#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import copy
import csv
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import Dataset
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATv2Conv, global_max_pool

from grain_diffusion_utils import (
    FeatureNormalizer,
    build_forward_edge_features,
    build_forward_graph_features_batch,
    build_forward_graph_features_single,
    build_forward_node_features,
    compute_forward_feature_stats,
    denormalize_prediction,
    ensure_parent,
    get_pool_weight,
    load_label_payload,
    normalize_name,
    resolve_path,
    split_indices_by_names,
    take_first_n,
    torch_load_compat,
)


def detect_columns_by_names(label_names: Sequence[str], requested_names: Sequence[str]) -> Tuple[List[int], List[str]]:
    lookup = {normalize_name(name): i for i, name in enumerate(label_names)}
    cols, names = [], []
    for name in requested_names:
        key = normalize_name(name)
        if key not in lookup:
            raise KeyError(f"Requested target '{name}' not found in label names: {label_names}")
        cols.append(int(lookup[key]))
        names.append(label_names[lookup[key]])
    return cols, names


class StressDataset(Dataset):
    def __init__(
        self,
        graphs: Sequence[Data],
        sigma_raw: torch.Tensor,
        sigma_norm: torch.Tensor,
        strain_values: Sequence[float],
        graph_indices: Sequence[int],
    ) -> None:
        self.graphs = list(graphs)
        self.sigma_raw = sigma_raw
        self.sigma_norm = sigma_norm
        self.strain_values = [float(x) for x in strain_values]
        self.items: List[Tuple[int, int]] = []
        for gi in graph_indices:
            for si in range(len(self.strain_values)):
                self.items.append((int(gi), int(si)))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        graph_idx, strain_idx = self.items[idx]
        data = self.graphs[graph_idx].clone()
        data.strain_id = torch.tensor([strain_idx], dtype=torch.long)
        data.eps_cond = torch.tensor([self.strain_values[strain_idx]], dtype=torch.float32)
        data.y = self.sigma_norm[graph_idx, strain_idx].view(1, 1).float()
        data.y_raw = self.sigma_raw[graph_idx, strain_idx].view(1, 1).float()
        return data


class MLP(nn.Module):
    def __init__(self, dims: Sequence[int], dropout: float = 0.0) -> None:
        super().__init__()
        layers: List[nn.Module] = []
        for in_dim, out_dim in zip(dims[:-1], dims[1:]):
            layers.append(nn.Linear(in_dim, out_dim))
            if out_dim != dims[-1]:
                layers.append(nn.SiLU())
                if dropout > 0.0:
                    layers.append(nn.Dropout(dropout))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EdgeAwareGATBlock(nn.Module):
    def __init__(self, hidden_dim: int, heads: int, edge_dim: int, dropout: float) -> None:
        super().__init__()
        self.gat = GATv2Conv(
            hidden_dim, hidden_dim, heads=heads, concat=False,
            edge_dim=edge_dim, dropout=dropout, add_self_loops=False,
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.ffn = MLP([hidden_dim, hidden_dim * 2, hidden_dim], dropout=dropout)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        h = self.gat(x, edge_index, edge_attr)
        x = self.norm1(x + self.dropout(h))
        x = self.norm2(x + self.dropout(self.ffn(x)))
        return x


class GrainDiffusionStressPredictor(nn.Module):
    def __init__(
        self,
        node_input_dim: int,
        edge_input_dim: int,
        graph_scalar_dim: int,
        hidden_dim: int,
        heads: Sequence[int] = (3, 3, 2),
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.node_embed = MLP([node_input_dim, hidden_dim, hidden_dim], dropout=dropout)
        self.edge_embed = MLP([edge_input_dim, hidden_dim, hidden_dim], dropout=dropout)
        self.blocks = nn.ModuleList([EdgeAwareGATBlock(hidden_dim, int(h), hidden_dim, dropout) for h in heads])
        pooled_dim = len(heads) * hidden_dim * 3 + graph_scalar_dim + 1
        self.head = nn.Sequential(
            nn.Linear(pooled_dim, hidden_dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    @staticmethod
    def pool_one_layer(x: torch.Tensor, batch_index: torch.Tensor, pool_weight: torch.Tensor) -> torch.Tensor:
        pool_weight = pool_weight.view(-1, 1).to(x.dtype)
        num_graph = int(batch_index.max().item()) + 1 if batch_index.numel() > 0 else 1
        mean_num = torch.zeros(num_graph, x.shape[1], device=x.device, dtype=x.dtype)
        mean_den = torch.zeros(num_graph, 1, device=x.device, dtype=x.dtype)
        sq_num = torch.zeros(num_graph, x.shape[1], device=x.device, dtype=x.dtype)
        mean_num.index_add_(0, batch_index, x * pool_weight)
        sq_num.index_add_(0, batch_index, (x ** 2) * pool_weight)
        mean_den.index_add_(0, batch_index, pool_weight)
        mean = mean_num / mean_den.clamp_min(1e-12)
        second = sq_num / mean_den.clamp_min(1e-12)
        std = torch.sqrt(torch.clamp(second - mean ** 2, min=0.0) + 1e-8)
        mx = global_max_pool(x, batch_index)
        return torch.cat([mean, std, mx], dim=-1)

    def forward(
        self,
        node_feat: torch.Tensor,
        edge_index: torch.Tensor,
        edge_feat: torch.Tensor,
        batch_index: torch.Tensor,
        pool_weight: torch.Tensor,
        graph_scalar: torch.Tensor,
        eps_cond: torch.Tensor,
    ) -> torch.Tensor:
        x = self.node_embed(node_feat)
        e = self.edge_embed(edge_feat)
        pooled_list = []
        for block in self.blocks:
            x = block(x, edge_index, e)
            pooled_list.append(self.pool_one_layer(x, batch_index, pool_weight))
        parts = pooled_list + [graph_scalar, eps_cond]
        return self.head(torch.cat(parts, dim=-1))


def _model_inputs(batch, node_norm, edge_norm, graph_norm, cond_norm):
    node_feat = node_norm.normalize(build_forward_node_features(batch))
    edge_feat = edge_norm.normalize(build_forward_edge_features(batch))
    graph_scalar = graph_norm.normalize(build_forward_graph_features_batch(batch))
    pool_weight = get_pool_weight(batch)
    eps_cond = cond_norm.normalize(batch.eps_cond.float().view(-1, 1))
    return node_feat, edge_feat, graph_scalar, pool_weight, eps_cond


@torch.no_grad()
def predict_selected_stresses(
    graphs: Sequence[Data],
    model: GrainDiffusionStressPredictor,
    node_norm: FeatureNormalizer,
    edge_norm: FeatureNormalizer,
    graph_norm: FeatureNormalizer,
    cond_norm: FeatureNormalizer,
    target_stats: Dict[str, torch.Tensor],
    *,
    strain_values: Sequence[float],
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    loader = DataLoader(list(graphs), batch_size=batch_size, shuffle=False, num_workers=0)
    pred_cols = []
    for eps in strain_values:
        col = []
        for batch in loader:
            batch = batch.to(device)
            node_feat = node_norm.normalize(build_forward_node_features(batch))
            edge_feat = edge_norm.normalize(build_forward_edge_features(batch))
            graph_scalar = graph_norm.normalize(build_forward_graph_features_batch(batch))
            pool_weight = get_pool_weight(batch)
            eps_raw = torch.full((graph_scalar.shape[0], 1), float(eps), dtype=graph_scalar.dtype, device=batch.edge_index.device)
            eps_cond = cond_norm.normalize(eps_raw)
            pred = model(node_feat, batch.edge_index, edge_feat, batch.batch, pool_weight, graph_scalar, eps_cond)
            col.append(pred.detach().cpu())
        pred_cols.append(torch.cat(col, dim=0).view(-1))
    pred_norm = torch.stack(pred_cols, dim=1)
    return denormalize_prediction(pred_norm, target_stats)


def _prepare_target_stats(sigma_raw: torch.Tensor, train_indices: Sequence[int]) -> Dict[str, torch.Tensor]:
    idx_t = torch.as_tensor(list(train_indices), dtype=torch.long)
    mean = sigma_raw[idx_t].mean(dim=0)
    std = sigma_raw[idx_t].std(dim=0, unbiased=False).clamp_min(1e-12)
    sigma_norm = (sigma_raw - mean.view(1, -1)) / std.view(1, -1)
    return {"mean": mean, "std": std, "sigma_norm": sigma_norm}


def _run_epoch(model, loader, optimizer, device, node_norm, edge_norm, graph_norm, cond_norm, grad_clip, train):
    model.train(bool(train))
    loss_sum, n_batch = 0.0, 0
    for batch in loader:
        batch = batch.to(device)
        node_feat, edge_feat, graph_scalar, pool_weight, eps_cond = _model_inputs(batch, node_norm, edge_norm, graph_norm, cond_norm)
        if train:
            optimizer.zero_grad(set_to_none=True)
            pred = model(node_feat, batch.edge_index, edge_feat, batch.batch, pool_weight, graph_scalar, eps_cond)
            loss = torch.nn.functional.mse_loss(pred, batch.y)
            loss.backward()
            clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()
        else:
            with torch.no_grad():
                pred = model(node_feat, batch.edge_index, edge_feat, batch.batch, pool_weight, graph_scalar, eps_cond)
                loss = torch.nn.functional.mse_loss(pred, batch.y)
        loss_sum += float(loss.detach().cpu())
        n_batch += 1
    return loss_sum / max(n_batch, 1)


def train_forward_model(
    *,
    dataset_pt: str | Path,
    labels_pt: str | Path,
    output_ckpt_pt: str | Path,
    output_log_csv: str | Path,
    stress_target_names: Sequence[str],
    strain_values: Sequence[float],
    seed: int = 42,
    batch_size: int = 8,
    hidden_dim: int = 128,
    heads: Sequence[int] = (3, 3, 2),
    dropout: float = 0.10,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    epochs: int = 100,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    patience: int = 80,
    grad_clip: float = 1.0,
    max_train_graphs: Optional[int] = None,
    max_val_graphs: Optional[int] = None,
    max_test_graphs: Optional[int] = None,
) -> Dict[str, object]:
    dataset_pt = resolve_path(dataset_pt)
    labels_pt = resolve_path(labels_pt)
    output_ckpt_pt = ensure_parent(output_ckpt_pt)
    output_log_csv = ensure_parent(output_log_csv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)

    graphs: List[Data] = torch_load_compat(dataset_pt, map_location="cpu")
    label_tensor, label_names, graph_name_list = load_label_payload(labels_pt)
    stress_cols, stress_names = detect_columns_by_names(label_names, stress_target_names)

    train_idx, val_idx, test_idx = split_indices_by_names(graph_name_list, seed, val_ratio, test_ratio)
    train_idx = take_first_n(train_idx, max_train_graphs)
    val_idx = take_first_n(val_idx, max_val_graphs)
    test_idx = take_first_n(test_idx, max_test_graphs)

    sigma_raw = label_tensor[:, stress_cols].float()
    prep = _prepare_target_stats(sigma_raw, train_idx)
    sigma_norm = prep["sigma_norm"]
    target_stats = {"mean": prep["mean"], "std": prep["std"]}

    train_graphs = [graphs[i] for i in train_idx]
    feat_stats = compute_forward_feature_stats(train_graphs)
    node_norm = FeatureNormalizer(feat_stats["node_mean"], feat_stats["node_std"]).to(device)
    edge_norm = FeatureNormalizer(feat_stats["edge_mean"], feat_stats["edge_std"]).to(device)
    graph_norm = FeatureNormalizer(feat_stats["graph_mean"], feat_stats["graph_std"]).to(device)
    cond_vals = torch.tensor([[float(x)] for x in strain_values], dtype=torch.float32)
    cond_norm = FeatureNormalizer(cond_vals.mean(dim=0), cond_vals.std(dim=0, unbiased=False).clamp_min(1e-6)).to(device)

    train_loader = DataLoader(StressDataset(graphs, sigma_raw, sigma_norm, strain_values, train_idx), batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(StressDataset(graphs, sigma_raw, sigma_norm, strain_values, val_idx), batch_size=batch_size, shuffle=False, num_workers=0)

    sample_graph = graphs[train_idx[0]]
    node_dim = build_forward_node_features(sample_graph).shape[1]
    edge_dim = build_forward_edge_features(sample_graph).shape[1]
    graph_dim = build_forward_graph_features_single(sample_graph).shape[1]
    model = GrainDiffusionStressPredictor(node_dim, edge_dim, graph_dim, hidden_dim, heads, dropout).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=20)

    best_state = None
    best_val = float("inf")
    best_epoch = -1
    bad_epoch = 0

    with output_log_csv.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_loss", "epoch_sec", "lr"])
        for epoch in range(int(epochs)):
            t0 = time.perf_counter()
            train_loss = _run_epoch(model, train_loader, optimizer, device, node_norm, edge_norm, graph_norm, cond_norm, grad_clip, train=True)
            val_loss = _run_epoch(model, val_loader, optimizer, device, node_norm, edge_norm, graph_norm, cond_norm, grad_clip, train=False)
            scheduler.step(val_loss)
            epoch_sec = time.perf_counter() - t0
            lr_cur = float(optimizer.param_groups[0]["lr"])
            writer.writerow([epoch, train_loss, val_loss, epoch_sec, lr_cur])
            f.flush()
            print(f"epoch={epoch:03d} train_loss={train_loss:.6f} val_loss={val_loss:.6f} epoch_sec={epoch_sec:.2f} lr={lr_cur:.2e}")
            if val_loss < best_val:
                best_val = float(val_loss)
                best_epoch = int(epoch)
                bad_epoch = 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                bad_epoch += 1
            if bad_epoch >= int(patience):
                break

    if best_state is None:
        best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)

    ckpt = {
        "kind": "grain_diffusion_forward_stress_predictor",
        "model_state_dict": model.state_dict(),
        "feature_stats": feat_stats,
        "cond_stats": {"mean": cond_norm.mean.detach().cpu(), "std": cond_norm.std.detach().cpu()},
        "target_stats": target_stats,
        "node_input_dim": int(node_dim),
        "edge_input_dim": int(edge_dim),
        "graph_scalar_dim": int(graph_dim),
        "hidden_dim": int(hidden_dim),
        "heads": list(heads),
        "dropout": float(dropout),
        "stress_cols": list(stress_cols),
        "stress_names": list(stress_names),
        "strain_values": list(strain_values),
        "train_indices": list(train_idx),
        "val_indices": list(val_idx),
        "test_indices": list(test_idx),
        "graph_name_list": list(graph_name_list),
        "target_interface": {
            "elastic_label_for_E": "0.25",
            "elastic_strain_for_E": 0.0025,
            "yield_label_for_proxy": "1.00",
        },
    }
    torch.save(ckpt, output_ckpt_pt)
    return {"best_epoch": int(best_epoch), "best_val_loss": float(best_val)}


def load_forward_model_from_ckpt(
    ckpt_pt: str | Path,
    device: torch.device,
) -> Tuple[GrainDiffusionStressPredictor, FeatureNormalizer, FeatureNormalizer, FeatureNormalizer, FeatureNormalizer, Dict[str, torch.Tensor], Dict]:
    ckpt = torch_load_compat(ckpt_pt, map_location="cpu")
    model = GrainDiffusionStressPredictor(
        node_input_dim=int(ckpt["node_input_dim"]),
        edge_input_dim=int(ckpt["edge_input_dim"]),
        graph_scalar_dim=int(ckpt["graph_scalar_dim"]),
        hidden_dim=int(ckpt["hidden_dim"]),
        heads=ckpt["heads"],
        dropout=float(ckpt["dropout"]),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    feat_stats = ckpt["feature_stats"]
    node_norm = FeatureNormalizer(feat_stats["node_mean"], feat_stats["node_std"]).to(device)
    edge_norm = FeatureNormalizer(feat_stats["edge_mean"], feat_stats["edge_std"]).to(device)
    graph_norm = FeatureNormalizer(feat_stats["graph_mean"], feat_stats["graph_std"]).to(device)
    cond_stats = ckpt["cond_stats"]
    cond_norm = FeatureNormalizer(cond_stats["mean"], cond_stats["std"]).to(device)
    target_stats = {
        "mean": torch.as_tensor(ckpt["target_stats"]["mean"]).to(device),
        "std": torch.as_tensor(ckpt["target_stats"]["std"]).to(device),
    }
    return model, node_norm, edge_norm, graph_norm, cond_norm, target_stats, ckpt
