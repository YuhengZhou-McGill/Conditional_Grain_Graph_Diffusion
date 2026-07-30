#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import csv
import random
import sys
import time
from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_
from torch_geometric.loader import DataLoader

SCRIPT_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd().resolve()
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import grain_diffusion_config as CFG
from grain_diffusion_diffusion_core import (
    PhysEdgeGraphDenoiser,
    CosineDiffusionSchedule,
    prepare_graphs_for_diffusion,
    build_diffusion_node_features,
    build_diffusion_edge_features,
    q_sample,
)
from grain_diffusion_utils import (
    ensure_parent,
    get_grain_volume_fraction,
    get_pool_weight,
    load_label_payload,
    resolve_path,
    torch_load_compat,
)


def split_train_val_indices(num_graphs: int, seed: int, val_ratio: float):
    if val_ratio <= 0:
        return list(range(num_graphs)), []
    g = torch.Generator().manual_seed(int(seed))
    perm = torch.randperm(num_graphs, generator=g).tolist()
    n_val = max(1, min(int(round(num_graphs * float(val_ratio))), num_graphs - 1))
    return perm[n_val:], perm[:n_val]


def subset_by_indices(seq, indices):
    return [seq[int(i)] for i in indices]


def run_one_epoch(*, model, loader, schedule, optimizer, scaler, device, cond_dropout, grad_clip, use_amp, train: bool):
    model.train(bool(train))
    loss_sum = 0.0
    n_batch = 0
    for batch_data in loader:
        batch_data = batch_data.to(device, non_blocking=(device.type == "cuda"))
        num_graph = int(batch_data.cond.shape[0])
        batch_index = batch_data.batch

        t_graph = torch.randint(0, schedule.num_diffusion_step, (num_graph,), device=device)
        t_node = t_graph[batch_index]

        cond_graph = batch_data.cond.float().view(num_graph, -1)
        if train and cond_dropout > 0:
            keep = (torch.rand(num_graph, device=device) > cond_dropout).float().view(-1, 1)
            cond_graph = cond_graph * keep

        x0 = torch.cat([batch_data.diff_rotvec0.float(), batch_data.diff_phase_logit0.float()], dim=-1)
        noise = torch.randn_like(x0)
        xt = q_sample(x0, t_node, schedule, noise)

        node_in = build_diffusion_node_features(xt[:, :3], xt[:, 3:4], get_grain_volume_fraction(batch_data).float())
        edge_in = build_diffusion_edge_features(batch_data.edge_contact_area_fraction.float())
        pool_weight = get_pool_weight(batch_data).float()

        if train:
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, enabled=use_amp):
                pred_noise = model(node_in, batch_data.edge_index, edge_in, batch_index, pool_weight, t_graph, cond_graph)
                loss = F.mse_loss(pred_noise, noise)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            with torch.no_grad(), torch.amp.autocast(device.type, enabled=use_amp):
                pred_noise = model(node_in, batch_data.edge_index, edge_in, batch_index, pool_weight, t_graph, cond_graph)
                loss = F.mse_loss(pred_noise, noise)

        loss_sum += float(loss.detach().cpu())
        n_batch += 1

    return loss_sum / max(n_batch, 1)


def main():
    dataset_pt = resolve_path(CFG.GRAPH_DATASET_PT)
    labels_pt = resolve_path(CFG.GRAPH_LABELS_PT)
    output_ckpt_pt = ensure_parent(CFG.DIFFUSION_MODEL_PT)
    output_log_csv = ensure_parent(CFG.DIFFUSION_TRAIN_LOG_CSV)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(CFG.USE_AMP and device.type == "cuda")

    torch.manual_seed(int(CFG.SEED))
    np.random.seed(int(CFG.SEED) % (2**32 - 1))
    random.seed(int(CFG.SEED))

    data_list = torch_load_compat(dataset_pt, map_location="cpu")
    label_tensor, label_names, _ = load_label_payload(labels_pt)

    cond_stats = prepare_graphs_for_diffusion(
        data_list,
        label_tensor,
        label_names,
        conditioning_target_names=CFG.DIFFUSION_CONDITION_TARGET_NAMES,
    )

    train_idx, val_idx = split_train_val_indices(len(data_list), seed=int(CFG.SEED), val_ratio=float(CFG.DIFFUSION_VAL_RATIO))
    train_data = subset_by_indices(data_list, train_idx)
    val_data = subset_by_indices(data_list, val_idx)
    print(f"num_graphs={len(data_list)} train={len(train_data)} val={len(val_data)}")

    train_loader = DataLoader(train_data, batch_size=int(CFG.BATCH_SIZE_DIFFUSION), shuffle=True, num_workers=0, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_data, batch_size=int(CFG.BATCH_SIZE_DIFFUSION), shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    g0 = train_data[0]
    node_input_dim = build_diffusion_node_features(g0.diff_rotvec0.float(), g0.diff_phase_logit0.float(), get_grain_volume_fraction(g0).float()).shape[1]
    edge_input_dim = build_diffusion_edge_features(g0.edge_contact_area_fraction.float()).shape[1]

    model = PhysEdgeGraphDenoiser(
        node_input_dim=node_input_dim,
        edge_input_dim=edge_input_dim,
        hidden_dim=int(CFG.HIDDEN_DIM_DIFFUSION),
        heads=CFG.HEADS,
        dropout=float(CFG.DROPOUT_DIFFUSION),
    ).to(device)

    schedule = CosineDiffusionSchedule(int(CFG.NUM_DIFFUSION_STEP)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(CFG.LR_DIFFUSION), weight_decay=float(CFG.WEIGHT_DECAY))
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    train_hist: List[float] = []
    val_hist: List[float] = []
    best_val = float("inf")
    best_epoch = -1
    best_state = None
    bad_epoch = 0
    patience = int(CFG.PATIENCE_DIFFUSION)

    with output_log_csv.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_loss", "epoch_sec", "lr"])

        for epoch in range(int(CFG.EPOCHS_DIFFUSION)):
            t0 = time.perf_counter()
            train_loss = run_one_epoch(model=model, loader=train_loader, schedule=schedule, optimizer=optimizer, scaler=scaler,
                                       device=device, cond_dropout=float(CFG.COND_DROPOUT), grad_clip=float(CFG.GRAD_CLIP), use_amp=use_amp, train=True)
            val_loss = run_one_epoch(model=model, loader=val_loader, schedule=schedule, optimizer=optimizer, scaler=scaler,
                                     device=device, cond_dropout=0.0, grad_clip=float(CFG.GRAD_CLIP), use_amp=use_amp, train=False)
            train_hist.append(float(train_loss))
            val_hist.append(float(val_loss))

            if val_loss < best_val:
                best_val = float(val_loss)
                best_epoch = int(epoch)
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                bad_epoch = 0
            else:
                bad_epoch += 1

            epoch_sec = time.perf_counter() - t0
            lr_cur = float(optimizer.param_groups[0]["lr"])
            writer.writerow([epoch, train_loss, val_loss, epoch_sec, lr_cur])
            f.flush()
            print(f"epoch={epoch:03d} train_loss={train_loss:.6f} val_loss={val_loss:.6f} epoch_sec={epoch_sec:.2f} lr={lr_cur:.2e}")

            if bad_epoch >= patience:
                print(f"Early stopping: no validation improvement for {patience} epochs.")
                break

    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        best_epoch = len(train_hist) - 1
        best_val = val_hist[-1] if val_hist else float("nan")
    model.load_state_dict(best_state)

    ckpt = {
        "kind": "physedge_graph_diffusion",
        "model_state_dict": model.state_dict(),
        "node_input_dim": int(node_input_dim),
        "edge_input_dim": int(edge_input_dim),
        "hidden_dim": int(CFG.HIDDEN_DIM_DIFFUSION),
        "heads": list(CFG.HEADS),
        "dropout": float(CFG.DROPOUT_DIFFUSION),
        "cond_dim": int(cond_stats.get("cond_dim", 3)),
        "state_dim": 4,
        "num_diffusion_step": int(CFG.NUM_DIFFUSION_STEP),
        "cond_dropout": float(CFG.COND_DROPOUT),
        "cond_stats": cond_stats,
        "conditioning_target_names": list(cond_stats.get("conditioning_target_names", [])),
        "conditioning_target_cols": list(cond_stats.get("conditioning_target_cols", [])),
        "train_indices": list(map(int, train_idx)),
        "val_indices": list(map(int, val_idx)),
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val),
    }
    torch.save(ckpt, output_ckpt_pt)
    print(f"Wrote checkpoint: {output_ckpt_pt}")
    print(f"Wrote log: {output_log_csv}")


if __name__ == "__main__":
    main()
