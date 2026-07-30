#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.nn import GATv2Conv, global_max_pool

from grain_diffusion_utils import (
    euler_bunge_to_rotmat_torch,
    get_grain_volume_fraction,
    get_pool_weight,
    normalize_name,
    rotmat_to_euler_bunge_torch,
    so3_exp_map,
    so3_log_map,
    torch_load_compat,
)

def sinusoidal_time_embedding(time_step: torch.Tensor, embedding_dim: int) -> torch.Tensor:
    half_dim = embedding_dim // 2
    device = time_step.device
    exponent = -math.log(10000.0) / max(half_dim - 1, 1)
    freqs = torch.exp(torch.arange(half_dim, device=device).float() * exponent)
    angle = time_step.float()[:, None] * freqs[None, :]
    emb = torch.cat([torch.sin(angle), torch.cos(angle)], dim=-1)
    if embedding_dim % 2 == 1:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb


class CosineDiffusionSchedule:
    def __init__(self, num_diffusion_step: int, s: float = 0.008) -> None:
        self.num_diffusion_step = int(num_diffusion_step)
        steps = self.num_diffusion_step
        t = torch.linspace(0, steps, steps + 1, dtype=torch.float32) / steps
        f_t = torch.cos(((t + s) / (1 + s)) * math.pi / 2) ** 2
        alpha_bar = f_t / f_t[0]
        beta = 1.0 - (alpha_bar[1:] / alpha_bar[:-1])
        beta = beta.clamp(1e-5, 0.999)
        alpha = 1.0 - beta
        alpha_bar = torch.cumprod(alpha, dim=0)
        alpha_bar_prev = torch.cat([torch.ones(1), alpha_bar[:-1]], dim=0)
        posterior_variance = beta * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar)
        posterior_variance = posterior_variance.clamp_min(1e-12)
        self.beta = beta
        self.alpha = alpha
        self.alpha_bar = alpha_bar
        self.alpha_bar_prev = alpha_bar_prev
        self.posterior_variance = posterior_variance

    def to(self, device: torch.device) -> "CosineDiffusionSchedule":
        self.beta = self.beta.to(device)
        self.alpha = self.alpha.to(device)
        self.alpha_bar = self.alpha_bar.to(device)
        self.alpha_bar_prev = self.alpha_bar_prev.to(device)
        self.posterior_variance = self.posterior_variance.to(device)
        return self


def _extract_schedule_value(schedule: torch.Tensor, time_step: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    gathered = schedule[time_step]
    while gathered.dim() < target.dim():
        gathered = gathered.unsqueeze(-1)
    return gathered


def q_sample(x0: torch.Tensor, time_step: torch.Tensor, schedule: CosineDiffusionSchedule, noise: torch.Tensor) -> torch.Tensor:
    sqrt_ab = torch.sqrt(_extract_schedule_value(schedule.alpha_bar, time_step, x0))
    sqrt_1mab = torch.sqrt(1.0 - _extract_schedule_value(schedule.alpha_bar, time_step, x0))
    return sqrt_ab * x0 + sqrt_1mab * noise


def p_sample(xt: torch.Tensor, pred_noise: torch.Tensor, time_step: torch.Tensor, schedule: CosineDiffusionSchedule) -> torch.Tensor:
    beta_t = _extract_schedule_value(schedule.beta, time_step, xt)
    alpha_t = _extract_schedule_value(schedule.alpha, time_step, xt)
    alpha_bar_t = _extract_schedule_value(schedule.alpha_bar, time_step, xt)
    sqrt_one_minus_alpha_bar_t = torch.sqrt(1.0 - alpha_bar_t)
    mean = (1.0 / torch.sqrt(alpha_t)) * (xt - (beta_t / (sqrt_one_minus_alpha_bar_t + 1e-12)) * pred_noise)
    posterior_var = _extract_schedule_value(schedule.posterior_variance, time_step, xt)
    noise = torch.randn_like(xt)
    mask = (time_step != 0).float()
    while mask.dim() < xt.dim():
        mask = mask.unsqueeze(-1)
    return mean + mask * torch.sqrt(posterior_var) * noise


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
        self.gat = GATv2Conv(hidden_dim, hidden_dim, heads=heads, concat=False, edge_dim=edge_dim, dropout=dropout, add_self_loops=False)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.ffn = MLP([hidden_dim, hidden_dim * 2, hidden_dim], dropout=dropout)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        h = self.gat(x, edge_index, edge_attr)
        x = self.norm1(x + self.dropout(h))
        x = self.norm2(x + self.dropout(self.ffn(x)))
        return x


class PhysEdgeGraphDenoiser(nn.Module):
    def __init__(
        self,
        node_input_dim: int,
        edge_input_dim: int,
        hidden_dim: int,
        heads: Sequence[int],
        dropout: float,
        cond_dim: int = 3,
        state_dim: int = 4,
    ) -> None:
        super().__init__()
        self.time_dim = hidden_dim
        self.cond_dim = int(cond_dim)
        self.node_embed = MLP([node_input_dim, hidden_dim, hidden_dim], dropout=dropout)
        self.edge_embed = MLP([edge_input_dim, hidden_dim, hidden_dim], dropout=dropout)
        self.blocks = nn.ModuleList([EdgeAwareGATBlock(hidden_dim, int(h), hidden_dim, dropout) for h in heads])
        self.time_mlp = MLP([hidden_dim, hidden_dim, hidden_dim], dropout=dropout)
        self.cond_mlp = MLP([cond_dim, hidden_dim, hidden_dim], dropout=dropout)
        graph_context_in_dim = len(heads) * hidden_dim * 3 + hidden_dim + hidden_dim
        self.graph_context = nn.Sequential(
            nn.Linear(graph_context_in_dim, hidden_dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
        )
        self.out = MLP([len(heads) * hidden_dim + hidden_dim, hidden_dim * 2, hidden_dim, state_dim], dropout=0.0)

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
        node_input: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        batch_index: torch.Tensor,
        pool_weight: torch.Tensor,
        time_graph: torch.Tensor,
        cond_graph: torch.Tensor,
    ) -> torch.Tensor:
        x = self.node_embed(node_input)
        e = self.edge_embed(edge_attr)
        node_states = []
        pooled_states = []
        for block in self.blocks:
            x = block(x, edge_index, e)
            node_states.append(x)
            pooled_states.append(self.pool_one_layer(x, batch_index, pool_weight))

        t_emb_graph = self.time_mlp(sinusoidal_time_embedding(time_graph, self.time_dim))
        c_emb_graph = self.cond_mlp(cond_graph)
        graph_context = self.graph_context(torch.cat(pooled_states + [t_emb_graph, c_emb_graph], dim=-1))
        node_context = graph_context[batch_index]
        node_stack = torch.cat(node_states, dim=-1)
        return self.out(torch.cat([node_stack, node_context], dim=-1))


def detect_conditioning_stress_columns(
    label_names: Sequence[str],
    conditioning_target_names: Sequence[str],
) -> Tuple[List[int], List[str]]:
    lookup = {normalize_name(name): i for i, name in enumerate(label_names)}
    cols: List[int] = []
    names: List[str] = []
    for name in conditioning_target_names:
        key = normalize_name(name)
        if key not in lookup:
            raise KeyError(f"Conditioning target '{name}' not found in label names {label_names}")
        cols.append(int(lookup[key]))
        names.append(label_names[lookup[key]])
    if len(cols) != 2:
        raise ValueError("Diffusion conditioning expects exactly two stress labels.")
    return cols, names


def _zscore_tensor(x: torch.Tensor) -> Tuple[torch.Tensor, float, float]:
    mean = x.mean()
    std = x.std(unbiased=False).clamp_min(1e-12)
    return (x - mean) / std, float(mean.item()), float(std.item())


def _normalize_scalar(value: float, mean: float, std: float) -> float:
    return (float(value) - float(mean)) / max(float(std), 1e-12)


def convert_target_E_yield_to_sigma_proxy(target_E: float, target_Yield: float, elastic_strain_for_E: float = 0.0025) -> Tuple[float, float]:
    strain = max(float(elastic_strain_for_E), 1e-12)
    return float(target_E) * strain, float(target_Yield)


def build_condition_vector(
    *,
    target_vf_alpha: float,
    cond_stats: Dict[str, float],
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    target_sigma_025: Optional[float] = None,
    target_sigma_100: Optional[float] = None,
    target_E: Optional[float] = None,
    target_Yield: Optional[float] = None,
    elastic_strain_for_E: float = 0.0025,
) -> torch.Tensor:
    if target_sigma_025 is None or target_sigma_100 is None:
        if target_E is None or target_Yield is None:
            raise ValueError("Need either target_sigma_025/target_sigma_100 or target_E/target_Yield.")
        target_sigma_025, target_sigma_100 = convert_target_E_yield_to_sigma_proxy(target_E, target_Yield, elastic_strain_for_E)
    return torch.tensor(
        [
            _normalize_scalar(target_sigma_025, cond_stats["sigma_025_mean"], cond_stats["sigma_025_std"]),
            _normalize_scalar(target_sigma_100, cond_stats["sigma_100_mean"], cond_stats["sigma_100_std"]),
            _normalize_scalar(target_vf_alpha, cond_stats["vf_alpha_mean"], cond_stats["vf_alpha_std"]),
        ],
        device=device,
        dtype=dtype,
    ).view(1, 3)


def prepare_graphs_for_diffusion(
    data_list,
    label_tensor: torch.Tensor,
    label_names: Sequence[str],
    conditioning_target_names: Sequence[str],
) -> Dict[str, object]:
    stress_cols, stress_names = detect_conditioning_stress_columns(label_names, conditioning_target_names)
    sigma_raw = label_tensor[:, stress_cols].float()
    vf_alpha_raw = torch.tensor(
        [float((data.grain_volume_fraction.view(-1) * data.phase.view(-1)).sum().item()) for data in data_list],
        dtype=torch.float32,
    )
    sigma_025_norm, sigma_025_mean, sigma_025_std = _zscore_tensor(sigma_raw[:, 0])
    sigma_100_norm, sigma_100_mean, sigma_100_std = _zscore_tensor(sigma_raw[:, 1])
    vf_alpha_norm, vf_alpha_mean, vf_alpha_std = _zscore_tensor(vf_alpha_raw)

    for i, data in enumerate(data_list):
        data.diff_rotvec0 = so3_log_map(euler_bunge_to_rotmat_torch(data.ori.float())).cpu().contiguous()
        data.diff_phase_logit0 = data.phase_logit.float().cpu().contiguous()
        data.cond = torch.tensor(
            [float(sigma_025_norm[i].item()), float(sigma_100_norm[i].item()), float(vf_alpha_norm[i].item())],
            dtype=torch.float32,
        ).view(1, 3)

    return {
        "conditioning_mode": "stress_0.25_stress_1.00_vf_alpha",
        "conditioning_target_cols": [int(col) for col in stress_cols],
        "conditioning_target_names": list(stress_names),
        "cond_dim": 3,
        "sigma_025_mean": sigma_025_mean,
        "sigma_025_std": sigma_025_std,
        "sigma_100_mean": sigma_100_mean,
        "sigma_100_std": sigma_100_std,
        "vf_alpha_mean": vf_alpha_mean,
        "vf_alpha_std": vf_alpha_std,
    }


def build_diffusion_node_features(rotvec_t: torch.Tensor, phase_logit_t: torch.Tensor, grain_volume_fraction: torch.Tensor) -> torch.Tensor:
    return torch.cat([rotvec_t, phase_logit_t, grain_volume_fraction], dim=-1)


def build_diffusion_edge_features(edge_contact_area_fraction: torch.Tensor) -> torch.Tensor:
    return edge_contact_area_fraction.float().view(-1, 1)


def load_diffusion_model_from_ckpt(ckpt_path: str | Path, device: torch.device) -> Tuple[PhysEdgeGraphDenoiser, CosineDiffusionSchedule, Dict]:
    ckpt = torch_load_compat(ckpt_path, map_location="cpu")
    model = PhysEdgeGraphDenoiser(
        node_input_dim=int(ckpt["node_input_dim"]),
        edge_input_dim=int(ckpt["edge_input_dim"]),
        hidden_dim=int(ckpt["hidden_dim"]),
        heads=ckpt["heads"],
        dropout=float(ckpt.get("dropout", 0.0)),
        cond_dim=int(ckpt.get("cond_dim", 3)),
        state_dim=int(ckpt.get("state_dim", 4)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    schedule = CosineDiffusionSchedule(int(ckpt["num_diffusion_step"])).to(device)
    return model, schedule, ckpt


@torch.no_grad()
def classifier_free_noise_prediction(
    model: PhysEdgeGraphDenoiser,
    node_in: torch.Tensor,
    edge_index: torch.Tensor,
    edge_in: torch.Tensor,
    batch_index: torch.Tensor,
    pool_weight: torch.Tensor,
    time_graph: torch.Tensor,
    cond_graph: torch.Tensor,
    guidance_scale: float,
) -> torch.Tensor:
    if guidance_scale <= 1.0:
        return model(node_in, edge_index, edge_in, batch_index, pool_weight, time_graph, cond_graph)
    pred_uncond = model(node_in, edge_index, edge_in, batch_index, pool_weight, time_graph, torch.zeros_like(cond_graph))
    pred_cond = model(node_in, edge_index, edge_in, batch_index, pool_weight, time_graph, cond_graph)
    return pred_uncond + guidance_scale * (pred_cond - pred_uncond)


@torch.no_grad()
def shift_phase_logits_to_target_vf(phase_logit: torch.Tensor, grain_volume_fraction: torch.Tensor, target_vf: float, num_iter: int = 48) -> torch.Tensor:
    target_vf = float(np.clip(target_vf, 1e-6, 1.0 - 1e-6))
    weights = grain_volume_fraction.view(-1)
    lo = torch.tensor(-30.0, device=phase_logit.device, dtype=phase_logit.dtype)
    hi = torch.tensor(30.0, device=phase_logit.device, dtype=phase_logit.dtype)

    def vf_for_delta(delta):
        prob = torch.sigmoid(phase_logit.view(-1) + delta)
        return float((weights * prob).sum().item())

    for _ in range(num_iter):
        mid = 0.5 * (lo + hi)
        if vf_for_delta(mid) < target_vf:
            lo = mid
        else:
            hi = mid
    delta = 0.5 * (lo + hi)
    return phase_logit + delta


@torch.no_grad()
def _materialize_graph_state(input_graph, rotvec_out: torch.Tensor, phase_logit_out: torch.Tensor):
    out_graph = input_graph.clone()
    out_graph.ori = rotmat_to_euler_bunge_torch(so3_exp_map(rotvec_out)).detach().cpu()
    out_graph.phase_logit = phase_logit_out.detach().cpu()
    out_graph.phase = (torch.sigmoid(phase_logit_out) > 0.5).float().detach().cpu()
    out_graph.graph_vf_alpha = torch.tensor(
        [(out_graph.grain_volume_fraction.view(-1) * out_graph.phase.view(-1)).sum().item()],
        dtype=torch.float32,
    ).view(1, 1)
    return out_graph


@torch.no_grad()
def sample_conditioned_graph_from_input(
    input_graph,
    diffusion_model: PhysEdgeGraphDenoiser,
    diffusion_schedule: CosineDiffusionSchedule,
    diffusion_ckpt: Dict,
    *,
    target_vf_alpha: float,
    target_sigma_025: Optional[float] = None,
    target_sigma_100: Optional[float] = None,
    target_E: Optional[float] = None,
    target_Yield: Optional[float] = None,
    guidance_scale: float = 2.0,
    start_from_input_noise_step: Optional[int] = None,
    use_vf_projection_each_step: bool = True,
    random_seed: Optional[int] = None,
    elastic_strain_for_E: float = 0.0025,
):
    if random_seed is not None:
        torch.manual_seed(int(random_seed))
        np.random.seed(int(random_seed) % (2**32 - 1))
        random.seed(int(random_seed))

    device = next(diffusion_model.parameters()).device
    graph = input_graph.clone().to(device)

    cond_graph = build_condition_vector(
        target_vf_alpha=target_vf_alpha,
        target_sigma_025=target_sigma_025,
        target_sigma_100=target_sigma_100,
        target_E=target_E,
        target_Yield=target_Yield,
        cond_stats=diffusion_ckpt["cond_stats"],
        device=device,
        dtype=graph.ori.dtype,
        elastic_strain_for_E=elastic_strain_for_E,
    )

    rotvec0 = so3_log_map(euler_bunge_to_rotmat_torch(graph.ori.float()))
    phase_logit0 = graph.phase_logit.float().view(-1, 1)
    x0 = torch.cat([rotvec0, phase_logit0], dim=-1)
    batch_index = torch.zeros(graph.ori.shape[0], device=device, dtype=torch.long)
    grain_volume_fraction = get_grain_volume_fraction(graph).float()
    pool_weight = get_pool_weight(graph).float()
    edge_in = build_diffusion_edge_features(graph.edge_contact_area_fraction.float())

    T = diffusion_schedule.num_diffusion_step
    if start_from_input_noise_step is None:
        x_t = torch.randn_like(x0)
        start_t = T - 1
    else:
        start_t = int(max(0, min(T - 1, start_from_input_noise_step)))
        t_node = torch.full((graph.ori.shape[0],), start_t, device=device, dtype=torch.long)
        x_t = q_sample(x0, t_node, diffusion_schedule, torch.randn_like(x0))

    for t in range(start_t, -1, -1):
        t_graph = torch.tensor([t], device=device, dtype=torch.long)
        t_node = torch.full((graph.ori.shape[0],), t, device=device, dtype=torch.long)
        node_in = build_diffusion_node_features(x_t[:, :3], x_t[:, 3:4], grain_volume_fraction)
        pred_noise = classifier_free_noise_prediction(
            diffusion_model, node_in, graph.edge_index, edge_in, batch_index, pool_weight, t_graph, cond_graph, guidance_scale,
        )
        x_prev = p_sample(x_t, pred_noise, t_node, diffusion_schedule)
        if use_vf_projection_each_step:
            phase_proj = shift_phase_logits_to_target_vf(x_prev[:, 3:4], grain_volume_fraction, target_vf_alpha)
            x_prev = torch.cat([x_prev[:, :3], phase_proj], dim=-1)
        x_t = x_prev

    return _materialize_graph_state(input_graph, x_t[:, :3], x_t[:, 3:4])
