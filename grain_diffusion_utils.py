#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch_geometric.data import Data


def get_script_dir() -> Path:
    try:
        return Path(__file__).resolve().parent
    except NameError:
        return Path.cwd().resolve()


def resolve_path(path_text: str | Path) -> Path:
    path = Path(path_text)
    if path.is_absolute():
        return path
    return (get_script_dir() / path).resolve()


def ensure_parent(path_text: str | Path) -> Path:
    path = resolve_path(path_text)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def torch_load_compat(path_text: str | Path, map_location: str | torch.device = "cpu"):
    path = resolve_path(path_text)
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def normalize_name(text: str) -> str:
    return str(text).strip().lower().replace(" ", "").replace("_", "")


def load_label_payload(label_pt: str | Path) -> Tuple[torch.Tensor, List[str], List[str]]:
    payload = torch_load_compat(label_pt, map_location="cpu")
    return (
        payload["label_tensor"].float(),
        list(payload.get("label_name_list", [])),
        list(payload.get("name_list", [])),
    )


def split_indices_by_names(
    name_list: Sequence[str],
    seed: int,
    val_ratio: float,
    test_ratio: float,
) -> Tuple[List[int], List[int], List[int]]:
    names = [str(x) for x in name_list]
    if len(names) != len(set(names)):
        raise ValueError("Graph names must be unique for name-based split.")
    sorted_names = sorted(names)
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(sorted_names), generator=g).tolist()
    n_test = int(round(len(sorted_names) * test_ratio))
    n_val = int(round(len(sorted_names) * val_ratio))
    n_test = min(n_test, max(len(sorted_names) - 2, 0))
    n_val = min(n_val, max(len(sorted_names) - n_test - 1, 0))
    test_names = {sorted_names[i] for i in perm[:n_test]}
    val_names = {sorted_names[i] for i in perm[n_test:n_test + n_val]}
    train_idx, val_idx, test_idx = [], [], []
    for i, name in enumerate(names):
        if name in val_names:
            val_idx.append(i)
        elif name in test_names:
            test_idx.append(i)
        else:
            train_idx.append(i)
    return train_idx, val_idx, test_idx


def take_first_n(indices: Sequence[int], n_max: Optional[int]) -> List[int]:
    if n_max is None or int(n_max) <= 0:
        return list(indices)
    return list(indices[: int(n_max)])

def so3_hat(omega: torch.Tensor) -> torch.Tensor:
    ox, oy, oz = omega[..., 0], omega[..., 1], omega[..., 2]
    zero = torch.zeros_like(ox)
    row0 = torch.stack([zero, -oz, oy], dim=-1)
    row1 = torch.stack([oz, zero, -ox], dim=-1)
    row2 = torch.stack([-oy, ox, zero], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def so3_exp_map(omega: torch.Tensor) -> torch.Tensor:
    theta = torch.linalg.norm(omega, dim=-1, keepdim=True)
    theta_safe = theta.clamp_min(1e-8)
    axis = omega / theta_safe
    axis_hat = so3_hat(axis)
    axis_hat_sq = axis_hat @ axis_hat
    ident = torch.eye(3, device=omega.device, dtype=omega.dtype)
    ident = ident.view(*([1] * (omega.dim() - 1)), 3, 3).expand(*omega.shape[:-1], 3, 3)
    sin_theta = torch.sin(theta)[..., None]
    cos_theta = torch.cos(theta)[..., None]
    rot = ident + sin_theta * axis_hat + (1.0 - cos_theta) * axis_hat_sq
    small = (theta < 1e-6).float()[..., None]
    rot_small = ident + so3_hat(omega)
    return rot * (1.0 - small) + rot_small * small


def so3_log_map(rotation: torch.Tensor) -> torch.Tensor:
    trace = rotation[..., 0, 0] + rotation[..., 1, 1] + rotation[..., 2, 2]
    cos_theta = torch.clamp((trace - 1.0) / 2.0, -1.0 + 1e-6, 1.0 - 1e-6)
    theta = torch.acos(cos_theta)
    sin_theta = torch.sin(theta)
    factor = theta / (2.0 * sin_theta + 1e-12)
    omega_x = factor * (rotation[..., 2, 1] - rotation[..., 1, 2])
    omega_y = factor * (rotation[..., 0, 2] - rotation[..., 2, 0])
    omega_z = factor * (rotation[..., 1, 0] - rotation[..., 0, 1])
    omega = torch.stack([omega_x, omega_y, omega_z], dim=-1)
    small = (theta < 1e-4).unsqueeze(-1)
    omega_small = 0.5 * torch.stack(
        [
            rotation[..., 2, 1] - rotation[..., 1, 2],
            rotation[..., 0, 2] - rotation[..., 2, 0],
            rotation[..., 1, 0] - rotation[..., 0, 1],
        ],
        dim=-1,
    )
    return torch.where(small, omega_small, omega)


def euler_bunge_to_rotmat_torch(euler_rad: torch.Tensor) -> torch.Tensor:
    phi1 = euler_rad[..., 0]
    Phi = euler_rad[..., 1]
    phi2 = euler_rad[..., 2]
    c1 = torch.cos(phi1)
    s1 = torch.sin(phi1)
    c = torch.cos(Phi)
    s = torch.sin(Phi)
    c2 = torch.cos(phi2)
    s2 = torch.sin(phi2)
    r11 = c1 * c2 - s1 * s2 * c
    r12 = s1 * c2 + c1 * s2 * c
    r13 = s2 * s
    r21 = -c1 * s2 - s1 * c2 * c
    r22 = -s1 * s2 + c1 * c2 * c
    r23 = c2 * s
    r31 = s1 * s
    r32 = -c1 * s
    r33 = c
    row0 = torch.stack([r11, r12, r13], dim=-1)
    row1 = torch.stack([r21, r22, r23], dim=-1)
    row2 = torch.stack([r31, r32, r33], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def rotmat_to_euler_bunge_torch(rotation: torch.Tensor) -> torch.Tensor:
    r33 = rotation[..., 2, 2]
    Phi = torch.acos(torch.clamp(r33, -1.0 + 1e-6, 1.0 - 1e-6))
    sin_Phi = torch.sin(Phi)
    generic = (sin_Phi.abs() > 1e-6).float()
    phi1 = torch.atan2(rotation[..., 2, 0], -rotation[..., 2, 1]) * generic
    phi2 = torch.atan2(rotation[..., 0, 2], rotation[..., 1, 2]) * generic
    phi1 = torch.remainder(phi1, 2.0 * math.pi)
    phi2 = torch.remainder(phi2, 2.0 * math.pi)
    return torch.stack([phi1, Phi, phi2], dim=-1)


def get_phase_tensor(data) -> torch.Tensor:
    return data.phase.float().view(-1, 1)


def get_grain_volume_fraction(data) -> torch.Tensor:
    return data.grain_volume_fraction.float().view(-1, 1)


def get_pool_weight(data) -> torch.Tensor:
    return get_grain_volume_fraction(data)

def build_forward_node_features(data) -> torch.Tensor:
    phase = get_phase_tensor(data)
    ori = data.ori.float()
    trig = torch.cat([torch.sin(ori), torch.cos(ori)], dim=-1)
    vf = get_grain_volume_fraction(data)
    return torch.cat([phase, trig, vf], dim=-1)


def build_forward_edge_features(data) -> torch.Tensor:
    return data.edge_contact_area_fraction.float().view(-1, 1)


def build_forward_graph_features_single(data) -> torch.Tensor:
    vf_alpha = (get_grain_volume_fraction(data).view(-1) * get_phase_tensor(data).view(-1)).sum().view(1, 1)
    return vf_alpha.float()


def build_forward_graph_features_batch(batch_data) -> torch.Tensor:
    batch_index = batch_data.batch
    num_graph = int(batch_index.max().item()) + 1 if batch_index.numel() > 0 else 1
    vf = get_grain_volume_fraction(batch_data)
    out = torch.zeros(num_graph, 1, device=vf.device, dtype=vf.dtype)
    out.index_add_(0, batch_index, vf.view(-1, 1) * get_phase_tensor(batch_data).view(-1, 1))
    return out


@torch.no_grad()
def compute_forward_feature_stats(train_graphs: Sequence[Data]) -> Dict[str, torch.Tensor]:
    node_cat = torch.cat([build_forward_node_features(g) for g in train_graphs], dim=0)
    edge_cat = torch.cat([build_forward_edge_features(g) for g in train_graphs], dim=0)
    graph_cat = torch.cat([build_forward_graph_features_single(g) for g in train_graphs], dim=0)
    return {
        "node_mean": node_cat.mean(dim=0),
        "node_std": node_cat.std(dim=0, unbiased=False).clamp_min(1e-6),
        "edge_mean": edge_cat.mean(dim=0),
        "edge_std": edge_cat.std(dim=0, unbiased=False).clamp_min(1e-6),
        "graph_mean": graph_cat.mean(dim=0),
        "graph_std": graph_cat.std(dim=0, unbiased=False).clamp_min(1e-6),
    }


class FeatureNormalizer:
    def __init__(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.mean = mean
        self.std = std.clamp_min(1e-6) if std.numel() > 0 else std

    def to(self, device: torch.device) -> "FeatureNormalizer":
        return FeatureNormalizer(self.mean.to(device), self.std.to(device))

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        if self.mean.numel() == 0:
            return x
        return (x - self.mean) / self.std


def denormalize_prediction(pred_norm, target_stats):
    std = torch.as_tensor(target_stats["std"], device=pred_norm.device, dtype=pred_norm.dtype).view(1, -1)
    mean = torch.as_tensor(target_stats["mean"], device=pred_norm.device, dtype=pred_norm.dtype).view(1, -1)
    return pred_norm * std + mean


def array_stats(values: Sequence[float] | np.ndarray | torch.Tensor) -> Dict[str, float]:
    arr = np.asarray(values, dtype=float).reshape(-1)
    if arr.size == 0:
        return {"mean": float("nan"), "std": float("nan"), "min": float("nan"), "max": float("nan")}
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=0)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def write_series_stats_csv(path_text: str | Path, series_map: Dict[str, Sequence[float] | np.ndarray | torch.Tensor]) -> None:
    path = ensure_parent(path_text)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["series", "mean", "std", "min", "max"])
        for name, values in series_map.items():
            stats = array_stats(values)
            writer.writerow([str(name), stats["mean"], stats["std"], stats["min"], stats["max"]])


def resolve_sigma_condition_targets(
    *,
    target_sigma_025: Optional[float],
    target_sigma_100: Optional[float],
    target_E: Optional[float],
    target_Yield: Optional[float],
    elastic_strain_for_E: float,
) -> Tuple[float, float]:
    if target_sigma_025 is not None and target_sigma_100 is not None:
        return float(target_sigma_025), float(target_sigma_100)
    if target_E is None or target_Yield is None:
        raise ValueError("Need either (target_sigma_025, target_sigma_100) or (target_E, target_Yield).")
    strain = max(float(elastic_strain_for_E), 1e-12)
    return float(target_E) * strain, float(target_Yield)


def find_named_target_index(target_names: Sequence[str], query: str) -> int:
    q = normalize_name(query)
    for idx, name in enumerate(target_names):
        if normalize_name(name) == q:
            return int(idx)
    raise KeyError(f"Could not find target {query!r} in {list(target_names)}")


@torch.no_grad()
def extract_E_yield_from_stress_prediction(
    prediction_matrix: torch.Tensor,
    target_names: Sequence[str],
    *,
    elastic_label_for_E: str = "0.25",
    elastic_strain_for_E: float = 0.0025,
    yield_label_for_proxy: str = "1.00",
) -> Tuple[torch.Tensor, torch.Tensor]:
    e_idx = find_named_target_index(target_names, elastic_label_for_E)
    y_idx = find_named_target_index(target_names, yield_label_for_proxy)
    strain = max(float(elastic_strain_for_E), 1e-12)
    pred_E = prediction_matrix[:, e_idx].float() / strain
    pred_Y = prediction_matrix[:, y_idx].float()
    return pred_E, pred_Y


def _passes_one_range(value: float, value_range: Optional[Tuple[Optional[float], Optional[float]]]) -> bool:
    if value_range is None:
        return True
    lo, hi = value_range
    x = float(value)
    if lo is not None and x < float(lo):
        return False
    if hi is not None and x > float(hi):
        return False
    return True


def candidate_passes_filters(
    *,
    pred_vf: float,
    pred_E: float,
    pred_Yield: float,
    vf_range: Optional[Tuple[Optional[float], Optional[float]]] = None,
    E_range: Optional[Tuple[Optional[float], Optional[float]]] = None,
    Yield_range: Optional[Tuple[Optional[float], Optional[float]]] = None,
) -> bool:
    return (
        _passes_one_range(pred_vf, vf_range)
        and _passes_one_range(pred_E, E_range)
        and _passes_one_range(pred_Yield, Yield_range)
    )
