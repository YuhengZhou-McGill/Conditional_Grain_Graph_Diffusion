#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List

import numpy as np


def _normalize(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if n < eps:
        raise ValueError(f"Cannot normalize near-zero vector: {v}")
    return v / n


def _make_frame(x_dir: np.ndarray, z_dir: np.ndarray) -> np.ndarray:
    z = _normalize(z_dir)
    x = np.asarray(x_dir, dtype=np.float64)
    x = x - float(np.dot(x, z)) * z
    x = _normalize(x)
    y = _normalize(np.cross(z, x))
    x = _normalize(np.cross(y, z))
    return np.column_stack([x, y, z])


def _unique_frames(frames: Iterable[np.ndarray], tol_decimals: int = 8) -> np.ndarray:
    out: List[np.ndarray] = []
    seen = set()
    for F in frames:
        key = tuple(np.round(F.reshape(-1), tol_decimals))
        if key not in seen:
            seen.add(key)
            out.append(F)
    return np.stack(out, axis=0)


def _build_alpha_template_frames() -> np.ndarray:
    frames = []
    c_dirs = [np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, -1.0])]
    for c in c_dirs:
        for k in range(6):
            ang = math.radians(30.0 + 60.0 * k)
            a = np.array([math.cos(ang), math.sin(ang), 0.0], dtype=np.float64)
            frames.append(_make_frame(a, c))
    return _unique_frames(frames)


def _build_beta_template_frames() -> np.ndarray:
    frames = []
    normals = []

    for i, j in [(0, 1), (0, 2), (1, 2)]:
        for si in [-1.0, 1.0]:
            for sj in [-1.0, 1.0]:
                v = np.zeros(3, dtype=np.float64)
                v[i] = si
                v[j] = sj
                normals.append(v)

    dirs = []
    for sx in [-1.0, 1.0]:
        for sy in [-1.0, 1.0]:
            for sz in [-1.0, 1.0]:
                dirs.append(np.array([sx, sy, sz], dtype=np.float64))

    for n in normals:
        for d in dirs:
            if abs(float(np.dot(n, d))) < 1.0e-12:
                frames.append(_make_frame(d, n))
    return _unique_frames(frames)


ALPHA_TEMPLATE_FRAMES = _build_alpha_template_frames()
BETA_TEMPLATE_FRAMES = _build_beta_template_frames()


def _bunge_euler_to_matrix_np(phi1: float, Phi: float, phi2: float) -> np.ndarray:

    c1, s1 = math.cos(phi1), math.sin(phi1)
    c, s = math.cos(Phi), math.sin(Phi)
    c2, s2 = math.cos(phi2), math.sin(phi2)
    return np.array(
        [
            [c1 * c2 - s1 * s2 * c,  s1 * c2 + c1 * s2 * c,  s2 * s],
            [-c1 * s2 - s1 * c2 * c, -s1 * s2 + c1 * c2 * c, c2 * s],
            [s1 * s,                -c1 * s,                 c],
        ],
        dtype=np.float64,
    )


def _rotation_angle_deg_from_trace(trace_value):
    x = (np.asarray(trace_value) - 1.0) / 2.0
    x = np.clip(x, -1.0, 1.0)
    return np.degrees(np.arccos(x))


def _get_phase_probability(g: Any) -> np.ndarray:
    return g.phase.detach().float().view(-1).cpu().numpy()


def _get_rotation_matrices(g: Any, *, euler_in_degrees: bool = False) -> np.ndarray:
    ori = g.ori.detach().float().cpu().numpy()
    if euler_in_degrees:
        ori = np.deg2rad(ori)
    return np.stack([_bunge_euler_to_matrix_np(*row) for row in ori], axis=0)


def _beta_candidates_for_alpha(
    g: Any,
    alpha_node: int,
    beta_nodes: np.ndarray,
    *,
    search_mode: str,
    fallback_to_all_beta: bool,
) -> np.ndarray:
    if str(search_mode).lower() in {"all", "global"}:
        return beta_nodes

    if not hasattr(g, "edge_index") or g.edge_index is None:
        return beta_nodes if fallback_to_all_beta else np.array([], dtype=int)

    ei = g.edge_index.detach().cpu().numpy()
    neigh = set(ei[1, ei[0] == alpha_node].tolist()) | set(ei[0, ei[1] == alpha_node].tolist())
    beta_set = set(beta_nodes.tolist())
    neigh_beta = np.array([n for n in neigh if n in beta_set], dtype=int)

    if neigh_beta.size == 0 and fallback_to_all_beta:
        return beta_nodes
    return neigh_beta


def compute_bor_fraction_stats(
    g: Any,
    *,
    threshold_deg: float = 15.0,
    search_mode: str = "neighbor",
    euler_in_degrees: bool = False,
    alpha_phase_threshold: float = 0.5,
    fallback_to_all_beta: bool = False,
) -> Dict[str, float | int]:
    phase_prob = _get_phase_probability(g)
    alpha_nodes = np.where(phase_prob > float(alpha_phase_threshold))[0]
    beta_nodes = np.where(phase_prob <= float(alpha_phase_threshold))[0]

    def empty() -> Dict[str, float | int]:
        return {
            "num_alpha_total": int(alpha_nodes.size),
            "num_beta_total": int(beta_nodes.size),
            "num_alpha_used": 0,
            "mean_min_bor_deg": float("nan"),
            "std_min_bor_deg": float("nan"),
            "min_min_bor_deg": float("nan"),
            "max_min_bor_deg": float("nan"),
            "frac_bor_lt_threshold": float("nan"),
            "frac_bor_lt_5": float("nan"),
            "frac_bor_lt_10": float("nan"),
            "frac_bor_lt_15": float("nan"),
            "avg_num_beta_candidates": float("nan"),
        }

    if alpha_nodes.size == 0 or beta_nodes.size == 0:
        return empty()

    R = np.swapaxes(
        _get_rotation_matrices(g, euler_in_degrees=euler_in_degrees), -1, -2
    )
    beta_R = R[beta_nodes]
    beta_frames_all = np.einsum("nij,vjk->nvik", beta_R, BETA_TEMPLATE_FRAMES)

    graph_angles: List[float] = []
    candidate_counts: List[int] = []

    for a_node in alpha_nodes.tolist():
        cand_beta_nodes = _beta_candidates_for_alpha(
            g,
            int(a_node),
            beta_nodes,
            search_mode=search_mode,
            fallback_to_all_beta=bool(fallback_to_all_beta),
        )
        if cand_beta_nodes.size == 0:
            continue

        A = np.einsum("ij,vjk->vik", R[a_node], ALPHA_TEMPLATE_FRAMES)
        beta_pos = np.searchsorted(beta_nodes, cand_beta_nodes)
        B = beta_frames_all[beta_pos].reshape(-1, 3, 3)
        traces = np.einsum("aij,bij->ab", A, B)
        angles = _rotation_angle_deg_from_trace(traces)
        graph_angles.append(float(np.min(angles)))
        candidate_counts.append(int(cand_beta_nodes.size))

    arr = np.asarray(graph_angles, dtype=np.float64)
    if arr.size == 0:
        return empty()

    return {
        "num_alpha_total": int(alpha_nodes.size),
        "num_beta_total": int(beta_nodes.size),
        "num_alpha_used": int(arr.size),
        "mean_min_bor_deg": float(np.mean(arr)),
        "std_min_bor_deg": float(np.std(arr, ddof=0)),
        "min_min_bor_deg": float(np.min(arr)),
        "max_min_bor_deg": float(np.max(arr)),
        "frac_bor_lt_threshold": float(np.mean(arr < float(threshold_deg))),
        "frac_bor_lt_5": float(np.mean(arr < 5.0)),
        "frac_bor_lt_10": float(np.mean(arr < 10.0)),
        "frac_bor_lt_15": float(np.mean(arr < 15.0)),
        "avg_num_beta_candidates": float(np.mean(candidate_counts)) if candidate_counts else float("nan"),
    }
