#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import csv
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from grain_diffusion_diffusion_core import (
    load_diffusion_model_from_ckpt,
    sample_conditioned_graph_from_input,
)
from grain_diffusion_forward_core import (
    load_forward_model_from_ckpt,
    predict_selected_stresses,
)
from grain_diffusion_bor_utils import compute_bor_fraction_stats
from grain_diffusion_utils import (
    euler_bunge_to_rotmat_torch,
    extract_E_yield_from_stress_prediction,
    resolve_path,
    resolve_sigma_condition_targets,
    torch_load_compat,
)


def _safe_tess_name(graph_name: str) -> str:
    graph_name = str(graph_name)
    return graph_name if graph_name.lower().endswith(".tess") else f"{graph_name}.tess"


def _safe_output_tess_name(graph_name: str, suffix: str = "_conditioned") -> str:
    graph_name = str(graph_name)
    stem = graph_name[:-5] if graph_name.lower().endswith(".tess") else graph_name
    return f"{stem}{suffix}.tess"


def _score_component_key(component: object) -> str:
    return str(component).strip().lower().replace("-", "_").replace(" ", "_")


def _is_bor_component(component: object) -> bool:
    return _score_component_key(component) in {"bor", "bor_fraction", "bor_frac", "bor_lt", "bor_lt_threshold", "local_bor", "local_bor_fraction"}


def _bor_fraction_for_score(value: object) -> float:
    try:
        x = float(value)
    except Exception:
        return 0.0
    return float(np.clip(x, 0.0, 1.0)) if np.isfinite(x) else 0.0


def _empty_bor_stats() -> Dict[str, float]:
    keys = ["mean_min_bor_deg", "frac_bor_lt_threshold", "frac_bor_lt_5", "frac_bor_lt_10", "frac_bor_lt_15"]
    stats = {k: float("nan") for k in keys}
    stats["num_alpha_used"] = 0
    return stats


def _score_candidate(
    *,
    score_components: Sequence[str],
    pred_vf: float,
    pred_E: float,
    pred_Yield: float,
    target_vf_alpha: float,
    target_E: float,
    target_Yield: float,
    score_weights: Optional[Dict[str, float]],
    pred_bor_fraction: float,
) -> float:

    score = 0.0
    weights_lower = {_score_component_key(k): float(v) for k, v in (score_weights or {}).items()}
    for component in score_components:
        key = _score_component_key(component)
        weight = float(weights_lower.get(key, 1.0))
        if key == "vf_alpha":
            score += weight * abs(float(pred_vf) - float(target_vf_alpha))
        elif key == "e":
            score += weight * (abs(float(pred_E) - float(target_E)) / max(abs(float(target_E)), 1.0))
        elif key == "yield":
            score += weight * (abs(float(pred_Yield) - float(target_Yield)) / max(abs(float(target_Yield)), 1.0))
        elif _is_bor_component(component):
            score += weight * (1.0 - _bor_fraction_for_score(pred_bor_fraction))
        else:
            raise ValueError(f"Unsupported score component {component!r}")
    return float(score)


def _predict_graph_batch(graphs, predictor_bundle, *, batch_size, device):
    pred = predict_selected_stresses(
        graphs,
        predictor_bundle["model"],
        predictor_bundle["node_norm"],
        predictor_bundle["edge_norm"],
        predictor_bundle["graph_norm"],
        predictor_bundle["cond_norm"],
        predictor_bundle["target_stats"],
        strain_values=predictor_bundle["ckpt"]["strain_values"],
        batch_size=batch_size,
        device=device,
    )
    pred_E, pred_Yield = extract_E_yield_from_stress_prediction(
        pred,
        predictor_bundle["target_names"],
        elastic_label_for_E=predictor_bundle["target_interface"]["elastic_label_for_E"],
        elastic_strain_for_E=predictor_bundle["target_interface"]["elastic_strain_for_E"],
        yield_label_for_proxy=predictor_bundle["target_interface"]["yield_label_for_proxy"],
    )
    return pred, pred_E, pred_Yield


def _structure_delta_stats(input_graph, output_graph) -> Dict[str, float]:
    phase_in = input_graph.phase.view(-1).float()
    phase_out = output_graph.phase.view(-1).float()
    phase_changed = (phase_in != phase_out).float()
    to_alpha = ((phase_in < 0.5) & (phase_out > 0.5)).float()
    to_beta = ((phase_in > 0.5) & (phase_out < 0.5)).float()

    r_in = euler_bunge_to_rotmat_torch(input_graph.ori.float())
    r_out = euler_bunge_to_rotmat_torch(output_graph.ori.float())
    r_rel = torch.matmul(r_out, r_in.transpose(-1, -2))
    trace = r_rel[:, 0, 0] + r_rel[:, 1, 1] + r_rel[:, 2, 2]
    cos_theta = torch.clamp((trace - 1.0) / 2.0, -1.0, 1.0)
    ori_delta_deg = torch.rad2deg(torch.acos(cos_theta))

    return {
        "num_grains": int(phase_in.numel()),
        "num_undirected_edges": int(input_graph.edge_index.shape[1] // 2),
        "num_alpha_in": int((phase_in > 0.5).sum().item()),
        "num_alpha_out": int((phase_out > 0.5).sum().item()),
        "num_phase_changed": int(phase_changed.sum().item()),
        "frac_phase_changed": float(phase_changed.mean().item()),
        "num_phase_to_alpha": int(to_alpha.sum().item()),
        "num_phase_to_beta": int(to_beta.sum().item()),
        "ori_change_mean_deg": float(ori_delta_deg.mean().item()),
        "ori_change_std_deg": float(ori_delta_deg.std(unbiased=False).item()),
        "ori_change_median_deg": float(torch.median(ori_delta_deg).item()),
        "ori_change_max_deg": float(ori_delta_deg.max().item()),
    }


@torch.no_grad()
def run_condition_graphs_and_plot(
    *,
    dataset_pt: str | Path,
    diffusion_ckpt_pt: str | Path,
    predictor_ckpt_pt: str | Path,
    output_dir: str | Path,
    num_graphs: int,
    seed: int,
    target_vf_alpha: float,
    target_E: float,
    target_Yield: float,
    score_components: Sequence[str],
    score_weights: Dict[str, float],
    bor_fraction_threshold_deg: float = 15.0,
    bor_search_mode: str = "neighbor",
    start_from_input_noise_step: int = 50,
    guidance_scale: float = 6.0,
    use_vf_projection_each_step: bool = True,
    num_candidates_per_graph: int = 32,
    elastic_label_for_E: str = "0.25",
    elastic_strain_for_E: float = 0.0025,
    yield_label_for_proxy: str = "1.00",
    dpi: int = 160,
) -> Dict[str, str]:
    dataset_pt = resolve_path(dataset_pt)
    diffusion_ckpt_pt = resolve_path(diffusion_ckpt_pt)
    predictor_ckpt_pt = resolve_path(predictor_ckpt_pt)
    output_dir = resolve_path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    sigma_025, sigma_100 = resolve_sigma_condition_targets(
        target_sigma_025=None,
        target_sigma_100=None,
        target_E=target_E,
        target_Yield=target_Yield,
        elastic_strain_for_E=elastic_strain_for_E,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    graphs = torch_load_compat(dataset_pt, map_location="cpu")
    if len(graphs) == 0:
        raise ValueError(f"No graphs found in dataset {dataset_pt}")

    diffusion_model, diffusion_schedule, diffusion_ckpt = load_diffusion_model_from_ckpt(diffusion_ckpt_pt, device)
    forward_model, node_norm, edge_norm, graph_norm, cond_norm, target_stats, predictor_ckpt = load_forward_model_from_ckpt(predictor_ckpt_pt, device)
    predictor_bundle = {
        "model": forward_model,
        "node_norm": node_norm,
        "edge_norm": edge_norm,
        "graph_norm": graph_norm,
        "cond_norm": cond_norm,
        "target_stats": target_stats,
        "ckpt": predictor_ckpt,
        "target_names": list(predictor_ckpt.get("stress_names", [])),
        "target_interface": predictor_ckpt.get("target_interface", {
            "elastic_label_for_E": elastic_label_for_E,
            "elastic_strain_for_E": elastic_strain_for_E,
            "yield_label_for_proxy": yield_label_for_proxy,
        }),
    }

    active_score_components = list(score_components)
    active_score_weights = {str(k): float(v) for k, v in score_weights.items()}

    rng = random.Random(seed)
    selected = rng.sample(list(graphs), min(num_graphs, len(graphs)))

    rows: List[Dict[str, object]] = []
    generated_graphs: List[object] = []

    for graph_idx, graph in enumerate(selected):
        graph_t0 = time.perf_counter()
        pred_in_sigma, pred_in_E_t, pred_in_Yield_t = _predict_graph_batch([graph], predictor_bundle, batch_size=1, device=device)
        pred_in_E = float(pred_in_E_t[0].item())
        pred_in_Yield = float(pred_in_Yield_t[0].item())
        input_vf = float((graph.grain_volume_fraction.view(-1) * graph.phase.view(-1)).sum().item())
        input_bor_stats = compute_bor_fraction_stats(graph, threshold_deg=float(bor_fraction_threshold_deg), search_mode=str(bor_search_mode))

        best = None
        for candidate_idx in range(max(1, num_candidates_per_graph)):
            seed_i = seed + graph_idx * 100 + candidate_idx
            gen = sample_conditioned_graph_from_input(
                graph,
                diffusion_model,
                diffusion_schedule,
                diffusion_ckpt,
                target_vf_alpha=float(target_vf_alpha),
                target_sigma_025=float(sigma_025),
                target_sigma_100=float(sigma_100),
                guidance_scale=guidance_scale,
                start_from_input_noise_step=start_from_input_noise_step,
                use_vf_projection_each_step=use_vf_projection_each_step,
                random_seed=seed_i,
            )
            pred_sigma, pred_E_t, pred_Yield_t = _predict_graph_batch([gen], predictor_bundle, batch_size=1, device=device)
            pred_vf = float((gen.grain_volume_fraction.view(-1) * gen.phase.view(-1)).sum().item())
            pred_E = float(pred_E_t[0].item())
            pred_Yield = float(pred_Yield_t[0].item())
            bor_stats = compute_bor_fraction_stats(gen, threshold_deg=float(bor_fraction_threshold_deg), search_mode=str(bor_search_mode))
            pred_bor_fraction = _bor_fraction_for_score(bor_stats.get("frac_bor_lt_threshold"))
            score = _score_candidate(
                score_components=active_score_components,
                pred_vf=pred_vf,
                pred_E=pred_E,
                pred_Yield=pred_Yield,
                target_vf_alpha=target_vf_alpha,
                target_E=target_E,
                target_Yield=target_Yield,
                score_weights=active_score_weights,
                pred_bor_fraction=pred_bor_fraction,
            )
            cand = {
                "score": float(score),
                "graph": gen,
                "pred_sigma": pred_sigma.detach().cpu(),
                "pred_vf": float(pred_vf),
                "pred_E": float(pred_E),
                "pred_Yield": float(pred_Yield),
                "bor_stats": dict(bor_stats),
                "detail": _structure_delta_stats(graph, gen),
                "candidate_index": int(candidate_idx),
            }
            if best is None or cand["score"] < best["score"]:
                best = cand

        gen = best["graph"]
        best_bor_stats = best["bor_stats"]
        graph_name = str(graph.name)

        row: Dict[str, object] = {
            "graph_index": int(graph_idx),
            "graph_name": graph_name,
            "source_tess_name": _safe_tess_name(graph_name),
            "suggested_output_tess_name": _safe_output_tess_name(graph_name),
            "selected_candidate_index": int(best["candidate_index"]),
            "candidate_score": float(best["score"]),
            "score_components": ",".join(active_score_components),
            "input_vf": float(input_vf),
            "output_vf": float(best["pred_vf"]),
            "delta_vf": float(best["pred_vf"] - input_vf),
            "target_vf": float(target_vf_alpha),
            "pred_input_E": float(pred_in_E),
            "pred_output_E": float(best["pred_E"]),
            "delta_E": float(best["pred_E"] - pred_in_E),
            "target_E": float(target_E),
            "pred_input_Yield": float(pred_in_Yield),
            "pred_output_Yield": float(best["pred_Yield"]),
            "delta_Yield": float(best["pred_Yield"] - pred_in_Yield),
            "target_Yield": float(target_Yield),
            "target_sigma_025": float(sigma_025),
            "target_sigma_100": float(sigma_100),
            "bor_threshold_deg": float(bor_fraction_threshold_deg),
            "input_bor_frac_lt_threshold": float(input_bor_stats.get("frac_bor_lt_threshold", float("nan"))),
            "output_bor_frac_lt_threshold": float(best_bor_stats.get("frac_bor_lt_threshold", float("nan"))),
            "input_bor_mean_min_deg": float(input_bor_stats.get("mean_min_bor_deg", float("nan"))),
            "output_bor_mean_min_deg": float(best_bor_stats.get("mean_min_bor_deg", float("nan"))),
            "output_bor_frac_lt_5": float(best_bor_stats.get("frac_bor_lt_5", float("nan"))),
            "output_bor_frac_lt_10": float(best_bor_stats.get("frac_bor_lt_10", float("nan"))),
            "output_bor_frac_lt_15": float(best_bor_stats.get("frac_bor_lt_15", float("nan"))),
        }
        row.update(best["detail"])
        row["conditioning_sec"] = float(time.perf_counter() - graph_t0)

        for stress_label in predictor_bundle["target_names"]:
            key = str(stress_label).replace(".", "p")
            idx = predictor_bundle["target_names"].index(stress_label)
            row[f"pred_input_sigma_{key}"] = float(pred_in_sigma[0, idx].item())
            row[f"pred_output_sigma_{key}"] = float(best["pred_sigma"][0, idx].item())

        rows.append(row)
        generated_graphs.append(gen)
        print(
            f"[{graph_idx + 1:03d}/{len(selected):03d}] {graph_name} "
            f"score={best['score']:.6f} "
            f"vf={input_vf:.4f}->{best['pred_vf']:.4f} "
            f"E={pred_in_E:.4e}->{best['pred_E']:.4e} "
            f"Yield={pred_in_Yield:.4e}->{best['pred_Yield']:.4e} "
            f"BOR<{float(bor_fraction_threshold_deg):.0f}={row['input_bor_frac_lt_threshold']:.3f}->{row['output_bor_frac_lt_threshold']:.3f}"
        )

    csv_path = output_dir / "conditioned_50_graphs.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    generated_graphs_pt = output_dir / "conditioned_generated_graphs.pt"
    torch.save(generated_graphs, generated_graphs_pt)

    print(f"completed_conditioning num_graphs={len(rows)} csv={csv_path}")
    return {
        "csv_path": str(csv_path),
        "generated_graphs_pt": str(generated_graphs_pt),
    }
