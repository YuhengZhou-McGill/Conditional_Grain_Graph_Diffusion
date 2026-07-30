#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd().resolve()
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import grain_diffusion_config as CFG
from grain_diffusion_conditioning import run_condition_graphs_and_plot


def main():
    result = run_condition_graphs_and_plot(
        dataset_pt=CFG.GRAPH_DATASET_PT,
        diffusion_ckpt_pt=CFG.DIFFUSION_MODEL_PT,
        predictor_ckpt_pt=CFG.CONDITION_PREDICTOR_PT,
        output_dir=CFG.CONDITION_DIR,
        num_graphs=CFG.NUM_GRAPHS_CONDITION,
        seed=CFG.SEED,
        target_vf_alpha=CFG.TARGET_VF_ALPHA,
        target_E=CFG.TARGET_E,
        target_Yield=CFG.TARGET_YIELD,
        score_components=CFG.score_components(),
        score_weights=CFG.score_weights(),
        bor_fraction_threshold_deg=CFG.BOR_FRACTION_THRESHOLD_DEG,
        bor_search_mode=CFG.BOR_SEARCH_MODE,
        start_from_input_noise_step=CFG.START_TIME_STEP,
        guidance_scale=CFG.GUIDANCE_SCALE,
        use_vf_projection_each_step=CFG.USE_VF_PROJECTION_EACH_STEP,
        num_candidates_per_graph=CFG.NUM_CANDIDATES_PER_GRAPH,
        elastic_label_for_E=CFG.ELASTIC_LABEL_FOR_E,
        elastic_strain_for_E=CFG.ELASTIC_STRAIN_FOR_E,
        yield_label_for_proxy=CFG.YIELD_LABEL_FOR_PROXY,
        dpi=CFG.COND_PLOT_DPI,
    )
    print(result)
    return result


if __name__ == "__main__":
    main()
