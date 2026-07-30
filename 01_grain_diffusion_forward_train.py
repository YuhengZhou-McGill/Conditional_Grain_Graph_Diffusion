#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd().resolve()
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import grain_diffusion_config as CFG
from grain_diffusion_forward_core import train_forward_model


def main() -> dict:
    summary = train_forward_model(
        dataset_pt=CFG.GRAPH_DATASET_PT,
        labels_pt=CFG.GRAPH_LABELS_PT,
        output_ckpt_pt=CFG.FORWARD_MODEL_PT,
        output_log_csv=CFG.FORWARD_TRAIN_LOG_CSV,
        stress_target_names=CFG.STRESS_TARGET_NAMES,
        strain_values=CFG.STRAIN_VALUES,
        seed=CFG.SEED,
        batch_size=CFG.BATCH_SIZE_FORWARD,
        hidden_dim=CFG.HIDDEN_DIM_FORWARD,
        heads=CFG.HEADS,
        dropout=CFG.DROPOUT_FORWARD,
        lr=CFG.LR_FORWARD,
        weight_decay=CFG.WEIGHT_DECAY,
        epochs=CFG.EPOCHS_FORWARD,
        val_ratio=CFG.VAL_RATIO_FORWARD,
        test_ratio=CFG.TEST_RATIO_FORWARD,
        patience=CFG.PATIENCE_FORWARD,
        grad_clip=CFG.GRAD_CLIP,
        max_train_graphs=CFG.FORWARD_MAX_TRAIN_GRAPHS,
        max_val_graphs=CFG.FORWARD_MAX_VAL_GRAPHS,
        max_test_graphs=CFG.FORWARD_MAX_TEST_GRAPHS,
    )
    print(summary)
    return summary


if __name__ == "__main__":
    main()
