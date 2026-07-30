#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

# -----------------------------------------------------------------------------
# Project paths
# -----------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path(".").resolve()
PROJECT_DIR = BASE_DIR

GRAPH_DIR = PROJECT_DIR / "graphs"
GRAPH_DATASET_PT = GRAPH_DIR / "grain_diffusion_graph_dataset.pt"
GRAPH_LABELS_PT = GRAPH_DIR / "grain_diffusion_graph_labels.pt"

FORWARD_DIR = PROJECT_DIR / "forward"
FORWARD_MODEL_PT = FORWARD_DIR / "grain_diffusion_forward_stress.pt"
FORWARD_TRAIN_LOG_CSV = FORWARD_DIR / "grain_diffusion_forward_train_log.csv"
CONDITION_PREDICTOR_PT = FORWARD_MODEL_PT

DIFFUSION_DIR = PROJECT_DIR / "diffusion"
DIFFUSION_MODEL_PT = DIFFUSION_DIR / "grain_diffusion_model.pt"
DIFFUSION_TRAIN_LOG_CSV = DIFFUSION_DIR / "grain_diffusion_train_log.csv"

CONDITION_DIR = PROJECT_DIR / "conditioning"

# -----------------------------------------------------------------------------
# Forward stress predictor
# -----------------------------------------------------------------------------

STRESS_TARGET_NAMES = ["0.25", "0.50", "0.75", "1.00", "1.25", "1.50"]
STRAIN_VALUES = [0.0025, 0.0050, 0.0075, 0.0100, 0.0125, 0.0150]

SEED = 42
HEADS = (3, 3, 2)
WEIGHT_DECAY = 1.0e-4
GRAD_CLIP = 1.0

BATCH_SIZE_FORWARD = 64
HIDDEN_DIM_FORWARD = 128
DROPOUT_FORWARD = 0.10
LR_FORWARD = 1.0e-4
EPOCHS_FORWARD = 500
VAL_RATIO_FORWARD = 0.10
TEST_RATIO_FORWARD = 0.10
PATIENCE_FORWARD = 80

FORWARD_MAX_TRAIN_GRAPHS: Optional[int] = None
FORWARD_MAX_VAL_GRAPHS: Optional[int] = None
FORWARD_MAX_TEST_GRAPHS: Optional[int] = None

# -----------------------------------------------------------------------------
# Diffusion model
# -----------------------------------------------------------------------------

DIFFUSION_CONDITION_TARGET_NAMES = ["0.25", "1.00"]

BATCH_SIZE_DIFFUSION = 64
HIDDEN_DIM_DIFFUSION = 128
DROPOUT_DIFFUSION = 0.05
LR_DIFFUSION = 3.0e-4
EPOCHS_DIFFUSION = 500
NUM_DIFFUSION_STEP = 50
COND_DROPOUT = 0.10
GUIDANCE_SCALE = 6
START_TIME_STEP = 50
USE_AMP = True
DIFFUSION_VAL_RATIO = 0.10
PATIENCE_DIFFUSION = 80

# -----------------------------------------------------------------------------
# Conditioning targets and candidate ranking
# -----------------------------------------------------------------------------

TARGET_VF_ALPHA = 0.75
TARGET_E = 1.35e11
TARGET_YIELD = 1.1e9

ELASTIC_LABEL_FOR_E = "0.25"
ELASTIC_STRAIN_FOR_E = 0.0025
YIELD_LABEL_FOR_PROXY = "1.00"

NUM_GRAPHS_CONDITION = 50
NUM_CANDIDATES_PER_GRAPH = 32
USE_VF_PROJECTION_EACH_STEP = True
COND_PLOT_DPI = 160

CONDITION_SCORE_COMPONENTS = ("vf_alpha", "E", "Yield", "BOR")
CONDITION_SCORE_WEIGHTS = {"vf_alpha": 0, "E": 1.0, "Yield": 1.0, "BOR": 0.5}

BOR_SEARCH_MODE = "neighbor"
BOR_FRACTION_THRESHOLD_DEG = 15.0

# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def score_components() -> Tuple[str, ...]:
    return tuple(str(x) for x in CONDITION_SCORE_COMPONENTS)


def score_weights() -> dict:
    return {str(k): float(v) for k, v in CONDITION_SCORE_WEIGHTS.items()}
