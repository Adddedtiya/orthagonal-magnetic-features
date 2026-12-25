"""Shared constants for Paper 1 frozen MRI evaluation and clinical benchmarks."""

from __future__ import annotations

from typing import Final

from dinov3.mri.constants import (
    EVAL_PATCH_COSINE_MIN_OVERLAP,
    EVAL_PROBE_SEED,
    EVAL_RANKME_EPS,
    PHASE1_GLOBAL_SIZE,
)

# Schema version and reproducibility defaults (Source: Doc 05 & Phase 4 Wave 1, 2026-12-25)
EVAL_SCHEMA_VERSION     : Final[str]   = "1.0.0"
EVAL_SEED               : Final[int]   = EVAL_PROBE_SEED
EVAL_DEFAULT_IMAGE_SIZE : Final[int]   = PHASE1_GLOBAL_SIZE
EVAL_DEFAULT_BATCH_SIZE : Final[int]   = 8
EVAL_PATCH_OVERLAP_MIN  : Final[float] = EVAL_PATCH_COSINE_MIN_OVERLAP
EVAL_UNIT_NORM_EPS      : Final[float] = EVAL_RANKME_EPS

# Benchmark sweep grids (Source: Doc 05 Experiments 2-3, 2026-12-25)
FEW_SHOT_FRACTIONS     : Final[tuple[float, ...]] = (0.01, 0.05, 0.10, 0.25, 1.00)
ROBUSTNESS_RESOLUTIONS : Final[tuple[int, ...]]   = (512, 256, 128)
ROBUSTNESS_SEVERITIES  : Final[tuple[float, ...]] = (0.0, 0.25, 0.50, 0.75, 1.00)
CORRUPTION_NAMES       : Final[tuple[str, ...]]   = ("gibbs_ringing", "rician_noise", "bias_field", "lowres_blur")

# Sequence groupings for contrast-transfer breakdowns (Source: Doc 05 Experiment 3, 2026-12-25)
ESOTERIC_SEQUENCES   : Final[tuple[str, ...]] = ("PD", "DWI", "ADC")
STRUCTURAL_SEQUENCES : Final[tuple[str, ...]] = ("T1", "T2", "FLAIR")

# Probe, anomaly, segmentation, and PACS triage defaults (Source: Doc 05 Experiments 1 & 7, 2026-12-25)
DEFAULT_TRIAGE_TOP_K          : Final[int]   = 20
DEFAULT_PATCHCORE_CORESET_MAX : Final[int]   = 2048
DEFAULT_PATCHCORE_K           : Final[int]   = 5
MAHALANOBIS_REG_EPS           : Final[float] = 1e-4
FPN_HIDDEN_DIM                : Final[int]   = 128
MIL_HIDDEN_DIM                : Final[int]   = 128
HD95_PERCENTILE               : Final[float] = 95.0
ANOMALY_DICE_THRESHOLDS       : Final[int]   = 201
EVAL_PROBE_MAX_ITER           : Final[int]   = 1000
EVAL_RIDGE_ALPHA              : Final[float] = 1.0

# Natural-image baseline normalization constants (Source: ImageNet standard, 2026-12-25)
EVAL_IMAGENET_MEAN : Final[tuple[float, float, float]] = (0.485, 0.456, 0.406)
EVAL_IMAGENET_STD  : Final[tuple[float, float, float]] = (0.229, 0.224, 0.225)
UINT8_MAX_FLOAT    : Final[float]                      = 255.0

# Shared validation, image decoding, and metric constants (Source: Phase 4 Wave 1, 2026-12-25)
MIN_CLASS_COUNT        : Final[int]                 = 2
BINARY_CLASS_COUNT     : Final[int]                 = 2
MIN_REGRESSION_SAMPLES : Final[int]                 = 2
MIN_THRESHOLD_SWEEP    : Final[int]                 = 2
EXPECTED_NDIM_1D       : Final[int]                 = 1
EXPECTED_NDIM_2D       : Final[int]                 = 2
EXPECTED_NDIM_4D       : Final[int]                 = 4
BINARY_MASK_ZERO       : Final[int]                 = 0
BINARY_MASK_ONE        : Final[int]                 = 1
BACKGROUND_LABEL_ID    : Final[int]                 = 0
DICE_NUMERATOR_FACTOR  : Final[float]               = 2.0
EMPTY_BOTH_DICE        : Final[float]               = 1.0
EMPTY_ONE_DICE         : Final[float]               = 0.0
UNIT_FRACTION_MIN      : Final[float]               = 0.0
UNIT_FRACTION_MAX      : Final[float]               = 1.0
DEFAULT_SPACING_MM     : Final[tuple[float, float]] = (1.0, 1.0)
JSON_INDENT            : Final[int]                 = 2
BACKBONE_STATE_PREFIX  : Final[str]                 = "backbone."
SKIP_TEACHER_PREFIXES: Final[tuple[str, ...]] = (
    "dino_head.",
    "ibot_head.",
    "dino_loss.",
    "ibot_patch_loss.",
)
DEFAULT_ENCODER_ID       : Final[str] = "mri_vitb16_teacher"
DEFAULT_EVAL_DEVICE      : Final[str] = "cpu"
DEFAULT_MANIFEST_CONTEXT : Final[str] = "fit vs eval"
