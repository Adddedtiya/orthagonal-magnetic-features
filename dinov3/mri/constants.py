"""Behavioral, contract, and training constants for MRI DINOv3 ViT-Base/16."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

# Architecture constants (Source: AGENTS.md locked decision & Doc 03 Section 3, 2026-12-25)
MRI_ARCH_VIT_BASE      : Final[str]             = "vit_base"
MRI_IN_CHANS           : Final[int]             = 1
MRI_PATCH_SIZE         : Final[int]             = 16
MRI_EMBED_DIM          : Final[int]             = 768
MRI_DEPTH              : Final[int]             = 12
MRI_NUM_HEADS          : Final[int]             = 12
MRI_REGISTER_TOKENS    : Final[int]             = 4
MRI_FFN_LAYER          : Final[str]             = "swiglu"
MRI_LAYERSCALE_INIT    : Final[float]           = 1e-5
MRI_ROPE_BASE          : Final[float]           = 100.0
MRI_ROPE_NORM_COORDS   : Final                  = "separate"
MRI_ROPE_DTYPE_FP32    : Final                  = "fp32"
MRI_ROPE_DTYPE_BF16    : Final                  = "bf16"
MRI_MULTILAYER_INDICES : Final[tuple[int, ...]] = (2, 5, 8, 11)

# Image resolution bounds and phase crop sizes (Source: AGENTS.md locked decision, 2026-12-25)
MIN_IMAGE_SIZE     : Final[int] = 128
MAX_IMAGE_SIZE     : Final[int] = 1024
PHASE1_GLOBAL_SIZE : Final[int] = 256
PHASE1_LOCAL_SIZE  : Final[int] = 96
PHASE2_GLOBAL_SIZE : Final[int] = 512
PHASE2_LOCAL_SIZE  : Final[int] = 192
PHASE3_GLOBAL_SIZE : Final[int] = 512
PHASE3_LOCAL_SIZE  : Final[int] = 192

# Shard layout matching magnetic-procesing (Source: AGENTS.md locked decision, 2026-12-25)
SHARD_DIVISOR : Final[int]             = 64
TOTAL_SHARDS  : Final[int]             = 640
POOL_NAMES    : Final[tuple[str, ...]] = ("T1", "T2", "ADC", "FLAIR", "DWI", "PD_SWI")
POOL_SHARD_COUNTS: Final[Mapping[str, int]] = MappingProxyType(
    {
        "T1": 192,
        "T2": 128,
        "ADC": 128,
        "FLAIR": 64,
        "DWI": 64,
        "PD_SWI": 64,
    }
)
# Sequence-balanced sampling weights summing to exact 1.0.
# Doc 03 lines 18-26 list rounded p_s ~ N_s^0.5 shares (~24/22/19/16/11/9%, sum 101%).
POOL_MIX_WEIGHTS: Final[Mapping[str, float]] = MappingProxyType(
    {
        "T1": 0.25,
        "T2": 0.20,
        "ADC": 0.20,
        "FLAIR": 0.15,
        "DWI": 0.12,
        "PD_SWI": 0.08,
    }
)

# Sequence, plane, and cohort constants matching magnetic-procesing (Source: Doc 04, 2026-12-25)
ADC_SEQUENCES  : Final[frozenset[str]]  = frozenset({"ADC", "MD"})
CORE_SEQUENCES : Final[tuple[str, ...]] = ("T1", "T2", "FLAIR", "DWI", "ADC")
ALL_SEQUENCES  : Final[tuple[str, ...]] = ("T1", "T2", "FLAIR", "DWI", "ADC", "MD", "PD", "SWI")
SEQUENCE_TO_POOL: Final[Mapping[str, str]] = MappingProxyType(
    {
        "T1": "T1",
        "T2": "T2",
        "ADC": "ADC",
        "MD": "ADC",
        "FLAIR": "FLAIR",
        "DWI": "DWI",
        "PD": "PD_SWI",
        "SWI": "PD_SWI",
    }
)
PLANES         : Final[tuple[str, ...]] = ("axial", "coronal", "sagittal")
SAGITTAL_PLANE : Final[str]             = "sagittal"
PATHOLOGY_COHORTS: Final[frozenset[str]] = frozenset(
    {
        "Bonn_FCD",
        "IDC_remind",
        "IDC_vs_seg",
        "IDC_vs_mc_rc",
        "LUMIERE",
        "WMH_Challenge",
    }
)

# Normalization inverse constants matching magnetic-procesing (Source: Doc 04 Step 6, 2026-12-25)
UINT16_MAX         : Final[float]          = 65535.0
ZSCORE_MIN         : Final[float]          = -5.0
ZSCORE_MAX         : Final[float]          = 5.0
ZSCORE_SCALE       : Final[float]          = 10.0
NORM_MODE_ZSCORE   : Final[str]            = "zscore_m5_p5"
ADC_INVERSE_CENTER : Final[float]          = 0.25
ADC_INVERSE_SCALE  : Final[float]          = 0.25
ADC_BG_VALUE       : Final[float]          = -1.0
ADC_MIN_VALUE      : Final[float]          = -1.0
ADC_MAX_VALUE      : Final[float]          = 3.0
NORM_MODE_ADC      : Final[str]            = "adc_0_3.5e-3"
VALID_NORM_MODES   : Final[frozenset[str]] = frozenset({NORM_MODE_ZSCORE, NORM_MODE_ADC})

# Shard JSON sidecar keys matching magnetic-procesing SliceSidecar (Source: Doc 04, 2026-12-25)
SIDECAR_KEYS: Final[tuple[str, ...]] = (
    "seq",
    "plane",
    "cohort",
    "sub_cohort",
    "subject_id",
    "is_adc",
    "is_pathology",
    "anisotropy_ratio",
    "norm_mode",
    "manufacturer_clean",
    "field_strength_bucket",
    "age_bucket",
    "sex_clean",
    "has_mask",
)

# Validation pack layout constants matching magnetic-procesing (Source: Doc 06, 2026-12-25)
VAL_PACK_SCHEMA_VERSION    : Final[str] = "1.0.0"
VAL_PACK_PILLAR1_5_DIRNAME : Final[str] = "pillar1_5_probes"
VAL_PACK_PILLAR2_DIRNAME   : Final[str] = "pillar2_continuity"
VAL_PACK_PILLAR3_DIRNAME   : Final[str] = "pillar3_cka"
VAL_PACK_PILLAR4_DIRNAME   : Final[str] = "pillar4_synth_twins"
VAL_PACK_MANIFEST_FILENAME : Final[str] = "manifest.json"

# Label sentinel and FINO debiasing defaults (Source: Doc 06 Pillar 5, 2026-12-25)
ABSENT_LABEL_SENTINEL    : Final[int]             = -1
FINO_ADV_KEYS            : Final[tuple[str, ...]] = ("manufacturer_clean", "field_strength_bucket", "sub_cohort")
FINO_INFO_KEYS           : Final[tuple[str, ...]] = ("seq", "plane")
FINO_DEFAULT_LAMBDA_MAX  : Final[float]           = 0.1
FINO_DEFAULT_INFO_WEIGHT : Final[float]           = 0.2
FINO_ADV_WARMUP_FRAC     : Final[float]           = 0.1
FINO_ADV_RAMP_FRAC       : Final[float]           = 0.5
FINO_PROTO_EMA_MOMENTUM  : Final[float]           = 0.99

# Crop and MRI physics augmentation constants (Source: Doc 03 Section 3 & Doc 06 Pillars 3-4, 2026-12-25)
GLOBAL_CROPS_NUMBER          : Final[int]   = 2
LOCAL_CROPS_NUMBER           : Final[int]   = 8
GLOBAL_CROP_SCALE_MIN        : Final[float] = 0.45
GLOBAL_CROP_SCALE_MAX        : Final[float] = 1.0
LOCAL_CROP_SCALE_MIN         : Final[float] = 0.12
LOCAL_CROP_SCALE_MAX         : Final[float] = 0.45
LOCAL_CROP_MIN_FG_FRACTION   : Final[float] = 0.40
LOCAL_CROP_MAX_ATTEMPTS      : Final[int]   = 12
AUG_HFLIP_PROB               : Final[float] = 0.50
AUG_ROTATE_MAX_DEG           : Final[float] = 15.0
AUG_GAMMA_MIN                : Final[float] = 0.70
AUG_GAMMA_MAX                : Final[float] = 1.40
AUG_BIAS_FIELD_PROB_STUDENT  : Final[float] = 0.40
AUG_GIBBS_PROB_STUDENT       : Final[float] = 0.30
AUG_MOTION_PROB_STUDENT      : Final[float] = 0.20
AUG_RICIAN_PROB_STUDENT      : Final[float] = 0.40
AUG_GAMMA_PROB_STUDENT       : Final[float] = 0.40
AUG_LOWRES_BLUR_PROB_STUDENT : Final[float] = 0.25
AUG_LOWRES_TARGET_SIZE       : Final[int]   = 128
AUG_SKULL_STRIP_DROP_PROB    : Final[float] = 0.28
AUG_ADC_NOISE_STD_MAX        : Final[float] = 0.04
AUG_QUAL_NOISE_STD_MAX       : Final[float] = 0.08

# Loss, optimizer, and schedule constants (Source: AGENTS.md locked decision & Doc 03 Section 4, 2026-12-25)
IBOT_MASK_RATIO_MIN      : Final[float] = 0.15
IBOT_MASK_RATIO_MAX      : Final[float] = 0.40
IBOT_MASK_PROB           : Final[float] = 0.50
DINO_LOSS_WEIGHT         : Final[float] = 1.0
IBOT_LOSS_WEIGHT         : Final[float] = 1.0
KOLEO_LOSS_WEIGHT        : Final[float] = 0.1
PATCH_EMBED_FREEZE_STEPS : Final[int]   = 2_500
PHASE1_BATCH_SIZE        : Final[int]   = 1_024
PHASE1_STEPS             : Final[int]   = 200_000
PHASE1_WARMUP_STEPS      : Final[int]   = 20_000
PHASE1_LR                : Final[float] = 1.5e-3
PHASE1_MIN_LR            : Final[float] = 1.0e-6
PHASE1_WD_START          : Final[float] = 0.04
PHASE1_WD_END            : Final[float] = 0.40
PHASE1_EMA_START         : Final[float] = 0.994
PHASE1_EMA_END           : Final[float] = 1.0
PHASE1_DROP_PATH         : Final[float] = 0.1
PHASE2_BATCH_SIZE        : Final[int]   = 512
PHASE2_STEPS             : Final[int]   = 20_000
PHASE2_WARMUP_STEPS      : Final[int]   = 2_000
PHASE2_LR                : Final[float] = 5.0e-5
PHASE2_GRAM_WEIGHT       : Final[float] = 1.5
PHASE3_BATCH_SIZE        : Final[int]   = 512
PHASE3_STEPS             : Final[int]   = 20_000
PHASE3_WARMUP_STEPS      : Final[int]   = 1_000
PHASE3_LR                : Final[float] = 3.0e-5
ADAMW_BETA1              : Final[float] = 0.9
ADAMW_BETA2              : Final[float] = 0.999
GRAD_CLIP_NORM           : Final[float] = 3.0
MAX_CONSECUTIVE_NANS     : Final[int]   = 3

# Live proof evaluation constants (Source: Doc 06, 2026-12-25)
EVAL_PROBE_SEED               : Final[int]   = 42
EVAL_PATCH_COSINE_MIN_OVERLAP : Final[float] = 0.5
EVAL_RANKME_EPS               : Final[float] = 1e-12
EVAL_CKA_EPS                  : Final[float] = 1e-12
