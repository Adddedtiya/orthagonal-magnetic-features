"""Self-contained distributed training runner for MRI DINOv3 ViT-Base/16."""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import logging
import math
import os
import random
import shutil
import sys
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal, cast

import numpy as np
import torch
import torch.distributed as dist
from omegaconf import DictConfig, OmegaConf
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from dinov3.models.vision_transformer import DinoVisionTransformer
from dinov3.mri.augmentations import MriAugmentedSample, MriDataAugmentationDINO
from dinov3.mri.backbone_utils import build_mri_vit_backbone
from dinov3.mri.collate import MriCollatedBatch, collate_mri_batch
from dinov3.mri.constants import (
    ADAMW_BETA1,
    ADAMW_BETA2,
    FINO_ADV_WARMUP_FRAC,
    MRI_ROPE_NORM_COORDS,
    POOL_MIX_WEIGHTS,
    POOL_NAMES,
)
from dinov3.mri.fino_heads import compute_lambda
from dinov3.mri.health_gates import HEALTH_STATUS_CODES, evaluate_checkpoint_health
from dinov3.mri.live_eval import run_live_eval
from dinov3.mri.meta_arch import MRIGuidedSSLMetaArch
from dinov3.mri.schemas import (
    FinoGuideSpec,
    FinoHeadType,
    FinoMode,
    LiveEvalReport,
    MetadataVocab,
    MriTrainConfig,
    PrecisionMode,
    RopeDtype,
    TrainPhase,
)
from dinov3.mri.wds_loader import (
    build_metadata_vocab_from_json,
    build_mri_dataloader,
    build_sequence_balanced_dataset,
    discover_pool_shards,
    pin_worker_single_thread,
)

LOGGER: Final[logging.Logger] = logging.getLogger(__name__)

# Training runner defaults and schedule constants (Source: Doc 03 & DINOv3 defaults, 2026-12-25)
_DEFAULT_TEACHER_TEMP_START : Final[float]          = 0.04
_DEFAULT_TEACHER_TEMP_END   : Final[float]          = 0.07
_DEFAULT_EVAL_BATCH_SIZE    : Final[int]            = 8
_DEFAULT_SHUFFLE_BUFFER     : Final[int]            = 256
_DEFAULT_PREFETCH_FACTOR    : Final[int]            = 2
_DEFAULT_WORLD_SIZE         : Final[int]            = 1
_MIN_FINO_NUM_CLASSES       : Final[int]            = 2
_DEFAULT_RANK               : Final[int]            = 0
_COSINE_HALF                : Final[float]          = 0.5
_MIN_DECAY_STEPS            : Final[int]            = 1
_MIN_PARAM_NDIM_FOR_DECAY   : Final[int]            = 2
_EXIT_OK                    : Final[int]            = 0
_EXIT_FAILURE               : Final[int]            = 1
_TENSORBOARD_DIRNAME        : Final[str]            = "tensorboard"
_LATEST_CKPT_FILENAME       : Final[str]            = "latest.pt"
_CKPT_PREFIX                : Final[str]            = "checkpoint_step_"
_TEACHER_PREFIX             : Final[str]            = "teacher_step_"
_TAR_SUFFIX                 : Final[str]            = ".tar"
_RESUME_STEP_SEED_STRIDE    : Final[int]            = 1_009
_ENV_WORLD_SIZE             : Final[str]            = "WORLD_SIZE"
_ENV_RANK                   : Final[str]            = "RANK"
_ENV_LOCAL_RANK             : Final[str]            = "LOCAL_RANK"
_VALID_PHASES               : Final[frozenset[str]] = frozenset({"preflight", "phase1", "phase2", "phase3"})
_VALID_ROPE_DTYPES          : Final[frozenset[str]] = frozenset({"fp32", "bf16"})
_VALID_PRECISION_MODES      : Final[frozenset[str]] = frozenset({"bf16", "fp32"})
_VALID_FINO_MODES           : Final[frozenset[str]] = frozenset({"adversarial", "informative"})
_VALID_FINO_HEAD_TYPES      : Final[frozenset[str]] = frozenset({"classifier", "prototypical"})
_CONFIG_FIELD_NAMES         : Final[frozenset[str]] = frozenset(f.name for f in dataclasses.fields(MriTrainConfig))
_REQUIRED_CONFIG_FIELDS: Final[frozenset[str]] = frozenset(
    f.name
    for f in dataclasses.fields(MriTrainConfig)
    if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING
)
_FINO_GUIDE_FIELD_NAMES: Final[frozenset[str]] = frozenset(f.name for f in dataclasses.fields(FinoGuideSpec))


@dataclass(frozen=True, slots=True)
class DistributedContext:
    """Store process rank, device placement, and distributed status."""

    rank           : int
    local_rank     : int
    world_size     : int
    is_distributed : bool
    device         : torch.device


def _require_finite(value: float, name: str) -> float:
    """Refuse NaN or infinite floating-point values."""
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, received {value}")
    return value


def _require_mapping(raw: object, context: str) -> dict[str, object]:
    """Narrow a parsed config object to a string-keyed dictionary."""
    if not isinstance(raw, dict):
        raise TypeError(f"{context} must be a mapping, received {type(raw).__name__}")
    result: dict[str, object] = {}
    for key, value in raw.items():
        if not isinstance(key, str):
            raise TypeError(f"{context} contains non-string key: {key!r}")
        result[key] = value
    return result


def _parse_str(mapping: Mapping[str, object], key: str, context: str) -> str:
    """Read a required string field from a config mapping."""
    value = mapping[key]
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context}.{key} must be a non-empty string, received {value!r}")
    return value


def _parse_path(mapping: Mapping[str, object], key: str, context: str) -> Path:
    """Read a required filesystem path field from a config mapping."""
    value = mapping[key]
    if isinstance(value, Path):
        return value
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context}.{key} must be a non-empty path string, received {value!r}")
    return Path(value)


def _parse_optional_path(mapping: Mapping[str, object], key: str, context: str) -> Path | None:
    """Read an optional filesystem path field from a config mapping."""
    value = mapping[key]
    if value is None:
        return None
    if isinstance(value, Path):
        return value
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context}.{key} must be null or a non-empty path string, received {value!r}")
    return Path(value)


def _parse_int(mapping: Mapping[str, object], key: str, context: str) -> int:
    """Read a strict non-boolean integer from a config mapping."""
    value = mapping[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{context}.{key} must be an integer, received {value!r}")
    return value


def _parse_float(mapping: Mapping[str, object], key: str, context: str) -> float:
    """Read a strict finite numeric value as float from a config mapping."""
    value = mapping[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{context}.{key} must be a number, received {value!r}")
    return _require_finite(float(value), f"{context}.{key}")


def _parse_bool(mapping: Mapping[str, object], key: str, context: str) -> bool:
    """Read a strict boolean value from a config mapping."""
    value = mapping[key]
    if not isinstance(value, bool):
        raise TypeError(f"{context}.{key} must be a boolean, received {value!r}")
    return value


def _parse_fino_guides(mapping: Mapping[str, object], key: str, context: str) -> tuple[FinoGuideSpec, ...]:
    """Parse and validate a sequence of FINO guide specifications."""
    raw_list = mapping[key]
    if not isinstance(raw_list, (list, tuple)):
        raise TypeError(f"{context}.{key} must be a list, received {type(raw_list).__name__}")

    specs: list[FinoGuideSpec] = []
    for idx, raw_item in enumerate(raw_list):
        item_ctx = f"{context}.{key}[{idx}]"
        item     = _require_mapping(raw_item, item_ctx)
        present  = frozenset(item.keys())
        unknown  = present - _FINO_GUIDE_FIELD_NAMES
        if unknown:
            raise ValueError(f"{item_ctx} contains unknown keys: {sorted(unknown)}")
        missing = _FINO_GUIDE_FIELD_NAMES - present
        if missing:
            raise ValueError(f"{item_ctx} is missing required keys: {sorted(missing)}")

        mode_val = _parse_str(item, "mode", item_ctx)
        if mode_val not in _VALID_FINO_MODES:
            raise ValueError(f"{item_ctx}.mode is invalid: {mode_val!r}")
        head_type_val = _parse_str(item, "head_type", item_ctx)
        if head_type_val not in _VALID_FINO_HEAD_TYPES:
            raise ValueError(f"{item_ctx}.head_type is invalid: {head_type_val!r}")

        specs.append(
            FinoGuideSpec(
                key          = _parse_str(item, "key", item_ctx),
                num_classes  = _parse_int(item, "num_classes", item_ctx),
                mode         = cast(FinoMode, mode_val),
                loss_weight  = _parse_float(item, "loss_weight", item_ctx),
                healthy_only = _parse_bool(item, "healthy_only", item_ctx),
                head_type    = cast(FinoHeadType, head_type_val),
            )
        )
    return tuple(specs)


def load_mri_train_config(yaml_path: Path, overrides: Sequence[str] = ()) -> MriTrainConfig:
    """Load a YAML file with optional dotlist overrides into an immutable MriTrainConfig.

    Raises:
        FileNotFoundError: yaml_path does not exist.
        TypeError: Field values or config root have invalid types.
        ValueError: Unknown keys, missing keys, invalid ranges, or fp16 precision appear.
    """
    if not yaml_path.exists() or not yaml_path.is_file():
        raise FileNotFoundError(f"Config YAML file does not exist: {yaml_path}")

    loaded = OmegaConf.load(yaml_path)
    if not isinstance(loaded, DictConfig):
        raise TypeError(f"Config root at {yaml_path} must be a mapping")

    merged: DictConfig = loaded
    if overrides:
        dotlist_cfg = OmegaConf.from_dotlist(list(overrides))
        merged      = cast(DictConfig, OmegaConf.merge(loaded, dotlist_cfg))

    container = OmegaConf.to_container(merged, resolve=True, throw_on_missing=True)
    context   = str(yaml_path)
    mapping   = _require_mapping(container, context)

    present_keys = frozenset(mapping.keys())
    unknown_keys = present_keys - _CONFIG_FIELD_NAMES
    if unknown_keys:
        raise ValueError(f"Unknown MriTrainConfig keys in {yaml_path}: {sorted(unknown_keys)}")
    missing_keys = _REQUIRED_CONFIG_FIELDS - present_keys
    if missing_keys:
        raise ValueError(f"Missing required MriTrainConfig keys in {yaml_path}: {sorted(missing_keys)}")

    phase_val = _parse_str(mapping, "phase", context)
    if phase_val not in _VALID_PHASES:
        raise ValueError(f"{context}.phase is invalid: {phase_val!r}")
    rope_dtype_val = _parse_str(mapping, "pos_embed_rope_dtype", context)
    if rope_dtype_val not in _VALID_ROPE_DTYPES:
        raise ValueError(f"{context}.pos_embed_rope_dtype is invalid: {rope_dtype_val!r}")
    precision_val = _parse_str(mapping, "precision_mode", context)
    if precision_val not in _VALID_PRECISION_MODES:
        raise ValueError(
            f"{context}.precision_mode must be 'bf16' or 'fp32'; received {precision_val!r} "
            "(fp16 and GradScaler are disallowed)"
        )

    use_cpu_override  = _parse_bool(mapping, "use_cpu_override", context) if "use_cpu_override" in mapping else False
    use_torch_compile = _parse_bool(mapping, "use_torch_compile", context) if "use_torch_compile" in mapping else False
    max_nans = (
        _parse_int(mapping, "max_consecutive_nans", context)
        if "max_consecutive_nans" in mapping
        else cast(int, next(f.default for f in dataclasses.fields(MriTrainConfig) if f.name == "max_consecutive_nans"))
    )

    return MriTrainConfig(
        run_name                  = _parse_str(mapping, "run_name", context),
        phase                     = cast(TrainPhase, phase_val),
        shard_root                = _parse_path(mapping, "shard_root", context),
        val_pack_dir              = _parse_path(mapping, "val_pack_dir", context),
        output_dir                = _parse_path(mapping, "output_dir", context),
        arch                      = _parse_str(mapping, "arch", context),
        in_chans                  = _parse_int(mapping, "in_chans", context),
        patch_size                = _parse_int(mapping, "patch_size", context),
        n_storage_tokens          = _parse_int(mapping, "n_storage_tokens", context),
        ffn_layer                 = _parse_str(mapping, "ffn_layer", context),
        layerscale_init           = _parse_float(mapping, "layerscale_init", context),
        drop_path_rate            = _parse_float(mapping, "drop_path_rate", context),
        pos_embed_rope_base       = _parse_float(mapping, "pos_embed_rope_base", context),
        pos_embed_rope_dtype      = cast(RopeDtype, rope_dtype_val),
        global_crops_size         = _parse_int(mapping, "global_crops_size", context),
        local_crops_size          = _parse_int(mapping, "local_crops_size", context),
        global_crops_number       = _parse_int(mapping, "global_crops_number", context),
        local_crops_number        = _parse_int(mapping, "local_crops_number", context),
        physics_aug_enabled       = _parse_bool(mapping, "physics_aug_enabled", context),
        batch_size_per_gpu        = _parse_int(mapping, "batch_size_per_gpu", context),
        grad_accum_steps          = _parse_int(mapping, "grad_accum_steps", context),
        max_steps                 = _parse_int(mapping, "max_steps", context),
        warmup_steps              = _parse_int(mapping, "warmup_steps", context),
        lr                        = _parse_float(mapping, "lr", context),
        min_lr                    = _parse_float(mapping, "min_lr", context),
        wd_start                  = _parse_float(mapping, "wd_start", context),
        wd_end                    = _parse_float(mapping, "wd_end", context),
        ema_start                 = _parse_float(mapping, "ema_start", context),
        ema_end                   = _parse_float(mapping, "ema_end", context),
        patch_embed_freeze_steps  = _parse_int(mapping, "patch_embed_freeze_steps", context),
        dino_loss_weight          = _parse_float(mapping, "dino_loss_weight", context),
        ibot_loss_weight          = _parse_float(mapping, "ibot_loss_weight", context),
        koleo_loss_weight         = _parse_float(mapping, "koleo_loss_weight", context),
        ibot_mask_ratio_min       = _parse_float(mapping, "ibot_mask_ratio_min", context),
        ibot_mask_ratio_max       = _parse_float(mapping, "ibot_mask_ratio_max", context),
        ibot_mask_prob            = _parse_float(mapping, "ibot_mask_prob", context),
        grad_clip_norm            = _parse_float(mapping, "grad_clip_norm", context),
        gram_enabled              = _parse_bool(mapping, "gram_enabled", context),
        gram_teacher_ckpt         = _parse_optional_path(mapping, "gram_teacher_ckpt", context),
        gram_loss_weight          = _parse_float(mapping, "gram_loss_weight", context),
        gram_start_step           = _parse_int(mapping, "gram_start_step", context),
        gram_update_freq          = _parse_int(mapping, "gram_update_freq", context),
        fino_enabled              = _parse_bool(mapping, "fino_enabled", context),
        fino_lambda_max           = _parse_float(mapping, "fino_lambda_max", context),
        fino_info_weight          = _parse_float(mapping, "fino_info_weight", context),
        fino_adv_guides           = _parse_fino_guides(mapping, "fino_adv_guides", context),
        fino_info_guides          = _parse_fino_guides(mapping, "fino_info_guides", context),
        eval_period_steps         = _parse_int(mapping, "eval_period_steps", context),
        checkpoint_period_steps   = _parse_int(mapping, "checkpoint_period_steps", context),
        log_period_steps          = _parse_int(mapping, "log_period_steps", context),
        num_workers               = _parse_int(mapping, "num_workers", context),
        seed                      = _parse_int(mapping, "seed", context),
        resume_from               = _parse_optional_path(mapping, "resume_from", context),
        init_student_from_teacher = _parse_bool(mapping, "init_student_from_teacher", context),
        precision_mode            = cast(PrecisionMode, precision_val),
        use_cpu_override          = use_cpu_override,
        use_torch_compile         = use_torch_compile,
        max_consecutive_nans      = max_nans,
    )


def compute_lr(
    step         : int,
    total_steps  : int,
    warmup_steps : int,
    peak_lr      : float,
    min_lr       : float,
) -> float:
    """Compute learning rate with linear warmup followed by cosine decay."""
    if step < 0 or total_steps < 1:
        raise ValueError(f"Invalid step bounds: step={step}, total_steps={total_steps}")
    if warmup_steps < 0 or warmup_steps > total_steps:
        raise ValueError(f"Invalid warmup_steps={warmup_steps} for total_steps={total_steps}")
    _require_finite(peak_lr, "peak_lr")
    _require_finite(min_lr, "min_lr")
    if min_lr < 0.0 or peak_lr < min_lr:
        raise ValueError(f"Invalid LR bounds: min_lr={min_lr}, peak_lr={peak_lr}")

    if warmup_steps > 0 and step < warmup_steps:
        value = peak_lr * (float(step) / float(warmup_steps))
        return _require_finite(value, "compute_lr")
    if total_steps <= warmup_steps:
        return _require_finite(peak_lr, "compute_lr")
    if step >= total_steps:
        return _require_finite(min_lr, "compute_lr")

    decay_steps = max(_MIN_DECAY_STEPS, total_steps - warmup_steps)
    progress    = min(1.0, max(0.0, float(step - warmup_steps) / float(decay_steps)))
    cosine      = _COSINE_HALF * (1.0 + math.cos(math.pi * progress))
    value       = min_lr + (peak_lr - min_lr) * cosine
    return _require_finite(value, "compute_lr")


def compute_wd(step: int, total_steps: int, wd_start: float, wd_end: float) -> float:
    """Compute weight decay along a cosine ramp from wd_start to wd_end."""
    if step < 0 or total_steps < 1:
        raise ValueError(f"Invalid step bounds: step={step}, total_steps={total_steps}")
    _require_finite(wd_start, "wd_start")
    _require_finite(wd_end, "wd_end")
    if wd_start < 0.0 or wd_end < wd_start:
        raise ValueError(f"Invalid WD bounds: wd_start={wd_start}, wd_end={wd_end}")

    progress = min(1.0, max(0.0, float(step) / float(total_steps)))
    cosine   = _COSINE_HALF * (1.0 + math.cos(math.pi * progress))
    value    = wd_end + (wd_start - wd_end) * cosine
    return _require_finite(value, "compute_wd")


def compute_ema_momentum(step: int, total_steps: int, ema_start: float, ema_end: float) -> float:
    """Compute teacher EMA momentum along a cosine ramp from ema_start to ema_end."""
    if step < 0 or total_steps < 1:
        raise ValueError(f"Invalid step bounds: step={step}, total_steps={total_steps}")
    _require_finite(ema_start, "ema_start")
    _require_finite(ema_end, "ema_end")
    if not (0.0 <= ema_start <= ema_end <= 1.0):
        raise ValueError(f"Invalid EMA bounds: ema_start={ema_start}, ema_end={ema_end}")

    progress = min(1.0, max(0.0, float(step) / float(total_steps)))
    cosine   = _COSINE_HALF * (1.0 + math.cos(math.pi * progress))
    value    = ema_end + (ema_start - ema_end) * cosine
    return _require_finite(value, "compute_ema_momentum")


def compute_teacher_temp(
    step         : int,
    total_steps  : int,
    warmup_steps : int,
    temp_start   : float,
    temp_end     : float,
) -> float:
    """Compute teacher temperature with linear warmup followed by constant temp_end."""
    if step < 0 or total_steps < 1:
        raise ValueError(f"Invalid step bounds: step={step}, total_steps={total_steps}")
    if warmup_steps < 0 or warmup_steps > total_steps:
        raise ValueError(f"Invalid warmup_steps={warmup_steps} for total_steps={total_steps}")
    _require_finite(temp_start, "temp_start")
    _require_finite(temp_end, "temp_end")
    if temp_start <= 0.0 or temp_end <= 0.0:
        raise ValueError(f"Teacher temperatures must be positive: start={temp_start}, end={temp_end}")

    if warmup_steps == 0 or step >= warmup_steps:
        return _require_finite(temp_end, "compute_teacher_temp")
    progress = float(step) / float(warmup_steps)
    value    = temp_start + (temp_end - temp_start) * progress
    return _require_finite(value, "compute_teacher_temp")


def _read_env_int(name: str, default: int) -> int:
    """Read an integer environment variable when present."""
    if name not in os.environ:
        return default
    raw = os.environ[name].strip()
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, found {raw!r}") from exc


def init_distributed(use_cpu_override: bool) -> DistributedContext:
    """Initialize torch.distributed only when WORLD_SIZE exceeds 1."""
    world_size = _read_env_int(_ENV_WORLD_SIZE, _DEFAULT_WORLD_SIZE)
    rank       = _read_env_int(_ENV_RANK, _DEFAULT_RANK)
    local_rank = _read_env_int(_ENV_LOCAL_RANK, _DEFAULT_RANK)
    if world_size < 1:
        raise ValueError(f"{_ENV_WORLD_SIZE} must be >= 1, received {world_size}")
    if rank < 0 or rank >= world_size:
        raise ValueError(f"{_ENV_RANK} {rank} is outside [0, {world_size - 1}]")
    if local_rank < 0:
        raise ValueError(f"{_ENV_LOCAL_RANK} must be >= 0, received {local_rank}")

    use_cuda = (not use_cpu_override) and torch.cuda.is_available()
    if world_size > 1:
        backend: Literal["nccl", "gloo"] = "nccl" if use_cuda else "gloo"
        device = torch.device("cuda", local_rank) if backend == "nccl" else torch.device("cpu")
        if backend == "nccl":
            torch.cuda.set_device(local_rank)
        dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
        return DistributedContext(
            rank           = rank,
            local_rank     = local_rank,
            world_size     = world_size,
            is_distributed = True,
            device         = device,
        )

    device = torch.device("cuda", 0) if use_cuda else torch.device("cpu")
    return DistributedContext(
        rank           = _DEFAULT_RANK,
        local_rank     = _DEFAULT_RANK,
        world_size     = _DEFAULT_WORLD_SIZE,
        is_distributed = False,
        device         = device,
    )


def destroy_distributed(ctx: DistributedContext) -> None:
    """Destroy the active process group when distributed mode is enabled."""
    if ctx.is_distributed and dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def seed_all_ranks(base_seed: int, rank: int) -> None:
    """Seed Python, NumPy, and PyTorch generators deterministically per rank."""
    effective_seed = base_seed + rank
    random.seed(effective_seed)
    np.random.seed(effective_seed)
    torch.manual_seed(effective_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(effective_seed)


def _normalize_shard_urls_for_platform(pool_shards: Mapping[str, Sequence[str]]) -> dict[str, tuple[str, ...]]:
    """Convert absolute Windows shard paths to relative POSIX paths for WebDataset."""
    if os.name != "nt":
        return {pool: tuple(paths) for pool, paths in pool_shards.items()}

    cwd_resolved = Path.cwd().resolve()
    normalized: dict[str, tuple[str, ...]] = {}
    for pool, paths in pool_shards.items():
        rel_list: list[str] = []
        for raw_path in paths:
            candidate = Path(raw_path)
            if candidate.is_absolute():
                try:
                    rel_path = os.path.relpath(candidate.resolve(), cwd_resolved)
                except ValueError as exc:
                    raise ValueError(
                        f"Shard path {candidate} resides on a different drive than cwd {cwd_resolved}; "
                        "change working directory to shard_root on Windows"
                    ) from exc
                rel_list.append(Path(rel_path).as_posix())
            else:
                rel_list.append(candidate.as_posix())
        normalized[pool] = tuple(rel_list)
    return normalized


def _select_pools_for_loader(shard_root: Path, *, allow_partial_shards: bool) -> tuple[str, ...]:
    """Select all canonical pools or only populated pools when partial shards are allowed."""
    if not allow_partial_shards:
        return POOL_NAMES
    found = tuple(pool for pool in POOL_NAMES if any(shard_root.glob(f"{pool}_*{_TAR_SUFFIX}")))
    if not found:
        raise ValueError(f"No pool shard .tar files found in {shard_root}")
    return found


@dataclass(frozen=True, slots=True)
class _MriBatchCollator:
    """Picklable batch collator wrapper for multi-worker DataLoader execution."""

    patch_size       : int
    mask_ratio_tuple : tuple[float, float]
    mask_probability : float
    vocab            : MetadataVocab | None
    fino_keys        : tuple[str, ...]
    allow_unknown    : bool = False

    def __call__(self, samples: list[MriAugmentedSample]) -> MriCollatedBatch:
        """Collate one list of augmented MRI samples into a typed batch."""
        return collate_mri_batch(
            samples,
            patch_size       = self.patch_size,
            mask_ratio_tuple = self.mask_ratio_tuple,
            mask_probability = self.mask_probability,
            vocab            = self.vocab,
            fino_keys        = self.fino_keys,
            dtype            = torch.float32,
            allow_unknown    = self.allow_unknown,
        )


def build_training_dataloader(
    cfg : MriTrainConfig,
    ctx : DistributedContext,
    *,
    vocab                : MetadataVocab | None,
    allow_partial_shards : bool = False,
) -> DataLoader[MriCollatedBatch]:
    """Build the sequence-balanced WebDataset loader and collator for one training phase."""
    expected_pools = _select_pools_for_loader(cfg.shard_root, allow_partial_shards=allow_partial_shards)
    raw_shards = discover_pool_shards(
        cfg.shard_root,
        expected_pools = expected_pools,
        allow_partial  = allow_partial_shards,
    )
    pool_shards = _normalize_shard_urls_for_platform(raw_shards)

    augment = MriDataAugmentationDINO(
        global_crops_size         = cfg.global_crops_size,
        local_crops_size          = cfg.local_crops_size,
        local_crops_number        = cfg.local_crops_number,
        gram_teacher_crops_size   = cfg.global_crops_size if cfg.gram_enabled else None,
        apply_physics_corruptions = cfg.physics_aug_enabled,
        rng_seed                  = cfg.seed + ctx.rank,
    )

    fino_keys: tuple[str, ...] = (
        tuple(guide.key for guide in (*cfg.fino_adv_guides, *cfg.fino_info_guides)) if cfg.fino_enabled else ()
    )
    collator = _MriBatchCollator(
        patch_size       = cfg.patch_size,
        mask_ratio_tuple = (cfg.ibot_mask_ratio_min, cfg.ibot_mask_ratio_max),
        mask_probability = cfg.ibot_mask_prob,
        vocab            = vocab,
        fino_keys        = fino_keys,
        allow_unknown    = False,
    )

    dataset = build_sequence_balanced_dataset(
        pool_shards,
        pool_mix_weights = POOL_MIX_WEIGHTS,
        sample_transform = augment,
        resampled        = True,
        seed             = cfg.seed + ctx.rank,
        shuffle_buffer   = _DEFAULT_SHUFFLE_BUFFER,
        handler_warn     = False,
    )
    use_workers = cfg.num_workers > 0
    return build_mri_dataloader(
        dataset,
        batch_size         = cfg.batch_size_per_gpu,
        num_workers        = cfg.num_workers,
        collate_fn         = collator,
        pin_memory         = ctx.device.type == "cuda",
        drop_last          = True,
        prefetch_factor    = _DEFAULT_PREFETCH_FACTOR if use_workers else None,
        persistent_workers = use_workers,
        worker_init_fn     = pin_worker_single_thread if use_workers else None,
    )


def _is_no_decay_param(name: str, param: torch.Tensor) -> bool:
    """Identify parameters excluded from AdamW decoupled weight decay."""
    if param.ndim < _MIN_PARAM_NDIM_FOR_DECAY:
        return True
    lower = name.lower()
    return lower.endswith(".bias") or "norm" in lower


def build_optimizer(meta_arch: MRIGuidedSSLMetaArch, cfg: MriTrainConfig) -> torch.optim.AdamW:
    """Build AdamW with weight-decay and no-weight-decay groups over student and FINO heads."""
    decay_params    : list[nn.Parameter] = []
    no_decay_params : list[nn.Parameter] = []

    named_modules: list[tuple[str, nn.Module]] = [("student", meta_arch.student)]
    if cfg.fino_enabled:
        named_modules.append(("fino_adv_heads", meta_arch.fino_adv_heads))
        named_modules.append(("fino_info_heads", meta_arch.fino_info_heads))

    for prefix, module in named_modules:
        for param_name, param in module.named_parameters():
            if not param.requires_grad:
                continue
            full_name = f"{prefix}.{param_name}"
            if _is_no_decay_param(full_name, param):
                no_decay_params.append(param)
            else:
                decay_params.append(param)

    param_groups: list[dict[str, object]] = []
    if decay_params:
        param_groups.append({"params": decay_params, "weight_decay": cfg.wd_start})
    if no_decay_params:
        param_groups.append({"params": no_decay_params, "weight_decay": 0.0})

    return torch.optim.AdamW(
        param_groups,
        lr    = cfg.lr,
        betas = (ADAMW_BETA1, ADAMW_BETA2),
    )


def _update_optimizer_hparams(optimizer: torch.optim.Optimizer, *, lr: float, wd: float) -> None:
    """Assign learning rate and decoupled weight decay across optimizer parameter groups."""
    for group in optimizer.param_groups:
        group["lr"] = lr
        if float(group["weight_decay"]) > 0.0:
            group["weight_decay"] = wd


def _collect_trainable_params(optimizer: torch.optim.Optimizer) -> list[torch.Tensor]:
    """Collect all parameter tensors registered inside optimizer groups."""
    params: list[torch.Tensor] = []
    for group in optimizer.param_groups:
        for param in group["params"]:
            if isinstance(param, torch.Tensor):
                params.append(param)
    return params


def _move_batch_to_device(batch: MriCollatedBatch, device: torch.device) -> MriCollatedBatch:
    """Move all tensor entries in a collated MRI batch to the target device."""
    gram_crops = batch["collated_gram_teacher_crops"]
    return MriCollatedBatch(
        collated_teacher_global_crops = batch["collated_teacher_global_crops"].to(device, non_blocking=True),
        collated_global_crops         = batch["collated_global_crops"].to(device, non_blocking=True),
        collated_local_crops          = batch["collated_local_crops"].to(device, non_blocking=True),
        collated_gram_teacher_crops   = gram_crops.to(device, non_blocking=True) if gram_crops is not None else None,
        collated_masks                = batch["collated_masks"].to(device, non_blocking=True),
        mask_indices_list             = batch["mask_indices_list"].to(device, non_blocking=True),
        masks_weight                  = batch["masks_weight"].to(device, non_blocking=True),
        upperbound                    = batch["upperbound"],
        n_masked_patches              = batch["n_masked_patches"].to(device, non_blocking=True),
        is_pathology                  = batch["is_pathology"].to(device, non_blocking=True),
        is_adc                        = batch["is_adc"].to(device, non_blocking=True),
        fino_labels                   = {k: v.to(device, non_blocking=True) for k, v in batch["fino_labels"].items()},
    )


def _atomic_torch_save(payload: object, path: Path) -> None:
    """Write a PyTorch serialized object atomically via temp file and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f"{path.name}.", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _clone_state_dict_cpu(module: nn.Module) -> dict[str, torch.Tensor]:
    """Copy a module state dict into detached CPU tensors."""
    return {key: value.detach().cpu().clone() for key, value in module.state_dict().items()}


def _capture_rng_state() -> dict[str, object]:
    """Capture Python, NumPy, and PyTorch RNG states for deterministic resume."""
    state: dict[str, object] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: Mapping[str, object], *, rank: int, base_seed: int, next_step: int) -> None:
    """Restore rank-0 RNG state from checkpoint and derive distinct seeds for non-zero ranks."""
    if rank != 0:
        seed_all_ranks(base_seed + next_step * _RESUME_STEP_SEED_STRIDE, rank)
        return
    random.setstate(cast(tuple[Any, ...], state["python"]))
    np.random.set_state(cast(tuple[Any, ...], state["numpy"]))
    torch_state = state["torch"]
    if isinstance(torch_state, torch.Tensor):
        torch.set_rng_state(torch_state.cpu())
    if "cuda" in state and torch.cuda.is_available():
        cuda_states = state["cuda"]
        if isinstance(cuda_states, list) and len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all([s.cpu() for s in cuda_states if isinstance(s, torch.Tensor)])


def save_training_checkpoint(
    output_dir : Path,
    meta_arch  : MRIGuidedSSLMetaArch,
    optimizer  : torch.optim.Optimizer,
    *,
    next_step : int,
    cfg       : MriTrainConfig,
) -> tuple[Path, Path, Path]:
    """Save full trainer checkpoint, latest pointer, and consolidated teacher checkpoint atomically."""
    if next_step < 0:
        raise ValueError(f"next_step must be >= 0, received {next_step}")

    teacher_state = meta_arch.export_teacher_state_dict()
    full_payload: dict[str, object] = {
        "next_step": next_step,
        "run_name": cfg.run_name,
        "phase": cfg.phase,
        "student": _clone_state_dict_cpu(meta_arch.student),
        "teacher": teacher_state,
        "fino_adv_heads": _clone_state_dict_cpu(meta_arch.fino_adv_heads),
        "fino_info_heads": _clone_state_dict_cpu(meta_arch.fino_info_heads),
        "dino_loss": _clone_state_dict_cpu(meta_arch.dino_loss),
        "ibot_patch_loss": _clone_state_dict_cpu(meta_arch.ibot_patch_loss),
        "optimizer": optimizer.state_dict(),
        "rng_state": _capture_rng_state(),
    }
    if meta_arch.gram_teacher is not None:
        full_payload["gram_teacher"] = _clone_state_dict_cpu(meta_arch.gram_teacher)
    step_ckpt_path    = output_dir / f"{_CKPT_PREFIX}{next_step:07d}.pt"
    latest_ckpt_path  = output_dir / _LATEST_CKPT_FILENAME
    teacher_ckpt_path = output_dir / f"{_TEACHER_PREFIX}{next_step:07d}.pt"

    _atomic_torch_save(full_payload, step_ckpt_path)
    _atomic_torch_save(full_payload, latest_ckpt_path)
    _atomic_torch_save(teacher_state, teacher_ckpt_path)
    return step_ckpt_path, latest_ckpt_path, teacher_ckpt_path


def load_resume_checkpoint(
    checkpoint_path : Path,
    meta_arch       : MRIGuidedSSLMetaArch,
    optimizer       : torch.optim.Optimizer,
    device          : torch.device,
    *,
    has_external_gram_ckpt : bool = False,
    rank                   : int  = 0,
    base_seed              : int  = 0,
) -> int:
    """Restore local trusted trainer state and return the next global step index."""
    if not checkpoint_path.exists() or not checkpoint_path.is_file():
        raise FileNotFoundError(f"Resume checkpoint does not exist: {checkpoint_path}")

    # Local trusted trainer checkpoint contains optimizer metadata alongside tensors.
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise TypeError(f"Resume checkpoint at {checkpoint_path} must be a dict")

    next_step = int(payload["next_step"])
    if next_step < 0:
        raise ValueError(f"Invalid next_step in checkpoint {checkpoint_path}: {next_step}")

    meta_arch.student.load_state_dict(payload["student"], strict=True)
    meta_arch.teacher.load_state_dict(payload["teacher"], strict=True)
    meta_arch.teacher.requires_grad_(False)
    meta_arch.teacher.eval()
    if meta_arch.gram_teacher is not None:
        if "gram_teacher" in payload:
            meta_arch.gram_teacher.load_state_dict(payload["gram_teacher"], strict=True)
            meta_arch.gram_teacher.requires_grad_(False)
            meta_arch.gram_teacher.eval()
        elif not has_external_gram_ckpt:
            raise ValueError(f"Resume checkpoint {checkpoint_path} lacks gram_teacher state; supply gram_teacher_ckpt")
    meta_arch.fino_adv_heads.load_state_dict(payload["fino_adv_heads"], strict=True)
    meta_arch.fino_info_heads.load_state_dict(payload["fino_info_heads"], strict=True)
    meta_arch.dino_loss.load_state_dict(payload["dino_loss"], strict=True)
    meta_arch.ibot_patch_loss.load_state_dict(payload["ibot_patch_loss"], strict=True)
    optimizer.load_state_dict(payload["optimizer"])

    for state_dict in optimizer.state.values():
        for state_key, state_val in state_dict.items():
            if isinstance(state_val, torch.Tensor):
                state_dict[state_key] = state_val.to(device)
    if "rng_state" in payload and isinstance(payload["rng_state"], Mapping):
        _restore_rng_state(payload["rng_state"], rank=rank, base_seed=base_seed, next_step=next_step)
    return next_step


def _build_meta_arch(cfg: MriTrainConfig, *, init_teacher_ckpt: Path | None) -> MRIGuidedSSLMetaArch:
    """Construct MRIGuidedSSLMetaArch and load optional teacher and Gram checkpoints."""
    student_backbone = build_mri_vit_backbone(
        img_size                        = cfg.global_crops_size,
        patch_size                      = cfg.patch_size,
        in_chans                        = cfg.in_chans,
        n_storage_tokens                = cfg.n_storage_tokens,
        drop_path_rate                  = cfg.drop_path_rate,
        arch                            = cfg.arch,
        ffn_layer                       = cfg.ffn_layer,
        layerscale_init                 = cfg.layerscale_init,
        pos_embed_rope_base             = cfg.pos_embed_rope_base,
        pos_embed_rope_normalize_coords = MRI_ROPE_NORM_COORDS,
        pos_embed_rope_dtype            = cfg.pos_embed_rope_dtype,
        init_model_weights              = True,
    )
    meta_arch = MRIGuidedSSLMetaArch(
        student_backbone    = student_backbone,
        global_crops_number = cfg.global_crops_number,
        dino_loss_weight    = cfg.dino_loss_weight,
        ibot_loss_weight    = cfg.ibot_loss_weight,
        koleo_loss_weight   = cfg.koleo_loss_weight,
        gram_enabled        = cfg.gram_enabled,
        gram_loss_weight    = cfg.gram_loss_weight,
        gram_start_step     = cfg.gram_start_step,
        fino_enabled        = cfg.fino_enabled,
        fino_adv_guides     = cfg.fino_adv_guides,
        fino_info_guides    = cfg.fino_info_guides,
        fino_info_weight    = cfg.fino_info_weight,
    )

    source_ckpt: Path | None = None
    if cfg.init_student_from_teacher and cfg.resume_from is None:
        source_ckpt = init_teacher_ckpt if init_teacher_ckpt is not None else cfg.gram_teacher_ckpt
        if source_ckpt is None:
            raise ValueError(
                "init_student_from_teacher is True without resume_from; provide init_teacher_ckpt or gram_teacher_ckpt"
            )
        meta_arch.load_student_from_teacher_checkpoint(source_ckpt, map_location="cpu")

    if cfg.gram_enabled:
        if cfg.gram_teacher_ckpt is not None:
            meta_arch.load_gram_teacher_checkpoint(cfg.gram_teacher_ckpt, map_location="cpu")
        elif source_ckpt is not None:
            meta_arch.load_gram_teacher_checkpoint(source_ckpt, map_location="cpu")
        elif cfg.resume_from is None:
            raise ValueError(
                "gram_enabled is True without gram_teacher_ckpt or init_teacher_ckpt; refusing random gram_teacher"
            )

    return meta_arch


def _configure_cuda_tf32(cfg: MriTrainConfig, ctx: DistributedContext) -> None:
    """Enable TF32 matrix multiplication and cuDNN math for CUDA bf16 runs."""
    if ctx.device.type == "cuda" and cfg.precision_mode == "bf16":
        cuda_bk                   = cast(Any, torch.backends.cuda)
        cudnn_bk                  = cast(Any, torch.backends.cudnn)
        cuda_bk.matmul.allow_tf32 = True
        cudnn_bk.allow_tf32       = True
        torch.set_float32_matmul_precision("high")


def _require_c_compiler() -> str:
    """Resolve an executable C compiler for Triton/Inductor or abort immediately."""
    cc_env = os.environ.get("CC")
    if cc_env is not None and cc_env.strip():
        resolved = shutil.which(cc_env.strip())
        if resolved is not None:
            return resolved
    for candidate in ("gcc", "clang", "cc"):
        resolved = shutil.which(candidate)
        if resolved is not None:
            return resolved
    raise RuntimeError(
        "use_torch_compile=True on CUDA requires a C compiler (gcc/clang/cc) for Triton/Inductor. "
        "Install gcc first (e.g. `apt-get update && apt-get install -y gcc`), set CC=/path/to/gcc, "
        "or pass --set use_torch_compile=false."
    )


def _compile_meta_arch_backbones(meta_arch: MRIGuidedSSLMetaArch) -> None:
    """Compile student, teacher, and optional Gram backbones in-place to keep clean state_dict keys."""
    _require_c_compiler()
    # In-place Module.compile avoids _orig_mod. prefixes and preserves DinoVisionTransformer type.
    cast(Any, meta_arch.student["backbone"]).compile()
    cast(Any, meta_arch.teacher["backbone"]).compile()
    if meta_arch.gram_teacher is not None:
        cast(Any, meta_arch.gram_teacher).compile()


def _select_autocast_context(cfg: MriTrainConfig, ctx: DistributedContext) -> contextlib.AbstractContextManager[Any]:
    """Return CUDA bf16 autocast when configured on CUDA, else strict fp32 nullcontext."""
    if ctx.device.type == "cuda" and cfg.precision_mode == "bf16":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _select_next_batch(
    loader      : DataLoader[MriCollatedBatch],
    iterator_st : list[Iterator[MriCollatedBatch]],
) -> MriCollatedBatch:
    """Fetch the next collated batch and rebuild the iterator upon StopIteration."""
    try:
        return next(iterator_st[0])
    except StopIteration:
        iterator_st[0] = iter(loader)
        return next(iterator_st[0])


def _sync_barrier(ctx: DistributedContext) -> None:
    """Synchronize all ranks when distributed mode is active."""
    if ctx.is_distributed and dist.is_available() and dist.is_initialized():
        dist.barrier()


class _DdpLossWrapper(nn.Module):
    """Delegate DDP forward calls to MRIGuidedSSLMetaArch.forward_loss."""

    def __init__(self, meta_arch: MRIGuidedSSLMetaArch) -> None:
        super().__init__()
        self.meta_arch = meta_arch

    def forward(
        self,
        batch: MriCollatedBatch,
        *,
        step                  : int,
        teacher_temp          : float,
        fino_lambda           : float,
        strict_finite_metrics : bool = False,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Invoke forward_loss through DistributedDataParallel hooks."""
        return self.meta_arch.forward_loss(
            batch,
            step                  = step,
            teacher_temp          = teacher_temp,
            fino_lambda           = fino_lambda,
            strict_finite_metrics = strict_finite_metrics,
        )


def _log_step_metrics(
    *,
    step         : int,
    max_steps    : int,
    metrics      : Mapping[str, float],
    grad_norm    : float,
    lr           : float,
    wd           : float,
    ema_momentum : float,
    writer       : SummaryWriter | None,
) -> None:
    """Emit flushed stdout progress and TensorBoard scalar summaries on rank 0."""
    human_step = step + 1
    total_loss = metrics["total_loss"]
    dino_g     = metrics["dino_global_loss"]
    dino_l     = metrics["dino_local_loss"]
    ibot       = metrics["ibot_loss"]
    koleo      = metrics["koleo_loss"]
    parts = [
        f"step={human_step}/{max_steps}",
        f"loss={total_loss:.5f}",
        f"dino_g={dino_g:.5f}",
        f"dino_l={dino_l:.5f}",
        f"ibot={ibot:.5f}",
        f"koleo={koleo:.5f}",
        f"grad_norm={grad_norm:.4f}",
        f"lr={lr:.3e}",
        f"wd={wd:.4f}",
        f"ema={ema_momentum:.6f}",
    ]
    if "gram_loss" in metrics:
        parts.append(f"gram={metrics['gram_loss']:.5f}")
    if "fino_adv_loss" in metrics:
        parts.append(f"fino_adv={metrics['fino_adv_loss']:.5f}")
    if "fino_info_loss" in metrics:
        parts.append(f"fino_info={metrics['fino_info_loss']:.5f}")
    print(" ".join(parts), flush=True)

    if writer is not None:
        for metric_name, metric_val in metrics.items():
            writer.add_scalar(f"train/{metric_name}", metric_val, human_step)
        writer.add_scalar("train/grad_norm", grad_norm, human_step)
        writer.add_scalar("train/lr", lr, human_step)
        writer.add_scalar("train/wd", wd, human_step)
        writer.add_scalar("train/ema_momentum", ema_momentum, human_step)


def _sync_all_finite(is_finite: bool, ctx: DistributedContext) -> bool:
    """Agree on step finiteness across all ranks to avoid NCCL divergence or deadlock."""
    if not (ctx.is_distributed and dist.is_available() and dist.is_initialized()):
        return is_finite
    flag = torch.tensor(1 if is_finite else 0, device=ctx.device, dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    return int(flag.item()) == 1


def resize_fino_guides_from_vocab(cfg: MriTrainConfig, vocab: MetadataVocab) -> MriTrainConfig:
    """Return a copy of cfg with every FINO guide num_classes sized strictly from vocab."""

    def _resize_tuple(specs: tuple[FinoGuideSpec, ...]) -> tuple[FinoGuideSpec, ...]:
        updated: list[FinoGuideSpec] = []
        for spec in specs:
            if spec.key not in vocab.key_to_label_index:
                raise KeyError(f"FINO guide key {spec.key!r} is absent from metadata vocabulary")
            label_indices = vocab.key_to_label_index[spec.key].values()
            if not label_indices:
                raise ValueError(f"FINO guide key {spec.key!r} has an empty vocabulary")
            required_classes = max(vocab.count_classes(spec.key), max(label_indices) + 1)
            if required_classes < _MIN_FINO_NUM_CLASSES:
                raise ValueError(
                    f"FINO guide {spec.key!r} requires at least {_MIN_FINO_NUM_CLASSES} classes, "
                    f"found {required_classes}"
                )
            updated.append(dataclasses.replace(spec, num_classes=required_classes))
        return tuple(updated)

    return dataclasses.replace(
        cfg,
        fino_adv_guides  = _resize_tuple(cfg.fino_adv_guides),
        fino_info_guides = _resize_tuple(cfg.fino_info_guides),
    )


def _validate_vocab_against_guides(cfg: MriTrainConfig, vocab: MetadataVocab) -> None:
    """Refuse startup when a FINO guide key is absent or its vocabulary exceeds num_classes."""
    for spec in (*cfg.fino_adv_guides, *cfg.fino_info_guides):
        if spec.key not in vocab.key_to_label_index:
            raise KeyError(f"FINO guide key {spec.key!r} is absent from metadata vocabulary")
        class_count = vocab.count_classes(spec.key)
        if spec.num_classes < class_count:
            raise ValueError(
                f"FINO guide {spec.key!r} defines num_classes={spec.num_classes}, "
                f"smaller than vocabulary size {class_count}"
            )
        indices = vocab.key_to_label_index[spec.key].values()
        if indices and max(indices) >= spec.num_classes:
            raise ValueError(
                f"FINO guide {spec.key!r} has vocabulary index {max(indices)}, "
                f"which exceeds guide num_classes={spec.num_classes}"
            )


def _run_step_forward_backward(
    *,
    cfg         : MriTrainConfig,
    ctx         : DistributedContext,
    model       : MRIGuidedSSLMetaArch,
    ddp_model   : DistributedDataParallel | None,
    loader      : DataLoader[MriCollatedBatch],
    iterator_st : list[Iterator[MriCollatedBatch]],
    step        : int,
    teacher_t   : float,
    fino_lambda : float,
) -> tuple[bool, dict[str, float]]:
    """Run all accumulation micro-steps synchronously and report cross-rank finiteness."""
    metric_sums: dict[str, float] = {}
    all_finite = True
    for micro_idx in range(cfg.grad_accum_steps):
        batch       = _move_batch_to_device(_select_next_batch(loader, iterator_st), ctx.device)
        is_last     = micro_idx == cfg.grad_accum_steps - 1
        sync_ctx    = ddp_model.no_sync() if (ddp_model is not None and not is_last) else contextlib.nullcontext()
        autocast_cx = _select_autocast_context(cfg, ctx)

        with sync_ctx, autocast_cx:
            if ddp_model is not None:
                loss, micro_metrics = cast(
                    tuple[torch.Tensor, dict[str, float]],
                    ddp_model(
                        batch,
                        step                  = step,
                        teacher_temp          = teacher_t,
                        fino_lambda           = fino_lambda,
                        strict_finite_metrics = False,
                    ),
                )
            else:
                loss, micro_metrics = model.forward_loss(
                    batch,
                    step                  = step,
                    teacher_temp          = teacher_t,
                    fino_lambda           = fino_lambda,
                    strict_finite_metrics = False,
                )
            scaled_loss = loss / float(cfg.grad_accum_steps)

        loss_finite = bool(torch.isfinite(loss).all()) and bool(torch.isfinite(scaled_loss).all())
        if not loss_finite:
            all_finite = False

        # Run backward on ddp_model's exact autograd graph so all ranks complete reducer sync.
        if scaled_loss.requires_grad:
            scaled_loss.backward()  # type: ignore[no-untyped-call]
        for key, value in micro_metrics.items():
            if not math.isfinite(value):
                all_finite = False
            elif all_finite:
                metric_sums[key] = (metric_sums[key] + value) if key in metric_sums else value

    synchronized_finite = _sync_all_finite(all_finite, ctx)
    if not synchronized_finite:
        return False, metric_sums

    denom    = float(cfg.grad_accum_steps)
    averaged = {key: val / denom for key, val in metric_sums.items()}
    return True, averaged


def run_training(
    cfg: MriTrainConfig,
    *,
    metadata_vocab_path   : Path | None = None,
    init_teacher_ckpt     : Path | None = None,
    allow_partial_shards  : bool        = False,
    auto_size_fino_guides : bool        = False,
) -> Path:
    """Execute one MRI DINOv3 training phase and return the latest checkpoint path.

    Raises:
        RuntimeError: Consecutive non-finite losses or gradient norms reach max_consecutive_nans.
        ValueError: Configuration violates precision, vocab, or checkpoint requirements.
    """
    if cfg.precision_mode not in _VALID_PRECISION_MODES:
        raise ValueError(f"Unsupported precision_mode: {cfg.precision_mode!r}")
    if cfg.use_torch_compile and (not cfg.use_cpu_override) and torch.cuda.is_available():
        _require_c_compiler()

    vocab: MetadataVocab | None = None
    if cfg.fino_enabled:
        if metadata_vocab_path is None:
            raise ValueError("metadata_vocab_path is required when fino_enabled is True")
        vocab = build_metadata_vocab_from_json(metadata_vocab_path)
        if auto_size_fino_guides:
            cfg = resize_fino_guides_from_vocab(cfg, vocab)
        _validate_vocab_against_guides(cfg, vocab)

    ctx = init_distributed(cfg.use_cpu_override)
    _configure_cuda_tf32(cfg, ctx)
    writer: SummaryWriter | None = None
    try:
        seed_all_ranks(cfg.seed, ctx.rank)
        cfg.output_dir.mkdir(parents=True, exist_ok=True)

        meta_arch = _build_meta_arch(cfg, init_teacher_ckpt=init_teacher_ckpt)
        meta_arch.to(ctx.device)
        meta_arch.train()
        meta_arch.teacher.eval()
        if meta_arch.gram_teacher is not None:
            meta_arch.gram_teacher.eval()

        # Build optimizer BEFORE freezing patch_embed so unfrozen steps update those weights.
        optimizer        = build_optimizer(meta_arch, cfg)
        trainable_params = _collect_trainable_params(optimizer)

        start_step = 0
        if cfg.resume_from is not None:
            start_step = load_resume_checkpoint(
                cfg.resume_from,
                meta_arch,
                optimizer,
                ctx.device,
                has_external_gram_ckpt = cfg.gram_teacher_ckpt is not None,
                rank                   = ctx.rank,
                base_seed              = cfg.seed,
            )

        if cfg.use_torch_compile and ctx.device.type == "cuda":
            _compile_meta_arch_backbones(meta_arch)

        ddp_model: DistributedDataParallel | None = None
        if ctx.is_distributed:
            device_ids = [ctx.local_rank] if ctx.device.type == "cuda" else None
            ddp_model = DistributedDataParallel(
                _DdpLossWrapper(meta_arch),
                device_ids             = device_ids,
                find_unused_parameters = cfg.fino_enabled or cfg.patch_embed_freeze_steps > 0,
            )

        loader = build_training_dataloader(cfg, ctx, vocab=vocab, allow_partial_shards=allow_partial_shards)
        iterator_st: list[Iterator[MriCollatedBatch]] = [iter(loader)]

        if ctx.rank == 0:
            writer = SummaryWriter(log_dir=str(cfg.output_dir / _TENSORBOARD_DIRNAME))

        patch_embed_trainable : bool | None           = None
        prev_eval_report      : LiveEvalReport | None = None
        consecutive_nans = 0
        latest_ckpt_path = cfg.output_dir / _LATEST_CKPT_FILENAME

        for step in range(start_step, cfg.max_steps):
            want_trainable = step >= cfg.patch_embed_freeze_steps
            if patch_embed_trainable is None or patch_embed_trainable != want_trainable:
                meta_arch.set_patch_embed_trainable(want_trainable)
                patch_embed_trainable = want_trainable

            lr           = compute_lr(step, cfg.max_steps, cfg.warmup_steps, cfg.lr, cfg.min_lr)
            wd           = compute_wd(step, cfg.max_steps, cfg.wd_start, cfg.wd_end)
            ema_momentum = compute_ema_momentum(step, cfg.max_steps, cfg.ema_start, cfg.ema_end)
            teacher_t = compute_teacher_temp(
                step,
                cfg.max_steps,
                cfg.warmup_steps,
                _DEFAULT_TEACHER_TEMP_START,
                _DEFAULT_TEACHER_TEMP_END,
            )
            fino_lambda = (
                compute_lambda(
                    step,
                    cfg.max_steps,
                    lambda_max  = cfg.fino_lambda_max,
                    warmup_frac = FINO_ADV_WARMUP_FRAC,
                )
                if cfg.fino_enabled
                else 0.0
            )
            _update_optimizer_hparams(optimizer, lr=lr, wd=wd)
            optimizer.zero_grad(set_to_none=True)

            is_finite, metrics = _run_step_forward_backward(
                cfg         = cfg,
                ctx         = ctx,
                model       = meta_arch,
                ddp_model   = ddp_model,
                loader      = loader,
                iterator_st = iterator_st,
                step        = step,
                teacher_t   = teacher_t,
                fino_lambda = fino_lambda,
            )

            grad_norm = float("nan")
            if is_finite:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, cfg.grad_clip_norm).item())
                if not math.isfinite(grad_norm):
                    is_finite = False
            is_finite = _sync_all_finite(is_finite, ctx)

            if not is_finite:
                consecutive_nans += 1
                optimizer.zero_grad(set_to_none=True)
                msg = (
                    f"NON-FINITE loss or grad_norm at step={step + 1}/{cfg.max_steps} "
                    f"(consecutive={consecutive_nans}/{cfg.max_consecutive_nans}); skipping optimizer step"
                )
                LOGGER.error(msg)
                if ctx.rank == 0:
                    print(msg, flush=True)
                if consecutive_nans >= cfg.max_consecutive_nans:
                    raise RuntimeError(
                        f"Aborting training after {consecutive_nans} consecutive non-finite steps at step {step + 1}"
                    )
                continue

            consecutive_nans = 0
            optimizer.step()
            meta_arch.update_ema(ema_momentum)

            next_step = step + 1
            do_log    = next_step == 1 or next_step % cfg.log_period_steps == 0 or next_step == cfg.max_steps
            do_ckpt   = next_step % cfg.checkpoint_period_steps == 0 or next_step == cfg.max_steps
            do_eval   = next_step % cfg.eval_period_steps == 0

            if ctx.rank == 0 and do_log:
                _log_step_metrics(
                    step         = step,
                    max_steps    = cfg.max_steps,
                    metrics      = metrics,
                    grad_norm    = grad_norm,
                    lr           = lr,
                    wd           = wd,
                    ema_momentum = ema_momentum,
                    writer       = writer,
                )

            teacher_ckpt_for_eval: Path | None = None
            if do_ckpt:
                if ctx.rank == 0:
                    _step_ckpt, latest_ckpt_path, teacher_ckpt_for_eval = save_training_checkpoint(
                        cfg.output_dir,
                        meta_arch,
                        optimizer,
                        next_step = next_step,
                        cfg       = cfg,
                    )
                _sync_barrier(ctx)

            if do_eval:
                if ctx.rank == 0:
                    if ctx.device.type == "cuda":
                        torch.cuda.empty_cache()
                    teacher_backbone = cast(DinoVisionTransformer, meta_arch.teacher["backbone"])
                    report = run_live_eval(
                        teacher_backbone,
                        cfg.val_pack_dir,
                        cfg.output_dir,
                        step            = next_step,
                        checkpoint_path = str(teacher_ckpt_for_eval) if teacher_ckpt_for_eval is not None else None,
                        device          = ctx.device,
                        image_size      = cfg.global_crops_size,
                        batch_size      = min(cfg.batch_size_per_gpu, _DEFAULT_EVAL_BATCH_SIZE),
                        seed            = cfg.seed,
                    )
                    health = evaluate_checkpoint_health(
                        report,
                        phase        = cfg.phase,
                        embed_dim    = int(teacher_backbone.embed_dim),
                        prior_report = prev_eval_report,
                    )
                    print(health.summary_line, flush=True)
                    prev_eval_report = report
                    if writer is not None:
                        for seq_name, score in report.per_seq_rankme.items():
                            writer.add_scalar(f"eval/rankme_{seq_name}", score, next_step)
                        if report.cka_clean_vs_corrupt is not None:
                            writer.add_scalar("eval/cka_clean_vs_corrupt", report.cka_clean_vs_corrupt, next_step)
                        writer.add_scalar(
                            "eval/health_status_code", HEALTH_STATUS_CODES[health.overall_status], next_step
                        )
                _sync_barrier(ctx)

        return latest_ckpt_path
    finally:
        if writer is not None:
            writer.close()
        destroy_distributed(ctx)


def _build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for MRI DINOv3 training."""
    parser = argparse.ArgumentParser(description="Train MRI DINOv3 ViT-Base/16 across Phases 0-3.")
    parser.add_argument("--config", type=Path, required=True, help="Path to a locked YAML phase config.")
    parser.add_argument(
        "--set",
        dest    = "overrides",
        action  = "append",
        default = [],
        help    = "Repeatable OmegaConf dotlist override (key=value).",
    )
    parser.add_argument(
        "--metadata-vocab",
        type    = Path,
        default = None,
        help    = "Path to JSON metadata vocabulary file required when fino_enabled is true.",
    )
    parser.add_argument(
        "--init-teacher-ckpt",
        type    = Path,
        default = None,
        help    = "Optional consolidated teacher checkpoint used to initialize student weights.",
    )
    parser.add_argument(
        "--allow-partial-shards",
        action = "store_true",
        help   = "Allow shard directories that hold fewer than 640 total shards.",
    )
    parser.add_argument(
        "--auto-size-fino-guides",
        action = "store_true",
        help   = "Resize every FINO guide num_classes from the loaded metadata vocabulary.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments, load configuration, and execute one training run."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = _build_arg_parser().parse_args(list(argv) if argv is not None else None)
    cfg  = load_mri_train_config(args.config, overrides=args.overrides)
    run_training(
        cfg,
        metadata_vocab_path   = args.metadata_vocab,
        init_teacher_ckpt     = args.init_teacher_ckpt,
        allow_partial_shards  = bool(args.allow_partial_shards),
        auto_size_fino_guides = bool(args.auto_size_fino_guides),
    )
    return _EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
