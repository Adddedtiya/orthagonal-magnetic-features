"""Immutable domain schemas and validation rules for MRI DINOv3 training and evaluation."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from dinov3.mri.constants import (
    ABSENT_LABEL_SENTINEL,
    MAX_CONSECUTIVE_NANS,
    MAX_IMAGE_SIZE,
    MIN_IMAGE_SIZE,
    MRI_IN_CHANS,
    PLANES,
    POOL_SHARD_COUNTS,
    VALID_NORM_MODES,
)

TrainPhase    = Literal["preflight", "phase1", "phase2", "phase3"]
FinoMode      = Literal["adversarial", "informative"]
FinoHeadType  = Literal["classifier", "prototypical"]
RopeDtype     = Literal["fp32", "bf16"]
PrecisionMode = Literal["bf16", "fp32"]


def _require_non_empty(value: str, field_name: str) -> None:
    """Refuse an empty or whitespace-only string field."""
    if not value.strip():
        raise ValueError(f"{field_name} is empty")


def _require_finite(value: float, field_name: str) -> None:
    """Refuse a NaN or infinite float value."""
    if not math.isfinite(value):
        raise ValueError(f"{field_name} is non-finite: {value}")


def _require_optional_finite(value: float | None, field_name: str) -> None:
    """Refuse a non-finite optional float value when present."""
    if value is not None:
        _require_finite(value, field_name)


@dataclass(frozen=True, slots=True)
class SliceMetadata:
    """Store JSON sidecar metadata for one MRI training or validation slice."""

    seq                   : str
    plane                 : str
    cohort                : str
    sub_cohort            : str
    subject_id            : str
    is_adc                : bool
    is_pathology          : bool
    anisotropy_ratio      : float
    norm_mode             : str
    manufacturer_clean    : str | None
    field_strength_bucket : str | None
    age_bucket            : str | None
    sex_clean             : str | None
    has_mask              : bool

    def __post_init__(self) -> None:
        """Validate required metadata strings, plane, norm_mode, and anisotropy ratio."""
        _require_non_empty(self.seq, "SliceMetadata.seq")
        _require_non_empty(self.cohort, "SliceMetadata.cohort")
        _require_non_empty(self.sub_cohort, "SliceMetadata.sub_cohort")
        _require_non_empty(self.subject_id, "SliceMetadata.subject_id")
        if self.plane not in PLANES:
            raise ValueError(f"SliceMetadata.plane is invalid: {self.plane!r}; expected one of {PLANES}")
        if self.norm_mode not in VALID_NORM_MODES:
            raise ValueError(
                f"SliceMetadata.norm_mode is invalid: {self.norm_mode!r}; expected one of {sorted(VALID_NORM_MODES)}"
            )
        _require_finite(self.anisotropy_ratio, "SliceMetadata.anisotropy_ratio")
        if self.anisotropy_ratio <= 0.0:
            raise ValueError(f"SliceMetadata.anisotropy_ratio must be positive: {self.anisotropy_ratio}")


@dataclass(frozen=True, slots=True)
class MetadataVocab:
    """Map metadata field names to immutable string-to-index vocabularies."""

    key_to_label_index: Mapping[str, Mapping[str, int]]

    def __post_init__(self) -> None:
        """Freeze outer and inner mappings and refuse invalid class indices."""
        frozen_outer: dict[str, Mapping[str, int]] = {}
        for field_key, label_map in self.key_to_label_index.items():
            _require_non_empty(field_key, "MetadataVocab key")
            seen_indices : set[int]       = set()
            copied_inner : dict[str, int] = {}
            for label, index in label_map.items():
                _require_non_empty(label, f"MetadataVocab[{field_key}] label")
                if index < 0:
                    raise ValueError(f"MetadataVocab[{field_key}][{label}] index must be >= 0: {index}")
                if index in seen_indices:
                    raise ValueError(f"MetadataVocab[{field_key}] contains duplicate index: {index}")
                seen_indices.add(index)
                copied_inner[label] = index
            frozen_outer[field_key] = MappingProxyType(copied_inner)
        object.__setattr__(self, "key_to_label_index", MappingProxyType(frozen_outer))

    def encode(self, key: str, value: str | None, *, allow_unknown: bool = False) -> int:
        """Encode one metadata string into an integer label or the absent sentinel.

        Raises:
            KeyError: The metadata key is absent from the vocabulary.
            ValueError: The value is unknown and allow_unknown is False.
        """
        label_map = self.key_to_label_index[key]
        if value is None:
            return ABSENT_LABEL_SENTINEL
        if value in label_map:
            return label_map[value]
        if allow_unknown:
            return ABSENT_LABEL_SENTINEL
        raise ValueError(f"MetadataVocab[{key}] does not contain label {value!r}")

    def count_classes(self, key: str) -> int:
        """Return the number of registered classes for one metadata key."""
        return len(self.key_to_label_index[key])

    def __getstate__(self) -> dict[str, dict[str, int]]:
        """Serialize immutable MappingProxyType tables into plain dicts for pickle."""
        return {field_key: dict(label_map) for field_key, label_map in self.key_to_label_index.items()}

    def __setstate__(self, state: dict[str, dict[str, int]]) -> None:
        """Restore serialized dicts back into frozen MappingProxyType tables."""
        frozen_outer = {field_key: MappingProxyType(dict(label_map)) for field_key, label_map in state.items()}
        object.__setattr__(self, "key_to_label_index", MappingProxyType(frozen_outer))


@dataclass(frozen=True, slots=True, eq=False)
class DecodedMriSample:
    """Hold one decoded CHW float32 MRI slice, optional mask, and sidecar metadata."""

    key       : str
    pool      : str
    image_chw : NDArray[np.float32]
    mask_u8   : NDArray[np.uint8] | None
    metadata  : SliceMetadata

    def __post_init__(self) -> None:
        """Validate tensor shapes, dtypes, and finiteness, and lock array buffers read-only."""
        _require_non_empty(self.key, "DecodedMriSample.key")
        if self.pool not in POOL_SHARD_COUNTS:
            raise ValueError(f"DecodedMriSample.pool is invalid: {self.pool!r}")
        if self.image_chw.ndim != 3:
            raise ValueError(f"DecodedMriSample.image_chw must be 3D (C, H, W), found shape {self.image_chw.shape}")
        if self.image_chw.shape[0] != MRI_IN_CHANS:
            raise ValueError(
                f"DecodedMriSample.image_chw must have {MRI_IN_CHANS} channel, found {self.image_chw.shape[0]}"
            )
        if self.image_chw.dtype != np.float32:
            raise ValueError(f"DecodedMriSample.image_chw must have dtype float32, found {self.image_chw.dtype}")
        if not bool(np.all(np.isfinite(self.image_chw))):
            raise ValueError("DecodedMriSample.image_chw contains non-finite values")
        if self.mask_u8 is not None:
            if self.mask_u8.ndim != 2:
                raise ValueError(f"DecodedMriSample.mask_u8 must be 2D (H, W), found shape {self.mask_u8.shape}")
            if self.mask_u8.dtype != np.uint8:
                raise ValueError(f"DecodedMriSample.mask_u8 must have dtype uint8, found {self.mask_u8.dtype}")
            if self.mask_u8.shape != self.image_chw.shape[1:]:
                raise ValueError(
                    f"DecodedMriSample.mask_u8 shape {self.mask_u8.shape} does not match "
                    f"image HW {self.image_chw.shape[1:]}"
                )
            self.mask_u8.flags.writeable = False
        self.image_chw.flags.writeable = False


@dataclass(frozen=True, slots=True)
class FinoGuideSpec:
    """Define one adversarial or informative FINO metadata guide head."""

    key          : str
    num_classes  : int
    mode         : FinoMode
    loss_weight  : float
    healthy_only : bool
    head_type    : FinoHeadType

    def __post_init__(self) -> None:
        """Enforce finite positive weights, class count bounds, and pathology masking."""
        _require_non_empty(self.key, "FinoGuideSpec.key")
        if self.num_classes < 2:
            raise ValueError(f"FinoGuideSpec.num_classes must be >= 2, found {self.num_classes}")
        _require_finite(self.loss_weight, "FinoGuideSpec.loss_weight")
        if self.loss_weight <= 0.0:
            raise ValueError(f"FinoGuideSpec.loss_weight must be positive, found {self.loss_weight}")
        if self.mode not in ("adversarial", "informative"):
            raise ValueError(f"FinoGuideSpec.mode is invalid: {self.mode!r}")
        if self.head_type not in ("classifier", "prototypical"):
            raise ValueError(f"FinoGuideSpec.head_type is invalid: {self.head_type!r}")
        if self.mode == "adversarial" and not self.healthy_only:
            raise ValueError(f"FinoGuideSpec({self.key!r}): adversarial GRL guides require healthy_only=True")


@dataclass(frozen=True, slots=True)
class MriTrainConfig:
    """Store immutable configuration for one MRI DINOv3 training phase."""

    run_name                  : str
    phase                     : TrainPhase
    shard_root                : Path
    val_pack_dir              : Path
    output_dir                : Path
    arch                      : str
    in_chans                  : int
    patch_size                : int
    n_storage_tokens          : int
    ffn_layer                 : str
    layerscale_init           : float
    drop_path_rate            : float
    pos_embed_rope_base       : float
    pos_embed_rope_dtype      : RopeDtype
    global_crops_size         : int
    local_crops_size          : int
    global_crops_number       : int
    local_crops_number        : int
    physics_aug_enabled       : bool
    batch_size_per_gpu        : int
    grad_accum_steps          : int
    max_steps                 : int
    warmup_steps              : int
    lr                        : float
    min_lr                    : float
    wd_start                  : float
    wd_end                    : float
    ema_start                 : float
    ema_end                   : float
    patch_embed_freeze_steps  : int
    dino_loss_weight          : float
    ibot_loss_weight          : float
    koleo_loss_weight         : float
    ibot_mask_ratio_min       : float
    ibot_mask_ratio_max       : float
    ibot_mask_prob            : float
    grad_clip_norm            : float
    gram_enabled              : bool
    gram_teacher_ckpt         : Path | None
    gram_loss_weight          : float
    gram_start_step           : int
    gram_update_freq          : int
    fino_enabled              : bool
    fino_lambda_max           : float
    fino_info_weight          : float
    fino_adv_guides           : tuple[FinoGuideSpec, ...]
    fino_info_guides          : tuple[FinoGuideSpec, ...]
    eval_period_steps         : int
    checkpoint_period_steps   : int
    log_period_steps          : int
    num_workers               : int
    seed                      : int
    resume_from               : Path | None
    init_student_from_teacher : bool
    precision_mode            : PrecisionMode
    use_cpu_override          : bool = False
    use_torch_compile         : bool = False
    max_consecutive_nans      : int  = MAX_CONSECUTIVE_NANS

    def __post_init__(self) -> None:
        """Validate training invariants, numeric finiteness, and FINO safety rules."""
        _require_non_empty(self.run_name, "MriTrainConfig.run_name")
        if self.phase not in ("preflight", "phase1", "phase2", "phase3"):
            raise ValueError(f"MriTrainConfig.phase is invalid: {self.phase!r}")
        if self.in_chans != MRI_IN_CHANS:
            raise ValueError(f"MriTrainConfig.in_chans must equal {MRI_IN_CHANS}, found {self.in_chans}")
        if self.patch_size <= 0:
            raise ValueError(f"MriTrainConfig.patch_size must be positive, found {self.patch_size}")
        if not (MIN_IMAGE_SIZE <= self.global_crops_size <= MAX_IMAGE_SIZE):
            raise ValueError(
                f"MriTrainConfig.global_crops_size {self.global_crops_size} is outside "
                f"[{MIN_IMAGE_SIZE}, {MAX_IMAGE_SIZE}]"
            )
        if self.global_crops_size % self.patch_size != 0:
            raise ValueError(
                f"MriTrainConfig.global_crops_size {self.global_crops_size} is not divisible by {self.patch_size}"
            )
        if self.local_crops_size <= 0 or self.local_crops_size % self.patch_size != 0:
            raise ValueError(
                f"MriTrainConfig.local_crops_size {self.local_crops_size} must be positive and divisible by "
                f"{self.patch_size}"
            )
        if self.global_crops_number < 1 or self.local_crops_number < 0:
            raise ValueError("MriTrainConfig crop counts are out of range")
        if self.n_storage_tokens < 0:
            raise ValueError(f"MriTrainConfig.n_storage_tokens must be >= 0, found {self.n_storage_tokens}")
        if self.batch_size_per_gpu < 1 or self.grad_accum_steps < 1:
            raise ValueError("MriTrainConfig batch_size_per_gpu and grad_accum_steps must be >= 1")
        if self.max_steps < 1 or self.warmup_steps < 0 or self.warmup_steps > self.max_steps:
            raise ValueError(
                f"MriTrainConfig invalid steps: warmup_steps={self.warmup_steps}, max_steps={self.max_steps}"
            )
        if self.patch_embed_freeze_steps < 0:
            raise ValueError("MriTrainConfig.patch_embed_freeze_steps must be >= 0")
        if self.eval_period_steps < 1 or self.checkpoint_period_steps < 1 or self.log_period_steps < 1:
            raise ValueError("MriTrainConfig period step settings must be >= 1")
        if self.num_workers < 0 or self.max_consecutive_nans < 1:
            raise ValueError("MriTrainConfig num_workers must be >= 0 and max_consecutive_nans must be >= 1")
        if self.gram_start_step < 0 or self.gram_update_freq < 1:
            raise ValueError("MriTrainConfig gram_start_step must be >= 0 and gram_update_freq must be >= 1")
        if self.pos_embed_rope_dtype not in ("fp32", "bf16"):
            raise ValueError(f"MriTrainConfig.pos_embed_rope_dtype is invalid: {self.pos_embed_rope_dtype!r}")
        if self.precision_mode not in ("bf16", "fp32"):
            raise ValueError(f"MriTrainConfig.precision_mode is invalid: {self.precision_mode!r}")

        float_fields: tuple[tuple[str, float], ...] = (
            ("layerscale_init", self.layerscale_init),
            ("drop_path_rate", self.drop_path_rate),
            ("pos_embed_rope_base", self.pos_embed_rope_base),
            ("lr", self.lr),
            ("min_lr", self.min_lr),
            ("wd_start", self.wd_start),
            ("wd_end", self.wd_end),
            ("ema_start", self.ema_start),
            ("ema_end", self.ema_end),
            ("dino_loss_weight", self.dino_loss_weight),
            ("ibot_loss_weight", self.ibot_loss_weight),
            ("koleo_loss_weight", self.koleo_loss_weight),
            ("ibot_mask_ratio_min", self.ibot_mask_ratio_min),
            ("ibot_mask_ratio_max", self.ibot_mask_ratio_max),
            ("ibot_mask_prob", self.ibot_mask_prob),
            ("grad_clip_norm", self.grad_clip_norm),
            ("gram_loss_weight", self.gram_loss_weight),
            ("fino_lambda_max", self.fino_lambda_max),
            ("fino_info_weight", self.fino_info_weight),
        )
        for field_name, field_value in float_fields:
            _require_finite(field_value, f"MriTrainConfig.{field_name}")

        if not (0.0 <= self.drop_path_rate < 1.0):
            raise ValueError(f"MriTrainConfig.drop_path_rate must lie in [0, 1): {self.drop_path_rate}")
        if self.pos_embed_rope_base <= 0.0:
            raise ValueError(f"MriTrainConfig.pos_embed_rope_base must be > 0: {self.pos_embed_rope_base}")
        if self.min_lr < 0.0 or self.lr < self.min_lr:
            raise ValueError(f"MriTrainConfig invalid lr range: min_lr={self.min_lr}, lr={self.lr}")
        if self.wd_start < 0.0 or self.wd_end < self.wd_start:
            raise ValueError(f"MriTrainConfig invalid wd range: wd_start={self.wd_start}, wd_end={self.wd_end}")
        if not (0.0 <= self.ema_start <= self.ema_end <= 1.0):
            raise ValueError(f"MriTrainConfig invalid ema range: ema_start={self.ema_start}, ema_end={self.ema_end}")
        if not (0.0 <= self.ibot_mask_ratio_min < self.ibot_mask_ratio_max <= 1.0):
            raise ValueError(
                f"MriTrainConfig invalid iBOT mask ratio range: "
                f"[{self.ibot_mask_ratio_min}, {self.ibot_mask_ratio_max}]"
            )
        if not (0.0 <= self.ibot_mask_prob <= 1.0):
            raise ValueError(f"MriTrainConfig.ibot_mask_prob must lie in [0, 1]: {self.ibot_mask_prob}")
        if self.grad_clip_norm <= 0.0:
            raise ValueError(f"MriTrainConfig.grad_clip_norm must be > 0: {self.grad_clip_norm}")
        if self.gram_loss_weight < 0.0 or self.fino_lambda_max < 0.0 or self.fino_info_weight < 0.0:
            raise ValueError("MriTrainConfig Gram and FINO weights must be >= 0")

        for guide in self.fino_adv_guides:
            if guide.mode != "adversarial":
                raise ValueError(f"fino_adv_guides contains non-adversarial guide {guide.key!r}")
        for guide in self.fino_info_guides:
            if guide.mode != "informative":
                raise ValueError(f"fino_info_guides contains non-informative guide {guide.key!r}")


@dataclass(frozen=True, slots=True)
class LiveEvalReport:
    """Hold one live validation checkpoint report across all five robustness pillars."""

    step                 : int
    checkpoint_path      : Path
    zero_leakage_pass    : bool
    per_seq_rankme       : Mapping[str, float]
    seq_1nn_acc          : float | None
    seq_linear_acc       : float | None
    plane_linear_acc     : float | None
    vendor_linear_acc    : float | None
    field_linear_acc     : float | None
    continuity_spearman  : Mapping[str, float]
    cka_clean_vs_corrupt : float | None
    twin_patch_cosine    : float | None
    twin_recall_at_1     : float | None
    synthseg_macro_dice  : float | None
    pca_png_path         : Path | None
    elapsed_seconds      : float

    def __post_init__(self) -> None:
        """Freeze mapping fields and refuse non-finite metric values."""
        if self.step < 0:
            raise ValueError(f"LiveEvalReport.step must be >= 0, found {self.step}")
        _require_finite(self.elapsed_seconds, "LiveEvalReport.elapsed_seconds")
        if self.elapsed_seconds < 0.0:
            raise ValueError(f"LiveEvalReport.elapsed_seconds must be >= 0, found {self.elapsed_seconds}")

        rankme_copy: dict[str, float] = {}
        for seq_name, score in self.per_seq_rankme.items():
            _require_finite(score, f"LiveEvalReport.per_seq_rankme[{seq_name}]")
            rankme_copy[seq_name] = score
        object.__setattr__(self, "per_seq_rankme", MappingProxyType(rankme_copy))

        spearman_copy: dict[str, float] = {}
        for plane_name, rho in self.continuity_spearman.items():
            _require_finite(rho, f"LiveEvalReport.continuity_spearman[{plane_name}]")
            spearman_copy[plane_name] = rho
        object.__setattr__(self, "continuity_spearman", MappingProxyType(spearman_copy))

        optional_metrics: tuple[tuple[str, float | None], ...] = (
            ("seq_1nn_acc", self.seq_1nn_acc),
            ("seq_linear_acc", self.seq_linear_acc),
            ("plane_linear_acc", self.plane_linear_acc),
            ("vendor_linear_acc", self.vendor_linear_acc),
            ("field_linear_acc", self.field_linear_acc),
            ("cka_clean_vs_corrupt", self.cka_clean_vs_corrupt),
            ("twin_patch_cosine", self.twin_patch_cosine),
            ("twin_recall_at_1", self.twin_recall_at_1),
            ("synthseg_macro_dice", self.synthseg_macro_dice),
        )
        for metric_name, metric_val in optional_metrics:
            _require_optional_finite(metric_val, f"LiveEvalReport.{metric_name}")
