"""Immutable schemas, leakage guards, and strict JSON I/O for Paper 1 evaluation."""

from __future__ import annotations

import dataclasses
import json
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Final, NoReturn

import numpy as np
import torch

from dinov3.mri.constants import (
    NORM_MODE_ADC,
    NORM_MODE_ZSCORE,
    PLANES,
    VALID_NORM_MODES,
)
from dinov3.mri.eval.constants import (
    DEFAULT_MANIFEST_CONTEXT,
    EXPECTED_NDIM_2D,
    EXPECTED_NDIM_4D,
    JSON_INDENT,
    MIN_REGRESSION_SAMPLES,
    UNIT_FRACTION_MAX,
    UNIT_FRACTION_MIN,
)

_MIN_POSITIVE_COUNT : Final[int] = 1
_MIN_CLASS_COUNT    : Final[int] = 1
_GLOBAL_DIM_FACTOR  : Final[int] = 2

_MANIFEST_OPTIONAL_PATH_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "mask_path",
        "seg_path",
        "strip_image_path",
    }
)
_MANIFEST_OPTIONAL_STR_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "study_id",
        "series_id",
        "manufacturer",
        "field_strength",
    }
)
_MANIFEST_OPTIONAL_FLOAT_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "age_years",
        "slice_coord_mm",
    }
)


def _require_non_empty_text(value: str, field_name: str) -> None:
    """Refuse an empty or whitespace-only string value."""
    if not value.strip():
        raise ValueError(f"{field_name} is empty")


def _require_optional_non_empty_text(value: str | None, field_name: str) -> None:
    """Refuse an empty optional string when a value is present."""
    if value is not None:
        _require_non_empty_text(value, field_name)


def _require_finite_float(value: float, field_name: str) -> None:
    """Refuse a NaN or infinite float value."""
    if not math.isfinite(value):
        raise ValueError(f"{field_name} is non-finite: {value}")


def _require_optional_finite_float(value: float | None, field_name: str) -> None:
    """Refuse a non-finite optional float value when present."""
    if value is not None:
        _require_finite_float(value, field_name)


def _require_unit_interval(value: float, field_name: str) -> None:
    """Refuse a finite metric outside [0, 1]."""
    _require_finite_float(value, field_name)
    if not (UNIT_FRACTION_MIN <= value <= UNIT_FRACTION_MAX):
        raise ValueError(f"{field_name} lies outside [{UNIT_FRACTION_MIN}, {UNIT_FRACTION_MAX}]: {value}")


def _require_optional_unit_interval(value: float | None, field_name: str) -> None:
    """Refuse an optional metric outside [0, 1] when present."""
    if value is not None:
        _require_unit_interval(value, field_name)


def _require_finite_tensor(tensor: torch.Tensor, field_name: str) -> None:
    """Refuse a PyTorch tensor that contains NaN or infinite values."""
    if tensor.numel() == 0:
        raise ValueError(f"{field_name} is empty: shape {tuple(tensor.shape)}")
    if not bool(torch.isfinite(tensor).all().item()):
        raise ValueError(f"{field_name} contains non-finite values")


def _reject_json_constant(token: str) -> NoReturn:
    """Refuse NaN or Infinity tokens inside JSON input."""
    raise ValueError(f"JSON input contains non-finite constant: {token}")


def _require_strict_int(value: object, context: str) -> int:
    """Narrow a JSON value to a non-boolean integer."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{context}: expected int, found {type(value).__name__}")
    return value


def _require_strict_bool(value: object, context: str) -> bool:
    """Narrow a JSON value to a boolean."""
    if not isinstance(value, bool):
        raise TypeError(f"{context}: expected bool, found {type(value).__name__}")
    return value


def _require_strict_str(value: object, context: str) -> str:
    """Narrow a JSON value to a string."""
    if not isinstance(value, str):
        raise TypeError(f"{context}: expected str, found {type(value).__name__}")
    return value


def _require_strict_optional_str(value: object, context: str) -> str | None:
    """Narrow a JSON value to an optional string."""
    if value is None:
        return None
    return _require_strict_str(value, context)


def _require_strict_optional_float(value: object, context: str) -> float | None:
    """Narrow a JSON value to an optional finite float."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{context}: expected float or null, found {type(value).__name__}")
    number = float(value)
    _require_finite_float(number, context)
    return number


def _resolve_manifest_path(raw_value: str, base_dir: Path, context: str) -> Path:
    """Resolve a relative manifest path against the manifest parent directory."""
    _require_non_empty_text(raw_value, context)
    candidate = Path(raw_value)
    return candidate if candidate.is_absolute() else (base_dir / candidate)


@dataclass(frozen=True, slots=True)
class EvalSliceRecord:
    """Describe one held-out MRI slice entry for Paper 1 evaluation."""

    image_path       : Path
    subject_id       : str
    seq              : str
    plane            : str
    cohort           : str
    is_adc           : bool
    norm_mode        : str
    is_pathology     : bool
    mask_path        : Path | None  = None
    seg_path         : Path | None  = None
    label            : int | None   = None
    age_years        : float | None = None
    study_id         : str | None   = None
    series_id        : str | None   = None
    slice_coord_mm   : float | None = None
    manufacturer     : str | None   = None
    field_strength   : str | None   = None
    strip_image_path : Path | None  = None

    def __post_init__(self) -> None:
        """Validate required strings, plane, norm_mode contract, and numeric finiteness."""
        _require_non_empty_text(self.subject_id, "EvalSliceRecord.subject_id")
        _require_non_empty_text(self.seq, "EvalSliceRecord.seq")
        _require_non_empty_text(self.cohort, "EvalSliceRecord.cohort")
        if self.plane not in PLANES:
            raise ValueError(f"EvalSliceRecord.plane is invalid: {self.plane!r}; expected one of {PLANES}")
        if self.norm_mode not in VALID_NORM_MODES:
            raise ValueError(
                f"EvalSliceRecord.norm_mode is invalid: {self.norm_mode!r}; expected one of {sorted(VALID_NORM_MODES)}"
            )
        expected_norm = NORM_MODE_ADC if self.is_adc else NORM_MODE_ZSCORE
        if self.norm_mode != expected_norm:
            raise ValueError(
                f"EvalSliceRecord mismatch: is_adc={self.is_adc} expects norm_mode={expected_norm!r}, "
                f"found {self.norm_mode!r}"
            )
        if self.label is not None and (isinstance(self.label, bool) or self.label < 0):
            raise ValueError(f"EvalSliceRecord.label must be a non-negative integer, found {self.label!r}")
        _require_optional_finite_float(self.age_years, "EvalSliceRecord.age_years")
        _require_optional_finite_float(self.slice_coord_mm, "EvalSliceRecord.slice_coord_mm")
        _require_optional_non_empty_text(self.study_id, "EvalSliceRecord.study_id")
        _require_optional_non_empty_text(self.series_id, "EvalSliceRecord.series_id")
        _require_optional_non_empty_text(self.manufacturer, "EvalSliceRecord.manufacturer")
        _require_optional_non_empty_text(self.field_strength, "EvalSliceRecord.field_strength")


_EVAL_RECORD_ALL_FIELDS: Final[frozenset[str]] = frozenset(field.name for field in dataclasses.fields(EvalSliceRecord))
_EVAL_RECORD_REQUIRED_FIELDS: Final[frozenset[str]] = frozenset(
    field.name
    for field in dataclasses.fields(EvalSliceRecord)
    if field.default is dataclasses.MISSING and field.default_factory is dataclasses.MISSING
)


@dataclass(frozen=True, slots=True, eq=False)
class EncoderFeatureBundle:
    """Hold frozen multi-scale outputs from one encoder forward pass."""

    global_gap_gmp    : torch.Tensor
    cls_token         : torch.Tensor
    multiscale_maps   : tuple[torch.Tensor, ...]
    anomaly_patch_map : torch.Tensor

    def __post_init__(self) -> None:
        """Validate tensor ranks, batch alignment, channel dimensions, and finiteness."""
        if self.global_gap_gmp.ndim != EXPECTED_NDIM_2D:
            raise ValueError(
                f"EncoderFeatureBundle.global_gap_gmp must be 2D (B, 2*D), found {tuple(self.global_gap_gmp.shape)}"
            )
        if self.cls_token.ndim != EXPECTED_NDIM_2D:
            raise ValueError(f"EncoderFeatureBundle.cls_token must be 2D (B, D), found {tuple(self.cls_token.shape)}")
        if self.anomaly_patch_map.ndim != EXPECTED_NDIM_4D:
            raise ValueError(
                "EncoderFeatureBundle.anomaly_patch_map must be 4D (B, D_cat, H_p, W_p), "
                f"found {tuple(self.anomaly_patch_map.shape)}"
            )
        if not self.multiscale_maps:
            raise ValueError("EncoderFeatureBundle.multiscale_maps is empty")

        batch_size = int(self.cls_token.shape[0])
        embed_dim  = int(self.cls_token.shape[1])
        if int(self.global_gap_gmp.shape[0]) != batch_size:
            raise ValueError(
                f"global_gap_gmp batch {self.global_gap_gmp.shape[0]} differs from cls_token batch {batch_size}"
            )
        if int(self.global_gap_gmp.shape[1]) != _GLOBAL_DIM_FACTOR * embed_dim:
            raise ValueError(
                f"global_gap_gmp dim {self.global_gap_gmp.shape[1]} differs from 2 * embed_dim "
                f"({_GLOBAL_DIM_FACTOR * embed_dim})"
            )
        if int(self.anomaly_patch_map.shape[0]) != batch_size:
            raise ValueError(
                f"anomaly_patch_map batch {self.anomaly_patch_map.shape[0]} differs from cls_token batch {batch_size}"
            )

        _require_finite_tensor(self.global_gap_gmp, "EncoderFeatureBundle.global_gap_gmp")
        _require_finite_tensor(self.cls_token, "EncoderFeatureBundle.cls_token")
        _require_finite_tensor(self.anomaly_patch_map, "EncoderFeatureBundle.anomaly_patch_map")

        for idx, feature_map in enumerate(self.multiscale_maps):
            if feature_map.ndim != EXPECTED_NDIM_4D:
                raise ValueError(
                    f"multiscale_maps[{idx}] must be 4D (B, D_i, H_i, W_i), found {tuple(feature_map.shape)}"
                )
            if int(feature_map.shape[0]) != batch_size:
                raise ValueError(
                    f"multiscale_maps[{idx}] batch {feature_map.shape[0]} differs from cls_token batch {batch_size}"
                )
            _require_finite_tensor(feature_map, f"EncoderFeatureBundle.multiscale_maps[{idx}]")


@dataclass(frozen=True, slots=True)
class ClassificationMetrics:
    """Store classification accuracy, macro-F1, and optional AUROC."""

    auroc       : float | None
    macro_f1    : float
    accuracy    : float
    num_samples : int
    num_classes : int

    def __post_init__(self) -> None:
        """Validate sample counts, class counts, and unit-interval metrics."""
        _require_optional_unit_interval(self.auroc, "ClassificationMetrics.auroc")
        _require_unit_interval(self.macro_f1, "ClassificationMetrics.macro_f1")
        _require_unit_interval(self.accuracy, "ClassificationMetrics.accuracy")
        if self.num_samples < _MIN_POSITIVE_COUNT:
            raise ValueError(f"ClassificationMetrics.num_samples must be >= 1, found {self.num_samples}")
        if self.num_classes < _MIN_CLASS_COUNT:
            raise ValueError(f"ClassificationMetrics.num_classes must be >= 1, found {self.num_classes}")


@dataclass(frozen=True, slots=True)
class RegressionMetrics:
    """Store regression MAE and coefficient of determination."""

    mae         : float
    r2          : float
    num_samples : int

    def __post_init__(self) -> None:
        """Validate finite metrics, non-negative MAE, and minimum sample count."""
        _require_finite_float(self.mae, "RegressionMetrics.mae")
        if self.mae < 0.0:
            raise ValueError(f"RegressionMetrics.mae must be >= 0, found {self.mae}")
        _require_finite_float(self.r2, "RegressionMetrics.r2")
        if self.num_samples < MIN_REGRESSION_SAMPLES:
            raise ValueError(
                f"RegressionMetrics.num_samples must be >= {MIN_REGRESSION_SAMPLES}, found {self.num_samples}"
            )


@dataclass(frozen=True, slots=True)
class SegmentationMetrics:
    """Store aggregate and per-class Dice and HD95 segmentation scores."""

    mean_dice      : float
    mean_hd95      : float | None
    per_class_dice : Mapping[str, float]
    per_class_hd95 : Mapping[str, float | None]
    num_samples    : int

    def __post_init__(self) -> None:
        """Freeze per-class mappings and validate finite Dice and HD95 bounds."""
        _require_unit_interval(self.mean_dice, "SegmentationMetrics.mean_dice")
        if self.mean_hd95 is not None:
            _require_finite_float(self.mean_hd95, "SegmentationMetrics.mean_hd95")
            if self.mean_hd95 < 0.0:
                raise ValueError(f"SegmentationMetrics.mean_hd95 must be >= 0, found {self.mean_hd95}")
        if self.num_samples < _MIN_POSITIVE_COUNT:
            raise ValueError(f"SegmentationMetrics.num_samples must be >= 1, found {self.num_samples}")

        dice_copy: dict[str, float] = {}
        for cls_name, score in self.per_class_dice.items():
            _require_non_empty_text(cls_name, "SegmentationMetrics.per_class_dice key")
            _require_unit_interval(score, f"SegmentationMetrics.per_class_dice[{cls_name}]")
            dice_copy[cls_name] = score
        object.__setattr__(self, "per_class_dice", MappingProxyType(dice_copy))

        hd95_copy: dict[str, float | None] = {}
        for cls_name, dist in self.per_class_hd95.items():
            _require_non_empty_text(cls_name, "SegmentationMetrics.per_class_hd95 key")
            if dist is not None:
                _require_finite_float(dist, f"SegmentationMetrics.per_class_hd95[{cls_name}]")
                if dist < 0.0:
                    raise ValueError(f"SegmentationMetrics.per_class_hd95[{cls_name}] must be >= 0, found {dist}")
            hd95_copy[cls_name] = dist
        object.__setattr__(self, "per_class_hd95", MappingProxyType(hd95_copy))


@dataclass(frozen=True, slots=True)
class AnomalyMetrics:
    """Store pixel-level unsupervised anomaly localization scores."""

    pixel_auroc    : float
    auprc          : float
    max_dice       : float
    best_threshold : float
    num_pixels     : int

    def __post_init__(self) -> None:
        """Validate unit-interval anomaly metrics, threshold finiteness, and pixel count."""
        _require_unit_interval(self.pixel_auroc, "AnomalyMetrics.pixel_auroc")
        _require_unit_interval(self.auprc, "AnomalyMetrics.auprc")
        _require_unit_interval(self.max_dice, "AnomalyMetrics.max_dice")
        _require_finite_float(self.best_threshold, "AnomalyMetrics.best_threshold")
        if self.num_pixels < _MIN_POSITIVE_COUNT:
            raise ValueError(f"AnomalyMetrics.num_pixels must be >= 1, found {self.num_pixels}")


@dataclass(frozen=True, slots=True)
class FewShotPoint:
    """Record one label-efficiency curve measurement."""

    fraction           : float
    seed               : int
    num_train_subjects : int
    num_train_slices   : int
    metric_name        : str
    metric_value       : float

    def __post_init__(self) -> None:
        """Validate fraction bounds, counts, metric name, and finiteness."""
        _require_finite_float(self.fraction, "FewShotPoint.fraction")
        if not (UNIT_FRACTION_MIN < self.fraction <= UNIT_FRACTION_MAX):
            raise ValueError(f"FewShotPoint.fraction must lie in (0, 1], found {self.fraction}")
        if self.num_train_subjects < _MIN_POSITIVE_COUNT:
            raise ValueError(f"FewShotPoint.num_train_subjects must be >= 1, found {self.num_train_subjects}")
        if self.num_train_slices < _MIN_POSITIVE_COUNT:
            raise ValueError(f"FewShotPoint.num_train_slices must be >= 1, found {self.num_train_slices}")
        _require_non_empty_text(self.metric_name, "FewShotPoint.metric_name")
        _require_finite_float(self.metric_value, "FewShotPoint.metric_value")


@dataclass(frozen=True, slots=True)
class RobustnessCurvePoint:
    """Record one perturbation severity point for clinical invariance curves."""

    perturbation   : str
    severity       : float
    feature_cosine : float
    metric_name    : str
    metric_value   : float
    metric_delta   : float

    def __post_init__(self) -> None:
        """Validate perturbation strings and finite curve measurements."""
        _require_non_empty_text(self.perturbation, "RobustnessCurvePoint.perturbation")
        _require_non_empty_text(self.metric_name, "RobustnessCurvePoint.metric_name")
        _require_finite_float(self.severity, "RobustnessCurvePoint.severity")
        _require_finite_float(self.feature_cosine, "RobustnessCurvePoint.feature_cosine")
        _require_finite_float(self.metric_value, "RobustnessCurvePoint.metric_value")
        _require_finite_float(self.metric_delta, "RobustnessCurvePoint.metric_delta")


@dataclass(frozen=True, slots=True)
class SkullTransferReport:
    """Summarize raw-head versus skull-stripped invariance and transfer metrics."""

    brain_patch_cosine          : float
    recall_at_1_strip_to_raw    : float
    raw_to_raw                  : ClassificationMetrics
    raw_to_strip                : ClassificationMetrics
    strip_to_strip              : ClassificationMetrics
    strip_to_raw                : ClassificationMetrics
    delta_macro_f1_raw_to_strip : float
    delta_macro_f1_strip_to_raw : float
    delta_auroc_raw_to_strip    : float | None
    delta_auroc_strip_to_raw    : float | None

    def __post_init__(self) -> None:
        """Validate cosine, retrieval recall, and transfer delta finiteness."""
        _require_finite_float(self.brain_patch_cosine, "SkullTransferReport.brain_patch_cosine")
        _require_unit_interval(self.recall_at_1_strip_to_raw, "SkullTransferReport.recall_at_1_strip_to_raw")
        _require_finite_float(self.delta_macro_f1_raw_to_strip, "SkullTransferReport.delta_macro_f1_raw_to_strip")
        _require_finite_float(self.delta_macro_f1_strip_to_raw, "SkullTransferReport.delta_macro_f1_strip_to_raw")
        _require_optional_finite_float(self.delta_auroc_raw_to_strip, "SkullTransferReport.delta_auroc_raw_to_strip")
        _require_optional_finite_float(self.delta_auroc_strip_to_raw, "SkullTransferReport.delta_auroc_strip_to_raw")


@dataclass(frozen=True, slots=True)
class BaselineSpec:
    """Describe one comparison baseline encoder for Paper 1 benchmarks."""

    baseline_id                     : str
    display_name                    : str
    family                          : str
    input_channels                  : int
    is_3d                           : bool
    requires_external_weights       : bool
    potential_pretrain_overlap_note : str

    def __post_init__(self) -> None:
        """Validate baseline identifiers and input channel count."""
        _require_non_empty_text(self.baseline_id, "BaselineSpec.baseline_id")
        _require_non_empty_text(self.display_name, "BaselineSpec.display_name")
        _require_non_empty_text(self.family, "BaselineSpec.family")
        if self.input_channels < _MIN_POSITIVE_COUNT:
            raise ValueError(f"BaselineSpec.input_channels must be >= 1, found {self.input_channels}")


@dataclass(frozen=True, slots=True)
class AblationRow:
    """Record one row in a methodological ablation table."""

    variant            : str
    metric_name        : str
    metric_value       : float
    delta_vs_reference : float
    notes              : str

    def __post_init__(self) -> None:
        """Validate ablation label fields and finite numeric deltas."""
        _require_non_empty_text(self.variant, "AblationRow.variant")
        _require_non_empty_text(self.metric_name, "AblationRow.metric_name")
        _require_finite_float(self.metric_value, "AblationRow.metric_value")
        _require_finite_float(self.delta_vs_reference, "AblationRow.delta_vs_reference")


@dataclass(frozen=True, slots=True)
class HospitalPacsReport:
    """Summarize unlabeled raw hospital PACS validation metrics."""

    schema_version               : str
    encoder_id                   : str
    retrieval_recall_at_1        : float | None
    retrieval_recall_at_5        : float | None
    retrieval_mrr                : float | None
    seq_linear_acc               : float | None
    manufacturer_leakage_acc     : float | None
    field_strength_leakage_acc   : float | None
    continuity_spearman_by_plane : Mapping[str, float | None]
    per_seq_rankme               : Mapping[str, float]
    triage_manifest_path         : str | None
    pca_png_path                 : str | None
    precision_at_k_top           : float | None
    precision_at_k_bottom        : float | None
    enrichment_ratio             : float | None

    def __post_init__(self) -> None:
        """Freeze mapping fields and refuse non-finite report values."""
        _require_non_empty_text(self.schema_version, "HospitalPacsReport.schema_version")
        _require_non_empty_text(self.encoder_id, "HospitalPacsReport.encoder_id")
        _require_optional_unit_interval(self.retrieval_recall_at_1, "HospitalPacsReport.retrieval_recall_at_1")
        _require_optional_unit_interval(self.retrieval_recall_at_5, "HospitalPacsReport.retrieval_recall_at_5")
        _require_optional_unit_interval(self.retrieval_mrr, "HospitalPacsReport.retrieval_mrr")
        _require_optional_unit_interval(self.seq_linear_acc, "HospitalPacsReport.seq_linear_acc")
        _require_optional_unit_interval(self.manufacturer_leakage_acc, "HospitalPacsReport.manufacturer_leakage_acc")
        _require_optional_unit_interval(
            self.field_strength_leakage_acc,
            "HospitalPacsReport.field_strength_leakage_acc",
        )
        _require_optional_unit_interval(self.precision_at_k_top, "HospitalPacsReport.precision_at_k_top")
        _require_optional_unit_interval(self.precision_at_k_bottom, "HospitalPacsReport.precision_at_k_bottom")
        _require_optional_finite_float(self.enrichment_ratio, "HospitalPacsReport.enrichment_ratio")
        _require_optional_non_empty_text(self.triage_manifest_path, "HospitalPacsReport.triage_manifest_path")
        _require_optional_non_empty_text(self.pca_png_path, "HospitalPacsReport.pca_png_path")

        spearman_copy: dict[str, float | None] = {}
        for plane_name, rho in self.continuity_spearman_by_plane.items():
            _require_non_empty_text(plane_name, "HospitalPacsReport.continuity_spearman_by_plane key")
            _require_optional_finite_float(rho, f"HospitalPacsReport.continuity_spearman_by_plane[{plane_name}]")
            spearman_copy[plane_name] = rho
        object.__setattr__(self, "continuity_spearman_by_plane", MappingProxyType(spearman_copy))

        rankme_copy: dict[str, float] = {}
        for seq_name, score in self.per_seq_rankme.items():
            _require_non_empty_text(seq_name, "HospitalPacsReport.per_seq_rankme key")
            _require_finite_float(score, f"HospitalPacsReport.per_seq_rankme[{seq_name}]")
            rankme_copy[seq_name] = score
        object.__setattr__(self, "per_seq_rankme", MappingProxyType(rankme_copy))


def assert_disjoint_eval_subjects(
    fit_records  : Sequence[EvalSliceRecord],
    eval_records : Sequence[EvalSliceRecord],
    *,
    context: str = DEFAULT_MANIFEST_CONTEXT,
) -> None:
    """Raise ValueError when fit and eval record sets share any subject identifier."""
    fit_subjects  = {record.subject_id for record in fit_records}
    eval_subjects = {record.subject_id for record in eval_records}
    overlap       = sorted(fit_subjects & eval_subjects)
    if overlap:
        raise ValueError(f"Subject leakage detected in {context}: overlapping subject_ids={overlap}")


def _read_optional_field(mapping: Mapping[str, object], key: str) -> object:
    """Read an optional mapping entry, returning None when the key is absent."""
    if key in mapping:
        return mapping[key]
    return None


def _parse_single_manifest_entry(raw_item: object, base_dir: Path, index: int) -> EvalSliceRecord:
    """Parse one JSON object entry into a validated EvalSliceRecord."""
    context = f"manifest[{index}]"
    if not isinstance(raw_item, dict):
        raise TypeError(f"{context}: expected JSON object, found {type(raw_item).__name__}")

    item: dict[str, object] = {}
    for key, val in raw_item.items():
        if not isinstance(key, str):
            raise TypeError(f"{context}: expected string key, found {type(key).__name__}")
        item[key] = val

    present = frozenset(item.keys())
    missing = _EVAL_RECORD_REQUIRED_FIELDS - present
    if missing:
        raise ValueError(f"{context}: missing required keys {sorted(missing)}")
    unknown = present - _EVAL_RECORD_ALL_FIELDS
    if unknown:
        raise ValueError(f"{context}: unknown keys {sorted(unknown)}")

    image_path = _resolve_manifest_path(
        _require_strict_str(item["image_path"], f"{context}.image_path"),
        base_dir,
        f"{context}.image_path",
    )
    opt_paths: dict[str, Path | None] = {}
    for path_key in _MANIFEST_OPTIONAL_PATH_FIELDS:
        raw_opt_path = _read_optional_field(item, path_key)
        if raw_opt_path is None:
            opt_paths[path_key] = None
        else:
            opt_paths[path_key] = _resolve_manifest_path(
                _require_strict_str(raw_opt_path, f"{context}.{path_key}"),
                base_dir,
                f"{context}.{path_key}",
            )

    raw_label = _read_optional_field(item, "label")
    label_val = None if raw_label is None else _require_strict_int(raw_label, f"{context}.label")

    opt_strs: dict[str, str | None] = {}
    for str_key in _MANIFEST_OPTIONAL_STR_FIELDS:
        raw_opt_str = _read_optional_field(item, str_key)
        opt_strs[str_key] = _require_strict_optional_str(raw_opt_str, f"{context}.{str_key}")

    opt_floats: dict[str, float | None] = {}
    for float_key in _MANIFEST_OPTIONAL_FLOAT_FIELDS:
        raw_opt_float = _read_optional_field(item, float_key)
        opt_floats[float_key] = _require_strict_optional_float(raw_opt_float, f"{context}.{float_key}")

    return EvalSliceRecord(
        image_path       = image_path,
        subject_id       = _require_strict_str(item["subject_id"], f"{context}.subject_id"),
        seq              = _require_strict_str(item["seq"], f"{context}.seq"),
        plane            = _require_strict_str(item["plane"], f"{context}.plane"),
        cohort           = _require_strict_str(item["cohort"], f"{context}.cohort"),
        is_adc           = _require_strict_bool(item["is_adc"], f"{context}.is_adc"),
        norm_mode        = _require_strict_str(item["norm_mode"], f"{context}.norm_mode"),
        is_pathology     = _require_strict_bool(item["is_pathology"], f"{context}.is_pathology"),
        mask_path        = opt_paths["mask_path"],
        seg_path         = opt_paths["seg_path"],
        label            = label_val,
        age_years        = opt_floats["age_years"],
        study_id         = opt_strs["study_id"],
        series_id        = opt_strs["series_id"],
        slice_coord_mm   = opt_floats["slice_coord_mm"],
        manufacturer     = opt_strs["manufacturer"],
        field_strength   = opt_strs["field_strength"],
        strip_image_path = opt_paths["strip_image_path"],
    )


def parse_eval_manifest_json(path: Path) -> tuple[EvalSliceRecord, ...]:
    """Read a strict JSON array manifest and resolve relative paths to path.parent."""
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Evaluation manifest does not exist: {path}")
    try:
        text    = path.read_text(encoding="utf-8")
        payload = json.loads(text, parse_constant=_reject_json_constant)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Failed to parse evaluation manifest {path}: {exc}") from exc

    if not isinstance(payload, list):
        raise TypeError(f"Evaluation manifest {path} must contain a JSON array, found {type(payload).__name__}")

    base_dir = path.resolve().parent
    return tuple(_parse_single_manifest_entry(entry, base_dir, idx) for idx, entry in enumerate(payload))


def _serialize_json_value(value: object) -> object:
    """Convert dataclasses, frozen mappings, paths, and scalars into JSON-safe objects."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        _require_finite_float(value, "JSON payload float")
        return value
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, np.floating):
        scalar = float(value.item())
        _require_finite_float(scalar, "JSON payload numpy float")
        return scalar
    if isinstance(value, np.integer):
        return int(value.item())
    if isinstance(value, np.bool_):
        return bool(value.item())
    if isinstance(value, np.ndarray):
        return [_serialize_json_value(item) for item in value.tolist()]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {field.name: _serialize_json_value(getattr(value, field.name)) for field in dataclasses.fields(value)}
    if isinstance(value, Mapping):
        result: dict[str, object] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"JSON mapping key must be str, found {type(key).__name__}")
            result[key] = _serialize_json_value(item)
        return result
    if isinstance(value, (list, tuple)):
        return [_serialize_json_value(item) for item in value]
    raise TypeError(f"Unsupported value type for JSON serialization: {type(value).__name__}")


def write_eval_json_atomic(payload: object, out_path: Path) -> Path:
    """Write a strict finite UTF-8 JSON file atomically via temporary file replacement."""
    converted = _serialize_json_value(payload)
    encoded   = json.dumps(converted, indent=JSON_INDENT, allow_nan=False) + "\n"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode     = "w",
            encoding = "utf-8",
            dir      = out_path.parent,
            prefix   = f".{out_path.name}.",
            suffix   = ".tmp",
            delete   = False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, out_path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink()
    return out_path
