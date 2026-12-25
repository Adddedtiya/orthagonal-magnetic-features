"""Experiment 3 clinical robustness, skull-strip transfer, and invariance stress tests."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Final

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from dinov3.mri.constants import (
    ADC_BG_VALUE,
    ADC_MAX_VALUE,
    ADC_MIN_VALUE,
    AUG_ADC_NOISE_STD_MAX,
    AUG_QUAL_NOISE_STD_MAX,
    PLANES,
    ZSCORE_MAX,
    ZSCORE_MIN,
)
from dinov3.mri.eval.constants import (
    BINARY_CLASS_COUNT,
    CORRUPTION_NAMES,
    DEFAULT_EVAL_DEVICE,
    ESOTERIC_SEQUENCES,
    EVAL_DEFAULT_BATCH_SIZE,
    EVAL_DEFAULT_IMAGE_SIZE,
    EVAL_PATCH_OVERLAP_MIN,
    EVAL_PROBE_MAX_ITER,
    EVAL_SEED,
    EVAL_UNIT_NORM_EPS,
    EXPECTED_NDIM_2D,
    MIN_CLASS_COUNT,
    ROBUSTNESS_RESOLUTIONS,
    ROBUSTNESS_SEVERITIES,
    STRUCTURAL_SEQUENCES,
    UNIT_FRACTION_MAX,
    UNIT_FRACTION_MIN,
)
from dinov3.mri.eval.encoder_api import (
    FrozenMriEncoder,
    _validate_target_size,
    compute_classification_metrics,
    extract_dataset_features,
    load_eval_mask_uint8,
    load_eval_slice_float32,
)
from dinov3.mri.eval.schemas import (
    ClassificationMetrics,
    EvalSliceRecord,
    RobustnessCurvePoint,
    SkullTransferReport,
    assert_disjoint_eval_subjects,
)

# Severity-scaled perturbation parameters for clinical stress testing (Source: Doc 05 Exp 3, 2026-12-25)
_EVAL_GIBBS_MIN_KEEP_FRAC  : Final[float] = 0.25
_EVAL_RICIAN_STRESS_FACTOR : Final[float] = 4.0
_EVAL_BIAS_COEFF_STD_MAX   : Final[float] = 0.25
_EVAL_BIAS_DEV_MAX         : Final[float] = 0.40
_EVAL_LOWRES_MIN_FRAC      : Final[float] = 0.125
_EVAL_LOWRES_MIN_SIDE      : Final[int]   = 8
_HALF_FACTOR               : Final[float] = 0.5
_BIAS_POLY_DEGREE_TERMS    : Final[int]   = 5
_RESOLUTION_PERTURB_NAME   : Final[str]   = "resolution_downsample"
_PROBE_METRIC_NAME         : Final[str]   = "macro_f1"
_ESOTERIC_GROUP_KEY        : Final[str]   = "esoteric"
_STRUCTURAL_GROUP_KEY      : Final[str]   = "structural"


def _resolve_physical_bounds(is_adc: bool) -> tuple[float, float, float]:
    """Return background level, minimum clip, and maximum clip for ADC or qualitative MRI."""
    if is_adc:
        return ADC_BG_VALUE, ADC_MIN_VALUE, ADC_MAX_VALUE
    return ZSCORE_MIN, ZSCORE_MIN, ZSCORE_MAX


def _validate_eval_image_hw(image_hw: NDArray[np.float32]) -> NDArray[np.float32]:
    """Validate a non-empty finite 2D floating-point slice array."""
    if image_hw.ndim != EXPECTED_NDIM_2D or image_hw.size == 0:
        raise ValueError(f"Expected non-empty 2D slice array, found shape {image_hw.shape}")
    if not np.issubdtype(image_hw.dtype, np.floating):
        raise ValueError(f"Expected floating image dtype, found {image_hw.dtype}")
    arr = np.asarray(image_hw, dtype=np.float32)
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("Input slice contains non-finite values")
    return arr


def _apply_scaled_gibbs(
    hw       : NDArray[np.float32],
    severity : float,
    val_min  : float,
    val_max  : float,
) -> NDArray[np.float32]:
    """Truncate 2D k-space with an elliptical mask scaled monotonically by severity."""
    height, width = hw.shape
    keep_frac = 1.0 - severity * (1.0 - _EVAL_GIBBS_MIN_KEEP_FRAC)
    radius_h  = max(1.0, float(height) * keep_frac * _HALF_FACTOR)
    radius_w  = max(1.0, float(width) * keep_frac * _HALF_FACTOR)
    center_h  = float(height // 2)
    center_w  = float(width // 2)

    y_coords = np.arange(height, dtype=np.float64) - center_h
    x_coords = np.arange(width, dtype=np.float64) - center_w
    grid_y, grid_x = np.meshgrid(y_coords, x_coords, indexing="ij")
    keep_mask = ((grid_y / radius_h) ** 2 + (grid_x / radius_w) ** 2) <= 1.0

    kspace  = np.fft.fftshift(np.fft.fft2(hw.astype(np.float64)))
    rebuilt = np.fft.ifft2(np.fft.ifftshift(kspace * keep_mask)).real
    return np.clip(rebuilt, val_min, val_max).astype(np.float32)


def _apply_scaled_rician(
    hw       : NDArray[np.float32],
    severity : float,
    is_adc   : bool,
    rng      : np.random.Generator,
    bg_value : float,
    val_min  : float,
    val_max  : float,
) -> NDArray[np.float32]:
    """Add deterministic-level Rician noise relative to slice background intensity."""
    base_max = AUG_ADC_NOISE_STD_MAX if is_adc else AUG_QUAL_NOISE_STD_MAX
    sigma    = base_max * _EVAL_RICIAN_STRESS_FACTOR * severity
    shifted  = np.maximum(hw.astype(np.float64) - bg_value, 0.0)
    noise_re = rng.normal(0.0, sigma, size=hw.shape)
    noise_im = rng.normal(0.0, sigma, size=hw.shape)
    noisy    = np.sqrt((shifted + noise_re) ** 2 + noise_im**2) + bg_value
    return np.clip(noisy, val_min, val_max).astype(np.float32)


def _apply_scaled_bias_field(
    hw       : NDArray[np.float32],
    severity : float,
    rng      : np.random.Generator,
    val_min  : float,
    val_max  : float,
) -> NDArray[np.float32]:
    """Multiply intensities above val_min by a smooth quadratic field scaled by severity."""
    height, width = hw.shape
    ys = np.linspace(-1.0, 1.0, height, dtype=np.float64)
    xs = np.linspace(-1.0, 1.0, width, dtype=np.float64)
    grid_y, grid_x = np.meshgrid(ys, xs, indexing="ij")

    coeffs = rng.normal(0.0, _EVAL_BIAS_COEFF_STD_MAX * severity, size=_BIAS_POLY_DEGREE_TERMS)
    field = (
        1.0
        + coeffs[0] * grid_x
        + coeffs[1] * grid_y
        + coeffs[2] * (grid_x * grid_x)
        + coeffs[3] * (grid_x * grid_y)
        + coeffs[4] * (grid_y * grid_y)
    )
    max_dev = _EVAL_BIAS_DEV_MAX * severity
    field   = np.clip(field, 1.0 - max_dev, 1.0 + max_dev)

    shifted  = np.maximum(hw.astype(np.float64) - val_min, 0.0)
    modified = shifted * field + val_min
    return np.asarray(np.clip(modified, val_min, val_max), dtype=np.float32)


def _apply_scaled_lowres_blur(
    hw       : NDArray[np.float32],
    severity : float,
    val_min  : float,
    val_max  : float,
) -> NDArray[np.float32]:
    """Downsample and restore a 2D slice with bilinear interpolation scaled by severity."""
    height, width = hw.shape
    short_side   = min(height, width)
    scale        = 1.0 - severity * (1.0 - _EVAL_LOWRES_MIN_FRAC)
    min_side     = min(short_side, _EVAL_LOWRES_MIN_SIDE)
    target_short = max(min_side, round(float(short_side) * scale))
    ratio        = float(target_short) / float(short_side)
    down_h       = max(1, round(float(height) * ratio))
    down_w       = max(1, round(float(width) * ratio))

    tensor_in = torch.from_numpy(hw).unsqueeze(0).unsqueeze(0)
    down = F.interpolate(
        tensor_in,
        size          = (down_h, down_w),
        mode          = "bilinear",
        align_corners = False,
        antialias     = True,
    )
    restored = F.interpolate(down, size=(height, width), mode="bilinear", align_corners=False)
    blurred  = restored.squeeze(0).squeeze(0).numpy()
    return np.asarray(np.clip(blurred, val_min, val_max), dtype=np.float32)


def apply_eval_perturbation(
    image_hw: NDArray[np.float32],
    *,
    perturbation : str,
    severity     : float,
    is_adc       : bool,
    seed         : int,
) -> NDArray[np.float32]:
    """Apply one deterministic physics perturbation to a 2D MRI slice."""
    hw = _validate_eval_image_hw(image_hw)
    if perturbation not in CORRUPTION_NAMES:
        raise ValueError(f"Unsupported perturbation {perturbation!r}; expected one of {CORRUPTION_NAMES}")
    if not math.isfinite(severity) or not (UNIT_FRACTION_MIN <= severity <= UNIT_FRACTION_MAX):
        raise ValueError(f"severity must lie in [{UNIT_FRACTION_MIN}, {UNIT_FRACTION_MAX}], found {severity}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(f"seed must be int, found {type(seed).__name__}")

    if severity == UNIT_FRACTION_MIN:
        return np.array(hw, dtype=np.float32, copy=True)

    rng = np.random.default_rng(seed)
    bg_value, val_min, val_max = _resolve_physical_bounds(is_adc)

    if perturbation == "gibbs_ringing":
        out = _apply_scaled_gibbs(hw, severity, val_min, val_max)
    elif perturbation == "rician_noise":
        out = _apply_scaled_rician(hw, severity, is_adc, rng, bg_value, val_min, val_max)
    elif perturbation == "bias_field":
        out = _apply_scaled_bias_field(hw, severity, rng, val_min, val_max)
    else:
        out = _apply_scaled_lowres_blur(hw, severity, val_min, val_max)

    if not bool(np.all(np.isfinite(out))):
        raise ValueError(f"Perturbation {perturbation!r} produced non-finite values")
    return np.ascontiguousarray(out, dtype=np.float32)


def _extract_labels(records: Sequence[EvalSliceRecord], context: str) -> NDArray[np.int64]:
    """Collect integer classification labels from evaluation records."""
    if not records:
        raise ValueError(f"{context}: records is empty")
    labels: list[int] = []
    for idx, record in enumerate(records):
        if record.label is None:
            raise ValueError(f"{context}: record[{idx}] for subject {record.subject_id!r} lacks label")
        labels.append(record.label)
    return np.asarray(labels, dtype=np.int64)


def _fit_linear_probe(
    train_features : NDArray[np.float32],
    train_labels   : NDArray[np.int64],
    *,
    seed: int,
) -> Pipeline:
    """Fit a standardized multinomial logistic regression probe on frozen features."""
    if int(np.unique(train_labels).size) < MIN_CLASS_COUNT:
        raise ValueError("Linear probe training labels must contain at least 2 distinct classes")
    probe = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=EVAL_PROBE_MAX_ITER, random_state=seed)),
        ]
    )
    probe.fit(train_features, train_labels)
    return probe


def _score_linear_probe(
    probe    : Pipeline,
    features : NDArray[np.float32],
    labels   : NDArray[np.int64],
) -> ClassificationMetrics:
    """Score a fitted linear probe with class-aligned probabilities for subset metrics."""
    y_pred      = np.asarray(probe.predict(features), dtype=np.int64)
    unique_true = np.unique(labels)
    y_prob: NDArray[np.float64] | None = None

    if int(unique_true.size) >= MIN_CLASS_COUNT:
        raw_probs    = np.asarray(probe.predict_proba(features), dtype=np.float64)
        clf_classes  = np.asarray(probe.named_steps["clf"].classes_, dtype=np.int64)
        class_to_col = {int(cls_id): col_idx for col_idx, cls_id in enumerate(clf_classes.tolist())}
        if all(int(cls_id) in class_to_col for cls_id in unique_true.tolist()):
            col_indices = [class_to_col[int(cls_id)] for cls_id in unique_true.tolist()]
            sub_probs   = raw_probs[:, col_indices]
            row_sums    = sub_probs.sum(axis=1, keepdims=True)
            safe_sums   = np.where(row_sums > 0.0, row_sums, 1.0)
            aligned     = sub_probs / safe_sums
            y_prob      = aligned[:, 1] if int(unique_true.size) == BINARY_CLASS_COUNT else aligned

    return compute_classification_metrics(labels, y_pred, y_prob=y_prob)


def _compute_mean_vector_cosine(
    ref_features  : NDArray[np.float32],
    test_features : NDArray[np.float32],
) -> float:
    """Compute mean row-wise cosine similarity across matched feature matrices."""
    if ref_features.shape != test_features.shape:
        raise ValueError(f"Feature matrix shape mismatch: {ref_features.shape} vs {test_features.shape}")
    ref_f64   = np.asarray(ref_features, dtype=np.float64)
    test_f64  = np.asarray(test_features, dtype=np.float64)
    ref_norm  = np.maximum(np.linalg.norm(ref_f64, axis=1), EVAL_UNIT_NORM_EPS)
    test_norm = np.maximum(np.linalg.norm(test_f64, axis=1), EVAL_UNIT_NORM_EPS)
    cosines   = np.sum(ref_f64 * test_f64, axis=1) / (ref_norm * test_norm)
    mean_cos  = float(np.mean(cosines))
    if not math.isfinite(mean_cos):
        raise ValueError(f"Non-finite mean feature cosine: {mean_cos}")
    return mean_cos


def _compute_recall_at_1(
    query_features   : NDArray[np.float32],
    gallery_features : NDArray[np.float32],
) -> float:
    """Compute same-slice Recall@1 querying paired embeddings against the gallery."""
    q_f64  = np.asarray(query_features, dtype=np.float64)
    g_f64  = np.asarray(gallery_features, dtype=np.float64)
    q_norm = q_f64 / np.maximum(np.linalg.norm(q_f64, axis=1, keepdims=True), EVAL_UNIT_NORM_EPS)
    g_norm = g_f64 / np.maximum(np.linalg.norm(g_f64, axis=1, keepdims=True), EVAL_UNIT_NORM_EPS)
    sim    = q_norm @ g_norm.T
    top1   = np.argmax(sim, axis=1)
    target = np.arange(q_f64.shape[0], dtype=np.int64)
    return float(np.mean(top1 == target))


def _load_slice_arrays(
    records     : Sequence[EvalSliceRecord],
    target_size : int,
    patch_size  : int,
) -> tuple[NDArray[np.float32], ...]:
    """Load all evaluation slices as float32 2D arrays at target_size."""
    return tuple(
        load_eval_slice_float32(
            record.image_path,
            is_adc      = record.is_adc,
            norm_mode   = record.norm_mode,
            target_size = target_size,
            patch_size  = patch_size,
        )
        for record in records
    )


def _encode_slice_arrays(
    encoder    : FrozenMriEncoder,
    arrays     : Sequence[NDArray[np.float32]],
    batch_size : int,
    device     : str | torch.device,
) -> NDArray[np.float32]:
    """Encode 2D float32 slice arrays into a contiguous (N, 2*D) global feature matrix."""
    target_device = torch.device(device)
    chunks: list[NDArray[np.float32]] = []
    for start in range(0, len(arrays), batch_size):
        batch_slice = arrays[start : start + batch_size]
        stacked     = np.stack(batch_slice, axis=0)[:, np.newaxis, :, :]
        tensor      = torch.from_numpy(stacked).to(device=target_device, dtype=torch.float32)
        bundle      = encoder.extract_features(tensor)
        chunks.append(bundle.global_gap_gmp.detach().to(device="cpu", dtype=torch.float32).numpy())
    return np.ascontiguousarray(np.concatenate(chunks, axis=0), dtype=np.float32)


def _resize_with_roundtrip(
    image_hw  : NDArray[np.float32],
    res       : int,
    eval_size : int,
    *,
    is_adc: bool,
) -> NDArray[np.float32]:
    """Downsample a slice to res and interpolate back to eval_size within physical bounds."""
    if res == eval_size:
        return np.array(image_hw, dtype=np.float32, copy=True)

    _, val_min, val_max = _resolve_physical_bounds(is_adc)
    down_interp = cv2.INTER_AREA if res < eval_size else cv2.INTER_LINEAR
    up_interp   = cv2.INTER_LINEAR if res < eval_size else cv2.INTER_AREA
    down        = cv2.resize(image_hw, (res, res), interpolation=down_interp)
    restored    = cv2.resize(down, (eval_size, eval_size), interpolation=up_interp)
    clipped     = np.clip(restored, val_min, val_max).astype(np.float32)
    return np.ascontiguousarray(clipped, dtype=np.float32)


def evaluate_skull_strip_transfer(
    encoder       : FrozenMriEncoder,
    train_records : Sequence[EvalSliceRecord],
    eval_records  : Sequence[EvalSliceRecord],
    *,
    target_size : int                = EVAL_DEFAULT_IMAGE_SIZE,
    batch_size  : int                = EVAL_DEFAULT_BATCH_SIZE,
    seed        : int                = EVAL_SEED,
    device      : str | torch.device = DEFAULT_EVAL_DEVICE,
) -> SkullTransferReport:
    """Measure brain-interior cosine, Recall@1, and bidirectional raw/strip probe transfer."""
    assert_disjoint_eval_subjects(train_records, eval_records, context="skull_strip_transfer")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, found {batch_size}")
    _validate_target_size(target_size, encoder.patch_size)

    train_y = _extract_labels(train_records, "skull_strip_transfer train")
    eval_y  = _extract_labels(eval_records, "skull_strip_transfer eval")

    for record in train_records:
        if record.strip_image_path is None:
            raise ValueError(f"Training record for subject {record.subject_id!r} lacks strip_image_path")
    for record in eval_records:
        if record.strip_image_path is None:
            raise ValueError(f"Evaluation record for subject {record.subject_id!r} lacks strip_image_path")
        if record.mask_path is None:
            raise ValueError(f"Evaluation record for subject {record.subject_id!r} lacks mask_path")

    train_raw, _ = extract_dataset_features(
        encoder,
        train_records,
        target_size     = target_size,
        batch_size      = batch_size,
        use_strip_image = False,
        device          = device,
    )
    train_strip, _ = extract_dataset_features(
        encoder,
        train_records,
        target_size     = target_size,
        batch_size      = batch_size,
        use_strip_image = True,
        device          = device,
    )

    target_device = torch.device(device)
    raw_eval_chunks   : list[NDArray[np.float32]] = []
    strip_eval_chunks : list[NDArray[np.float32]] = []
    interior_cos_sum = 0.0
    interior_count   = 0

    for start in range(0, len(eval_records), batch_size):
        batch = eval_records[start : start + batch_size]
        raw_arrays   : list[NDArray[np.float32]] = []
        strip_arrays : list[NDArray[np.float32]] = []
        mask_arrays  : list[NDArray[np.uint8]]   = []
        for record in batch:
            assert record.strip_image_path is not None and record.mask_path is not None
            raw_arrays.append(
                load_eval_slice_float32(
                    record.image_path,
                    is_adc      = record.is_adc,
                    norm_mode   = record.norm_mode,
                    target_size = target_size,
                    patch_size  = encoder.patch_size,
                )
            )
            strip_arrays.append(
                load_eval_slice_float32(
                    record.strip_image_path,
                    is_adc      = record.is_adc,
                    norm_mode   = record.norm_mode,
                    target_size = target_size,
                    patch_size  = encoder.patch_size,
                )
            )
            mask_arrays.append(load_eval_mask_uint8(record.mask_path, target_size=target_size, allow_multiclass=False))

        raw_tensor = torch.from_numpy(np.stack(raw_arrays, axis=0)[:, np.newaxis, :, :]).to(
            device=target_device, dtype=torch.float32
        )
        strip_tensor = torch.from_numpy(np.stack(strip_arrays, axis=0)[:, np.newaxis, :, :]).to(
            device=target_device, dtype=torch.float32
        )
        raw_bundle   = encoder.extract_features(raw_tensor)
        strip_bundle = encoder.extract_features(strip_tensor)

        raw_eval_chunks.append(raw_bundle.global_gap_gmp.detach().to(device="cpu", dtype=torch.float32).numpy())
        strip_eval_chunks.append(strip_bundle.global_gap_gmp.detach().to(device="cpu", dtype=torch.float32).numpy())

        raw_patch   = raw_bundle.anomaly_patch_map.detach().to(device="cpu", dtype=torch.float64)
        strip_patch = strip_bundle.anomaly_patch_map.detach().to(device="cpu", dtype=torch.float64)
        grid_h      = int(raw_patch.shape[2])
        grid_w      = int(raw_patch.shape[3])

        raw_norm   = torch.linalg.vector_norm(raw_patch, dim=1).clamp(min=EVAL_UNIT_NORM_EPS)
        strip_norm = torch.linalg.vector_norm(strip_patch, dim=1).clamp(min=EVAL_UNIT_NORM_EPS)
        cos_map    = (raw_patch * strip_patch).sum(dim=1) / (raw_norm * strip_norm)

        mask_tensor = torch.from_numpy(np.stack(mask_arrays, axis=0)[:, np.newaxis, :, :].astype(np.float32))
        overlap_map = F.adaptive_avg_pool2d(mask_tensor, output_size=(grid_h, grid_w)).squeeze(1)
        keep_cells  = overlap_map >= EVAL_PATCH_OVERLAP_MIN

        selected = cos_map[keep_cells]
        if selected.numel() > 0:
            interior_cos_sum += float(selected.sum().item())
            interior_count += int(selected.numel())

    if interior_count == 0:
        raise ValueError(f"No patch grid cells met foreground mask overlap >= {EVAL_PATCH_OVERLAP_MIN}")

    brain_patch_cosine = interior_cos_sum / float(interior_count)
    eval_raw           = np.ascontiguousarray(np.concatenate(raw_eval_chunks, axis=0), dtype=np.float32)
    eval_strip         = np.ascontiguousarray(np.concatenate(strip_eval_chunks, axis=0), dtype=np.float32)
    recall_at_1        = _compute_recall_at_1(eval_strip, eval_raw)

    raw_probe      = _fit_linear_probe(train_raw, train_y, seed=seed)
    strip_probe    = _fit_linear_probe(train_strip, train_y, seed=seed)
    raw_to_raw     = _score_linear_probe(raw_probe, eval_raw, eval_y)
    raw_to_strip   = _score_linear_probe(raw_probe, eval_strip, eval_y)
    strip_to_strip = _score_linear_probe(strip_probe, eval_strip, eval_y)
    strip_to_raw   = _score_linear_probe(strip_probe, eval_raw, eval_y)

    delta_auroc_raw_to_strip = (
        raw_to_strip.auroc - raw_to_raw.auroc
        if raw_to_strip.auroc is not None and raw_to_raw.auroc is not None
        else None
    )
    delta_auroc_strip_to_raw = (
        strip_to_raw.auroc - strip_to_strip.auroc
        if strip_to_raw.auroc is not None and strip_to_strip.auroc is not None
        else None
    )

    return SkullTransferReport(
        brain_patch_cosine          = brain_patch_cosine,
        recall_at_1_strip_to_raw    = recall_at_1,
        raw_to_raw                  = raw_to_raw,
        raw_to_strip                = raw_to_strip,
        strip_to_strip              = strip_to_strip,
        strip_to_raw                = strip_to_raw,
        delta_macro_f1_raw_to_strip = raw_to_strip.macro_f1 - raw_to_raw.macro_f1,
        delta_macro_f1_strip_to_raw = strip_to_raw.macro_f1 - strip_to_strip.macro_f1,
        delta_auroc_raw_to_strip    = delta_auroc_raw_to_strip,
        delta_auroc_strip_to_raw    = delta_auroc_strip_to_raw,
    )


def evaluate_corruption_degradation_curves(
    encoder       : FrozenMriEncoder,
    train_records : Sequence[EvalSliceRecord],
    eval_records  : Sequence[EvalSliceRecord],
    *,
    perturbations : Sequence[str]      = CORRUPTION_NAMES,
    severities    : Sequence[float]    = ROBUSTNESS_SEVERITIES,
    target_size   : int                = EVAL_DEFAULT_IMAGE_SIZE,
    batch_size    : int                = EVAL_DEFAULT_BATCH_SIZE,
    seed          : int                = EVAL_SEED,
    device        : str | torch.device = DEFAULT_EVAL_DEVICE,
) -> tuple[RobustnessCurvePoint, ...]:
    """Sweep clinical corruptions and measure feature cosine and macro-F1 degradation."""
    assert_disjoint_eval_subjects(train_records, eval_records, context="corruption_degradation_curves")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, found {batch_size}")
    if not perturbations:
        raise ValueError("perturbations is empty")
    if not severities:
        raise ValueError("severities is empty")
    for name in perturbations:
        if name not in CORRUPTION_NAMES:
            raise ValueError(f"Unsupported perturbation {name!r}; expected one of {CORRUPTION_NAMES}")
    for sev in severities:
        if not math.isfinite(sev) or not (UNIT_FRACTION_MIN <= sev <= UNIT_FRACTION_MAX):
            raise ValueError(f"severity must lie in [{UNIT_FRACTION_MIN}, {UNIT_FRACTION_MAX}], found {sev}")
    _validate_target_size(target_size, encoder.patch_size)

    train_y = _extract_labels(train_records, "corruption_degradation_curves train")
    eval_y  = _extract_labels(eval_records, "corruption_degradation_curves eval")

    train_global, _ = extract_dataset_features(
        encoder,
        train_records,
        target_size = target_size,
        batch_size  = batch_size,
        device      = device,
    )
    probe        = _fit_linear_probe(train_global, train_y, seed=seed)
    clean_slices = _load_slice_arrays(eval_records, target_size, encoder.patch_size)
    clean_global = _encode_slice_arrays(encoder, clean_slices, batch_size, device)
    clean_score  = _score_linear_probe(probe, clean_global, eval_y)

    points: list[RobustnessCurvePoint] = []
    for perturbation in perturbations:
        for severity in severities:
            sev_val = float(severity)
            perturbed = [
                apply_eval_perturbation(
                    clean_slices[idx],
                    perturbation = perturbation,
                    severity     = sev_val,
                    is_adc       = eval_records[idx].is_adc,
                    seed         = seed + idx,
                )
                for idx in range(len(eval_records))
            ]
            pert_global = _encode_slice_arrays(encoder, perturbed, batch_size, device)
            mean_cosine = _compute_mean_vector_cosine(clean_global, pert_global)
            pert_score  = _score_linear_probe(probe, pert_global, eval_y)
            points.append(
                RobustnessCurvePoint(
                    perturbation   = perturbation,
                    severity       = sev_val,
                    feature_cosine = mean_cosine,
                    metric_name    = _PROBE_METRIC_NAME,
                    metric_value   = pert_score.macro_f1,
                    metric_delta   = pert_score.macro_f1 - clean_score.macro_f1,
                )
            )
    return tuple(points)


def evaluate_resolution_degradation_curve(
    encoder       : FrozenMriEncoder,
    train_records : Sequence[EvalSliceRecord],
    eval_records  : Sequence[EvalSliceRecord],
    *,
    resolutions : Sequence[int]      = ROBUSTNESS_RESOLUTIONS,
    eval_size   : int                = EVAL_DEFAULT_IMAGE_SIZE,
    batch_size  : int                = EVAL_DEFAULT_BATCH_SIZE,
    seed        : int                = EVAL_SEED,
    device      : str | torch.device = DEFAULT_EVAL_DEVICE,
) -> tuple[RobustnessCurvePoint, ...]:
    """Evaluate feature cosine and macro-F1 degradation across downsampled scan resolutions."""
    assert_disjoint_eval_subjects(train_records, eval_records, context="resolution_degradation_curve")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, found {batch_size}")
    if not resolutions:
        raise ValueError("resolutions is empty")
    for res in resolutions:
        if isinstance(res, bool) or res < 1:
            raise ValueError(f"resolution must be a positive integer, found {res!r}")
    _validate_target_size(eval_size, encoder.patch_size)

    train_y = _extract_labels(train_records, "resolution_degradation_curve train")
    eval_y  = _extract_labels(eval_records, "resolution_degradation_curve eval")

    train_global, _ = extract_dataset_features(
        encoder,
        train_records,
        target_size = eval_size,
        batch_size  = batch_size,
        device      = device,
    )
    probe        = _fit_linear_probe(train_global, train_y, seed=seed)
    clean_slices = _load_slice_arrays(eval_records, eval_size, encoder.patch_size)
    clean_global = _encode_slice_arrays(encoder, clean_slices, batch_size, device)
    clean_score  = _score_linear_probe(probe, clean_global, eval_y)

    points: list[RobustnessCurvePoint] = []
    for res in resolutions:
        resized_slices = [
            _resize_with_roundtrip(clean_slices[idx], res, eval_size, is_adc=eval_records[idx].is_adc)
            for idx in range(len(eval_records))
        ]
        res_global  = _encode_slice_arrays(encoder, resized_slices, batch_size, device)
        mean_cosine = _compute_mean_vector_cosine(clean_global, res_global)
        res_score   = _score_linear_probe(probe, res_global, eval_y)
        points.append(
            RobustnessCurvePoint(
                perturbation   = _RESOLUTION_PERTURB_NAME,
                severity       = float(res),
                feature_cosine = mean_cosine,
                metric_name    = _PROBE_METRIC_NAME,
                metric_value   = res_score.macro_f1,
                metric_delta   = res_score.macro_f1 - clean_score.macro_f1,
            )
        )
    return tuple(points)


def evaluate_any_axis_consistency(
    encoder       : FrozenMriEncoder,
    train_records : Sequence[EvalSliceRecord],
    eval_records  : Sequence[EvalSliceRecord],
    *,
    target_size : int                = EVAL_DEFAULT_IMAGE_SIZE,
    batch_size  : int                = EVAL_DEFAULT_BATCH_SIZE,
    seed        : int                = EVAL_SEED,
    device      : str | torch.device = DEFAULT_EVAL_DEVICE,
) -> dict[str, ClassificationMetrics | None]:
    """Stratify linear-probe classification accuracy across axial, coronal, and sagittal planes."""
    assert_disjoint_eval_subjects(train_records, eval_records, context="any_axis_consistency")
    train_y = _extract_labels(train_records, "any_axis_consistency train")
    eval_y  = _extract_labels(eval_records, "any_axis_consistency eval")

    train_global, _ = extract_dataset_features(
        encoder,
        train_records,
        target_size = target_size,
        batch_size  = batch_size,
        device      = device,
    )
    eval_global, _ = extract_dataset_features(
        encoder,
        eval_records,
        target_size = target_size,
        batch_size  = batch_size,
        device      = device,
    )
    probe = _fit_linear_probe(train_global, train_y, seed=seed)

    results: dict[str, ClassificationMetrics | None] = {}
    for plane in PLANES:
        indices = [idx for idx, record in enumerate(eval_records) if record.plane == plane]
        if not indices:
            results[plane] = None
        else:
            idx_arr = np.asarray(indices, dtype=np.int64)
            results[plane] = _score_linear_probe(probe, eval_global[idx_arr], eval_y[idx_arr])
    return results


def evaluate_esoteric_contrast_breakdown(
    encoder       : FrozenMriEncoder,
    train_records : Sequence[EvalSliceRecord],
    eval_records  : Sequence[EvalSliceRecord],
    *,
    target_size : int                = EVAL_DEFAULT_IMAGE_SIZE,
    batch_size  : int                = EVAL_DEFAULT_BATCH_SIZE,
    seed        : int                = EVAL_SEED,
    device      : str | torch.device = DEFAULT_EVAL_DEVICE,
) -> dict[str, ClassificationMetrics | None]:
    """Report linear-probe metrics for esoteric contrasts, structural contrasts, and each sequence."""
    assert_disjoint_eval_subjects(train_records, eval_records, context="esoteric_contrast_breakdown")
    train_y = _extract_labels(train_records, "esoteric_contrast_breakdown train")
    eval_y  = _extract_labels(eval_records, "esoteric_contrast_breakdown eval")

    train_global, _ = extract_dataset_features(
        encoder,
        train_records,
        target_size = target_size,
        batch_size  = batch_size,
        device      = device,
    )
    eval_global, _ = extract_dataset_features(
        encoder,
        eval_records,
        target_size = target_size,
        batch_size  = batch_size,
        device      = device,
    )
    probe = _fit_linear_probe(train_global, train_y, seed=seed)

    def _score_indices(indices: list[int]) -> ClassificationMetrics | None:
        if not indices:
            return None
        idx_arr = np.asarray(indices, dtype=np.int64)
        return _score_linear_probe(probe, eval_global[idx_arr], eval_y[idx_arr])

    esoteric_indices   = [idx for idx, rec in enumerate(eval_records) if rec.seq in ESOTERIC_SEQUENCES]
    structural_indices = [idx for idx, rec in enumerate(eval_records) if rec.seq in STRUCTURAL_SEQUENCES]

    results: dict[str, ClassificationMetrics | None] = {
        _ESOTERIC_GROUP_KEY   : _score_indices(esoteric_indices),
        _STRUCTURAL_GROUP_KEY : _score_indices(structural_indices),
    }
    present_sequences = sorted({rec.seq for rec in eval_records})
    for seq_name in present_sequences:
        seq_indices = [idx for idx, rec in enumerate(eval_records) if rec.seq == seq_name]
        results[seq_name] = _score_indices(seq_indices)
    return results
