"""Run Experiment 5 methodological ablations for Paper 1 frozen MRI evaluation.

This module implements:
1. Quantitative ADC physics preservation: physical ADC clamping vs. naive
   per-slice z-score normalization with a random gamma transform.
2. Checkpoint progression ablation across frozen ViT milestones (for example,
   Checkpoint A 256px, Checkpoint B without Gram anchoring, Checkpoint B with
   Gram anchoring, and Checkpoint C with Gram anchoring plus FINO debiasing).

Experiment 5 #3 (distillation objective ablation into the 0.1s CPU student) is
deferred to Phase 5 per DEV-007.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Final

import cv2
import numpy as np
import torch
from numpy.typing import NDArray

from dinov3.mri.constants import (
    AUG_GAMMA_MAX,
    AUG_GAMMA_MIN,
    ZSCORE_MAX,
    ZSCORE_MIN,
    ZSCORE_SCALE,
)
from dinov3.mri.eval.constants import (
    DEFAULT_EVAL_DEVICE,
    DEFAULT_PATCHCORE_CORESET_MAX,
    DEFAULT_PATCHCORE_K,
    EVAL_DEFAULT_BATCH_SIZE,
    EVAL_DEFAULT_IMAGE_SIZE,
    EVAL_SEED,
    EVAL_UNIT_NORM_EPS,
    EXPECTED_NDIM_2D,
    UNIT_FRACTION_MAX,
    UNIT_FRACTION_MIN,
)
from dinov3.mri.eval.encoder_api import (
    FrozenMriEncoder,
    compute_pixel_anomaly_metrics,
    load_eval_mask_uint8,
    load_eval_slice_float32,
)
from dinov3.mri.eval.schemas import (
    AblationRow,
    AnomalyMetrics,
    EncoderFeatureBundle,
    EvalSliceRecord,
    assert_disjoint_eval_subjects,
    write_eval_json_atomic,
)

# Module-private ablation identifiers and numerical limits (Source: Doc 05 Exp 5, 2026-12-25)
_ADC_ABLATION_REF_NAME     : Final[str]   = "adc_naive_zscore_gamma"
_ADC_ABLATION_VARIANT_NAME : Final[str]   = "adc_physical_clamp"
_ADC_ABLATION_VARIANT_NOTE : Final[str]   = "Physical ADC clamp vs naive z-score [-5, 5] and random gamma"
_CHECKPOINT_REF_NOTE       : Final[str]   = "Reference checkpoint baseline"
_CHECKPOINT_VARIANT_NOTE   : Final[str]   = "Progression delta vs reference checkpoint"
_MIN_STD_FLOOR             : Final[float] = 1e-6
_PATCH_KNN_CHUNK_SIZE      : Final[int]   = 512
_NAIVE_RNG_OFFSET          : Final[int]   = 10000
_COSINE_DIST_MAX           : Final[float] = 2.0


def apply_naive_zscore_gamma_ablation(
    image_hw : NDArray[np.float32],
    rng      : np.random.Generator,
) -> NDArray[np.float32]:
    """Re-normalize a 2D slice with per-slice z-score clip [-5, 5] and random gamma."""
    arr = np.asarray(image_hw, dtype=np.float64)
    if arr.ndim != EXPECTED_NDIM_2D or arr.size == 0:
        raise ValueError(f"image_hw must be a non-empty 2D array, found shape {arr.shape}")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("image_hw contains non-finite values")

    mean = float(np.mean(arr))
    std  = float(np.std(arr))
    if not (math.isfinite(mean) and math.isfinite(std)):
        raise ValueError("image_hw statistics are non-finite")

    if std <= _MIN_STD_FLOOR:
        zscored = np.zeros_like(arr, dtype=np.float64)
    else:
        zscored = (arr - mean) / std

    clipped = np.clip(zscored, ZSCORE_MIN, ZSCORE_MAX)
    unit    = np.clip((clipped - ZSCORE_MIN) / ZSCORE_SCALE, UNIT_FRACTION_MIN, UNIT_FRACTION_MAX)
    gamma   = float(rng.uniform(low=AUG_GAMMA_MIN, high=AUG_GAMMA_MAX))
    if not math.isfinite(gamma) or gamma <= 0.0:
        raise ValueError(f"Sampled gamma is invalid: {gamma}")

    transformed = np.power(unit, gamma) * ZSCORE_SCALE + ZSCORE_MIN
    out         = np.ascontiguousarray(transformed, dtype=np.float32)
    if not bool(np.all(np.isfinite(out))):
        raise ValueError("Naive z-score gamma ablation produced non-finite values")
    return out


def _normalize_patch_rows(tokens: NDArray[np.float32]) -> NDArray[np.float32]:
    """Scale every patch vector to unit L2 norm with a finite floor."""
    norms      = np.linalg.norm(tokens, axis=1, keepdims=True)
    safe_norms = np.maximum(norms, np.float32(EVAL_UNIT_NORM_EPS))
    return np.ascontiguousarray(tokens / safe_norms, dtype=np.float32)


def _extract_bundle_patch_grid(bundle: EncoderFeatureBundle) -> tuple[NDArray[np.float32], int, int]:
    """Convert anomaly patch map (B, D, H_p, W_p) to normalized flat tokens and grid size."""
    patch_tensor = bundle.anomaly_patch_map.detach().to(device="cpu", dtype=torch.float32).numpy()
    batch_size, channels, grid_h, grid_w = (int(dim) for dim in patch_tensor.shape)
    tokens = np.transpose(patch_tensor, (0, 2, 3, 1)).reshape(batch_size * grid_h * grid_w, channels)
    return _normalize_patch_rows(tokens), grid_h, grid_w


def _select_deterministic_coreset(
    bank     : NDArray[np.float32],
    max_size : int,
    seed     : int,
) -> NDArray[np.float32]:
    """Subsample healthy patch vectors deterministically when exceeding max_size."""
    count = int(bank.shape[0])
    if count == 0:
        raise ValueError("Healthy patch bank is empty")
    if count <= max_size:
        return bank
    rng     = np.random.default_rng(seed)
    indices = rng.choice(count, size=max_size, replace=False)
    return np.ascontiguousarray(bank[indices], dtype=np.float32)


def _compute_knn_cosine_distances(
    query_tokens : NDArray[np.float32],
    bank_tokens  : NDArray[np.float32],
    k_neighbors  : int,
) -> NDArray[np.float32]:
    """Compute mean k-NN cosine distance for each query patch vector against bank_tokens."""
    if query_tokens.shape[1] != bank_tokens.shape[1]:
        raise ValueError(
            f"Patch dimension mismatch: query has {query_tokens.shape[1]}, bank has {bank_tokens.shape[1]}"
        )
    bank_count = int(bank_tokens.shape[0])
    if bank_count == 0:
        raise ValueError("bank_tokens is empty")
    eff_k = min(k_neighbors, bank_count)

    num_queries = int(query_tokens.shape[0])
    distances   = np.empty((num_queries,), dtype=np.float32)
    bank_t      = bank_tokens.T

    for start in range(0, num_queries, _PATCH_KNN_CHUNK_SIZE):
        stop = min(start + _PATCH_KNN_CHUNK_SIZE, num_queries)
        sim  = query_tokens[start:stop] @ bank_t
        if eff_k == bank_count:
            top_sim = sim
        else:
            part_idx = np.argpartition(sim, kth=bank_count - eff_k, axis=1)[:, -eff_k:]
            top_sim  = np.take_along_axis(sim, part_idx, axis=1)
        mean_sim = np.mean(top_sim, axis=1)
        dist     = np.clip(1.0 - mean_sim, 0.0, _COSINE_DIST_MAX)
        distances[start:stop] = dist.astype(np.float32)

    if not bool(np.all(np.isfinite(distances))):
        raise ValueError("k-NN cosine distances contain non-finite values")
    return distances


def _load_adc_batch_tensor(
    records: Sequence[EvalSliceRecord],
    *,
    target_size : int,
    patch_size  : int,
    apply_naive : bool,
    seed_base   : int,
    device      : torch.device,
) -> torch.Tensor:
    """Load one batch of ADC slices with optional naive z-score and gamma ablation."""
    slices: list[NDArray[np.float32]] = []
    for offset, record in enumerate(records):
        arr = load_eval_slice_float32(
            record.image_path,
            is_adc      = record.is_adc,
            norm_mode   = record.norm_mode,
            target_size = target_size,
            patch_size  = patch_size,
        )
        if apply_naive:
            rng = np.random.default_rng(seed_base + offset)
            arr = apply_naive_zscore_gamma_ablation(arr, rng)
        slices.append(arr)
    stacked = np.stack(slices, axis=0)[:, np.newaxis, :, :]
    return torch.from_numpy(stacked).to(device=device, dtype=torch.float32)


def _validate_adc_records(
    adc_healthy_records : Sequence[EvalSliceRecord],
    adc_test_records    : Sequence[EvalSliceRecord],
) -> None:
    """Validate disjoint subjects, healthy-only fit bank, ADC flags, and test masks."""
    if not adc_healthy_records:
        raise ValueError("adc_healthy_records is empty")
    if not adc_test_records:
        raise ValueError("adc_test_records is empty")

    assert_disjoint_eval_subjects(adc_healthy_records, adc_test_records, context="exp5 adc ablation")

    for record in adc_healthy_records:
        if not record.is_adc:
            raise ValueError(f"Non-ADC record in adc_healthy_records: subject_id={record.subject_id!r}")
        if record.is_pathology:
            raise ValueError(f"Pathology record refused in adc_healthy_records: subject_id={record.subject_id!r}")

    for record in adc_test_records:
        if not record.is_adc:
            raise ValueError(f"Non-ADC record in adc_test_records: subject_id={record.subject_id!r}")
        if record.seg_path is None and record.mask_path is None:
            raise ValueError(f"Missing seg_path and mask_path in adc_test_records: subject_id={record.subject_id!r}")


def _evaluate_adc_knn_anomaly(
    encoder             : FrozenMriEncoder,
    adc_healthy_records : Sequence[EvalSliceRecord],
    adc_test_records    : Sequence[EvalSliceRecord],
    *,
    apply_naive : bool,
    target_size : int,
    batch_size  : int,
    seed        : int,
    device      : torch.device,
) -> AnomalyMetrics:
    """Fit a healthy ADC patch k-NN bank and score pixel anomaly metrics on test slices."""
    bank_chunks: list[NDArray[np.float32]] = []
    for start in range(0, len(adc_healthy_records), batch_size):
        batch_recs = adc_healthy_records[start : start + batch_size]
        tensor = _load_adc_batch_tensor(
            batch_recs,
            target_size = target_size,
            patch_size  = encoder.patch_size,
            apply_naive = apply_naive,
            seed_base   = seed + start,
            device      = device,
        )
        bundle = encoder.extract_features(tensor)
        tokens, _grid_h, _grid_w = _extract_bundle_patch_grid(bundle)
        bank_chunks.append(tokens)

    full_bank = np.concatenate(bank_chunks, axis=0)
    coreset   = _select_deterministic_coreset(full_bank, DEFAULT_PATCHCORE_CORESET_MAX, seed)

    score_maps : list[NDArray[np.float32]] = []
    mask_maps  : list[NDArray[np.uint8]]   = []
    for start in range(0, len(adc_test_records), batch_size):
        batch_recs = adc_test_records[start : start + batch_size]
        tensor = _load_adc_batch_tensor(
            batch_recs,
            target_size = target_size,
            patch_size  = encoder.patch_size,
            apply_naive = apply_naive,
            seed_base   = seed + _NAIVE_RNG_OFFSET + start,
            device      = device,
        )
        bundle = encoder.extract_features(tensor)
        tokens, grid_h, grid_w = _extract_bundle_patch_grid(bundle)
        patch_dists = _compute_knn_cosine_distances(tokens, coreset, DEFAULT_PATCHCORE_K)
        dist_grids  = patch_dists.reshape(len(batch_recs), grid_h, grid_w)

        for idx, record in enumerate(batch_recs):
            target_path = record.seg_path if record.seg_path is not None else record.mask_path
            if target_path is None:
                raise ValueError(
                    f"Missing seg_path and mask_path in adc_test_records: subject_id={record.subject_id!r}"
                )
            raw_mask = load_eval_mask_uint8(target_path, target_size=target_size, allow_multiclass=True)
            mask_u8  = np.asarray(raw_mask > 0, dtype=np.uint8)
            upsampled = np.asarray(
                cv2.resize(dist_grids[idx], (target_size, target_size), interpolation=cv2.INTER_LINEAR),
                dtype=np.float32,
            )
            score_maps.append(upsampled)
            mask_maps.append(mask_u8)

    all_scores = np.concatenate([smap.ravel() for smap in score_maps], axis=0)
    all_masks  = np.concatenate([mmap.ravel() for mmap in mask_maps], axis=0)
    return compute_pixel_anomaly_metrics(all_scores, all_masks)


def run_adc_physics_ablation(
    physical_encoder    : FrozenMriEncoder,
    naive_encoder       : FrozenMriEncoder,
    adc_healthy_records : Sequence[EvalSliceRecord],
    adc_test_records    : Sequence[EvalSliceRecord],
    *,
    target_size   : int                = EVAL_DEFAULT_IMAGE_SIZE,
    batch_size    : int                = EVAL_DEFAULT_BATCH_SIZE,
    seed          : int                = EVAL_SEED,
    device        : str | torch.device = DEFAULT_EVAL_DEVICE,
    out_json_path : Path | None        = None,
) -> tuple[AblationRow, ...]:
    """Compare physical ADC clamping against naive z-score plus gamma on anomaly metrics."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, found {batch_size}")
    _validate_adc_records(adc_healthy_records, adc_test_records)
    target_device = torch.device(device)

    physical_metrics = _evaluate_adc_knn_anomaly(
        physical_encoder,
        adc_healthy_records,
        adc_test_records,
        apply_naive = False,
        target_size = target_size,
        batch_size  = batch_size,
        seed        = seed,
        device      = target_device,
    )
    naive_metrics = _evaluate_adc_knn_anomaly(
        naive_encoder,
        adc_healthy_records,
        adc_test_records,
        apply_naive = True,
        target_size = target_size,
        batch_size  = batch_size,
        seed        = seed,
        device      = target_device,
    )

    metric_pairs = (
        ("pixel_auroc", physical_metrics.pixel_auroc, naive_metrics.pixel_auroc),
        ("auprc", physical_metrics.auprc, naive_metrics.auprc),
        ("max_dice", physical_metrics.max_dice, naive_metrics.max_dice),
    )
    rows = tuple(
        AblationRow(
            variant            = _ADC_ABLATION_VARIANT_NAME,
            metric_name        = metric_name,
            metric_value       = physical_val,
            delta_vs_reference = physical_val - naive_val,
            notes              = f"ref={_ADC_ABLATION_REF_NAME}:{naive_val:.6f}; {_ADC_ABLATION_VARIANT_NOTE}",
        )
        for metric_name, physical_val, naive_val in metric_pairs
    )

    if out_json_path is not None:
        write_eval_json_atomic(rows, out_json_path)
    return rows


def _validate_metric_mapping(raw_metrics: Mapping[str, float], variant_name: str) -> dict[str, float]:
    """Convert an evaluation metric mapping to validated finite float values."""
    if not raw_metrics:
        raise ValueError(f"eval_fn returned an empty metric mapping for checkpoint {variant_name!r}")
    validated: dict[str, float] = {}
    for key, raw_val in raw_metrics.items():
        if not key.strip():
            raise ValueError(f"Empty metric key returned for checkpoint {variant_name!r}")
        if isinstance(raw_val, bool):
            raise TypeError(f"Boolean metric value refused for {variant_name!r}[{key!r}]")
        val = float(raw_val)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite metric value for {variant_name!r}[{key!r}]: {val}")
        validated[key] = val
    return validated


def run_checkpoint_progression_ablation(
    named_encoders : Sequence[tuple[str, FrozenMriEncoder]],
    eval_fn        : Callable[[FrozenMriEncoder], Mapping[str, float]],
    *,
    reference_name : str | None  = None,
    out_json_path  : Path | None = None,
) -> tuple[AblationRow, ...]:
    """Evaluate named checkpoints identically and compute exact deltas vs reference_name."""
    if not named_encoders:
        raise ValueError("named_encoders is empty")

    seen_names: set[str] = set()
    for name, _encoder in named_encoders:
        if not name.strip():
            raise ValueError("Checkpoint name is empty")
        if name in seen_names:
            raise ValueError(f"Duplicate checkpoint name: {name!r}")
        seen_names.add(name)

    resolved_ref = named_encoders[0][0] if reference_name is None else reference_name
    if resolved_ref not in seen_names:
        raise ValueError(f"reference_name {resolved_ref!r} is absent from named_encoders: {sorted(seen_names)}")

    results_by_name: dict[str, dict[str, float]] = {}
    for name, encoder in named_encoders:
        results_by_name[name] = _validate_metric_mapping(eval_fn(encoder), name)

    ref_metrics = results_by_name[resolved_ref]
    ref_keys    = frozenset(ref_metrics.keys())
    for name, metrics in results_by_name.items():
        cur_keys = frozenset(metrics.keys())
        if cur_keys != ref_keys:
            raise ValueError(
                f"Metric keys for checkpoint {name!r} ({sorted(cur_keys)}) differ from "
                f"reference {resolved_ref!r} ({sorted(ref_keys)})"
            )

    sorted_keys = sorted(ref_keys)
    rows: list[AblationRow] = []
    for name, _encoder in named_encoders:
        metrics = results_by_name[name]
        note    = _CHECKPOINT_REF_NOTE if name == resolved_ref else f"{_CHECKPOINT_VARIANT_NOTE} ({resolved_ref})"
        for metric_name in sorted_keys:
            metric_val = metrics[metric_name]
            ref_val    = ref_metrics[metric_name]
            rows.append(
                AblationRow(
                    variant            = name,
                    metric_name        = metric_name,
                    metric_value       = metric_val,
                    delta_vs_reference = metric_val - ref_val,
                    notes              = note,
                )
            )

    result = tuple(rows)
    if out_json_path is not None:
        write_eval_json_atomic(result, out_json_path)
    return result
