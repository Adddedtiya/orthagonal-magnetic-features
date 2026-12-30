"""CLI utility for per-sequence checkpoint inspection and final-step live evaluation."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Final, cast

import cv2
import numpy as np
import torch
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support
from sklearn.preprocessing import StandardScaler

from dinov3.models.vision_transformer import DinoVisionTransformer
from dinov3.mri.backbone_utils import extract_multilayer_features
from dinov3.mri.constants import (
    ADC_BG_VALUE,
    EVAL_PATCH_COSINE_MIN_OVERLAP,
    EVAL_PROBE_SEED,
    PHASE1_GLOBAL_SIZE,
    VAL_PACK_MANIFEST_FILENAME,
    VAL_PACK_PILLAR1_5_DIRNAME,
    VAL_PACK_PILLAR3_DIRNAME,
    VAL_PACK_PILLAR4_DIRNAME,
    VAL_PACK_SCHEMA_VERSION,
    ZSCORE_MIN,
)
from dinov3.mri.eval.constants import CORRUPTION_NAMES
from dinov3.mri.eval.encoder_api import (
    Dinov3MriFrozenEncoder,
    load_eval_mask_uint8,
    load_eval_slice_float32,
)
from dinov3.mri.eval.exp3_robustness import apply_eval_perturbation
from dinov3.mri.eval.schemas import write_eval_json_atomic
from dinov3.mri.health_gates import evaluate_checkpoint_health
from dinov3.mri.live_eval import compute_linear_cka, compute_rankme, run_live_eval

_CANONICAL_SEQ_ORDER : Final[tuple[str, ...]] = ("T1", "T2", "FLAIR", "ADC", "DWI", "PD", "SWI")
_STEP_PATTERN        : Final[re.Pattern[str]] = re.compile(r"teacher_step_(\d+)\.pt$")
_PERTURB_SEVERITY    : Final[float]           = 0.5
_PROBE_MAX_ITER      : Final[int]             = 1000
_FG_RANGE_FRACTION   : Final[float]           = 0.05
_MIN_FG_PATCHES      : Final[int]             = 4
_MIN_CKA_SLICES      : Final[int]             = 2
_MIN_PROBE_CLASSES   : Final[int]             = 2
_PCA_COMPONENTS      : Final[int]             = 3
_HEADER_HEIGHT_PX    : Final[int]             = 24
_ROW_LABEL_WIDTH_PX  : Final[int]             = 72
_TILE_PAD_PX         : Final[int]             = 4
_UINT8_SCALE         : Final[float]           = 255.0
_UNIT_EPS            : Final[float]           = 1e-12
_RANGE_EPS           : Final[float]           = 1e-6
_SPLIT_FIT           : Final[str]             = "probe_fit"
_SPLIT_EVAL          : Final[str]             = "probe_eval"
_EXIT_OK             : Final[int]             = 0
_EXIT_FAILURE        : Final[int]             = 1
_ROW_TITLES          : Final[tuple[str, ...]] = ("RAW", "PCA-ALL", "PCA-BRAIN")


def infer_step_from_checkpoint(checkpoint_path: Path) -> int:
    """Parse integer training step from a teacher_step_<digits>.pt filename."""
    match = _STEP_PATTERN.search(checkpoint_path.name)
    if match is None:
        raise ValueError(f"Cannot infer training step from checkpoint filename: {checkpoint_path.name!r}")
    return int(match.group(1))


def _ordered_sequences(present: Iterable[str]) -> list[str]:
    """Return canonical sequence names present followed by sorted extra names."""
    unique  = set(present)
    ordered = [name for name in _CANONICAL_SEQ_ORDER if name in unique]
    extras  = sorted(unique - set(ordered))
    return ordered + extras


def _require_mapping(value: object, context: str) -> dict[str, object]:
    """Narrow a decoded JSON object to a string-keyed dictionary."""
    if not isinstance(value, dict):
        raise TypeError(f"{context} must be a JSON object, found {type(value).__name__}")
    return cast(dict[str, object], value)


def _load_pillar_entries(val_pack_dir: Path, pillar_key: str) -> tuple[Path, list[dict[str, object]]]:
    """Load one validated val_pack pillar manifest inside val_pack_dir."""
    top_path = val_pack_dir / VAL_PACK_MANIFEST_FILENAME
    if not top_path.is_file():
        raise FileNotFoundError(f"val_pack manifest not found: {top_path}")
    top_obj = _require_mapping(json.loads(top_path.read_text(encoding="utf-8")), str(top_path))
    if top_obj.get("schema_version") != VAL_PACK_SCHEMA_VERSION:
        raise ValueError(f"Unsupported val_pack schema_version: {top_obj.get('schema_version')!r}")
    if top_obj.get("zero_leakage_pass") is not True:
        raise ValueError("Refusing inspection because val_pack zero_leakage_pass is not True")

    pillars_map  = _require_mapping(top_obj.get("pillars"), "manifest.pillars")
    rel_manifest = pillars_map.get(pillar_key)
    if not isinstance(rel_manifest, str) or not rel_manifest.strip():
        raise ValueError(f"Missing manifest path for pillar {pillar_key!r}")

    resolved_root = val_pack_dir.resolve()
    manifest_path = (resolved_root / rel_manifest).resolve()
    if not manifest_path.is_relative_to(resolved_root):
        raise ValueError(f"Pillar manifest escapes val_pack root: {rel_manifest!r}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Pillar manifest not found: {manifest_path}")

    raw_list = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw_list, list):
        raise TypeError(f"Pillar manifest {pillar_key!r} must be a JSON list")
    entries = [_require_mapping(item, f"{pillar_key}[{idx}]") for idx, item in enumerate(raw_list)]
    return manifest_path.parent, entries


def _resolve_file(base_dir: Path, relpath_obj: object, context: str) -> Path:
    """Resolve a safe relative file path under base_dir."""
    if not isinstance(relpath_obj, str) or not relpath_obj.strip():
        raise ValueError(f"{context} requires a non-empty relative path")
    rel = Path(relpath_obj)
    if rel.is_absolute():
        raise ValueError(f"{context} path must be relative: {relpath_obj!r}")
    resolved_base = base_dir.resolve()
    resolved_file = (resolved_base / rel).resolve()
    if not resolved_file.is_relative_to(resolved_base):
        raise ValueError(f"{context} path escapes pillar root: {relpath_obj!r}")
    return resolved_file


def _extract_final_features(
    backbone : DinoVisionTransformer,
    slices   : Sequence[NDArray[np.float32]],
    *,
    device     : torch.device,
    batch_size : int,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Extract final-block patch maps and CLS tokens under inference_mode."""
    if not slices:
        raise ValueError("slices sequence is empty")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, found {batch_size}")

    stacked        = np.stack(slices, axis=0)[:, np.newaxis, :, :].astype(np.float32, copy=False)
    last_layer_idx = int(backbone.n_blocks) - 1
    patch_chunks : list[NDArray[np.float32]] = []
    cls_chunks   : list[NDArray[np.float32]] = []

    with torch.inference_mode():
        for start in range(0, int(stacked.shape[0]), batch_size):
            tensor_in = torch.from_numpy(stacked[start : start + batch_size]).to(device=device, dtype=torch.float32)
            outputs = extract_multilayer_features(
                backbone,
                tensor_in,
                layer_indices = (last_layer_idx,),
                norm          = True,
            )
            patch_map, cls_token = outputs[0]
            patch_chunks.append(patch_map.detach().to(device="cpu", dtype=torch.float32).numpy())
            cls_chunks.append(cls_token.detach().to(device="cpu", dtype=torch.float32).numpy())

    return np.concatenate(patch_chunks, axis=0), np.concatenate(cls_chunks, axis=0)


def _l2_normalize(matrix: NDArray[np.float64]) -> NDArray[np.float64]:
    """Scale rows of a 2D matrix to unit L2 norm."""
    norms = np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), _UNIT_EPS)
    return matrix / norms


def _resize_slice(image_hw: NDArray[np.float32], image_size: int) -> NDArray[np.float32]:
    """Resize a 2D float32 slice to square image_size using area or linear filtering."""
    height, width = int(image_hw.shape[0]), int(image_hw.shape[1])
    if height == image_size and width == image_size:
        return image_hw
    interp = cv2.INTER_AREA if max(height, width) > image_size else cv2.INTER_LINEAR
    return np.asarray(cv2.resize(image_hw, (image_size, image_size), interpolation=interp), dtype=np.float32)


def _resize_mask(mask_u8: NDArray[np.uint8], image_size: int) -> NDArray[np.uint8]:
    """Resize a 2D uint8 mask to square image_size using nearest-neighbor filtering."""
    height, width = int(mask_u8.shape[0]), int(mask_u8.shape[1])
    if height == image_size and width == image_size:
        return mask_u8
    return np.asarray(cv2.resize(mask_u8, (image_size, image_size), interpolation=cv2.INTER_NEAREST), dtype=np.uint8)


def _scale_channels_to_uint8(projected: NDArray[np.float64]) -> NDArray[np.uint8]:
    """Scale each column of an (N, 3) array independently to uint8 [0, 255]."""
    scaled = np.zeros_like(projected, dtype=np.float64)
    for ch in range(projected.shape[1]):
        col  = projected[:, ch]
        low  = float(np.min(col))
        high = float(np.max(col))
        span = high - low
        if span > _UNIT_EPS:
            scaled[:, ch] = (col - low) / span
    return np.asarray(np.rint(np.clip(scaled, 0.0, 1.0) * _UINT8_SCALE), dtype=np.uint8)


def _fit_pca_rgb(tokens: NDArray[np.float64]) -> NDArray[np.uint8]:
    """Project an (N, D) token matrix onto 3 SVD principal components in uint8 RGB."""
    centered = tokens - np.mean(tokens, axis=0, keepdims=True)
    _u, _s, vt = np.linalg.svd(centered, full_matrices=False)
    n_comp    = min(_PCA_COMPONENTS, int(vt.shape[0]))
    projected = np.zeros((centered.shape[0], _PCA_COMPONENTS), dtype=np.float64)
    projected[:, :n_comp] = centered @ vt[:n_comp].T
    return _scale_channels_to_uint8(projected)


def _build_raw_rgb_tile(image_hw: NDArray[np.float32]) -> NDArray[np.uint8]:
    """Contrast-stretch a 2D slice between p1 and p99 into an RGB uint8 tile."""
    low  = float(np.percentile(image_hw, 1.0))
    high = float(np.percentile(image_hw, 99.0))
    span = high - low
    norm = np.clip((image_hw - low) / span, 0.0, 1.0) if span > _UNIT_EPS else np.zeros_like(image_hw)
    gray = np.asarray(np.rint(norm * _UINT8_SCALE), dtype=np.uint8)
    return np.stack((gray, gray, gray), axis=-1)


def _compute_fg_patch_mask(
    image_hw: NDArray[np.float32], grid_h: int, grid_w: int, *, is_adc: bool
) -> NDArray[np.bool_]:
    """Identify foreground brain patches from per-patch mean intensity."""
    patch_h    = int(image_hw.shape[0]) // grid_h
    patch_w    = int(image_hw.shape[1]) // grid_w
    patch_mean = image_hw.reshape(grid_h, patch_h, grid_w, patch_w).mean(axis=(1, 3))
    bg_floor   = float(ADC_BG_VALUE if is_adc else ZSCORE_MIN)
    p99        = float(np.percentile(image_hw, 99.0))
    threshold  = bg_floor + _FG_RANGE_FRACTION * max(p99 - bg_floor, _RANGE_EPS)
    fg_mask    = np.asarray(patch_mean > threshold, dtype=np.bool_)
    if int(np.sum(fg_mask)) < _MIN_FG_PATCHES:
        fg_mask = np.asarray(patch_mean > float(np.percentile(patch_mean, 25.0)), dtype=np.bool_)
    if not bool(np.any(fg_mask)):
        fg_mask = np.ones((grid_h, grid_w), dtype=np.bool_)
    return fg_mask


def analyze_pillar1_per_sequence(
    backbone     : DinoVisionTransformer,
    val_pack_dir : Path,
    *,
    device     : torch.device,
    image_size : int,
    batch_size : int,
    seed       : int,
) -> tuple[dict[str, object], dict[str, dict[str, object]]]:
    """Compute per-sequence RankMe, linear-probe metrics, confusion matrix, and 1-NN accuracy."""
    pillar_dir, entries = _load_pillar_entries(val_pack_dir, VAL_PACK_PILLAR1_5_DIRNAME)
    if not entries:
        return {
            "overall_linear_acc": None,
            "overall_1nn_acc": None,
            "macro_f1": None,
            "per_sequence": {},
            "confusion_matrix": {},
        }, {}

    images_hw : list[NDArray[np.float32]]              = []
    seqs      : list[str]                              = []
    splits    : list[str]                              = []
    rep_keys  : dict[str, tuple[bool, bool, str, int]] = {}

    for idx, entry in enumerate(entries):
        ctx       = f"pillar1_5_probes[{idx}]"
        relpath   = str(entry["image_relpath"])
        seq       = str(entry["seq"])
        plane     = str(entry["plane"])
        is_adc    = bool(entry["is_adc"])
        norm_mode = str(entry["norm_mode"])
        is_path   = bool(entry["is_pathology"])
        split     = str(entry["split_half"])
        slug      = str(entry.get("slug", relpath))

        img_path = _resolve_file(pillar_dir, relpath, ctx)
        img_hw = load_eval_slice_float32(
            img_path,
            is_adc      = is_adc,
            norm_mode   = norm_mode,
            target_size = image_size,
            patch_size  = int(backbone.patch_size),
        )
        images_hw.append(img_hw)
        seqs.append(seq)
        splits.append(split)

        sort_key = (plane != "axial", is_path, slug, idx)
        if seq not in rep_keys or sort_key < rep_keys[seq]:
            rep_keys[seq] = sort_key

    patch_maps, cls_tokens = _extract_final_features(backbone, images_hw, device=device, batch_size=batch_size)
    embed_dim = int(cls_tokens.shape[1])
    seq_order = _ordered_sequences(seqs)

    fit_idx  = [i for i, s in enumerate(splits) if s == _SPLIT_FIT]
    eval_idx = [i for i, s in enumerate(splits) if s == _SPLIT_EVAL]

    per_seq: dict[str, dict[str, object]] = {}
    for seq in seq_order:
        all_idx  = [i for i, s in enumerate(seqs) if s == seq]
        n_total  = len(all_idx)
        n_fit    = sum(1 for i in all_idx if splits[i] == _SPLIT_FIT)
        n_eval   = sum(1 for i in all_idx if splits[i] == _SPLIT_EVAL)
        rankme   = compute_rankme(cls_tokens[all_idx])
        cap      = min(n_total, embed_dim)
        util_pct = (100.0 * rankme / float(cap)) if cap > 0 else 0.0
        per_seq[seq] = {
            "n_total": n_total,
            "n_fit": n_fit,
            "n_eval": n_eval,
            "rankme": rankme,
            "rankme_cap": cap,
            "rankme_util_pct": util_pct,
            "precision": None,
            "recall": None,
            "f1": None,
            "support": 0,
            "one_nn_acc": None,
        }

    overall_linear_acc : float | None              = None
    overall_1nn_acc    : float | None              = None
    macro_f1           : float | None              = None
    confusion_matrix   : dict[str, dict[str, int]] = {}

    if fit_idx and eval_idx:
        x_fit  = cls_tokens[fit_idx].astype(np.float64)
        x_eval = cls_tokens[eval_idx].astype(np.float64)
        y_fit  = [seqs[i] for i in fit_idx]
        y_eval = [seqs[i] for i in eval_idx]

        # Cosine 1-NN per sequence.
        sim             = _l2_normalize(x_eval) @ _l2_normalize(x_fit).T
        nearest         = np.argmax(sim, axis=1)
        nn_correct      = [y_fit[int(j)] == y_eval[i] for i, j in enumerate(nearest)]
        overall_1nn_acc = float(np.mean(nn_correct))
        for seq in seq_order:
            hits = [nn_correct[i] for i, label in enumerate(y_eval) if label == seq]
            if hits:
                per_seq[seq]["one_nn_acc"] = float(np.mean(hits))

        # Standardized linear probe per sequence + confusion matrix.
        fit_classes = set(y_fit)
        valid_pos   = [i for i, label in enumerate(y_eval) if label in fit_classes]
        if len(fit_classes) >= _MIN_PROBE_CLASSES and valid_pos:
            x_eval_valid = x_eval[valid_pos]
            y_eval_valid = [y_eval[i] for i in valid_pos]
            scaler       = StandardScaler()
            clf          = LogisticRegression(max_iter=_PROBE_MAX_ITER, random_state=seed)
            clf.fit(scaler.fit_transform(x_fit), np.asarray(y_fit))
            preds_arr = np.asarray(clf.predict(scaler.transform(x_eval_valid)), dtype=object)
            preds     = [str(item) for item in preds_arr.tolist()]

            overall_linear_acc = float(np.mean([p == t for p, t in zip(preds, y_eval_valid, strict=True)]))
            eval_labels        = [seq for seq in seq_order if seq in fit_classes or seq in set(y_eval_valid)]
            prec, rec, f1_vals, supp = precision_recall_fscore_support(
                y_eval_valid,
                preds,
                labels        = eval_labels,
                zero_division = 0.0,
            )
            prec_arr = np.asarray(prec, dtype=np.float64)
            rec_arr  = np.asarray(rec, dtype=np.float64)
            f1_arr   = np.asarray(f1_vals, dtype=np.float64)
            supp_arr = np.asarray(supp, dtype=np.int64)
            present_f1: list[float] = []
            for label_idx, seq in enumerate(eval_labels):
                support_count = int(supp_arr[label_idx])
                per_seq[seq]["precision"] = float(prec_arr[label_idx])
                per_seq[seq]["recall"] = float(rec_arr[label_idx])
                per_seq[seq]["f1"] = float(f1_arr[label_idx])
                per_seq[seq]["support"] = support_count
                if support_count > 0:
                    present_f1.append(float(f1_arr[label_idx]))
            macro_f1 = float(np.mean(present_f1)) if present_f1 else None

            confusion_matrix = {true_s: {pred_s: 0 for pred_s in eval_labels} for true_s in eval_labels}
            for true_s, pred_s in zip(y_eval_valid, preds, strict=True):
                confusion_matrix[true_s][pred_s] += 1

    seq_samples: dict[str, dict[str, object]] = {}
    for seq in seq_order:
        sel_idx = rep_keys[seq][3]
        seq_samples[seq] = {
            "entry": entries[sel_idx],
            "image_hw": images_hw[sel_idx],
            "patch_chw": patch_maps[sel_idx],
        }

    summary: dict[str, object] = {
        "overall_linear_acc": overall_linear_acc,
        "overall_1nn_acc": overall_1nn_acc,
        "macro_f1": macro_f1,
        "per_sequence": per_seq,
        "confusion_matrix": confusion_matrix,
    }
    return summary, seq_samples


def analyze_pillar3_per_sequence(
    backbone     : DinoVisionTransformer,
    val_pack_dir : Path,
    *,
    device     : torch.device,
    image_size : int,
    batch_size : int,
    seed       : int,
) -> dict[str, dict[str, object]]:
    """Compute per-sequence clean-versus-corrupted linear CKA over Pillar 3."""
    pillar_dir, entries = _load_pillar_entries(val_pack_dir, VAL_PACK_PILLAR3_DIRNAME)
    if not entries:
        return {}

    clean_slices : list[NDArray[np.float32]] = []
    adc_flags    : list[bool]                = []
    entry_seeds  : list[int]                 = []
    by_seq       : dict[str, list[int]]      = {}

    for idx, entry in enumerate(entries):
        ctx       = f"pillar3_cka[{idx}]"
        seq       = str(entry["seq"])
        is_adc    = bool(entry["is_adc"])
        norm_mode = str(entry["norm_mode"])
        c_seed    = int(str(entry["corruption_seed"]))
        img_path  = _resolve_file(pillar_dir, entry["image_relpath"], ctx)
        clean_slices.append(
            load_eval_slice_float32(
                img_path,
                is_adc      = is_adc,
                norm_mode   = norm_mode,
                target_size = image_size,
                patch_size  = int(backbone.patch_size),
            )
        )
        adc_flags.append(is_adc)
        entry_seeds.append(c_seed)
        by_seq.setdefault(seq, []).append(idx)

    _clean_patches, clean_cls = _extract_final_features(backbone, clean_slices, device=device, batch_size=batch_size)
    corr_cls_map: dict[str, NDArray[np.float32]] = {}
    for offset_idx, corr_name in enumerate(CORRUPTION_NAMES):
        corrupted = [
            apply_eval_perturbation(
                img_hw,
                perturbation = corr_name,
                severity     = _PERTURB_SEVERITY,
                is_adc       = is_adc,
                seed         = c_seed + seed + offset_idx * 1000,
            )
            for img_hw, is_adc, c_seed in zip(clean_slices, adc_flags, entry_seeds, strict=True)
        ]
        _corr_patches, corr_cls = _extract_final_features(backbone, corrupted, device=device, batch_size=batch_size)
        corr_cls_map[corr_name] = corr_cls

    results: dict[str, dict[str, object]] = {}
    for seq in _ordered_sequences(by_seq.keys()):
        indices = by_seq[seq]
        if len(indices) < _MIN_CKA_SLICES:
            results[seq] = {"n_slices": len(indices), "mean_cka": None, "by_corruption": {}}
            continue
        by_corr: dict[str, float] = {}
        for corr_name in CORRUPTION_NAMES:
            by_corr[corr_name] = compute_linear_cka(clean_cls[indices], corr_cls_map[corr_name][indices])
        results[seq] = {
            "n_slices": len(indices),
            "mean_cka": float(np.mean(list(by_corr.values()))),
            "by_corruption": by_corr,
        }
    return results


def analyze_pillar4_per_sequence(
    backbone     : DinoVisionTransformer,
    val_pack_dir : Path,
    *,
    device     : torch.device,
    image_size : int,
    batch_size : int,
) -> dict[str, dict[str, object]]:
    """Compute per-sequence interior patch cosine across Pillar 4 skull-strip twins."""
    pillar_dir, entries = _load_pillar_entries(val_pack_dir, VAL_PACK_PILLAR4_DIRNAME)
    if not entries:
        return {}

    raw_slices   : list[NDArray[np.float32]] = []
    strip_slices : list[NDArray[np.float32]] = []
    strip_masks  : list[NDArray[np.uint8]]   = []
    seqs         : list[str]                 = []

    for idx, entry in enumerate(entries):
        ctx       = f"pillar4_synth_twins[{idx}]"
        seq       = str(entry["seq"])
        is_adc    = bool(entry["is_adc"])
        norm_mode = str(entry["norm_mode"])
        raw_path  = _resolve_file(pillar_dir, entry["raw_relpath"], ctx)
        strip_p   = _resolve_file(pillar_dir, entry["strip_relpath"], ctx)

        raw_native   = load_eval_slice_float32(raw_path, is_adc=is_adc, norm_mode=norm_mode, target_size=None)
        strip_native = load_eval_mask_uint8(strip_p, target_size=None, allow_multiclass=False)
        if raw_native.shape != strip_native.shape:
            raise ValueError(f"{ctx} shape mismatch: raw={raw_native.shape}, strip={strip_native.shape}")

        stripped = raw_native.copy()
        stripped[strip_native == 0] = np.float32(ADC_BG_VALUE if is_adc else ZSCORE_MIN)
        raw_slices.append(_resize_slice(raw_native, image_size))
        strip_slices.append(_resize_slice(stripped, image_size))
        strip_masks.append(_resize_mask(strip_native, image_size))
        seqs.append(seq)

    raw_patches, _raw_cls = _extract_final_features(backbone, raw_slices, device=device, batch_size=batch_size)
    strip_patches, _strip_cls = _extract_final_features(backbone, strip_slices, device=device, batch_size=batch_size)

    grid_h, grid_w = int(raw_patches.shape[2]), int(raw_patches.shape[3])
    patch_h = image_size // grid_h
    patch_w = image_size // grid_w

    scores_by_seq : dict[str, list[float]] = {}
    counts_by_seq : dict[str, int]         = {}
    for idx, (seq, mask_u8) in enumerate(zip(seqs, strip_masks, strict=True)):
        counts_by_seq[seq] = counts_by_seq.get(seq, 0) + 1
        overlap   = mask_u8.reshape(grid_h, patch_h, grid_w, patch_w).mean(axis=(1, 3))
        keep_mask = overlap >= EVAL_PATCH_COSINE_MIN_OVERLAP
        if not bool(np.any(keep_mask)):
            continue
        raw_vecs   = _l2_normalize(raw_patches[idx][:, keep_mask].T.astype(np.float64))
        strip_vecs = _l2_normalize(strip_patches[idx][:, keep_mask].T.astype(np.float64))
        cos_vals   = np.sum(raw_vecs * strip_vecs, axis=1)
        scores_by_seq.setdefault(seq, []).extend(float(v) for v in cos_vals if math.isfinite(float(v)))

    results: dict[str, dict[str, object]] = {}
    for seq in _ordered_sequences(counts_by_seq.keys()):
        cos_list = scores_by_seq.get(seq, [])
        results[seq] = {
            "n_twins": counts_by_seq[seq],
            "twin_patch_cosine": float(np.mean(cos_list)) if cos_list else None,
        }
    return results


def save_per_sequence_pca_panel(
    seq_samples  : Mapping[str, Mapping[str, object]],
    out_png_path : Path,
    *,
    image_size: int,
) -> Path:
    """Save a labeled 3-row (RAW, PCA-ALL, PCA-BRAIN) by N-sequence PCA PNG panel atomically."""
    seq_order = _ordered_sequences(seq_samples.keys())
    if not seq_order:
        raise ValueError("No sequence samples available for PCA panel")

    n_cols   = len(seq_order)
    n_rows   = len(_ROW_TITLES)
    pad      = _TILE_PAD_PX
    canvas_w = _ROW_LABEL_WIDTH_PX + n_cols * image_size + (n_cols + 1) * pad
    canvas_h = _HEADER_HEIGHT_PX + n_rows * image_size + (n_rows + 1) * pad
    canvas   = Image.new("RGB", (canvas_w, canvas_h), color=(0, 0, 0))
    draw     = ImageDraw.Draw(canvas)
    font     = ImageFont.load_default()

    for row_idx, row_title in enumerate(_ROW_TITLES):
        y_center = _HEADER_HEIGHT_PX + pad + row_idx * (image_size + pad) + image_size // 2 - 6
        draw.text((8, y_center), row_title, fill=(235, 235, 235), font=font)

    for col_idx, seq in enumerate(seq_order):
        sample    = seq_samples[seq]
        entry     = _require_mapping(sample["entry"], f"seq_samples[{seq}].entry")
        image_hw  = cast(NDArray[np.float32], sample["image_hw"])
        patch_chw = cast(NDArray[np.float32], sample["patch_chw"])
        is_adc    = bool(entry["is_adc"])

        dim, grid_h, grid_w = (int(s) for s in patch_chw.shape)
        tokens_all = np.transpose(patch_chw, (1, 2, 0)).reshape(-1, dim).astype(np.float64)
        rgb_all    = _fit_pca_rgb(tokens_all).reshape(grid_h, grid_w, _PCA_COMPONENTS)

        fg_mask   = _compute_fg_patch_mask(image_hw, grid_h, grid_w, is_adc=is_adc)
        rgb_brain = np.zeros((grid_h, grid_w, _PCA_COMPONENTS), dtype=np.uint8)
        fg_tokens = np.transpose(patch_chw, (1, 2, 0))[fg_mask].astype(np.float64)
        rgb_brain[fg_mask] = _fit_pca_rgb(fg_tokens)

        raw_tile   = Image.fromarray(_build_raw_rgb_tile(image_hw), mode="RGB")
        all_tile   = Image.fromarray(rgb_all, mode="RGB").resize((image_size, image_size), Image.Resampling.NEAREST)
        brain_tile = Image.fromarray(rgb_brain, mode="RGB").resize((image_size, image_size), Image.Resampling.NEAREST)

        x0 = _ROW_LABEL_WIDTH_PX + pad + col_idx * (image_size + pad)
        draw.text((x0 + 6, 6), seq, fill=(255, 255, 255), font=font)
        for row_idx, tile in enumerate((raw_tile, all_tile, brain_tile)):
            y0 = _HEADER_HEIGHT_PX + pad + row_idx * (image_size + pad)
            canvas.paste(tile, (x0, y0))

    out_png_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f"{out_png_path.name}.", suffix=".png.tmp", dir=str(out_png_path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        canvas.save(tmp_path, format="PNG")
        os.replace(tmp_path, out_png_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return out_png_path


def _resolve_device(device_arg: str) -> torch.device:
    """Resolve auto, cpu, or cuda device selection."""
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def inspect_checkpoint(
    *,
    checkpoint_path     : Path | None,
    val_pack_dir        : Path,
    out_dir             : Path,
    image_size          : int                          = PHASE1_GLOBAL_SIZE,
    batch_size          : int                          = 16,
    device              : str                          = "auto",
    seed                : int                          = EVAL_PROBE_SEED,
    write_live_eval_dir : Path | None                  = None,
    step                : int | None                   = None,
    phase               : str                          = "phase1",
    backbone            : DinoVisionTransformer | None = None,
) -> dict[str, object]:
    """Run per-sequence inspection across val_pack and optionally emit a live_eval report."""
    resolved_device = _resolve_device(device)
    if backbone is None:
        if checkpoint_path is None:
            raise ValueError("Provide checkpoint_path when backbone is None")
        encoder = Dinov3MriFrozenEncoder.from_checkpoint(
            checkpoint_path,
            img_size = image_size,
            device   = resolved_device,
        )
        active_backbone = encoder.backbone
    else:
        active_backbone = backbone
        active_backbone.eval()

    live_eval_json : str | None = None
    health_summary : str | None = None
    resolved_step  : int | None = step
    if write_live_eval_dir is not None:
        if resolved_step is None:
            if checkpoint_path is None:
                raise ValueError("Provide step when write_live_eval_dir is set without checkpoint_path")
            resolved_step = infer_step_from_checkpoint(checkpoint_path)
        live_report = run_live_eval(
            active_backbone,
            val_pack_dir,
            write_live_eval_dir,
            step            = resolved_step,
            checkpoint_path = str(checkpoint_path) if checkpoint_path is not None else None,
            device          = resolved_device,
            image_size      = image_size,
            batch_size      = batch_size,
            seed            = seed,
        )
        health = evaluate_checkpoint_health(
            live_report,
            phase     = phase,
            embed_dim = int(active_backbone.embed_dim),
        )
        live_eval_json = str(write_live_eval_dir / f"live_eval_step_{resolved_step:07d}.json")
        health_summary = health.summary_line

    p1_summary, seq_samples = analyze_pillar1_per_sequence(
        active_backbone,
        val_pack_dir,
        device     = resolved_device,
        image_size = image_size,
        batch_size = batch_size,
        seed       = seed,
    )
    p3_summary = analyze_pillar3_per_sequence(
        active_backbone,
        val_pack_dir,
        device     = resolved_device,
        image_size = image_size,
        batch_size = batch_size,
        seed       = seed,
    )
    p4_summary = analyze_pillar4_per_sequence(
        active_backbone,
        val_pack_dir,
        device     = resolved_device,
        image_size = image_size,
        batch_size = batch_size,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    pca_path = save_per_sequence_pca_panel(seq_samples, out_dir / "per_sequence_pca.png", image_size=image_size)
    report: dict[str, object] = {
        "checkpoint_path": str(checkpoint_path) if checkpoint_path is not None else None,
        "step": resolved_step,
        "phase": phase,
        "image_size": image_size,
        "live_eval_json": live_eval_json,
        "health_summary": health_summary,
        "pca_panel_png": str(pca_path),
        "pillar1": p1_summary,
        "pillar3_per_sequence": p3_summary,
        "pillar4_per_sequence": p4_summary,
    }
    report_path = out_dir / "per_sequence_report.json"
    write_eval_json_atomic(report, report_path)
    return report


def _fmt_opt(value: object, fmt: str) -> str:
    """Format an optional floating-point metric cleanly for table output."""
    if value is None:
        return "n/a"
    return format(float(str(value)), fmt)


def _print_summary_table(report: Mapping[str, object], out_dir: Path) -> None:
    """Print a compact per-sequence metric table and notable confusions."""
    p1        = _require_mapping(report["pillar1"], "report.pillar1")
    per_seq   = _require_mapping(p1["per_sequence"], "report.pillar1.per_sequence")
    confusion = _require_mapping(p1["confusion_matrix"], "report.pillar1.confusion_matrix")
    p3        = _require_mapping(report["pillar3_per_sequence"], "report.pillar3_per_sequence")
    p4        = _require_mapping(report["pillar4_per_sequence"], "report.pillar4_per_sequence")

    header = f"{'SEQ':<6} | {'N':>4} | {'RankMe':>6} | {'Cap':>4} | {'Util%':>5} | {'LinF1':>5} | {'1-NN':>5} | {'CKA':>5} | {'Twins':>5}"
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for seq in _ordered_sequences(per_seq.keys()):
        row    = _require_mapping(per_seq[seq], f"per_sequence[{seq}]")
        p3_row = _require_mapping(p3[seq], f"pillar3[{seq}]") if seq in p3 else {}
        p4_row = _require_mapping(p4[seq], f"pillar4[{seq}]") if seq in p4 else {}
        print(
            f"{seq:<6} | {int(str(row['n_total'])):>4} | {_fmt_opt(row['rankme'], '.1f'):>6} | "
            f"{int(str(row['rankme_cap'])):>4} | {_fmt_opt(row['rankme_util_pct'], '.1f'):>5} | "
            f"{_fmt_opt(row['f1'], '.3f'):>5} | {_fmt_opt(row['one_nn_acc'], '.3f'):>5} | "
            f"{_fmt_opt(p3_row.get('mean_cka'), '.3f'):>5} | {int(str(p4_row.get('n_twins', 0))):>5}",
            flush=True,
        )

    pairs: list[tuple[int, str, str]] = []
    for true_seq, pred_obj in confusion.items():
        pred_map = _require_mapping(pred_obj, f"confusion[{true_seq}]")
        for pred_seq, count_obj in pred_map.items():
            count = int(str(count_obj))
            if true_seq != pred_seq and count > 0:
                pairs.append((count, true_seq, pred_seq))
    if pairs:
        pairs.sort(reverse=True)
        top_text = ", ".join(f"{t}->{p}:{c}" for c, t, p in pairs[:5])
        print(f"top_confusions: {top_text}", flush=True)

    if report.get("health_summary"):
        print(str(report["health_summary"]), flush=True)
    if report.get("live_eval_json"):
        print(f"live_eval_json: {report['live_eval_json']}", flush=True)
    print(f"report_json: {out_dir / 'per_sequence_report.json'}", flush=True)
    print(f"pca_panel_png: {report['pca_panel_png']}", flush=True)


def _build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for per-sequence checkpoint inspection."""
    parser = argparse.ArgumentParser(description="Inspect per-sequence MRI features across val_pack.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to teacher_step_*.pt checkpoint.")
    parser.add_argument("--val-pack", type=Path, required=True, help="Path to zero-NIfTI val_pack directory.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for JSON and PCA PNG.")
    parser.add_argument("--image-size", type=int, default=PHASE1_GLOBAL_SIZE, help="Square inference resolution.")
    parser.add_argument("--batch-size", type=int, default=16, help="Inference batch size.")
    parser.add_argument("--device", default="auto", help="Execution device: auto, cpu, or cuda.")
    parser.add_argument("--seed", type=int, default=EVAL_PROBE_SEED, help="Deterministic probe and corruption seed.")
    parser.add_argument(
        "--write-live-eval-dir", type=Path, default=None, help="Optional dir for live_eval_step_*.json."
    )
    parser.add_argument("--step", type=int, default=None, help="Optional explicit step override.")
    parser.add_argument("--phase", default="phase1", help="Phase label for health gate evaluation.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run per-sequence inspection CLI and return 0 on success."""
    args = _build_arg_parser().parse_args(list(argv) if argv is not None else None)
    try:
        report = inspect_checkpoint(
            checkpoint_path     = args.checkpoint,
            val_pack_dir        = args.val_pack,
            out_dir             = args.out_dir,
            image_size          = args.image_size,
            batch_size          = args.batch_size,
            device              = args.device,
            seed                = args.seed,
            write_live_eval_dir = args.write_live_eval_dir,
            step                = args.step,
            phase               = args.phase,
        )
    except (FileNotFoundError, KeyError, OSError, TypeError, ValueError, RuntimeError) as exc:
        print(f"[inspect_per_sequence] ERROR: {exc}", file=sys.stderr, flush=True)
        return _EXIT_FAILURE

    _print_summary_table(report, args.out_dir)
    return _EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
