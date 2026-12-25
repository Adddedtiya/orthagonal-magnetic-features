"""Run Experiment 7 unlabeled raw hospital PACS validation for Paper 1.

Steps 1 through 4 and Top-K / Bottom-K triage manifest generation require zero
radiologist labels. Clinicians only assign binary labels to the blinded triage
CSV when measuring enrichment ratios.
"""

from __future__ import annotations

import csv
import math
import os
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import torch
from numpy.typing import NDArray
from PIL import Image
from scipy.stats import spearmanr

from dinov3.mri.constants import PLANES
from dinov3.mri.eval.constants import (
    DEFAULT_EVAL_DEVICE,
    DEFAULT_PATCHCORE_CORESET_MAX,
    DEFAULT_PATCHCORE_K,
    DEFAULT_TRIAGE_TOP_K,
    EVAL_DEFAULT_BATCH_SIZE,
    EVAL_DEFAULT_IMAGE_SIZE,
    EVAL_SCHEMA_VERSION,
    EVAL_SEED,
    EVAL_UNIT_NORM_EPS,
    MIN_CLASS_COUNT,
    UINT8_MAX_FLOAT,
)
from dinov3.mri.eval.encoder_api import (
    FrozenMriEncoder,
    extract_dataset_features,
    iter_encoded_batches,
)
from dinov3.mri.eval.schemas import (
    EncoderFeatureBundle,
    EvalSliceRecord,
    HospitalPacsReport,
    assert_disjoint_eval_subjects,
    write_eval_json_atomic,
)
from dinov3.mri.live_eval import compute_rankme, fit_and_score_linear_probe

# Module-private validation thresholds and layout constants (Source: Doc 05 Exp 7, 2026-12-25)
_RETRIEVAL_TOP_K        : Final[int]   = 5
_MIN_CONTINUITY_SLICES  : Final[int]   = 3
_MIN_RANKME_SLICES      : Final[int]   = 2
_DEFAULT_MAX_PCA_IMAGES : Final[int]   = 8
_PCA_COMPONENTS         : Final[int]   = 3
_PCA_MAX_COLS           : Final[int]   = 4
_PCA_TILE_PADDING_PX    : Final[int]   = 4
_PATCH_KNN_CHUNK_SIZE   : Final[int]   = 512
_TOP_HOT_PATCH_FRACTION : Final[float] = 0.10
_COSINE_DIST_MAX        : Final[float] = 2.0
_TRIAGE_JSON_NAME       : Final[str]   = "triage_manifest.json"
_TRIAGE_CSV_NAME        : Final[str]   = "triage_review.csv"
_REPORT_JSON_NAME       : Final[str]   = "hospital_pacs_report.json"
_PCA_PNG_NAME           : Final[str]   = "clinical_patch_pca.png"
_BLIND_CSV_COLUMNS: Final[tuple[str, ...]] = (
    "blind_review_id",
    "subject_id",
    "study_id",
    "cohort",
    "slice_count",
    "radiologist_abnormal_0_or_1",
)


@dataclass(frozen=True, slots=True)
class _StudyScoreEntry:
    """Store aggregated anomaly score metadata for one hospital study."""

    subject_id  : str
    study_id    : str
    cohort      : str
    slice_count : int
    max_score   : float


def _l2_normalize_rows(matrix: NDArray[np.float64]) -> NDArray[np.float64]:
    """Scale each row vector to unit L2 norm with a finite zero-norm floor."""
    norms      = np.linalg.norm(matrix, axis=1, keepdims=True)
    safe_norms = np.maximum(norms, EVAL_UNIT_NORM_EPS)
    return matrix / safe_norms


def _normalize_patch_tokens_f32(tokens: NDArray[np.float32]) -> NDArray[np.float32]:
    """Scale each float32 patch vector to unit L2 norm with a finite floor."""
    norms      = np.linalg.norm(tokens, axis=1, keepdims=True)
    safe_norms = np.maximum(norms, np.float32(EVAL_UNIT_NORM_EPS))
    return np.ascontiguousarray(tokens / safe_norms, dtype=np.float32)


def _extract_bundle_patch_tokens(bundle: EncoderFeatureBundle) -> tuple[NDArray[np.float32], int, int]:
    """Flatten anomaly_patch_map into unit-norm (B*H*W, D) patch vectors and grid shape."""
    patch_np = bundle.anomaly_patch_map.detach().to(device="cpu", dtype=torch.float32).numpy()
    batch_size, channels, grid_h, grid_w = (int(dim) for dim in patch_np.shape)
    tokens = np.transpose(patch_np, (0, 2, 3, 1)).reshape(batch_size * grid_h * grid_w, channels)
    return _normalize_patch_tokens_f32(tokens), grid_h, grid_w


def _select_coreset_bank(bank: NDArray[np.float32], max_size: int, seed: int) -> NDArray[np.float32]:
    """Subsample healthy patch vectors deterministically when exceeding max_size."""
    count = int(bank.shape[0])
    if count == 0:
        raise ValueError("Healthy patch memory bank is empty")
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
    eff_k       = min(k_neighbors, bank_count)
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
        distances[start:stop] = np.clip(1.0 - mean_sim, 0.0, _COSINE_DIST_MAX).astype(np.float32)

    if not bool(np.all(np.isfinite(distances))):
        raise ValueError("k-NN cosine distances contain non-finite values")
    return distances


def _write_png_atomic(path: Path, image: Image.Image) -> Path:
    """Write a PNG file atomically via temporary sibling file replacement."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode   = "wb",
            dir    = path.parent,
            prefix = f".{path.name}.",
            suffix = ".png.tmp",
            delete = False,
        ) as handle:
            tmp_path = Path(handle.name)
            image.save(handle, format="PNG")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink()
    return path


def _write_csv_atomic(path: Path, header: Sequence[str], rows: Sequence[Sequence[object]]) -> Path:
    """Write a UTF-8 CSV file atomically via temporary sibling file replacement."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode     = "w",
            encoding = "utf-8",
            newline  = "",
            dir      = path.parent,
            prefix   = f".{path.name}.",
            suffix   = ".csv.tmp",
            delete   = False,
        ) as handle:
            tmp_path = Path(handle.name)
            writer   = csv.writer(handle)
            writer.writerow(header)
            for row in rows:
                writer.writerow(row)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink()
    return path


def evaluate_cross_sequence_retrieval(
    encoder : FrozenMriEncoder,
    records : Sequence[EvalSliceRecord],
    *,
    target_size : int                = EVAL_DEFAULT_IMAGE_SIZE,
    batch_size  : int                = EVAL_DEFAULT_BATCH_SIZE,
    device      : str | torch.device = DEFAULT_EVAL_DEVICE,
) -> tuple[float | None, float | None, float | None]:
    """Compute cross-sequence same-patient Recall@1, Recall@5, and MRR."""
    if not records:
        return None, None, None

    _global_feats, cls_feats = extract_dataset_features(
        encoder,
        records,
        target_size = target_size,
        batch_size  = batch_size,
        device      = device,
    )
    normed = _l2_normalize_rows(cls_feats.astype(np.float64))
    sim_mx = normed @ normed.T
    count  = len(records)

    r1_hits : list[float] = []
    r5_hits : list[float] = []
    rr_vals : list[float] = []

    for q_idx in range(count):
        q_rec = records[q_idx]
        candidate_indices: list[int] = []
        has_positive = False
        for c_idx in range(count):
            if c_idx == q_idx:
                continue
            c_rec = records[c_idx]
            if q_rec.series_id is not None and c_rec.series_id is not None and q_rec.series_id == c_rec.series_id:
                continue
            if q_rec.subject_id == c_rec.subject_id and q_rec.seq == c_rec.seq:
                continue
            candidate_indices.append(c_idx)
            if c_rec.subject_id == q_rec.subject_id:
                has_positive = True

        if not has_positive:
            continue

        cand_scores = sim_mx[q_idx, candidate_indices]
        order       = np.argsort(-cand_scores, kind="mergesort")
        rank        = 0
        for pos, ord_idx in enumerate(order):
            c_idx = candidate_indices[int(ord_idx)]
            if records[c_idx].subject_id == q_rec.subject_id:
                rank = pos + 1
                break

        r1_hits.append(1.0 if rank == 1 else 0.0)
        r5_hits.append(1.0 if rank <= _RETRIEVAL_TOP_K else 0.0)
        rr_vals.append(1.0 / float(rank))

    if not r1_hits:
        return None, None, None
    return float(np.mean(r1_hits)), float(np.mean(r5_hits)), float(np.mean(rr_vals))


def _score_within_sequence_leakage(
    train_features : NDArray[np.float32],
    train_records  : Sequence[EvalSliceRecord],
    eval_features  : NDArray[np.float32],
    eval_records   : Sequence[EvalSliceRecord],
    read_tag       : Callable[[EvalSliceRecord], str | None],
    *,
    seed: int,
) -> float | None:
    """Average linear probe leakage accuracy across sequences with >= 2 shared classes."""
    train_seqs = {record.seq for record in train_records}
    eval_seqs  = {record.seq for record in eval_records}
    shared_seq = sorted(train_seqs & eval_seqs)

    seq_scores: list[float] = []
    for seq_name in shared_seq:
        fit_idx : list[int] = []
        fit_lbl : list[str] = []
        for idx, record in enumerate(train_records):
            if record.seq != seq_name:
                continue
            tag = read_tag(record)
            if tag is not None:
                fit_idx.append(idx)
                fit_lbl.append(tag)

        ev_idx : list[int] = []
        ev_lbl : list[str] = []
        for idx, record in enumerate(eval_records):
            if record.seq != seq_name:
                continue
            tag = read_tag(record)
            if tag is not None:
                ev_idx.append(idx)
                ev_lbl.append(tag)

        if not fit_idx or not ev_idx:
            continue
        fit_classes = set(fit_lbl)
        ev_classes  = set(ev_lbl)
        if len(fit_classes) < MIN_CLASS_COUNT or len(ev_classes) < MIN_CLASS_COUNT:
            continue
        if len(fit_classes & ev_classes) < MIN_CLASS_COUNT:
            continue

        score = fit_and_score_linear_probe(
            train_features[fit_idx],
            fit_lbl,
            eval_features[ev_idx],
            ev_lbl,
            seed=seed,
        )
        if score is not None:
            seq_scores.append(score)

    if not seq_scores:
        return None
    return float(np.mean(seq_scores))


def evaluate_dicom_tag_disentanglement(
    encoder       : FrozenMriEncoder,
    train_records : Sequence[EvalSliceRecord],
    eval_records  : Sequence[EvalSliceRecord],
    *,
    target_size : int                = EVAL_DEFAULT_IMAGE_SIZE,
    batch_size  : int                = EVAL_DEFAULT_BATCH_SIZE,
    seed        : int                = EVAL_SEED,
    device      : str | torch.device = DEFAULT_EVAL_DEVICE,
) -> tuple[float | None, float | None, float | None]:
    """Evaluate sequence separation and within-sequence scanner/field leakage probes."""
    if not train_records:
        raise ValueError("train_records is empty")
    if not eval_records:
        raise ValueError("eval_records is empty")
    assert_disjoint_eval_subjects(train_records, eval_records, context="exp7 dicom tag disentanglement")

    _train_global, train_cls = extract_dataset_features(
        encoder,
        train_records,
        target_size = target_size,
        batch_size  = batch_size,
        device      = device,
    )
    _eval_global, eval_cls = extract_dataset_features(
        encoder,
        eval_records,
        target_size = target_size,
        batch_size  = batch_size,
        device      = device,
    )

    train_seqs = [record.seq for record in train_records]
    eval_seqs  = [record.seq for record in eval_records]
    seq_acc    = fit_and_score_linear_probe(train_cls, train_seqs, eval_cls, eval_seqs, seed=seed)

    manufacturer_acc = _score_within_sequence_leakage(
        train_cls,
        train_records,
        eval_cls,
        eval_records,
        lambda rec: rec.manufacturer,
        seed=seed,
    )
    field_acc = _score_within_sequence_leakage(
        train_cls,
        train_records,
        eval_cls,
        eval_records,
        lambda rec: rec.field_strength,
        seed=seed,
    )
    return seq_acc, manufacturer_acc, field_acc


def evaluate_intra_volume_continuity(
    encoder : FrozenMriEncoder,
    records : Sequence[EvalSliceRecord],
    *,
    target_size : int                = EVAL_DEFAULT_IMAGE_SIZE,
    batch_size  : int                = EVAL_DEFAULT_BATCH_SIZE,
    device      : str | torch.device = DEFAULT_EVAL_DEVICE,
) -> dict[str, float | None]:
    """Compute per-plane Spearman correlation between slice distance and embedding distance."""
    per_plane_scores: dict[str, list[float]] = {plane: [] for plane in PLANES}
    if not records:
        return {plane: None for plane in PLANES}

    grouped: dict[tuple[str, str, str, str | None], list[tuple[float, EvalSliceRecord]]] = {}
    for record in records:
        if record.slice_coord_mm is None:
            continue
        key = (record.subject_id, record.seq, record.plane, record.series_id)
        if key not in grouped:
            grouped[key] = []
        grouped[key].append((record.slice_coord_mm, record))

    valid_groups    : list[tuple[str, list[tuple[float, EvalSliceRecord]]]] = []
    ordered_records : list[EvalSliceRecord]                                 = []
    group_slices    : list[tuple[int, int]]                                 = []
    for (_subj, _seq, plane, _series), items in sorted(
        grouped.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2], "" if kv[0][3] is None else kv[0][3])
    ):
        if len(items) < _MIN_CONTINUITY_SLICES:
            continue
        items_sorted = sorted(items, key=lambda pair: pair[0])
        start        = len(ordered_records)
        ordered_records.extend(rec for _coord, rec in items_sorted)
        stop = len(ordered_records)
        valid_groups.append((plane, items_sorted))
        group_slices.append((start, stop))

    if not ordered_records:
        return {plane: None for plane in PLANES}

    _global_feats, cls_feats = extract_dataset_features(
        encoder,
        ordered_records,
        target_size = target_size,
        batch_size  = batch_size,
        device      = device,
    )

    for (plane, items_sorted), (start, stop) in zip(valid_groups, group_slices, strict=True):
        normed       = _l2_normalize_rows(cls_feats[start:stop].astype(np.float64))
        center_idx   = len(items_sorted) // 2
        center_coord = items_sorted[center_idx][0]
        center_vec   = normed[center_idx]

        phys_dists = np.asarray([abs(coord - center_coord) for coord, _rec in items_sorted], dtype=np.float64)
        emb_dists  = np.asarray([1.0 - float(np.dot(vec, center_vec)) for vec in normed], dtype=np.float64)
        if float(np.std(phys_dists)) == 0.0 or float(np.std(emb_dists)) == 0.0:
            continue

        rho = float(spearmanr(phys_dists, emb_dists).statistic)
        if math.isfinite(rho):
            per_plane_scores[plane].append(rho)

    return {plane: (float(np.mean(per_plane_scores[plane])) if per_plane_scores[plane] else None) for plane in PLANES}


def _save_patch_pca_contact_sheet(
    patch_maps  : Sequence[NDArray[np.float32]],
    target_size : int,
    out_png     : Path,
) -> Path:
    """Project patch maps to 3-component SVD RGB tiles and save a PNG grid atomically."""
    if not patch_maps:
        raise ValueError("patch_maps is empty")
    stacked = np.stack(patch_maps, axis=0)
    count, dim, grid_h, grid_w = (int(val) for val in stacked.shape)
    tokens   = np.transpose(stacked, (0, 2, 3, 1)).reshape(-1, dim).astype(np.float64)
    centered = tokens - np.mean(tokens, axis=0, keepdims=True)
    _u, _s, vt = np.linalg.svd(centered, full_matrices=False)
    n_comp    = min(_PCA_COMPONENTS, int(vt.shape[0]))
    projected = np.zeros((centered.shape[0], _PCA_COMPONENTS), dtype=np.float64)
    projected[:, :n_comp] = centered @ vt[:n_comp].T

    for ch in range(_PCA_COMPONENTS):
        col  = projected[:, ch]
        low  = float(np.min(col))
        high = float(np.max(col))
        span = high - low
        if span > EVAL_UNIT_NORM_EPS:
            projected[:, ch] = (col - low) / span
        else:
            projected[:, ch] = 0.0

    rgb_grid  = np.rint(np.clip(projected, 0.0, 1.0) * UINT8_MAX_FLOAT).astype(np.uint8)
    rgb_tiles = rgb_grid.reshape(count, grid_h, grid_w, _PCA_COMPONENTS)

    cols     = min(_PCA_MAX_COLS, count)
    rows     = math.ceil(count / cols)
    pad      = _PCA_TILE_PADDING_PX
    canvas_h = rows * target_size + (rows + 1) * pad
    canvas_w = cols * target_size + (cols + 1) * pad
    canvas   = np.zeros((canvas_h, canvas_w, _PCA_COMPONENTS), dtype=np.uint8)

    for idx in range(count):
        tile_row = idx // cols
        tile_col = idx % cols
        tile_img = Image.fromarray(rgb_tiles[idx], mode="RGB").resize(
            (target_size, target_size),
            resample=Image.Resampling.NEAREST,
        )
        y0 = pad + tile_row * (target_size + pad)
        x0 = pad + tile_col * (target_size + pad)
        canvas[y0 : y0 + target_size, x0 : x0 + target_size, :] = np.asarray(tile_img, dtype=np.uint8)

    return _write_png_atomic(out_png, Image.fromarray(canvas, mode="RGB"))


def evaluate_clinical_representation_health(
    encoder : FrozenMriEncoder,
    records : Sequence[EvalSliceRecord],
    *,
    out_pca_png    : Path | None        = None,
    target_size    : int                = EVAL_DEFAULT_IMAGE_SIZE,
    batch_size     : int                = EVAL_DEFAULT_BATCH_SIZE,
    max_pca_images : int                = _DEFAULT_MAX_PCA_IMAGES,
    device         : str | torch.device = DEFAULT_EVAL_DEVICE,
) -> tuple[dict[str, float], Path | None]:
    """Compute per-sequence RankMe and write an optional Patch-PCA RGB contact sheet."""
    if not records:
        raise ValueError("records is empty")
    if max_pca_images < 1:
        raise ValueError(f"max_pca_images must be >= 1, found {max_pca_images}")

    cls_chunks : list[NDArray[np.float32]] = []
    pca_maps   : list[NDArray[np.float32]] = []
    for _batch_recs, bundle in iter_encoded_batches(
        encoder,
        records,
        target_size = target_size,
        batch_size  = batch_size,
        device      = device,
    ):
        cls_chunks.append(bundle.cls_token.detach().to(device="cpu", dtype=torch.float32).numpy())
        if out_pca_png is not None and len(pca_maps) < max_pca_images:
            last_map  = bundle.multiscale_maps[-1].detach().to(device="cpu", dtype=torch.float32).numpy()
            remaining = max_pca_images - len(pca_maps)
            for idx in range(min(remaining, int(last_map.shape[0]))):
                pca_maps.append(last_map[idx])

    cls_matrix = np.concatenate(cls_chunks, axis=0)
    by_seq: dict[str, list[int]] = {}
    for idx, record in enumerate(records):
        if record.seq not in by_seq:
            by_seq[record.seq] = []
        by_seq[record.seq].append(idx)

    per_seq_rankme: dict[str, float] = {}
    for seq_name in sorted(by_seq.keys()):
        indices = by_seq[seq_name]
        if len(indices) < _MIN_RANKME_SLICES:
            continue
        per_seq_rankme[seq_name] = compute_rankme(cls_matrix[indices])

    saved_png: Path | None = None
    if out_pca_png is not None:
        saved_png = _save_patch_pca_contact_sheet(pca_maps, target_size, out_pca_png)
    return per_seq_rankme, saved_png


def _validate_binary_triage_labels(labels: Sequence[int], field_name: str) -> tuple[int, ...]:
    """Validate a non-empty sequence of binary {0, 1} non-boolean clinician ratings."""
    if not labels:
        raise ValueError(f"{field_name} is empty")
    parsed: list[int] = []
    for val in labels:
        if isinstance(val, bool) or not isinstance(val, int) or val not in (0, 1):
            raise ValueError(f"{field_name} contains non-binary value: {val!r}")
        parsed.append(val)
    return tuple(parsed)


def compute_triage_enrichment(
    top_k_labels    : Sequence[int],
    bottom_k_labels : Sequence[int],
) -> tuple[float, float, float | None]:
    """Compute top-K precision, bottom-K precision, and enrichment ratio from binary labels."""
    top_vals    = _validate_binary_triage_labels(top_k_labels, "top_k_labels")
    bottom_vals = _validate_binary_triage_labels(bottom_k_labels, "bottom_k_labels")

    prec_top    = float(sum(top_vals)) / float(len(top_vals))
    prec_bottom = float(sum(bottom_vals)) / float(len(bottom_vals))
    enrichment  = None if prec_bottom == 0.0 else (prec_top / prec_bottom)
    return prec_top, prec_bottom, enrichment


def _score_hospital_studies(
    encoder                : FrozenMriEncoder,
    public_healthy_records : Sequence[EvalSliceRecord],
    hospital_records       : Sequence[EvalSliceRecord],
    *,
    target_size : int,
    batch_size  : int,
    seed        : int,
    device      : str | torch.device,
) -> list[_StudyScoreEntry]:
    """Build a healthy patch memory bank and compute max slice scores per hospital study."""
    bank_chunks: list[NDArray[np.float32]] = []
    for _batch_recs, bundle in iter_encoded_batches(
        encoder,
        public_healthy_records,
        target_size = target_size,
        batch_size  = batch_size,
        device      = device,
    ):
        tokens, _grid_h, _grid_w = _extract_bundle_patch_tokens(bundle)
        bank_chunks.append(tokens)

    coreset = _select_coreset_bank(np.concatenate(bank_chunks, axis=0), DEFAULT_PATCHCORE_CORESET_MAX, seed)

    study_scores : dict[tuple[str, str], list[float]]          = {}
    study_meta   : dict[tuple[str, str], tuple[str, str, str]] = {}
    for batch_recs, bundle in iter_encoded_batches(
        encoder,
        hospital_records,
        target_size = target_size,
        batch_size  = batch_size,
        device      = device,
    ):
        tokens, grid_h, grid_w = _extract_bundle_patch_tokens(bundle)
        patch_dists = _compute_knn_cosine_distances(tokens, coreset, DEFAULT_PATCHCORE_K)
        per_slice   = patch_dists.reshape(len(batch_recs), grid_h * grid_w)
        hot_count   = max(1, math.ceil(float(grid_h * grid_w) * _TOP_HOT_PATCH_FRACTION))

        for idx, record in enumerate(batch_recs):
            sorted_desc = np.sort(per_slice[idx])[::-1]
            slice_score = float(np.mean(sorted_desc[:hot_count]))
            if not math.isfinite(slice_score):
                raise ValueError(f"Non-finite slice anomaly score for subject {record.subject_id!r}")
            study_label = record.subject_id if record.study_id is None else record.study_id
            study_key   = (record.subject_id, study_label)
            if study_key not in study_scores:
                study_scores[study_key] = []
                study_meta[study_key] = (record.subject_id, study_label, record.cohort)
            study_scores[study_key].append(slice_score)

    entries: list[_StudyScoreEntry] = []
    for study_key, slice_vals in study_scores.items():
        subject_id, study_label, cohort = study_meta[study_key]
        entries.append(
            _StudyScoreEntry(
                subject_id  = subject_id,
                study_id    = study_label,
                cohort      = cohort,
                slice_count = len(slice_vals),
                max_score   = float(max(slice_vals)),
            )
        )
    entries.sort(key=lambda item: (-item.max_score, item.subject_id, item.study_id))
    return entries


def run_zero_shot_anomaly_triage(
    encoder                : FrozenMriEncoder,
    public_healthy_records : Sequence[EvalSliceRecord],
    hospital_records       : Sequence[EvalSliceRecord],
    *,
    out_dir     : Path,
    top_k       : int                = DEFAULT_TRIAGE_TOP_K,
    target_size : int                = EVAL_DEFAULT_IMAGE_SIZE,
    batch_size  : int                = EVAL_DEFAULT_BATCH_SIZE,
    seed        : int                = EVAL_SEED,
    device      : str | torch.device = DEFAULT_EVAL_DEVICE,
) -> tuple[Path, Path]:
    """Score unlabeled hospital studies and export blinded Top-K and Bottom-K triage files."""
    if not public_healthy_records:
        raise ValueError("public_healthy_records is empty")
    if not hospital_records:
        raise ValueError("hospital_records is empty")
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, found {top_k}")
    assert_disjoint_eval_subjects(
        public_healthy_records,
        hospital_records,
        context="exp7 zero-shot anomaly triage",
    )
    for record in public_healthy_records:
        if record.is_pathology:
            raise ValueError(f"Pathology record refused in public_healthy_records: subject_id={record.subject_id!r}")

    ranked_studies = _score_hospital_studies(
        encoder,
        public_healthy_records,
        hospital_records,
        target_size = target_size,
        batch_size  = batch_size,
        seed        = seed,
        device      = device,
    )
    if len(ranked_studies) < 2:
        raise ValueError(
            f"At least 2 scored hospital studies are required for disjoint triage, found {len(ranked_studies)}"
        )
    effective_k = min(top_k, len(ranked_studies) // 2)
    top_entries = ranked_studies[:effective_k]
    bot_entries = list(reversed(ranked_studies[-effective_k:]))

    combined: list[tuple[str, _StudyScoreEntry]] = [("top_k", entry) for entry in top_entries]
    combined.extend(("bottom_k", entry) for entry in bot_entries)
    rng   = np.random.default_rng(seed)
    order = rng.permutation(len(combined))

    csv_rows  : list[tuple[str, str, str, str, int, str]] = []
    blind_map : list[dict[str, object]]                   = []
    for review_idx, raw_pos in enumerate(order, start=1):
        bucket, entry = combined[int(raw_pos)]
        blind_id = f"REV_{review_idx:04d}"
        csv_rows.append((blind_id, entry.subject_id, entry.study_id, entry.cohort, entry.slice_count, ""))
        blind_map.append(
            {
                "blind_review_id": blind_id,
                "bucket": bucket,
                "subject_id": entry.subject_id,
                "study_id": entry.study_id,
                "cohort": entry.cohort,
                "slice_count": entry.slice_count,
                "max_score": entry.max_score,
            }
        )

    manifest_payload: dict[str, object] = {
        "schema_version": EVAL_SCHEMA_VERSION,
        "encoder_id": encoder.encoder_id,
        "top_k_requested": top_k,
        "effective_k": effective_k,
        "num_studies": len(ranked_studies),
        "top_k_studies": [
            {
                "subject_id": item.subject_id,
                "study_id": item.study_id,
                "cohort": item.cohort,
                "slice_count": item.slice_count,
                "max_score": item.max_score,
            }
            for item in top_entries
        ],
        "bottom_k_studies": [
            {
                "subject_id": item.subject_id,
                "study_id": item.study_id,
                "cohort": item.cohort,
                "slice_count": item.slice_count,
                "max_score": item.max_score,
            }
            for item in bot_entries
        ],
        "blind_review_mapping": blind_map,
    }

    json_path = write_eval_json_atomic(manifest_payload, out_dir / _TRIAGE_JSON_NAME)
    csv_path  = _write_csv_atomic(out_dir / _TRIAGE_CSV_NAME, _BLIND_CSV_COLUMNS, csv_rows)
    return json_path, csv_path


def run_hospital_pacs_suite(
    encoder                : FrozenMriEncoder,
    public_healthy_records : Sequence[EvalSliceRecord],
    hospital_train_records : Sequence[EvalSliceRecord],
    hospital_eval_records  : Sequence[EvalSliceRecord],
    *,
    out_dir         : Path,
    top_k           : int                  = DEFAULT_TRIAGE_TOP_K,
    target_size     : int                  = EVAL_DEFAULT_IMAGE_SIZE,
    batch_size      : int                  = EVAL_DEFAULT_BATCH_SIZE,
    seed            : int                  = EVAL_SEED,
    device          : str | torch.device   = DEFAULT_EVAL_DEVICE,
    top_k_labels    : Sequence[int] | None = None,
    bottom_k_labels : Sequence[int] | None = None,
) -> HospitalPacsReport:
    """Run all five Experiment 7 hospital PACS validations and write report JSON atomically."""
    if not hospital_train_records:
        raise ValueError("hospital_train_records is empty")
    if not hospital_eval_records:
        raise ValueError("hospital_eval_records is empty")
    if (top_k_labels is None) != (bottom_k_labels is None):
        raise ValueError("Provide both top_k_labels and bottom_k_labels together, or omit both")

    assert_disjoint_eval_subjects(
        hospital_train_records,
        hospital_eval_records,
        context="exp7 hospital pacs suite",
    )
    all_hospital = tuple(hospital_train_records) + tuple(hospital_eval_records)

    r1, r5, mrr = evaluate_cross_sequence_retrieval(
        encoder,
        all_hospital,
        target_size = target_size,
        batch_size  = batch_size,
        device      = device,
    )
    seq_acc, manufacturer_acc, field_acc = evaluate_dicom_tag_disentanglement(
        encoder,
        hospital_train_records,
        hospital_eval_records,
        target_size = target_size,
        batch_size  = batch_size,
        seed        = seed,
        device      = device,
    )
    continuity_by_plane = evaluate_intra_volume_continuity(
        encoder,
        all_hospital,
        target_size = target_size,
        batch_size  = batch_size,
        device      = device,
    )
    per_seq_rankme, pca_path = evaluate_clinical_representation_health(
        encoder,
        all_hospital,
        out_pca_png = out_dir / _PCA_PNG_NAME,
        target_size = target_size,
        batch_size  = batch_size,
        device      = device,
    )
    triage_json_path, _triage_csv_path = run_zero_shot_anomaly_triage(
        encoder,
        public_healthy_records,
        all_hospital,
        out_dir     = out_dir,
        top_k       = top_k,
        target_size = target_size,
        batch_size  = batch_size,
        seed        = seed,
        device      = device,
    )

    prec_top    : float | None = None
    prec_bottom : float | None = None
    enrichment  : float | None = None
    if top_k_labels is not None and bottom_k_labels is not None:
        prec_top, prec_bottom, enrichment = compute_triage_enrichment(top_k_labels, bottom_k_labels)

    report = HospitalPacsReport(
        schema_version               = EVAL_SCHEMA_VERSION,
        encoder_id                   = encoder.encoder_id,
        retrieval_recall_at_1        = r1,
        retrieval_recall_at_5        = r5,
        retrieval_mrr                = mrr,
        seq_linear_acc               = seq_acc,
        manufacturer_leakage_acc     = manufacturer_acc,
        field_strength_leakage_acc   = field_acc,
        continuity_spearman_by_plane = continuity_by_plane,
        per_seq_rankme               = per_seq_rankme,
        triage_manifest_path         = triage_json_path.as_posix(),
        pca_png_path                 = pca_path.as_posix() if pca_path is not None else None,
        precision_at_k_top           = prec_top,
        precision_at_k_bottom        = prec_bottom,
        enrichment_ratio             = enrichment,
    )
    write_eval_json_atomic(report, out_dir / _REPORT_JSON_NAME)
    return report
