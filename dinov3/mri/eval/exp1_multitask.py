"""Implement Experiment 1 unified frozen-feature multi-task benchmarks."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Final, Literal

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from torch import nn

from dinov3.mri.eval.constants import (
    BACKGROUND_LABEL_ID,
    DEFAULT_EVAL_DEVICE,
    DEFAULT_PATCHCORE_CORESET_MAX,
    DEFAULT_PATCHCORE_K,
    EVAL_DEFAULT_BATCH_SIZE,
    EVAL_DEFAULT_IMAGE_SIZE,
    EVAL_PROBE_MAX_ITER,
    EVAL_RIDGE_ALPHA,
    EVAL_SEED,
    EVAL_UNIT_NORM_EPS,
    EXPECTED_NDIM_2D,
    EXPECTED_NDIM_4D,
    FPN_HIDDEN_DIM,
    MAHALANOBIS_REG_EPS,
    MIL_HIDDEN_DIM,
    MIN_CLASS_COUNT,
    MIN_REGRESSION_SAMPLES,
)
from dinov3.mri.eval.encoder_api import (
    FloatArray,
    FrozenMriEncoder,
    compute_classification_metrics,
    compute_hd95,
    compute_multiclass_dice,
    compute_pixel_anomaly_metrics,
    compute_regression_metrics,
    extract_dataset_features,
    iter_encoded_batches,
    load_eval_mask_uint8,
)
from dinov3.mri.eval.schemas import (
    AnomalyMetrics,
    ClassificationMetrics,
    EvalSliceRecord,
    RegressionMetrics,
    SegmentationMetrics,
    assert_disjoint_eval_subjects,
)

AnomalyMethod = Literal["patchcore", "mahalanobis"]

_DEFAULT_MIL_EPOCHS   : Final[int]            = 30
_DEFAULT_MIL_LR       : Final[float]          = 1e-3
_DEFAULT_SEG_EPOCHS   : Final[int]            = 15
_DEFAULT_SEG_LR       : Final[float]          = 1e-3
_FPN_MAX_NORM_GROUPS  : Final[int]            = 8
_FPN_LATERAL_KERNEL   : Final[int]            = 1
_FPN_FUSE_KERNEL      : Final[int]            = 3
_FPN_FUSE_PADDING     : Final[int]            = 1
_EXPECTED_PATCH_NDIM  : Final[int]            = 3
_MIN_HW_LEN           : Final[int]            = 2
_COSINE_MIN           : Final[float]          = -1.0
_COSINE_MAX           : Final[float]          = 1.0
_SYMMETRY_HALF        : Final[float]          = 0.5
_MIN_SAMPLE_COUNT     : Final[int]            = 1
_SINGLE_BATCH_SIZE    : Final[int]            = 1
_VALID_ANOMALY_METHOD : Final[frozenset[str]] = frozenset({"patchcore", "mahalanobis"})


def _require_non_empty_records(records: Sequence[EvalSliceRecord], context: str) -> None:
    """Refuse an empty record sequence."""
    if not records:
        raise ValueError(f"{context} is empty")


def _require_finite_matrix(matrix: NDArray[np.float32], name: str) -> None:
    """Refuse a NumPy matrix that contains non-finite values."""
    if matrix.size == 0 or not bool(np.all(np.isfinite(matrix))):
        raise ValueError(f"{name} is empty or contains non-finite values")


def _require_positive_hw(out_hw: tuple[int, int]) -> tuple[int, int]:
    """Validate a two-element positive spatial output shape."""
    if len(out_hw) != _MIN_HW_LEN:
        raise ValueError(f"out_hw must have length {_MIN_HW_LEN}, found {out_hw}")
    out_h, out_w = out_hw
    if out_h < _MIN_SAMPLE_COUNT or out_w < _MIN_SAMPLE_COUNT:
        raise ValueError(f"out_hw must contain positive integers, found {out_hw}")
    return out_h, out_w


def _select_group_norm_groups(channels: int) -> int:
    """Choose the largest GroupNorm divisor up to the configured cap."""
    max_groups = min(_FPN_MAX_NORM_GROUPS, channels)
    for groups in range(max_groups, 0, -1):
        if channels % groups == 0:
            return groups
    return _MIN_SAMPLE_COUNT


def _extract_required_labels(records: Sequence[EvalSliceRecord], context: str) -> NDArray[np.int64]:
    """Collect integer classification labels and refuse missing entries."""
    labels: list[int] = []
    for record in records:
        if record.label is None:
            raise ValueError(f"{context}: record for subject {record.subject_id!r} lacks label")
        labels.append(record.label)
    return np.asarray(labels, dtype=np.int64)


def _extract_required_ages(records: Sequence[EvalSliceRecord], context: str) -> NDArray[np.float64]:
    """Collect finite brain-age targets and refuse missing entries."""
    ages: list[float] = []
    for record in records:
        if record.age_years is None:
            raise ValueError(f"{context}: record for subject {record.subject_id!r} lacks age_years")
        if not math.isfinite(record.age_years):
            raise ValueError(f"{context}: record for subject {record.subject_id!r} has non-finite age_years")
        ages.append(record.age_years)
    return np.asarray(ages, dtype=np.float64)


def _align_eval_probabilities(
    raw_probs     : NDArray[np.float64],
    model_classes : NDArray[np.int64],
    y_true        : NDArray[np.int64],
) -> NDArray[np.float64] | None:
    """Align probability columns to the sorted classes present in evaluation labels."""
    unique_true = np.unique(y_true)
    if int(unique_true.size) < MIN_CLASS_COUNT:
        return None
    class_to_col = {int(cls_id): idx for idx, cls_id in enumerate(model_classes.tolist())}
    col_indices: list[int] = []
    for cls_id in unique_true.tolist():
        if int(cls_id) not in class_to_col:
            return None
        col_indices.append(class_to_col[int(cls_id)])
    aligned = np.ascontiguousarray(raw_probs[:, col_indices], dtype=np.float64)
    if not bool(np.all(np.isfinite(aligned))):
        raise ValueError("Predicted probabilities contain non-finite values")
    row_sums = aligned.sum(axis=1, keepdims=True)
    safe_den = np.where(row_sums > 0.0, row_sums, 1.0)
    aligned  = np.ascontiguousarray(aligned / safe_den, dtype=np.float64)
    if not bool(np.all(np.isfinite(aligned))):
        raise ValueError("Renormalized probabilities contain non-finite values")
    return aligned


def _group_patient_indices(
    records: Sequence[EvalSliceRecord],
    *,
    num_classes : int,
    context     : str,
) -> tuple[list[tuple[str, list[int], int]], NDArray[np.int64]]:
    """Group slice indices per subject and reject missing or conflicting labels."""
    grouped: dict[str, tuple[list[int], int]] = {}
    for idx, record in enumerate(records):
        if record.label is None:
            raise ValueError(f"{context}: record for subject {record.subject_id!r} lacks label")
        if record.label < 0 or record.label >= num_classes:
            raise ValueError(
                f"{context}: label {record.label} for subject {record.subject_id!r} lies outside [0, {num_classes - 1}]"
            )
        if record.subject_id in grouped:
            indices, existing_label = grouped[record.subject_id]
            if existing_label != record.label:
                raise ValueError(
                    f"{context}: conflicting labels ({existing_label} vs {record.label}) "
                    f"for subject {record.subject_id!r}"
                )
            indices.append(idx)
        else:
            grouped[record.subject_id] = ([idx], record.label)

    patients = [(subject_id, indices, label) for subject_id, (indices, label) in grouped.items()]
    labels   = np.asarray([label for _, _, label in patients], dtype=np.int64)
    return patients, labels


def _normalize_patch_tensor(
    patch_map         : torch.Tensor | FloatArray,
    expected_channels : int,
) -> NDArray[np.float32]:
    """Validate and reshape a single (C, H_p, W_p) patch map into (P, C, H_p, W_p) parts."""
    if isinstance(patch_map, torch.Tensor):
        arr = patch_map.detach().to(device="cpu", dtype=torch.float32).numpy()
    else:
        arr = np.asarray(patch_map, dtype=np.float32)

    if arr.ndim == EXPECTED_NDIM_4D:
        if int(arr.shape[0]) != _SINGLE_BATCH_SIZE:
            raise ValueError(f"Expected single-slice patch map batch of 1, found shape {arr.shape}")
        arr = arr[0]
    elif arr.ndim != _EXPECTED_PATCH_NDIM:
        raise ValueError(f"patch_map must be 3D (C, H_p, W_p) or 4D (1, C, H_p, W_p), found {arr.shape}")

    if int(arr.shape[0]) != expected_channels:
        raise ValueError(f"patch_map channels ({int(arr.shape[0])}) differ from fitted dimension ({expected_channels})")
    if int(arr.shape[1]) < _MIN_SAMPLE_COUNT or int(arr.shape[2]) < _MIN_SAMPLE_COUNT:
        raise ValueError(f"patch_map spatial dimensions must be positive, found {arr.shape}")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("patch_map contains non-finite values")
    return np.ascontiguousarray(arr, dtype=np.float32)


def _upsample_score_grid(score_grid: NDArray[np.float32], out_hw: tuple[int, int]) -> NDArray[np.float32]:
    """Bilinearly upsample a 2D float32 anomaly score map to out_hw."""
    out_h, out_w = _require_positive_hw(out_hw)
    if score_grid.shape == (out_h, out_w):
        return np.ascontiguousarray(score_grid, dtype=np.float32)
    tensor   = torch.from_numpy(score_grid).unsqueeze(0).unsqueeze(0)
    upsample = F.interpolate(tensor, size=(out_h, out_w), mode="bilinear", align_corners=False)
    result   = upsample.squeeze(0).squeeze(0).to(device="cpu", dtype=torch.float32).numpy()
    return np.ascontiguousarray(result, dtype=np.float32)


def evaluate_slice_linear_probe(
    encoder       : FrozenMriEncoder,
    train_records : Sequence[EvalSliceRecord],
    eval_records  : Sequence[EvalSliceRecord],
    *,
    target_size     : int                = EVAL_DEFAULT_IMAGE_SIZE,
    batch_size      : int                = EVAL_DEFAULT_BATCH_SIZE,
    seed            : int                = EVAL_SEED,
    device          : str | torch.device = DEFAULT_EVAL_DEVICE,
    use_strip_image : bool               = False,
) -> ClassificationMetrics:
    """Fit a standardized logistic probe on frozen GAP+GMP slice features and score eval slices."""
    assert_disjoint_eval_subjects(train_records, eval_records, context="slice linear probe")
    _require_non_empty_records(train_records, "train_records")
    _require_non_empty_records(eval_records, "eval_records")

    y_train = _extract_required_labels(train_records, "slice linear probe train")
    y_eval  = _extract_required_labels(eval_records, "slice linear probe eval")
    if int(np.unique(y_train).size) < MIN_CLASS_COUNT:
        raise ValueError("slice linear probe requires at least 2 distinct training classes")

    x_train, _ = extract_dataset_features(
        encoder,
        train_records,
        target_size     = target_size,
        batch_size      = batch_size,
        use_strip_image = use_strip_image,
        device          = device,
    )
    x_eval, _ = extract_dataset_features(
        encoder,
        eval_records,
        target_size     = target_size,
        batch_size      = batch_size,
        use_strip_image = use_strip_image,
        device          = device,
    )
    _require_finite_matrix(x_train, "x_train")
    _require_finite_matrix(x_eval, "x_eval")

    scaler        = StandardScaler()
    x_train_scale = scaler.fit_transform(x_train)
    x_eval_scale  = scaler.transform(x_eval)

    classifier = LogisticRegression(max_iter=EVAL_PROBE_MAX_ITER, random_state=seed)
    classifier.fit(x_train_scale, y_train)
    y_pred    = np.asarray(classifier.predict(x_eval_scale), dtype=np.int64)
    raw_probs = np.asarray(classifier.predict_proba(x_eval_scale), dtype=np.float64)
    classes   = np.asarray(classifier.classes_, dtype=np.int64)
    y_prob    = _align_eval_probabilities(raw_probs, classes, y_eval)
    return compute_classification_metrics(y_eval, y_pred, y_prob=y_prob)


def evaluate_brain_age_regression(
    encoder       : FrozenMriEncoder,
    train_records : Sequence[EvalSliceRecord],
    eval_records  : Sequence[EvalSliceRecord],
    *,
    target_size : int                = EVAL_DEFAULT_IMAGE_SIZE,
    batch_size  : int                = EVAL_DEFAULT_BATCH_SIZE,
    alpha       : float              = EVAL_RIDGE_ALPHA,
    device      : str | torch.device = DEFAULT_EVAL_DEVICE,
) -> RegressionMetrics:
    """Fit a standardized ridge regressor on frozen GAP+GMP features for brain age prediction."""
    assert_disjoint_eval_subjects(train_records, eval_records, context="brain age regression")
    _require_non_empty_records(train_records, "train_records")
    _require_non_empty_records(eval_records, "eval_records")
    if not (math.isfinite(alpha) and alpha > 0.0):
        raise ValueError(f"alpha must be finite and positive, found {alpha}")

    y_train = _extract_required_ages(train_records, "brain age train")
    y_eval  = _extract_required_ages(eval_records, "brain age eval")
    if int(y_train.size) < MIN_REGRESSION_SAMPLES or int(y_eval.size) < MIN_REGRESSION_SAMPLES:
        raise ValueError(f"brain age regression requires at least {MIN_REGRESSION_SAMPLES} samples per split")

    x_train, _ = extract_dataset_features(
        encoder,
        train_records,
        target_size = target_size,
        batch_size  = batch_size,
        device      = device,
    )
    x_eval, _ = extract_dataset_features(
        encoder,
        eval_records,
        target_size = target_size,
        batch_size  = batch_size,
        device      = device,
    )
    _require_finite_matrix(x_train, "x_train")
    _require_finite_matrix(x_eval, "x_eval")

    scaler        = StandardScaler()
    x_train_scale = scaler.fit_transform(x_train)
    x_eval_scale  = scaler.transform(x_eval)

    regressor = Ridge(alpha=alpha)
    regressor.fit(x_train_scale, y_train)
    y_pred = np.asarray(regressor.predict(x_eval_scale), dtype=np.float64)
    return compute_regression_metrics(y_eval, y_pred)


class AttentionMilHead(nn.Module):
    """Pool variable-length patient slice embeddings with 1-layer gated tanh attention."""

    def __init__(
        self,
        in_dim      : int,
        num_classes : int,
        *,
        hidden_dim: int = MIL_HIDDEN_DIM,
    ) -> None:
        """Initialize attention projection layers and linear classification head."""
        super().__init__()
        if in_dim < _MIN_SAMPLE_COUNT:
            raise ValueError(f"in_dim must be >= 1, found {in_dim}")
        if num_classes < MIN_CLASS_COUNT:
            raise ValueError(f"num_classes must be >= {MIN_CLASS_COUNT}, found {num_classes}")
        if hidden_dim < _MIN_SAMPLE_COUNT:
            raise ValueError(f"hidden_dim must be >= 1, found {hidden_dim}")

        self._attn_v     = nn.Linear(in_dim, hidden_dim)
        self._attn_u     = nn.Linear(in_dim, hidden_dim)
        self._attn_w     = nn.Linear(hidden_dim, _MIN_SAMPLE_COUNT)
        self._classifier = nn.Linear(in_dim, num_classes)

    def forward(self, bag: torch.Tensor) -> torch.Tensor:
        """Project a (S, in_dim) slice embedding bag to (num_classes,) patient logits."""
        if bag.ndim != EXPECTED_NDIM_2D or int(bag.shape[0]) < _MIN_SAMPLE_COUNT:
            raise ValueError(f"bag must have shape (S >= 1, in_dim), found {tuple(bag.shape)}")
        gated   = torch.tanh(self._attn_v(bag)) * torch.sigmoid(self._attn_u(bag))
        weights = torch.softmax(self._attn_w(gated), dim=0)
        pooled  = torch.sum(weights * bag, dim=0)
        logits: torch.Tensor = self._classifier(pooled)
        return logits


def evaluate_patient_attention_mil(
    encoder       : FrozenMriEncoder,
    train_records : Sequence[EvalSliceRecord],
    eval_records  : Sequence[EvalSliceRecord],
    *,
    num_classes : int,
    target_size : int                = EVAL_DEFAULT_IMAGE_SIZE,
    batch_size  : int                = EVAL_DEFAULT_BATCH_SIZE,
    epochs      : int                = _DEFAULT_MIL_EPOCHS,
    lr          : float              = _DEFAULT_MIL_LR,
    seed        : int                = EVAL_SEED,
    device      : str | torch.device = DEFAULT_EVAL_DEVICE,
) -> ClassificationMetrics:
    """Aggregate frozen slice embeddings per patient and train a gated attention MIL head."""
    assert_disjoint_eval_subjects(train_records, eval_records, context="patient attention MIL")
    _require_non_empty_records(train_records, "train_records")
    _require_non_empty_records(eval_records, "eval_records")
    if num_classes < MIN_CLASS_COUNT:
        raise ValueError(f"num_classes must be >= {MIN_CLASS_COUNT}, found {num_classes}")
    if epochs < _MIN_SAMPLE_COUNT:
        raise ValueError(f"epochs must be >= 1, found {epochs}")
    if not (math.isfinite(lr) and lr > 0.0):
        raise ValueError(f"lr must be finite and positive, found {lr}")

    train_patients, train_labels = _group_patient_indices(
        train_records,
        num_classes = num_classes,
        context     = "patient attention MIL train",
    )
    eval_patients, eval_labels = _group_patient_indices(
        eval_records,
        num_classes = num_classes,
        context     = "patient attention MIL eval",
    )
    if int(np.unique(train_labels).size) < MIN_CLASS_COUNT:
        raise ValueError("patient attention MIL requires at least 2 distinct training classes")

    x_train, _ = extract_dataset_features(
        encoder,
        train_records,
        target_size = target_size,
        batch_size  = batch_size,
        device      = device,
    )
    x_eval, _ = extract_dataset_features(
        encoder,
        eval_records,
        target_size = target_size,
        batch_size  = batch_size,
        device      = device,
    )
    _require_finite_matrix(x_train, "x_train")
    _require_finite_matrix(x_eval, "x_eval")

    scaler        = StandardScaler()
    x_train_scale = np.ascontiguousarray(scaler.fit_transform(x_train), dtype=np.float32)
    x_eval_scale  = np.ascontiguousarray(scaler.transform(x_eval), dtype=np.float32)

    target_device = torch.device(device)
    train_bags: list[tuple[torch.Tensor, torch.Tensor]] = [
        (
            torch.from_numpy(x_train_scale[indices]).to(device=target_device, dtype=torch.float32),
            torch.tensor(label, device=target_device, dtype=torch.long),
        )
        for _, indices, label in train_patients
    ]
    eval_bags: list[torch.Tensor] = [
        torch.from_numpy(x_eval_scale[indices]).to(device=target_device, dtype=torch.float32)
        for _, indices, _ in eval_patients
    ]

    torch.manual_seed(seed)
    rng       = np.random.default_rng(seed)
    head      = AttentionMilHead(in_dim=int(x_train_scale.shape[1]), num_classes=num_classes, hidden_dim=MIL_HIDDEN_DIM)
    head      = head.to(device=target_device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    head.train()
    num_train_patients = len(train_bags)
    for _ in range(epochs):
        order = rng.permutation(num_train_patients)
        for patient_idx in order.tolist():
            bag_tensor, label_tensor = train_bags[int(patient_idx)]
            optimizer.zero_grad(set_to_none=True)
            logits = head(bag_tensor).unsqueeze(0)
            loss   = criterion(logits, label_tensor.unsqueeze(0))
            loss.backward()
            optimizer.step()

    head.eval()
    prob_rows : list[NDArray[np.float64]] = []
    pred_list : list[int]                 = []
    with torch.inference_mode():
        for bag_tensor in eval_bags:
            logits = head(bag_tensor)
            probs  = torch.softmax(logits, dim=0).to(device="cpu", dtype=torch.float64).numpy()
            prob_rows.append(probs)
            pred_list.append(int(np.argmax(probs)))

    raw_probs = np.stack(prob_rows, axis=0)
    y_pred    = np.asarray(pred_list, dtype=np.int64)
    classes   = np.arange(num_classes, dtype=np.int64)
    y_prob    = _align_eval_probabilities(raw_probs, classes, eval_labels)
    return compute_classification_metrics(eval_labels, y_pred, y_prob=y_prob)


class LightweightFpnDecoder(nn.Module):
    """Project and fuse multi-scale frozen feature maps into dense segmentation logits."""

    def __init__(
        self,
        in_channels : Sequence[int],
        num_classes : int,
        *,
        hidden_dim: int = FPN_HIDDEN_DIM,
    ) -> None:
        """Build 1x1 lateral projections, additive fusion, and a 3x3 segmentation head."""
        super().__init__()
        channels = tuple(in_channels)
        if not channels:
            raise ValueError("in_channels is empty")
        for idx, ch in enumerate(channels):
            if ch < _MIN_SAMPLE_COUNT:
                raise ValueError(f"in_channels[{idx}] must be >= 1, found {ch}")
        if num_classes < MIN_CLASS_COUNT:
            raise ValueError(f"num_classes must be >= {MIN_CLASS_COUNT}, found {num_classes}")
        if hidden_dim < _MIN_SAMPLE_COUNT:
            raise ValueError(f"hidden_dim must be >= 1, found {hidden_dim}")

        self._in_channels = channels
        groups            = _select_group_norm_groups(hidden_dim)
        self._projections = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(ch, hidden_dim, kernel_size=_FPN_LATERAL_KERNEL, bias=False),
                    nn.GroupNorm(groups, hidden_dim),
                    nn.GELU(),
                )
                for ch in channels
            ]
        )
        self._fuse_head = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=_FPN_FUSE_KERNEL, padding=_FPN_FUSE_PADDING, bias=False),
            nn.GroupNorm(groups, hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, num_classes, kernel_size=_FPN_LATERAL_KERNEL),
        )

    def forward(self, feature_maps: Sequence[torch.Tensor], out_hw: tuple[int, int]) -> torch.Tensor:
        """Fuse multi-scale (B, C_i, H_i, W_i) maps and upsample logits to out_hw."""
        out_h, out_w = _require_positive_hw(out_hw)
        if len(feature_maps) != len(self._projections):
            raise ValueError(f"Expected {len(self._projections)} feature maps, found {len(feature_maps)}")

        batch_size = int(feature_maps[0].shape[0])
        max_h      = max(int(fmap.shape[2]) for fmap in feature_maps)
        max_w      = max(int(fmap.shape[3]) for fmap in feature_maps)

        fused: torch.Tensor | None = None
        for idx, (fmap, proj) in enumerate(zip(feature_maps, self._projections, strict=True)):
            if fmap.ndim != EXPECTED_NDIM_4D:
                raise ValueError(f"feature_maps[{idx}] must be 4D, found shape {tuple(fmap.shape)}")
            if int(fmap.shape[0]) != batch_size:
                raise ValueError(f"feature_maps[{idx}] batch size differs from {batch_size}")
            if int(fmap.shape[1]) != self._in_channels[idx]:
                raise ValueError(
                    f"feature_maps[{idx}] channels ({int(fmap.shape[1])}) differ from {self._in_channels[idx]}"
                )
            projected = proj(fmap)
            if int(projected.shape[2]) != max_h or int(projected.shape[3]) != max_w:
                projected = F.interpolate(projected, size=(max_h, max_w), mode="bilinear", align_corners=False)
            fused = projected if fused is None else (fused + projected)

        if fused is None:
            raise ValueError("feature_maps is empty")
        logits: torch.Tensor = self._fuse_head(fused)
        if int(logits.shape[2]) != out_h or int(logits.shape[3]) != out_w:
            logits = F.interpolate(logits, size=(out_h, out_w), mode="bilinear", align_corners=False)
        return logits


def _collect_segmentation_cache(
    encoder : FrozenMriEncoder,
    records : Sequence[EvalSliceRecord],
    *,
    num_classes : int,
    target_size : int,
    batch_size  : int,
    device      : str | torch.device,
    context     : str,
) -> tuple[list[tuple[torch.Tensor, ...]], list[torch.Tensor], tuple[int, ...]]:
    """Extract detached multi-scale frozen maps and validated multiclass masks once."""
    per_slice_maps  : list[tuple[torch.Tensor, ...]] = []
    per_slice_masks : list[torch.Tensor]             = []
    in_channels     : tuple[int, ...] | None         = None

    for batch_records, bundle in iter_encoded_batches(
        encoder,
        records,
        target_size = target_size,
        batch_size  = batch_size,
        device      = device,
    ):
        batch_channels = tuple(int(fmap.shape[1]) for fmap in bundle.multiscale_maps)
        if in_channels is None:
            in_channels = batch_channels
        elif in_channels != batch_channels:
            raise ValueError(f"{context}: inconsistent multi-scale channel counts {in_channels} vs {batch_channels}")

        cpu_maps = tuple(fmap.detach().to(device="cpu", dtype=torch.float32).clone() for fmap in bundle.multiscale_maps)
        for local_idx, record in enumerate(batch_records):
            if record.seg_path is None:
                raise ValueError(f"{context}: record for subject {record.subject_id!r} lacks seg_path")
            mask_u8 = load_eval_mask_uint8(record.seg_path, target_size=target_size, allow_multiclass=True)
            max_id  = int(np.max(mask_u8))
            if max_id >= num_classes:
                raise ValueError(
                    f"{context}: mask {record.seg_path} contains label {max_id} >= num_classes ({num_classes})"
                )
            per_slice_maps.append(tuple(fmap[local_idx] for fmap in cpu_maps))
            per_slice_masks.append(torch.from_numpy(mask_u8.astype(np.int64)))

    if in_channels is None:
        raise ValueError(f"{context}: no samples collected")
    return per_slice_maps, per_slice_masks, in_channels


def evaluate_dense_segmentation(
    encoder       : FrozenMriEncoder,
    train_records : Sequence[EvalSliceRecord],
    eval_records  : Sequence[EvalSliceRecord],
    *,
    num_classes : int,
    class_names : Mapping[int, str],
    target_size : int                = EVAL_DEFAULT_IMAGE_SIZE,
    batch_size  : int                = EVAL_DEFAULT_BATCH_SIZE,
    epochs      : int                = _DEFAULT_SEG_EPOCHS,
    lr          : float              = _DEFAULT_SEG_LR,
    seed        : int                = EVAL_SEED,
    device      : str | torch.device = DEFAULT_EVAL_DEVICE,
) -> SegmentationMetrics:
    """Train a lightweight FPN decoder on frozen multi-scale features and score Dice and HD95."""
    assert_disjoint_eval_subjects(train_records, eval_records, context="dense segmentation")
    _require_non_empty_records(train_records, "train_records")
    _require_non_empty_records(eval_records, "eval_records")
    if num_classes < MIN_CLASS_COUNT:
        raise ValueError(f"num_classes must be >= {MIN_CLASS_COUNT}, found {num_classes}")
    if not class_names:
        raise ValueError("class_names is empty")
    for cls_id in class_names:
        if cls_id < 0 or cls_id >= num_classes:
            raise ValueError(f"class_names key {cls_id} is outside [0, {num_classes - 1}]")
    if epochs < _MIN_SAMPLE_COUNT:
        raise ValueError(f"epochs must be >= 1, found {epochs}")
    if not (math.isfinite(lr) and lr > 0.0):
        raise ValueError(f"lr must be finite and positive, found {lr}")

    train_maps, train_masks, train_channels = _collect_segmentation_cache(
        encoder,
        train_records,
        num_classes = num_classes,
        target_size = target_size,
        batch_size  = batch_size,
        device      = device,
        context     = "dense segmentation train",
    )
    eval_maps, eval_masks, eval_channels = _collect_segmentation_cache(
        encoder,
        eval_records,
        num_classes = num_classes,
        target_size = target_size,
        batch_size  = batch_size,
        device      = device,
        context     = "dense segmentation eval",
    )
    if train_channels != eval_channels:
        raise ValueError(f"Train channels {train_channels} differ from eval channels {eval_channels}")

    target_device = torch.device(device)
    torch.manual_seed(seed)
    rng       = np.random.default_rng(seed)
    decoder   = LightweightFpnDecoder(in_channels=train_channels, num_classes=num_classes, hidden_dim=FPN_HIDDEN_DIM)
    decoder   = decoder.to(device=target_device)
    optimizer = torch.optim.AdamW(decoder.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    out_hw    = (target_size, target_size)

    decoder.train()
    num_train  = len(train_maps)
    num_layers = len(train_channels)
    for _ in range(epochs):
        order = rng.permutation(num_train)
        for start in range(0, num_train, batch_size):
            batch_ids = [int(i) for i in order[start : start + batch_size].tolist()]
            batch_feats = [
                torch.stack([train_maps[i][layer_idx] for i in batch_ids], dim=0).to(
                    device = target_device,
                    dtype  = torch.float32,
                )
                for layer_idx in range(num_layers)
            ]
            batch_targets = torch.stack([train_masks[i] for i in batch_ids], dim=0).to(
                device = target_device,
                dtype  = torch.long,
            )
            optimizer.zero_grad(set_to_none=True)
            logits = decoder(batch_feats, out_hw)
            loss   = criterion(logits, batch_targets)
            loss.backward()
            optimizer.step()

    decoder.eval()
    dice_by_class : dict[str, list[float]] = {}
    hd95_by_class : dict[str, list[float]] = {}
    for cls_id, cls_name in class_names.items():
        if cls_id != BACKGROUND_LABEL_ID:
            dice_by_class[cls_name] = []
            hd95_by_class[cls_name] = []

    num_eval = len(eval_maps)
    with torch.inference_mode():
        for start in range(0, num_eval, batch_size):
            end = min(start + batch_size, num_eval)
            batch_feats = [
                torch.stack([eval_maps[i][layer_idx] for i in range(start, end)], dim=0).to(
                    device = target_device,
                    dtype  = torch.float32,
                )
                for layer_idx in range(num_layers)
            ]
            logits = decoder(batch_feats, out_hw)
            preds  = torch.argmax(logits, dim=1).to(device="cpu", dtype=torch.int64).numpy()
            for offset, sample_idx in enumerate(range(start, end)):
                pred_slice = np.asarray(preds[offset], dtype=np.int64)
                gt_slice   = np.asarray(eval_masks[sample_idx].numpy(), dtype=np.int64)
                slice_dice = compute_multiclass_dice(
                    pred_slice,
                    gt_slice,
                    class_names       = class_names,
                    ignore_background = True,
                )
                for cls_name, score in slice_dice.items():
                    dice_by_class[cls_name].append(score)
                for cls_id, cls_name in class_names.items():
                    if cls_id == BACKGROUND_LABEL_ID:
                        continue
                    dist = compute_hd95(pred_slice == cls_id, gt_slice == cls_id)
                    if dist is not None:
                        hd95_by_class[cls_name].append(dist)

    per_class_dice = {cls_name: float(np.mean(scores)) for cls_name, scores in dice_by_class.items()}
    per_class_hd95: dict[str, float | None] = {
        cls_name: (float(np.mean(dists)) if dists else None) for cls_name, dists in hd95_by_class.items()
    }
    mean_dice    = float(np.mean(list(per_class_dice.values())))
    finite_hd95s = [val for val in per_class_hd95.values() if val is not None]
    mean_hd95    = float(np.mean(finite_hd95s)) if finite_hd95s else None

    return SegmentationMetrics(
        mean_dice      = mean_dice,
        mean_hd95      = mean_hd95,
        per_class_dice = per_class_dice,
        per_class_hd95 = per_class_hd95,
        num_samples    = num_eval,
    )


class PatchCoreAnomalyDetector:
    """Store an L2-normalized healthy patch bank for cosine k-NN anomaly scoring."""

    def __init__(self, *, k_neighbors: int = DEFAULT_PATCHCORE_K) -> None:
        """Configure the k-NN neighbor count for anomaly distance averaging."""
        if k_neighbors < _MIN_SAMPLE_COUNT:
            raise ValueError(f"k_neighbors must be >= 1, found {k_neighbors}")
        self._k_neighbors = k_neighbors
        self._bank: NDArray[np.float32] | None = None

    def fit(
        self,
        patch_features: FloatArray,
        *,
        coreset_max : int = DEFAULT_PATCHCORE_CORESET_MAX,
        seed        : int = EVAL_SEED,
    ) -> None:
        """Normalize healthy patch vectors and deterministically subsample a coreset bank."""
        if coreset_max < _MIN_SAMPLE_COUNT:
            raise ValueError(f"coreset_max must be >= 1, found {coreset_max}")
        feats = np.asarray(patch_features, dtype=np.float32)
        if feats.ndim != EXPECTED_NDIM_2D or int(feats.shape[0]) < _MIN_SAMPLE_COUNT or int(feats.shape[1]) < 1:
            raise ValueError(f"patch_features must be non-empty 2D (M, D), found shape {feats.shape}")
        if not bool(np.all(np.isfinite(feats))):
            raise ValueError("patch_features contains non-finite values")

        norms      = np.linalg.norm(feats, axis=1, keepdims=True)
        norms_safe = np.maximum(norms, np.float32(EVAL_UNIT_NORM_EPS))
        normalized = feats / norms_safe

        num_patches = int(normalized.shape[0])
        if num_patches > coreset_max:
            rng      = np.random.default_rng(seed)
            selected = np.sort(rng.choice(num_patches, size=coreset_max, replace=False))
            bank     = normalized[selected]
        else:
            bank = normalized
        self._bank = np.ascontiguousarray(bank, dtype=np.float32)

    def score_map(
        self,
        patch_map: torch.Tensor | FloatArray,
        *,
        out_hw: tuple[int, int],
    ) -> NDArray[np.float32]:
        """Compute mean cosine distance to the k nearest healthy patches and upsample."""
        if self._bank is None:
            raise RuntimeError("PatchCoreAnomalyDetector must be fitted before score_map")
        bank     = self._bank
        arr      = _normalize_patch_tensor(patch_map, expected_channels=int(bank.shape[1]))
        channels = int(arr.shape[0])
        hp       = int(arr.shape[1])
        wp       = int(arr.shape[2])

        queries    = arr.reshape(channels, hp * wp).T
        norms      = np.linalg.norm(queries, axis=1, keepdims=True)
        norms_safe = np.maximum(norms, np.float32(EVAL_UNIT_NORM_EPS))
        q_norm     = queries / norms_safe

        sims  = np.clip(q_norm @ bank.T, _COSINE_MIN, _COSINE_MAX)
        dists = np.float32(1.0) - sims
        k_eff = min(self._k_neighbors, int(bank.shape[0]))
        if k_eff == int(bank.shape[0]):
            patch_scores = np.mean(dists, axis=1)
        else:
            nearest      = np.partition(dists, k_eff - 1, axis=1)[:, :k_eff]
            patch_scores = np.mean(nearest, axis=1)

        grid = np.ascontiguousarray(patch_scores.reshape(hp, wp), dtype=np.float32)
        return _upsample_score_grid(grid, out_hw)


class MahalanobisAnomalyDetector:
    """Fit a regularized Gaussian precision matrix over healthy patch embeddings."""

    def __init__(self) -> None:
        """Initialize an unfitted Mahalanobis detector."""
        self._mean      : NDArray[np.float32] | None = None
        self._precision : NDArray[np.float32] | None = None

    def fit(
        self,
        patch_features: FloatArray,
        *,
        reg_eps: float = MAHALANOBIS_REG_EPS,
    ) -> None:
        """Estimate healthy patch mean and regularized inverse covariance in float64."""
        if not (math.isfinite(reg_eps) and reg_eps > 0.0):
            raise ValueError(f"reg_eps must be finite and positive, found {reg_eps}")
        feats64 = np.asarray(patch_features, dtype=np.float64)
        if (
            feats64.ndim != EXPECTED_NDIM_2D
            or int(feats64.shape[0]) < MIN_REGRESSION_SAMPLES
            or int(feats64.shape[1]) < 1
        ):
            raise ValueError(
                f"patch_features must be 2D (M >= {MIN_REGRESSION_SAMPLES}, D), found shape {feats64.shape}"
            )
        if not bool(np.all(np.isfinite(feats64))):
            raise ValueError("patch_features contains non-finite values")

        mean      = np.mean(feats64, axis=0)
        centered  = feats64 - mean
        cov       = (centered.T @ centered) / float(int(feats64.shape[0]) - 1)
        reg_cov   = cov + reg_eps * np.eye(int(feats64.shape[1]), dtype=np.float64)
        precision = np.linalg.inv(reg_cov)
        precision = (precision + precision.T) * _SYMMETRY_HALF

        if not bool(np.all(np.isfinite(mean))) or not bool(np.all(np.isfinite(precision))):
            raise ValueError("Estimated Mahalanobis statistics contain non-finite values")

        self._mean      = np.ascontiguousarray(mean, dtype=np.float32)
        self._precision = np.ascontiguousarray(precision, dtype=np.float32)

    def score_map(
        self,
        patch_map: torch.Tensor | FloatArray,
        *,
        out_hw: tuple[int, int],
    ) -> NDArray[np.float32]:
        """Compute per-patch Mahalanobis distance and bilinearly upsample to out_hw."""
        if self._mean is None or self._precision is None:
            raise RuntimeError("MahalanobisAnomalyDetector must be fitted before score_map")
        mean      = self._mean.astype(np.float64)
        precision = self._precision.astype(np.float64)
        arr       = _normalize_patch_tensor(patch_map, expected_channels=int(mean.shape[0]))
        channels  = int(arr.shape[0])
        hp        = int(arr.shape[1])
        wp        = int(arr.shape[2])

        queries   = arr.reshape(channels, hp * wp).T.astype(np.float64)
        diff      = queries - mean
        quad      = np.sum((diff @ precision) * diff, axis=1)
        distances = np.sqrt(np.maximum(quad, 0.0))
        grid      = np.ascontiguousarray(distances.reshape(hp, wp), dtype=np.float32)
        return _upsample_score_grid(grid, out_hw)


def _extract_healthy_patch_bank(
    encoder             : FrozenMriEncoder,
    healthy_fit_records : Sequence[EvalSliceRecord],
    *,
    target_size : int,
    batch_size  : int,
    device      : str | torch.device,
) -> NDArray[np.float32]:
    """Collect healthy patch embeddings, restricting to foreground when mask_path exists."""
    chunks: list[NDArray[np.float32]] = []
    for batch_records, bundle in iter_encoded_batches(
        encoder,
        healthy_fit_records,
        target_size = target_size,
        batch_size  = batch_size,
        device      = device,
    ):
        patch_batch = bundle.anomaly_patch_map.detach().to(device="cpu", dtype=torch.float32).numpy()
        for local_idx, record in enumerate(batch_records):
            sample_map = patch_batch[local_idx]
            channels   = int(sample_map.shape[0])
            hp         = int(sample_map.shape[1])
            wp         = int(sample_map.shape[2])
            flat_patch = sample_map.reshape(channels, hp * wp).T
            if record.mask_path is not None:
                fg_full = load_eval_mask_uint8(record.mask_path, target_size=target_size, allow_multiclass=False)
                fg_grid = cv2.resize(fg_full, (wp, hp), interpolation=cv2.INTER_NEAREST)
                keep    = fg_grid.ravel() > 0
                if not bool(np.any(keep)):
                    raise ValueError(
                        f"Foreground mask for healthy subject {record.subject_id!r} is empty at ({hp}, {wp})"
                    )
                chunks.append(np.ascontiguousarray(flat_patch[keep], dtype=np.float32))
            else:
                chunks.append(np.ascontiguousarray(flat_patch, dtype=np.float32))

    bank = np.ascontiguousarray(np.concatenate(chunks, axis=0), dtype=np.float32)
    _require_finite_matrix(bank, "healthy_patch_bank")
    return bank


def evaluate_unsupervised_anomaly(
    encoder             : FrozenMriEncoder,
    healthy_fit_records : Sequence[EvalSliceRecord],
    eval_records        : Sequence[EvalSliceRecord],
    *,
    method      : AnomalyMethod      = "patchcore",
    target_size : int                = EVAL_DEFAULT_IMAGE_SIZE,
    batch_size  : int                = EVAL_DEFAULT_BATCH_SIZE,
    coreset_max : int                = DEFAULT_PATCHCORE_CORESET_MAX,
    k_neighbors : int                = DEFAULT_PATCHCORE_K,
    reg_eps     : float              = MAHALANOBIS_REG_EPS,
    seed        : int                = EVAL_SEED,
    device      : str | torch.device = DEFAULT_EVAL_DEVICE,
) -> AnomalyMetrics:
    """Fit a healthy-only anomaly detector and score pixel-level lesion localization."""
    assert_disjoint_eval_subjects(healthy_fit_records, eval_records, context="unsupervised anomaly")
    _require_non_empty_records(healthy_fit_records, "healthy_fit_records")
    _require_non_empty_records(eval_records, "eval_records")
    if method not in _VALID_ANOMALY_METHOD:
        raise ValueError(f"Unsupported anomaly method {method!r}; expected one of {sorted(_VALID_ANOMALY_METHOD)}")

    for record in healthy_fit_records:
        if record.is_pathology:
            raise ValueError(f"healthy_fit_records contains pathology slice for subject {record.subject_id!r}")

    healthy_patches = _extract_healthy_patch_bank(
        encoder,
        healthy_fit_records,
        target_size = target_size,
        batch_size  = batch_size,
        device      = device,
    )

    detector: PatchCoreAnomalyDetector | MahalanobisAnomalyDetector
    if method == "patchcore":
        detector = PatchCoreAnomalyDetector(k_neighbors=k_neighbors)
        detector.fit(healthy_patches, coreset_max=coreset_max, seed=seed)
    else:
        detector = MahalanobisAnomalyDetector()
        detector.fit(healthy_patches, reg_eps=reg_eps)

    out_hw = (target_size, target_size)
    score_maps : list[NDArray[np.float32]] = []
    gt_masks   : list[NDArray[np.uint8]]   = []
    for batch_records, bundle in iter_encoded_batches(
        encoder,
        eval_records,
        target_size = target_size,
        batch_size  = batch_size,
        device      = device,
    ):
        patch_batch = bundle.anomaly_patch_map.detach().to(device="cpu", dtype=torch.float32)
        for local_idx, record in enumerate(batch_records):
            mask_path = record.seg_path if record.seg_path is not None else record.mask_path
            if mask_path is None:
                raise ValueError(f"Eval record for subject {record.subject_id!r} lacks seg_path and mask_path")
            raw_mask = load_eval_mask_uint8(mask_path, target_size=target_size, allow_multiclass=True)
            bin_mask = (raw_mask > 0).astype(np.uint8)
            score    = detector.score_map(patch_batch[local_idx], out_hw=out_hw)
            score_maps.append(score)
            gt_masks.append(bin_mask)

    all_scores = np.stack(score_maps, axis=0)
    all_masks  = np.stack(gt_masks, axis=0)
    return compute_pixel_anomaly_metrics(all_scores, all_masks)
