"""Unified frozen MRI encoder API, image loading, and shared clinical metrics."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Protocol, runtime_checkable

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from PIL import Image, UnidentifiedImageError
from scipy.ndimage import binary_erosion, distance_transform_edt
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
)

from dinov3.models.vision_transformer import DinoVisionTransformer
from dinov3.mri.backbone_utils import RopeDtype, build_mri_vit_backbone, extract_multilayer_features
from dinov3.mri.constants import (
    MAX_IMAGE_SIZE,
    MIN_IMAGE_SIZE,
    MRI_ARCH_VIT_BASE,
    MRI_FFN_LAYER,
    MRI_IN_CHANS,
    MRI_LAYERSCALE_INIT,
    MRI_MULTILAYER_INDICES,
    MRI_PATCH_SIZE,
    MRI_REGISTER_TOKENS,
    MRI_ROPE_BASE,
    MRI_ROPE_DTYPE_FP32,
)
from dinov3.mri.eval.constants import (
    ANOMALY_DICE_THRESHOLDS,
    BACKBONE_STATE_PREFIX,
    BACKGROUND_LABEL_ID,
    BINARY_CLASS_COUNT,
    BINARY_MASK_ONE,
    BINARY_MASK_ZERO,
    DEFAULT_ENCODER_ID,
    DEFAULT_EVAL_DEVICE,
    DEFAULT_SPACING_MM,
    DICE_NUMERATOR_FACTOR,
    EMPTY_BOTH_DICE,
    EMPTY_ONE_DICE,
    EVAL_DEFAULT_BATCH_SIZE,
    EVAL_DEFAULT_IMAGE_SIZE,
    EVAL_UNIT_NORM_EPS,
    EXPECTED_NDIM_1D,
    EXPECTED_NDIM_2D,
    EXPECTED_NDIM_4D,
    HD95_PERCENTILE,
    MIN_CLASS_COUNT,
    MIN_REGRESSION_SAMPLES,
    MIN_THRESHOLD_SWEEP,
    SKIP_TEACHER_PREFIXES,
)
from dinov3.mri.eval.schemas import (
    AnomalyMetrics,
    ClassificationMetrics,
    EncoderFeatureBundle,
    EvalSliceRecord,
    RegressionMetrics,
)
from dinov3.mri.wds_loader import decode_uint16_png_to_float32

IntArray = (
    NDArray[np.int8]
    | NDArray[np.int16]
    | NDArray[np.int32]
    | NDArray[np.int64]
    | NDArray[np.uint8]
    | NDArray[np.uint16]
    | NDArray[np.uint32]
    | NDArray[np.uint64]
)
FloatArray = NDArray[np.float16] | NDArray[np.float32] | NDArray[np.float64]
MaskArray  = NDArray[np.bool_] | IntArray


@runtime_checkable
class FrozenMriEncoder(Protocol):
    """Define the frozen single-channel 2D MRI encoder interface."""

    @property
    def encoder_id(self) -> str:
        """Return the unique identifier for this encoder."""
        ...

    @property
    def embed_dim(self) -> int:
        """Return the token embedding channel dimension."""
        ...

    @property
    def patch_size(self) -> int:
        """Return the spatial patch stride in pixels."""
        ...

    def extract_features(self, images: torch.Tensor) -> EncoderFeatureBundle:
        """Extract frozen global and dense features from a normalized (B, 1, H, W) tensor."""
        ...


def _validate_layer_indices(layer_indices: Sequence[int], n_blocks: int) -> tuple[int, ...]:
    """Validate strictly ascending block indices against backbone depth."""
    indices = tuple(layer_indices)
    if not indices:
        raise ValueError("layer_indices is empty")
    prev_idx = -1
    for idx in indices:
        if idx < 0 or idx >= n_blocks:
            raise ValueError(f"layer index {idx} lies outside [0, {n_blocks - 1}]")
        if idx <= prev_idx:
            raise ValueError(f"layer_indices must be strictly ascending without duplicates: {indices}")
        prev_idx = idx
    return indices


def _validate_target_size(target_size: int, patch_size: int) -> None:
    """Validate an evaluation square resolution against MRI bounds and patch stride."""
    if not (MIN_IMAGE_SIZE <= target_size <= MAX_IMAGE_SIZE):
        raise ValueError(f"target_size {target_size} lies outside [{MIN_IMAGE_SIZE}, {MAX_IMAGE_SIZE}]")
    if patch_size <= 0 or target_size % patch_size != 0:
        raise ValueError(f"target_size {target_size} is not divisible by patch_size {patch_size}")


def _read_backbone_state_dict(checkpoint_path: Path) -> dict[str, torch.Tensor]:
    """Load tensor-only teacher weights with weights_only=True and strip wrapper prefixes."""
    if not checkpoint_path.exists() or not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint file does not exist: {checkpoint_path}")

    raw_obj = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(raw_obj, dict):
        raise TypeError(f"Checkpoint {checkpoint_path} must contain a dict, found {type(raw_obj).__name__}")

    backbone_state: dict[str, torch.Tensor] = {}
    for key, value in raw_obj.items():
        if not isinstance(key, str) or not isinstance(value, torch.Tensor):
            raise TypeError(f"Checkpoint {checkpoint_path} contains non-tensor entry for key {key!r}")
        if any(key.startswith(prefix) for prefix in SKIP_TEACHER_PREFIXES):
            continue
        if key.startswith(BACKBONE_STATE_PREFIX):
            backbone_state[key.removeprefix(BACKBONE_STATE_PREFIX)] = value
        else:
            backbone_state[key] = value

    patch_key = "patch_embed.proj.weight"
    if patch_key not in backbone_state:
        raise KeyError(f"Checkpoint {checkpoint_path} lacks required weight {patch_key!r}")
    if int(backbone_state[patch_key].shape[1]) != MRI_IN_CHANS:
        raise ValueError(
            f"Checkpoint {checkpoint_path} patch_embed expects {int(backbone_state[patch_key].shape[1])} "
            f"channels, not {MRI_IN_CHANS}"
        )
    return backbone_state


class Dinov3MriFrozenEncoder:
    """Wrap a frozen single-channel DINOv3 Vision Transformer for Paper 1 evaluation."""

    def __init__(
        self,
        backbone: DinoVisionTransformer,
        *,
        layer_indices : Sequence[int]      = MRI_MULTILAYER_INDICES,
        encoder_id    : str                = DEFAULT_ENCODER_ID,
        device        : str | torch.device = DEFAULT_EVAL_DEVICE,
    ) -> None:
        """Freeze backbone weights, switch to eval mode, and validate layer selection."""
        if not encoder_id.strip():
            raise ValueError("encoder_id is empty")
        validated_indices = _validate_layer_indices(layer_indices, int(backbone.n_blocks))
        target_device     = torch.device(device)

        backbone.to(target_device)
        backbone.requires_grad_(False)
        backbone.eval()

        self._backbone      = backbone
        self._layer_indices = validated_indices
        self._encoder_id    = encoder_id
        self._device        = target_device

    @property
    def encoder_id(self) -> str:
        """Return the configured encoder identifier."""
        return self._encoder_id

    @property
    def embed_dim(self) -> int:
        """Return the ViT token embedding dimension."""
        return int(self._backbone.embed_dim)

    @property
    def patch_size(self) -> int:
        """Return the ViT patch stride in pixels."""
        return int(self._backbone.patch_size)

    @property
    def layer_indices(self) -> tuple[int, ...]:
        """Return the selected intermediate block indices."""
        return self._layer_indices

    @property
    def backbone(self) -> DinoVisionTransformer:
        """Return the wrapped frozen backbone module."""
        return self._backbone

    @property
    def device(self) -> torch.device:
        """Return the execution device for inference."""
        return self._device

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: Path,
        *,
        arch                 : str                          = MRI_ARCH_VIT_BASE,
        img_size             : int                          = EVAL_DEFAULT_IMAGE_SIZE,
        layer_indices        : Sequence[int]                = MRI_MULTILAYER_INDICES,
        device               : str | torch.device           = DEFAULT_EVAL_DEVICE,
        encoder_id           : str                          = DEFAULT_ENCODER_ID,
        patch_size           : int                          = MRI_PATCH_SIZE,
        n_storage_tokens     : int                          = MRI_REGISTER_TOKENS,
        ffn_layer            : str                          = MRI_FFN_LAYER,
        layerscale_init      : float | None                 = MRI_LAYERSCALE_INIT,
        pos_embed_rope_base  : float                        = MRI_ROPE_BASE,
        pos_embed_rope_dtype : RopeDtype                    = MRI_ROPE_DTYPE_FP32,
        backbone             : DinoVisionTransformer | None = None,
    ) -> Dinov3MriFrozenEncoder:
        """Build a frozen encoder from a consolidated teacher checkpoint."""
        target_backbone = (
            backbone
            if backbone is not None
            else build_mri_vit_backbone(
                img_size             = img_size,
                patch_size           = patch_size,
                in_chans             = MRI_IN_CHANS,
                n_storage_tokens     = n_storage_tokens,
                arch                 = arch,
                ffn_layer            = ffn_layer,
                layerscale_init      = layerscale_init,
                pos_embed_rope_base  = pos_embed_rope_base,
                pos_embed_rope_dtype = pos_embed_rope_dtype,
                init_model_weights   = False,
            )
        )
        backbone_state = _read_backbone_state_dict(checkpoint_path)
        target_backbone.load_state_dict(backbone_state, strict=True)
        return cls(
            target_backbone,
            layer_indices = layer_indices,
            encoder_id    = encoder_id,
            device        = device,
        )

    def extract_features(self, images: torch.Tensor) -> EncoderFeatureBundle:
        """Run frozen inference and assemble global, CLS, multi-scale, and L2-normalized patch features."""
        if images.ndim != EXPECTED_NDIM_4D:
            raise ValueError(f"images must be 4D (B, 1, H, W), found shape {tuple(images.shape)}")
        if int(images.shape[1]) != MRI_IN_CHANS:
            raise ValueError(f"images must have {MRI_IN_CHANS} channel, found {int(images.shape[1])}")
        if not bool(torch.isfinite(images).all().item()):
            raise ValueError("images contains non-finite values")

        inputs = images.to(device=self._device, dtype=torch.float32)
        with torch.inference_mode():
            outputs = extract_multilayer_features(
                self._backbone,
                inputs,
                layer_indices      = self._layer_indices,
                return_class_token = True,
                norm               = True,
            )
            last_map, cls_token = outputs[-1]
            gap             = last_map.mean(dim=(2, 3))
            gmp             = last_map.amax(dim=(2, 3))
            global_gap_gmp  = torch.cat((gap, gmp), dim=1)
            multiscale_maps = tuple(patch_map for patch_map, _ in outputs)

            max_h = max(int(fmap.shape[2]) for fmap in multiscale_maps)
            max_w = max(int(fmap.shape[3]) for fmap in multiscale_maps)
            aligned_maps: list[torch.Tensor] = []
            for fmap in multiscale_maps:
                if int(fmap.shape[2]) == max_h and int(fmap.shape[3]) == max_w:
                    aligned_maps.append(fmap)
                else:
                    aligned_maps.append(F.interpolate(fmap, size=(max_h, max_w), mode="bilinear", align_corners=False))
            concat_map  = torch.cat(aligned_maps, dim=1)
            patch_norms = torch.linalg.vector_norm(concat_map, dim=1, keepdim=True).clamp(min=EVAL_UNIT_NORM_EPS)
            anomaly_map = concat_map / patch_norms

        return EncoderFeatureBundle(
            global_gap_gmp    = global_gap_gmp,
            cls_token         = cls_token,
            multiscale_maps   = multiscale_maps,
            anomaly_patch_map = anomaly_map,
        )


def load_eval_slice_float32(
    image_path: Path,
    *,
    is_adc      : bool,
    norm_mode   : str,
    target_size : int | None = None,
    patch_size  : int        = MRI_PATCH_SIZE,
) -> NDArray[np.float32]:
    """Decode one lossless uint16 PNG slice into float32 model space with optional square resize."""
    if not image_path.exists() or not image_path.is_file():
        raise FileNotFoundError(f"Evaluation slice PNG does not exist: {image_path}")
    slice_arr = decode_uint16_png_to_float32(image_path.read_bytes(), norm_mode=norm_mode, is_adc=is_adc)

    if target_size is not None:
        _validate_target_size(target_size, patch_size)
        if slice_arr.shape != (target_size, target_size):
            height, width = slice_arr.shape
            interp    = cv2.INTER_AREA if (target_size < height or target_size < width) else cv2.INTER_LINEAR
            resized   = cv2.resize(slice_arr, (target_size, target_size), interpolation=interp)
            slice_arr = np.asarray(resized, dtype=np.float32)

    if not bool(np.all(np.isfinite(slice_arr))):
        raise ValueError(f"Loaded slice contains non-finite values: {image_path}")
    return np.ascontiguousarray(slice_arr, dtype=np.float32)


def load_eval_mask_uint8(
    mask_path: Path,
    *,
    target_size      : int | None = None,
    allow_multiclass : bool       = False,
) -> NDArray[np.uint8]:
    """Decode one 2D uint8 PNG mask with optional nearest-neighbor square resize."""
    if not mask_path.exists() or not mask_path.is_file():
        raise FileNotFoundError(f"Evaluation mask PNG does not exist: {mask_path}")
    try:
        with Image.open(mask_path) as image:
            mask_u8 = np.array(image, copy=True)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(f"Failed to decode mask PNG {mask_path}: {exc}") from exc

    if mask_u8.ndim != EXPECTED_NDIM_2D or mask_u8.dtype != np.uint8 or mask_u8.size == 0:
        raise ValueError(
            f"Expected non-empty 2D uint8 mask in {mask_path}, found shape {mask_u8.shape}, dtype {mask_u8.dtype}"
        )
    if not allow_multiclass:
        is_binary = bool(np.all((mask_u8 == BINARY_MASK_ZERO) | (mask_u8 == BINARY_MASK_ONE)))
        if not is_binary:
            raise ValueError(f"Binary mask {mask_path} contains values outside {{0, 1}}")

    if target_size is not None:
        if target_size <= 0:
            raise ValueError(f"target_size must be positive, found {target_size}")
        if mask_u8.shape != (target_size, target_size):
            resized = cv2.resize(mask_u8, (target_size, target_size), interpolation=cv2.INTER_NEAREST)
            mask_u8 = np.asarray(resized, dtype=np.uint8)
    return np.ascontiguousarray(mask_u8, dtype=np.uint8)


def iter_encoded_batches(
    encoder : FrozenMriEncoder,
    records : Sequence[EvalSliceRecord],
    *,
    target_size     : int                = EVAL_DEFAULT_IMAGE_SIZE,
    batch_size      : int                = EVAL_DEFAULT_BATCH_SIZE,
    use_strip_image : bool               = False,
    device          : str | torch.device = DEFAULT_EVAL_DEVICE,
) -> Iterator[tuple[tuple[EvalSliceRecord, ...], EncoderFeatureBundle]]:
    """Yield batched EncoderFeatureBundle results without holding full patch tensors in memory."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, found {batch_size}")
    _validate_target_size(target_size, encoder.patch_size)
    target_device = torch.device(device)

    for start in range(0, len(records), batch_size):
        batch_records = tuple(records[start : start + batch_size])
        arrays: list[NDArray[np.float32]] = []
        for record in batch_records:
            if use_strip_image:
                if record.strip_image_path is None:
                    raise ValueError(f"Record for subject {record.subject_id!r} lacks strip_image_path")
                slice_path = record.strip_image_path
            else:
                slice_path = record.image_path
            arr = load_eval_slice_float32(
                slice_path,
                is_adc      = record.is_adc,
                norm_mode   = record.norm_mode,
                target_size = target_size,
                patch_size  = encoder.patch_size,
            )
            arrays.append(arr)
        stacked = np.stack(arrays, axis=0)[:, np.newaxis, :, :]
        tensor  = torch.from_numpy(stacked).to(device=target_device, dtype=torch.float32)
        bundle  = encoder.extract_features(tensor)
        yield batch_records, bundle


def extract_dataset_features(
    encoder : FrozenMriEncoder,
    records : Sequence[EvalSliceRecord],
    *,
    target_size     : int                = EVAL_DEFAULT_IMAGE_SIZE,
    batch_size      : int                = EVAL_DEFAULT_BATCH_SIZE,
    use_strip_image : bool               = False,
    device          : str | torch.device = DEFAULT_EVAL_DEVICE,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Extract concatenated (N, 2*D) global GAP+GMP and (N, D) CLS feature matrices."""
    if not records:
        raise ValueError("records is empty")

    global_chunks : list[NDArray[np.float32]] = []
    cls_chunks    : list[NDArray[np.float32]] = []
    for _, bundle in iter_encoded_batches(
        encoder,
        records,
        target_size     = target_size,
        batch_size      = batch_size,
        use_strip_image = use_strip_image,
        device          = device,
    ):
        global_chunks.append(bundle.global_gap_gmp.detach().to(device="cpu", dtype=torch.float32).numpy())
        cls_chunks.append(bundle.cls_token.detach().to(device="cpu", dtype=torch.float32).numpy())

    global_matrix = np.ascontiguousarray(np.concatenate(global_chunks, axis=0), dtype=np.float32)
    cls_matrix    = np.ascontiguousarray(np.concatenate(cls_chunks, axis=0), dtype=np.float32)
    return global_matrix, cls_matrix


def _to_1d_int_array(values: Sequence[int] | IntArray, name: str) -> NDArray[np.int64]:
    """Convert labels to a non-empty 1D int64 NumPy array."""
    arr = np.asarray(values, dtype=np.int64)
    if arr.ndim != EXPECTED_NDIM_1D or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 1D array, found shape {arr.shape}")
    return arr


def _to_1d_float_array(values: Sequence[float] | FloatArray, name: str) -> NDArray[np.float64]:
    """Convert numeric targets or predictions to a finite non-empty 1D float64 array."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != EXPECTED_NDIM_1D or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 1D array, found shape {arr.shape}")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"{name} contains non-finite values")
    return arr


def _to_binary_bool_mask(mask: MaskArray, name: str) -> NDArray[np.bool_]:
    """Validate and convert a binary {0, 1} or boolean array to bool."""
    arr = np.asarray(mask)
    if arr.size == 0:
        raise ValueError(f"{name} is empty")
    if arr.dtype == np.bool_:
        return np.asarray(arr, dtype=np.bool_)
    if np.issubdtype(arr.dtype, np.integer):
        if not bool(np.all((arr == BINARY_MASK_ZERO) | (arr == BINARY_MASK_ONE))):
            raise ValueError(f"{name} contains integer values outside {{0, 1}}")
        return np.asarray(arr, dtype=np.bool_)
    raise ValueError(f"{name} must have boolean or integer dtype, found {arr.dtype}")


def compute_classification_metrics(
    y_true : Sequence[int] | IntArray,
    y_pred : Sequence[int] | IntArray,
    y_prob : FloatArray | None = None,
) -> ClassificationMetrics:
    """Compute accuracy, macro-F1, and optional binary or multiclass OVR AUROC."""
    true_arr = _to_1d_int_array(y_true, "y_true")
    pred_arr = _to_1d_int_array(y_pred, "y_pred")
    if true_arr.shape != pred_arr.shape:
        raise ValueError(f"y_true shape {true_arr.shape} differs from y_pred shape {pred_arr.shape}")

    unique_true = np.unique(true_arr)
    unique_all  = np.unique(np.concatenate((true_arr, pred_arr)))
    num_samples = int(true_arr.shape[0])
    num_classes = int(unique_all.size)

    acc      = float(accuracy_score(true_arr, pred_arr))
    macro_f1 = float(f1_score(true_arr, pred_arr, average="macro", zero_division=0))

    auroc: float | None = None
    if y_prob is not None and unique_true.size >= MIN_CLASS_COUNT:
        prob_arr = np.asarray(y_prob, dtype=np.float64)
        if not bool(np.all(np.isfinite(prob_arr))):
            raise ValueError("y_prob contains non-finite values")
        if prob_arr.shape[0] != num_samples:
            raise ValueError(f"y_prob rows ({prob_arr.shape[0]}) differ from y_true length ({num_samples})")

        if unique_true.size == BINARY_CLASS_COUNT:
            if prob_arr.ndim == EXPECTED_NDIM_1D:
                scores = prob_arr
            elif prob_arr.ndim == EXPECTED_NDIM_2D and prob_arr.shape[1] == BINARY_CLASS_COUNT:
                scores = prob_arr[:, 1]
            else:
                raise ValueError(f"Binary y_prob must be 1D or (N, 2), found shape {prob_arr.shape}")
            auroc = float(roc_auc_score(true_arr, scores))
        else:
            if prob_arr.ndim != EXPECTED_NDIM_2D or prob_arr.shape[1] != int(unique_true.size):
                raise ValueError(
                    f"Multiclass y_prob must have shape ({num_samples}, {int(unique_true.size)}), "
                    f"found {prob_arr.shape}"
                )
            auroc = float(roc_auc_score(true_arr, prob_arr, multi_class="ovr", average="macro", labels=unique_true))

    return ClassificationMetrics(
        auroc       = auroc,
        macro_f1    = macro_f1,
        accuracy    = acc,
        num_samples = num_samples,
        num_classes = num_classes,
    )


def compute_regression_metrics(
    y_true : Sequence[float] | FloatArray,
    y_pred : Sequence[float] | FloatArray,
) -> RegressionMetrics:
    """Compute MAE and R-squared for finite 1D regression targets and predictions."""
    true_arr = _to_1d_float_array(y_true, "y_true")
    pred_arr = _to_1d_float_array(y_pred, "y_pred")
    if true_arr.shape != pred_arr.shape:
        raise ValueError(f"y_true shape {true_arr.shape} differs from y_pred shape {pred_arr.shape}")
    if int(true_arr.shape[0]) < MIN_REGRESSION_SAMPLES:
        raise ValueError(
            f"Regression metrics require at least {MIN_REGRESSION_SAMPLES} samples, found {int(true_arr.shape[0])}"
        )

    mae = float(mean_absolute_error(true_arr, pred_arr))
    r2  = float(r2_score(true_arr, pred_arr))
    return RegressionMetrics(mae=mae, r2=r2, num_samples=int(true_arr.shape[0]))


def compute_binary_dice(
    pred_mask : MaskArray,
    gt_mask   : MaskArray,
) -> float:
    """Compute binary Dice similarity coefficient with explicit empty-mask rules."""
    pred_bool = _to_binary_bool_mask(pred_mask, "pred_mask")
    gt_bool   = _to_binary_bool_mask(gt_mask, "gt_mask")
    if pred_bool.shape != gt_bool.shape:
        raise ValueError(f"pred_mask shape {pred_bool.shape} differs from gt_mask shape {gt_bool.shape}")

    pred_sum = int(np.count_nonzero(pred_bool))
    gt_sum   = int(np.count_nonzero(gt_bool))
    if pred_sum == 0 and gt_sum == 0:
        return EMPTY_BOTH_DICE
    if pred_sum == 0 or gt_sum == 0:
        return EMPTY_ONE_DICE

    intersection = int(np.count_nonzero(pred_bool & gt_bool))
    return float((DICE_NUMERATOR_FACTOR * intersection) / (pred_sum + gt_sum))


def compute_multiclass_dice(
    pred_labels : IntArray,
    gt_labels   : IntArray,
    *,
    class_names       : Mapping[int, str],
    ignore_background : bool = True,
) -> dict[str, float]:
    """Compute per-class Dice scores for an integer segmentation label map."""
    pred_arr = np.asarray(pred_labels)
    gt_arr   = np.asarray(gt_labels)
    if pred_arr.size == 0 or gt_arr.size == 0:
        raise ValueError("pred_labels and gt_labels must be non-empty")
    if pred_arr.shape != gt_arr.shape:
        raise ValueError(f"pred_labels shape {pred_arr.shape} differs from gt_labels shape {gt_arr.shape}")
    if not np.issubdtype(pred_arr.dtype, np.integer) or not np.issubdtype(gt_arr.dtype, np.integer):
        raise ValueError("pred_labels and gt_labels must have integer dtypes")
    if not class_names:
        raise ValueError("class_names is empty")

    scores: dict[str, float] = {}
    for label_id, label_name in class_names.items():
        if ignore_background and label_id == BACKGROUND_LABEL_ID:
            continue
        if not label_name.strip():
            raise ValueError(f"Empty class name for label_id {label_id}")
        scores[label_name] = compute_binary_dice(pred_arr == label_id, gt_arr == label_id)

    if not scores:
        raise ValueError("No classes remain after background filtering")
    return scores


def compute_hd95(
    pred_mask : MaskArray,
    gt_mask   : MaskArray,
    *,
    spacing_mm: tuple[float, float] = DEFAULT_SPACING_MM,
) -> float | None:
    """Compute symmetric 95th-percentile Hausdorff distance, returning None for empty masks."""
    pred_bool = _to_binary_bool_mask(pred_mask, "pred_mask")
    gt_bool   = _to_binary_bool_mask(gt_mask, "gt_mask")
    if pred_bool.ndim != EXPECTED_NDIM_2D or gt_bool.ndim != EXPECTED_NDIM_2D:
        raise ValueError(f"HD95 requires 2D masks, found {pred_bool.shape} and {gt_bool.shape}")
    if pred_bool.shape != gt_bool.shape:
        raise ValueError(f"pred_mask shape {pred_bool.shape} differs from gt_mask shape {gt_bool.shape}")
    sy, sx = spacing_mm
    if not (math.isfinite(sy) and math.isfinite(sx) and sy > 0.0 and sx > 0.0):
        raise ValueError(f"spacing_mm must contain finite positive values, found {spacing_mm}")

    if not bool(np.any(pred_bool)) or not bool(np.any(gt_bool)):
        return None

    pred_boundary = pred_bool & ~binary_erosion(pred_bool, border_value=0)
    gt_boundary   = gt_bool & ~binary_erosion(gt_bool, border_value=0)

    dt_to_gt   = np.asarray(distance_transform_edt(~gt_boundary, sampling=spacing_mm), dtype=np.float64)
    dt_to_pred = np.asarray(distance_transform_edt(~pred_boundary, sampling=spacing_mm), dtype=np.float64)

    pred_to_gt_dists = dt_to_gt[pred_boundary]
    gt_to_pred_dists = dt_to_pred[gt_boundary]
    all_dists        = np.concatenate((pred_to_gt_dists, gt_to_pred_dists))
    return float(np.percentile(all_dists, HD95_PERCENTILE))


def compute_pixel_anomaly_metrics(
    anomaly_scores : FloatArray,
    gt_mask        : MaskArray,
    *,
    num_thresholds: int = ANOMALY_DICE_THRESHOLDS,
) -> AnomalyMetrics:
    """Compute pixel AUROC, AUPRC, and sweep-maximum Dice for anomaly localization."""
    if num_thresholds < MIN_THRESHOLD_SWEEP:
        raise ValueError(f"num_thresholds must be >= {MIN_THRESHOLD_SWEEP}, found {num_thresholds}")
    scores_arr = np.asarray(anomaly_scores, dtype=np.float64)
    gt_bool    = _to_binary_bool_mask(gt_mask, "gt_mask")
    if scores_arr.shape != gt_bool.shape:
        raise ValueError(f"anomaly_scores shape {scores_arr.shape} differs from gt_mask shape {gt_bool.shape}")
    if not bool(np.all(np.isfinite(scores_arr))):
        raise ValueError("anomaly_scores contains non-finite values")

    flat_scores = scores_arr.ravel()
    flat_gt     = gt_bool.ravel().astype(np.int64)
    if int(np.unique(flat_gt).size) < MIN_CLASS_COUNT:
        raise ValueError("gt_mask must contain both normal (0) and anomaly (1) pixels")

    pixel_auroc = float(roc_auc_score(flat_gt, flat_scores))
    auprc       = float(average_precision_score(flat_gt, flat_scores))

    score_min  = float(np.min(flat_scores))
    score_max  = float(np.max(flat_scores))
    thresholds = np.linspace(score_min, score_max, num_thresholds, dtype=np.float64)

    gt_sum         = int(np.count_nonzero(flat_gt))
    best_dice      = -1.0
    best_threshold = float(thresholds[0])
    for threshold in thresholds:
        pred_pos = flat_scores >= threshold
        pred_sum = int(np.count_nonzero(pred_pos))
        if pred_sum == 0:
            dice = EMPTY_ONE_DICE
        else:
            tp   = int(np.count_nonzero(pred_pos & gt_bool.ravel()))
            dice = float((DICE_NUMERATOR_FACTOR * tp) / (pred_sum + gt_sum))
        if dice > best_dice:
            best_dice      = dice
            best_threshold = float(threshold)

    return AnomalyMetrics(
        pixel_auroc    = pixel_auroc,
        auprc          = auprc,
        max_dice       = best_dice,
        best_threshold = best_threshold,
        num_pixels     = int(flat_scores.size),
    )
