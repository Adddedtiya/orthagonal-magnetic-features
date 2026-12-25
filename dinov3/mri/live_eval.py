"""Self-contained zero-NIfTI live evaluator over val_pack PNG and JSON bundles."""

from __future__ import annotations

import json
import math
import os
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Final

import cv2
import numpy as np
import torch
from numpy.typing import NDArray
from PIL import Image
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from dinov3.models.vision_transformer import DinoVisionTransformer
from dinov3.mri.backbone_utils import extract_multilayer_features
from dinov3.mri.constants import (
    ADC_BG_VALUE,
    ADC_INVERSE_CENTER,
    ADC_INVERSE_SCALE,
    ADC_MAX_VALUE,
    ADC_MIN_VALUE,
    ADC_SEQUENCES,
    AUG_ADC_NOISE_STD_MAX,
    AUG_LOWRES_TARGET_SIZE,
    AUG_QUAL_NOISE_STD_MAX,
    EVAL_CKA_EPS,
    EVAL_PATCH_COSINE_MIN_OVERLAP,
    EVAL_PROBE_SEED,
    EVAL_RANKME_EPS,
    MAX_IMAGE_SIZE,
    MIN_IMAGE_SIZE,
    NORM_MODE_ADC,
    NORM_MODE_ZSCORE,
    PHASE1_GLOBAL_SIZE,
    PLANES,
    UINT16_MAX,
    VAL_PACK_MANIFEST_FILENAME,
    VAL_PACK_PILLAR1_5_DIRNAME,
    VAL_PACK_PILLAR2_DIRNAME,
    VAL_PACK_PILLAR3_DIRNAME,
    VAL_PACK_PILLAR4_DIRNAME,
    VAL_PACK_SCHEMA_VERSION,
    ZSCORE_MAX,
    ZSCORE_MIN,
    ZSCORE_SCALE,
)
from dinov3.mri.schemas import LiveEvalReport

# Module-private evaluation defaults (Source: Doc 06 live proof evaluator, 2026-12-25)
_EXPECTED_NDIM_2D       : Final[int]             = 2
_MIN_PROBE_CLASSES      : Final[int]             = 2
_MIN_CONTINUITY_SLICES  : Final[int]             = 3
_MIN_CKA_SAMPLES        : Final[int]             = 2
_MIN_RECALL_PAIRS       : Final[int]             = 2
_PROBE_MAX_ITER         : Final[int]             = 1000
_UNIT_NORM_EPS          : Final[float]           = 1e-12
_GIBBS_CENTER_FRACTION  : Final[float]           = 0.65
_MOTION_PHASE_SCALE     : Final[float]           = 0.35
_PCA_COMPONENTS         : Final[int]             = 3
_PCA_MAX_COLS           : Final[int]             = 4
_PCA_TILE_PADDING_PX    : Final[int]             = 4
_PCA_DEFAULT_MAX_IMAGES : Final[int]             = 8
_UINT8_SCALE            : Final[float]           = 255.0
_BACKGROUND_LABEL_ID    : Final[int]             = 0
_SPLIT_FIT              : Final[str]             = "probe_fit"
_SPLIT_EVAL             : Final[str]             = "probe_eval"
_VALID_SPLITS           : Final[frozenset[str]]  = frozenset({_SPLIT_FIT, _SPLIT_EVAL})
_CORRUPTION_NAMES       : Final[tuple[str, ...]] = ("gibbs_ringing", "rician_noise", "motion_ghosting", "lowres_blur")
_CORRUPTION_SEED_OFFSETS: Final[Mapping[str, int]] = MappingProxyType(
    {
        "gibbs_ringing": 1000,
        "rician_noise": 2000,
        "motion_ghosting": 3000,
        "lowres_blur": 4000,
    }
)
_UNCHECKPOINTED_LABEL: Final[str] = "uncheckpointed"


@dataclass(frozen=True, slots=True)
class Pillar1And5Metrics:
    """Store Pillar 1 representation metrics and Pillar 5 healthy-only invariance probes."""

    per_seq_rankme    : Mapping[str, float]
    seq_1nn_acc       : float | None
    seq_linear_acc    : float | None
    plane_linear_acc  : float | None
    vendor_linear_acc : float | None
    field_linear_acc  : float | None

    def __post_init__(self) -> None:
        """Freeze rank mapping and refuse non-finite metric values."""
        frozen_rankme: dict[str, float] = {}
        for seq_name, score in self.per_seq_rankme.items():
            if not math.isfinite(score):
                raise ValueError(f"Pillar1And5Metrics.per_seq_rankme[{seq_name}] is non-finite: {score}")
            frozen_rankme[seq_name] = score
        object.__setattr__(self, "per_seq_rankme", MappingProxyType(frozen_rankme))
        for field_name, metric in (
            ("seq_1nn_acc", self.seq_1nn_acc),
            ("seq_linear_acc", self.seq_linear_acc),
            ("plane_linear_acc", self.plane_linear_acc),
            ("vendor_linear_acc", self.vendor_linear_acc),
            ("field_linear_acc", self.field_linear_acc),
        ):
            if metric is not None and not math.isfinite(metric):
                raise ValueError(f"Pillar1And5Metrics.{field_name} is non-finite: {metric}")


def _to_numpy_2d_float64(matrix: NDArray[np.float32] | torch.Tensor, name: str) -> NDArray[np.float64]:
    """Convert a 2D array or tensor into a finite float64 NumPy matrix.

    Raises:
        ValueError: Input is not 2D, is empty, or contains non-finite values.
    """
    if isinstance(matrix, torch.Tensor):
        arr = matrix.detach().to(device="cpu", dtype=torch.float64).numpy()
    else:
        arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim != _EXPECTED_NDIM_2D:
        raise ValueError(f"{name} must be 2D, found shape {arr.shape}")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"{name} is empty: shape {arr.shape}")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"{name} contains non-finite values")
    return arr


def _to_optional_2d_float64(matrix: NDArray[np.float32] | torch.Tensor, name: str) -> NDArray[np.float64]:
    """Convert a 2D matrix that allows zero rows into a finite float64 NumPy array.

    Raises:
        ValueError: Input is not 2D or contains non-finite values.
    """
    if isinstance(matrix, torch.Tensor):
        arr = matrix.detach().to(device="cpu", dtype=torch.float64).numpy()
    else:
        arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim != _EXPECTED_NDIM_2D:
        raise ValueError(f"{name} must be 2D, found shape {arr.shape}")
    if arr.size > 0 and not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"{name} contains non-finite values")
    return arr


def _l2_normalize_rows(matrix: NDArray[np.float64]) -> NDArray[np.float64]:
    """Scale each row vector to unit L2 norm with a zero-norm floor."""
    norms      = np.linalg.norm(matrix, axis=1, keepdims=True)
    safe_norms = np.maximum(norms, _UNIT_NORM_EPS)
    return matrix / safe_norms


def _require_json_dict(value: object, context: str) -> dict[str, object]:
    """Require a decoded JSON object to be a dictionary."""
    if not isinstance(value, dict):
        raise TypeError(f"{context} must be a JSON object, found {type(value).__name__}")
    return value


def _require_json_list(value: object, context: str) -> list[object]:
    """Require a decoded JSON payload to be a list."""
    if not isinstance(value, list):
        raise TypeError(f"{context} must be a JSON list, found {type(value).__name__}")
    return value


def _require_str(mapping: Mapping[str, object], key: str, context: str) -> str:
    """Read a required string field from a JSON mapping."""
    val = mapping[key]
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"{context}[{key!r}] must be a non-empty string")
    return val


def _read_optional_str(mapping: Mapping[str, object], key: str, context: str) -> str | None:
    """Read an optional string field from a JSON mapping."""
    val = mapping[key]
    if val is None:
        return None
    if not isinstance(val, str):
        raise TypeError(f"{context}[{key!r}] must be a string or null")
    stripped = val.strip()
    return stripped if stripped else None


def _require_bool(mapping: Mapping[str, object], key: str, context: str) -> bool:
    """Read a required boolean field from a JSON mapping."""
    val = mapping[key]
    if not isinstance(val, bool):
        raise TypeError(f"{context}[{key!r}] must be a boolean")
    return val


def _require_int(mapping: Mapping[str, object], key: str, context: str) -> int:
    """Read a required integer field from a JSON mapping while rejecting booleans."""
    val = mapping[key]
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(f"{context}[{key!r}] must be an integer")
    return val


def _require_float(mapping: Mapping[str, object], key: str, context: str) -> float:
    """Read a required finite floating-point field from a JSON mapping."""
    val = mapping[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(f"{context}[{key!r}] must be a number")
    result = float(val)
    if not math.isfinite(result):
        raise ValueError(f"{context}[{key!r}] is non-finite: {result}")
    return result


def _require_split_half(mapping: Mapping[str, object], context: str) -> str:
    """Read and validate split_half against probe_fit or probe_eval."""
    split_half = _require_str(mapping, "split_half", context)
    if split_half not in _VALID_SPLITS:
        raise ValueError(f"{context}['split_half'] is invalid: {split_half!r}")
    return split_half


def _resolve_relative_path(pillar_dir: Path, relpath: str, context: str) -> Path:
    """Resolve a pillar-relative path and refuse traversal outside pillar_dir."""
    rel = Path(relpath)
    if rel.is_absolute():
        raise ValueError(f"{context} path must be relative to pillar directory: {relpath!r}")
    resolved_base = pillar_dir.resolve()
    resolved_path = (resolved_base / rel).resolve()
    if not resolved_path.is_relative_to(resolved_base):
        raise ValueError(f"{context} path escapes pillar directory: {relpath!r}")
    if not resolved_path.is_file():
        raise FileNotFoundError(f"{context} file not found: {resolved_path}")
    return resolved_path


def _load_top_manifest(val_pack_dir: Path) -> dict[str, object]:
    """Load and validate top-level val_pack/manifest.json schema and leakage flag."""
    manifest_path = val_pack_dir / VAL_PACK_MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"val_pack manifest not found: {manifest_path}")
    payload = _require_json_dict(json.loads(manifest_path.read_text(encoding="utf-8")), str(manifest_path))
    version = _require_str(payload, "schema_version", str(manifest_path))
    if version != VAL_PACK_SCHEMA_VERSION:
        raise ValueError(f"Unsupported val_pack schema_version {version!r}; expected {VAL_PACK_SCHEMA_VERSION!r}")
    zero_leakage = _require_bool(payload, "zero_leakage_pass", str(manifest_path))
    if not zero_leakage:
        raise ValueError("Refusing evaluation because val_pack zero_leakage_pass is False")
    return payload


def _load_pillar_manifest(val_pack_dir: Path, pillar_key: str) -> tuple[Path, list[dict[str, object]]]:
    """Load one pillar manifest list and return its base directory with validated objects."""
    top_manifest  = _load_top_manifest(val_pack_dir)
    pillars_obj   = _require_json_dict(top_manifest["pillars"], "manifest['pillars']")
    rel_manifest  = _require_str(pillars_obj, pillar_key, f"manifest['pillars'][{pillar_key!r}]")
    manifest_path = _resolve_relative_path(val_pack_dir, rel_manifest, f"pillar manifest {pillar_key}")
    pillar_dir    = manifest_path.parent
    raw_entries   = _require_json_list(json.loads(manifest_path.read_text(encoding="utf-8")), str(manifest_path))
    entries       = [_require_json_dict(entry, f"{pillar_key}[{idx}]") for idx, entry in enumerate(raw_entries)]
    return pillar_dir, entries


def _validate_norm_mode(norm_mode: str, is_adc: bool, context: str) -> None:
    """Validate that norm_mode matches the is_adc normalization branch."""
    expected = NORM_MODE_ADC if is_adc else NORM_MODE_ZSCORE
    if norm_mode != expected:
        raise ValueError(f"{context} has norm_mode={norm_mode!r}, expected {expected!r} for is_adc={is_adc}")


def _decode_uint16_png(png_path: Path) -> NDArray[np.uint16]:
    """Decode one 2D lossless uint16 PNG file from disk."""
    raw_bytes = png_path.read_bytes()
    if not raw_bytes:
        raise ValueError(f"PNG file is empty: {png_path}")
    raw_buf = np.frombuffer(raw_bytes, dtype=np.uint8)
    decoded = cv2.imdecode(raw_buf, cv2.IMREAD_UNCHANGED)
    if decoded is None:
        raise ValueError(f"OpenCV failed to decode PNG file: {png_path}")
    if decoded.ndim != _EXPECTED_NDIM_2D or decoded.dtype != np.uint16:
        raise ValueError(f"Expected 2D uint16 PNG at {png_path}, found shape {decoded.shape}, dtype {decoded.dtype}")
    return np.asarray(decoded, dtype=np.uint16)


def _decode_uint8_png(png_path: Path, *, binary: bool) -> NDArray[np.uint8]:
    """Decode one 2D uint8 mask or parcellation label PNG file from disk."""
    raw_bytes = png_path.read_bytes()
    if not raw_bytes:
        raise ValueError(f"Mask PNG file is empty: {png_path}")
    raw_buf = np.frombuffer(raw_bytes, dtype=np.uint8)
    decoded = cv2.imdecode(raw_buf, cv2.IMREAD_UNCHANGED)
    if decoded is None:
        raise ValueError(f"OpenCV failed to decode mask PNG file: {png_path}")
    if decoded.ndim != _EXPECTED_NDIM_2D or decoded.dtype != np.uint8:
        raise ValueError(f"Expected 2D uint8 PNG at {png_path}, found shape {decoded.shape}, dtype {decoded.dtype}")
    if binary and not bool(np.all((decoded == 0) | (decoded == 1))):
        raise ValueError(f"Binary mask at {png_path} contains values outside {{0, 1}}")
    return np.asarray(decoded, dtype=np.uint8)


def _decode_uint16_to_float32(array_u16: NDArray[np.uint16], *, is_adc: bool) -> NDArray[np.float32]:
    """Invert uint16 PNG storage back to float32 intensity matching magnetic-procesing."""
    if array_u16.dtype != np.uint16:
        raise ValueError(f"Expected uint16 dtype, found {array_u16.dtype}")
    unit = array_u16.astype(np.float32) / np.float32(UINT16_MAX)
    if is_adc:
        result = (unit - np.float32(ADC_INVERSE_CENTER)) / np.float32(ADC_INVERSE_SCALE)
    else:
        result = unit * np.float32(ZSCORE_SCALE) + np.float32(ZSCORE_MIN)
    out = np.asarray(result, dtype=np.float32)
    if not bool(np.all(np.isfinite(out))):
        raise ValueError("Decoded float32 slice contains non-finite values")
    return out


def _resize_image_f32(image: NDArray[np.float32], image_size: int) -> NDArray[np.float32]:
    """Resize one 2D float32 slice to square image_size x image_size."""
    height, width = int(image.shape[0]), int(image.shape[1])
    if height == image_size and width == image_size:
        return image
    interpolation = cv2.INTER_AREA if max(height, width) > image_size else cv2.INTER_LINEAR
    resized       = np.asarray(cv2.resize(image, (image_size, image_size), interpolation=interpolation), dtype=np.float32)
    if not bool(np.all(np.isfinite(resized))):
        raise ValueError("Resized float32 slice contains non-finite values")
    return resized


def _resize_label_u8(label: NDArray[np.uint8], image_size: int) -> NDArray[np.uint8]:
    """Resize one 2D uint8 mask or parcellation map with nearest-neighbor sampling."""
    height, width = int(label.shape[0]), int(label.shape[1])
    if height == image_size and width == image_size:
        return label
    resized = np.asarray(cv2.resize(label, (image_size, image_size), interpolation=cv2.INTER_NEAREST), dtype=np.uint8)
    return resized


def _load_slice_f32(png_path: Path, *, is_adc: bool, image_size: int) -> NDArray[np.float32]:
    """Decode, invert, and resize one uint16 MRI slice PNG to float32."""
    slice_u16 = _decode_uint16_png(png_path)
    slice_f32 = _decode_uint16_to_float32(slice_u16, is_adc=is_adc)
    return _resize_image_f32(slice_f32, image_size)


def _validate_eval_args(backbone: DinoVisionTransformer, image_size: int, batch_size: int) -> None:
    """Validate resolution bounds, patch alignment, and batch size for evaluation."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, found {batch_size}")
    if not (MIN_IMAGE_SIZE <= image_size <= MAX_IMAGE_SIZE):
        raise ValueError(f"image_size {image_size} is outside [{MIN_IMAGE_SIZE}, {MAX_IMAGE_SIZE}]")
    patch_size = int(backbone.patch_size)
    if image_size % patch_size != 0:
        raise ValueError(f"image_size {image_size} is not divisible by patch_size {patch_size}")


def _extract_features(
    backbone  : DinoVisionTransformer,
    images_hw : Sequence[NDArray[np.float32]],
    *,
    device     : torch.device | str,
    batch_size : int,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Extract final-block patch maps and CLS tokens in batches without gradients."""
    if not images_hw:
        raise ValueError("images_hw is empty")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, found {batch_size}")

    stacked        = np.stack(images_hw, axis=0)[:, np.newaxis, :, :].astype(np.float32, copy=False)
    target_device  = torch.device(device)
    last_layer_idx = int(backbone.n_blocks) - 1
    patch_chunks : list[NDArray[np.float32]] = []
    cls_chunks   : list[NDArray[np.float32]] = []

    with torch.inference_mode():
        for start in range(0, int(stacked.shape[0]), batch_size):
            batch_np     = stacked[start : start + batch_size]
            batch_tensor = torch.from_numpy(batch_np).to(device=target_device, dtype=torch.float32)
            outputs = extract_multilayer_features(
                backbone,
                batch_tensor,
                layer_indices = (last_layer_idx,),
                norm          = True,
            )
            patch_map, cls_token = outputs[0]
            if not bool(torch.all(torch.isfinite(patch_map))) or not bool(torch.all(torch.isfinite(cls_token))):
                raise ValueError("Backbone produced non-finite features during live evaluation")
            patch_chunks.append(patch_map.detach().to(device="cpu", dtype=torch.float32).numpy())
            cls_chunks.append(cls_token.detach().to(device="cpu", dtype=torch.float32).numpy())

    return np.concatenate(patch_chunks, axis=0), np.concatenate(cls_chunks, axis=0)


def _apply_value_clip(image: NDArray[np.float32], *, is_adc: bool) -> NDArray[np.float32]:
    """Clamp one corrupted slice to the valid domain for its normalization branch."""
    low  = ADC_MIN_VALUE if is_adc else ZSCORE_MIN
    high = ADC_MAX_VALUE if is_adc else ZSCORE_MAX
    return np.asarray(np.clip(image, low, high), dtype=np.float32)


def _apply_gibbs_ringing(image: NDArray[np.float32], *, is_adc: bool) -> NDArray[np.float32]:
    """Apply deterministic outer k-space truncation to induce Gibbs ringing."""
    height, width = int(image.shape[0]), int(image.shape[1])
    kspace = np.fft.fftshift(np.fft.fft2(image.astype(np.float64)))
    keep_h = max(1, round(height * _GIBBS_CENTER_FRACTION))
    keep_w = max(1, round(width * _GIBBS_CENTER_FRACTION))
    h0     = (height - keep_h) // 2
    w0     = (width - keep_w) // 2
    masked = np.zeros_like(kspace)
    masked[h0 : h0 + keep_h, w0 : w0 + keep_w] = kspace[h0 : h0 + keep_h, w0 : w0 + keep_w]
    recon = np.real(np.fft.ifft2(np.fft.ifftshift(masked)))
    return _apply_value_clip(recon.astype(np.float32), is_adc=is_adc)


def _apply_rician_noise(
    image: NDArray[np.float32],
    *,
    is_adc : bool,
    rng    : np.random.Generator,
) -> NDArray[np.float32]:
    """Apply seeded Rician magnitude noise relative to the branch intensity floor."""
    floor      = float(ADC_MIN_VALUE if is_adc else ZSCORE_MIN)
    sigma      = float(AUG_ADC_NOISE_STD_MAX if is_adc else AUG_QUAL_NOISE_STD_MAX)
    shifted    = np.maximum(image.astype(np.float64) - floor, 0.0)
    noise_real = rng.normal(loc=0.0, scale=sigma, size=image.shape)
    noise_imag = rng.normal(loc=0.0, scale=sigma, size=image.shape)
    corrupted  = np.sqrt((shifted + noise_real) ** 2 + noise_imag**2) + floor
    return _apply_value_clip(corrupted.astype(np.float32), is_adc=is_adc)


def _apply_motion_ghosting(
    image: NDArray[np.float32],
    *,
    is_adc : bool,
    rng    : np.random.Generator,
) -> NDArray[np.float32]:
    """Apply seeded alternating k-space phase perturbation to simulate motion ghosting."""
    height        = int(image.shape[0])
    kspace        = np.fft.fftshift(np.fft.fft2(image.astype(np.float64)))
    phase_offsets = rng.uniform(low=-_MOTION_PHASE_SCALE, high=_MOTION_PHASE_SCALE, size=(height // 2,))
    corrupted     = kspace.copy()
    corrupted[1 : 1 + 2 * phase_offsets.shape[0] : 2, :] *= np.exp(1j * phase_offsets[:, np.newaxis])
    recon = np.real(np.fft.ifft2(np.fft.ifftshift(corrupted)))
    return _apply_value_clip(recon.astype(np.float32), is_adc=is_adc)


def _apply_lowres_blur(image: NDArray[np.float32], *, is_adc: bool) -> NDArray[np.float32]:
    """Downsample to low-resolution target width and upsample back to original shape."""
    height, width = int(image.shape[0]), int(image.shape[1])
    low_side = min(AUG_LOWRES_TARGET_SIZE, height, width)
    down     = cv2.resize(image, (low_side, low_side), interpolation=cv2.INTER_AREA)
    up       = cv2.resize(down, (width, height), interpolation=cv2.INTER_LINEAR)
    return _apply_value_clip(np.asarray(up, dtype=np.float32), is_adc=is_adc)


def _apply_corruption(
    image           : NDArray[np.float32],
    corruption_name : str,
    *,
    is_adc : bool,
    rng    : np.random.Generator,
) -> NDArray[np.float32]:
    """Apply one named deterministic MRI physics corruption."""
    if corruption_name == "gibbs_ringing":
        return _apply_gibbs_ringing(image, is_adc=is_adc)
    if corruption_name == "rician_noise":
        return _apply_rician_noise(image, is_adc=is_adc, rng=rng)
    if corruption_name == "motion_ghosting":
        return _apply_motion_ghosting(image, is_adc=is_adc, rng=rng)
    if corruption_name == "lowres_blur":
        return _apply_lowres_blur(image, is_adc=is_adc)
    raise ValueError(f"Unknown corruption name: {corruption_name!r}")


def _write_json_atomic(path: Path, payload: Mapping[str, object]) -> None:
    """Write a JSON document atomically via a temporary sibling file and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f"{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _write_png_atomic(path: Path, image: Image.Image) -> None:
    """Write a PNG image atomically via a temporary sibling file and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f"{path.name}.", suffix=".png.tmp", dir=str(path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        image.save(tmp_path, format="PNG")
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def compute_rankme(
    embeddings: NDArray[np.float32] | torch.Tensor,
    *,
    eps: float = EVAL_RANKME_EPS,
) -> float:
    """Compute effective rank exp(-sum p_i log p_i) from singular values.

    Raises:
        ValueError: Input is empty, non-2D, non-finite, or eps is not positive finite.
    """
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"eps must be finite and positive, found {eps}")
    mat             = _to_numpy_2d_float64(embeddings, "embeddings")
    singular_values = np.linalg.svd(mat, compute_uv=False)
    total           = float(np.sum(singular_values))
    if not math.isfinite(total):
        raise ValueError("Singular value sum is non-finite")
    if total <= 0.0:
        return 0.0
    probs          = singular_values / total
    positive_probs = probs[probs > 0.0]
    entropy        = -float(np.sum(positive_probs * np.log(positive_probs + eps)))
    rank           = float(math.exp(entropy))
    if not math.isfinite(rank):
        raise ValueError(f"Computed RankMe is non-finite: {rank}")
    return max(0.0, rank)


def compute_linear_cka(
    x : NDArray[np.float32] | torch.Tensor,
    y : NDArray[np.float32] | torch.Tensor,
    *,
    eps: float = EVAL_CKA_EPS,
) -> float:
    """Compute centered linear CKA similarity in [0, 1] between two feature matrices.

    Raises:
        ValueError: Inputs are empty, non-2D, non-finite, have mismatched rows, or invalid eps.
    """
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"eps must be finite and positive, found {eps}")
    x_mat = _to_numpy_2d_float64(x, "x")
    y_mat = _to_numpy_2d_float64(y, "y")
    if x_mat.shape[0] != y_mat.shape[0]:
        raise ValueError(f"Row count mismatch between x ({x_mat.shape[0]}) and y ({y_mat.shape[0]})")

    x_centered = x_mat - np.mean(x_mat, axis=0, keepdims=True)
    y_centered = y_mat - np.mean(y_mat, axis=0, keepdims=True)
    cross      = x_centered.T @ y_centered
    gram_x     = x_centered.T @ x_centered
    gram_y     = y_centered.T @ y_centered
    num        = float(np.sum(cross * cross))
    norm_x     = float(np.sum(gram_x * gram_x))
    norm_y     = float(np.sum(gram_y * gram_y))
    denom      = math.sqrt(norm_x * norm_y)
    if not math.isfinite(num) or not math.isfinite(denom):
        raise ValueError("Linear CKA intermediate norm is non-finite")
    if denom <= eps:
        return 0.0
    score = float(np.clip(num / denom, 0.0, 1.0))
    return score


def fit_and_score_linear_probe(
    x_fit  : NDArray[np.float32] | torch.Tensor,
    y_fit  : Sequence[str] | Sequence[int],
    x_eval : NDArray[np.float32] | torch.Tensor,
    y_eval : Sequence[str] | Sequence[int],
    *,
    seed: int = EVAL_PROBE_SEED,
) -> float | None:
    """Fit a standardized logistic regression probe and score overlapping eval accuracy.

    Returns None when either split is empty, fewer than two unique classes exist in
    y_fit or y_eval, or y_fit and y_eval share no overlapping class labels. Evaluation
    scores standard accuracy across y_eval rows whose labels appear in y_fit.
    """
    fit_mat  = _to_optional_2d_float64(x_fit, "x_fit")
    eval_mat = _to_optional_2d_float64(x_eval, "x_eval")
    if fit_mat.shape[1] != eval_mat.shape[1]:
        raise ValueError(f"Feature dimension mismatch: x_fit has {fit_mat.shape[1]}, x_eval has {eval_mat.shape[1]}")
    if fit_mat.shape[0] != len(y_fit):
        raise ValueError(f"Row mismatch: x_fit has {fit_mat.shape[0]} rows, y_fit has {len(y_fit)} labels")
    if eval_mat.shape[0] != len(y_eval):
        raise ValueError(f"Row mismatch: x_eval has {eval_mat.shape[0]} rows, y_eval has {len(y_eval)} labels")

    if fit_mat.shape[0] == 0 or eval_mat.shape[0] == 0:
        return None
    fit_classes  = set(y_fit)
    eval_classes = set(y_eval)
    if len(fit_classes) < _MIN_PROBE_CLASSES or len(eval_classes) < _MIN_PROBE_CLASSES:
        return None
    overlap = fit_classes & eval_classes
    if not overlap:
        return None

    eval_indices = [idx for idx, label in enumerate(y_eval) if label in fit_classes]
    if not eval_indices:
        return None
    eval_mat_valid = eval_mat[eval_indices]
    y_eval_valid   = np.asarray([y_eval[idx] for idx in eval_indices])
    y_fit_arr      = np.asarray(list(y_fit))

    scaler        = StandardScaler()
    x_fit_scaled  = scaler.fit_transform(fit_mat)
    x_eval_scaled = scaler.transform(eval_mat_valid)

    clf = LogisticRegression(max_iter=_PROBE_MAX_ITER, random_state=seed)
    clf.fit(x_fit_scaled, y_fit_arr)
    preds = clf.predict(x_eval_scaled)
    acc   = float(np.mean(preds == y_eval_valid))
    if not math.isfinite(acc):
        raise ValueError(f"Linear probe accuracy is non-finite: {acc}")
    return acc


def compute_1nn_accuracy(
    x_fit  : NDArray[np.float32] | torch.Tensor,
    y_fit  : Sequence[str] | Sequence[int],
    x_eval : NDArray[np.float32] | torch.Tensor,
    y_eval : Sequence[str] | Sequence[int],
) -> float | None:
    """Compute L2-normalized cosine 1-NN accuracy from probe_fit to probe_eval.

    Returns None when either split has zero rows.
    """
    fit_mat  = _to_optional_2d_float64(x_fit, "x_fit")
    eval_mat = _to_optional_2d_float64(x_eval, "x_eval")
    if fit_mat.shape[1] != eval_mat.shape[1]:
        raise ValueError(f"Feature dimension mismatch: x_fit has {fit_mat.shape[1]}, x_eval has {eval_mat.shape[1]}")
    if fit_mat.shape[0] != len(y_fit):
        raise ValueError(f"Row mismatch: x_fit has {fit_mat.shape[0]} rows, y_fit has {len(y_fit)} labels")
    if eval_mat.shape[0] != len(y_eval):
        raise ValueError(f"Row mismatch: x_eval has {eval_mat.shape[0]} rows, y_eval has {len(y_eval)} labels")

    if fit_mat.shape[0] == 0 or eval_mat.shape[0] == 0:
        return None
    fit_norm  = _l2_normalize_rows(fit_mat)
    eval_norm = _l2_normalize_rows(eval_mat)
    sim       = eval_norm @ fit_norm.T
    nearest   = np.argmax(sim, axis=1)
    correct   = sum(1 for eval_idx, fit_idx in enumerate(nearest) if y_fit[int(fit_idx)] == y_eval[eval_idx])
    acc       = float(correct) / float(eval_mat.shape[0])
    if not math.isfinite(acc):
        raise ValueError(f"1-NN accuracy is non-finite: {acc}")
    return acc


def _score_healthy_only_probe(
    embeddings   : NDArray[np.float32],
    labels       : Sequence[str | None],
    is_pathology : Sequence[bool],
    split_halves : Sequence[str],
    *,
    seed: int,
) -> float | None:
    """Fit and score a linear probe strictly on non-pathology rows with present labels."""
    fit_indices  : list[int] = []
    fit_labels   : list[str] = []
    eval_indices : list[int] = []
    eval_labels  : list[str] = []

    for idx, (label, path_flag, split) in enumerate(zip(labels, is_pathology, split_halves, strict=True)):
        if path_flag or label is None:
            continue
        if split == _SPLIT_FIT:
            fit_indices.append(idx)
            fit_labels.append(label)
        elif split == _SPLIT_EVAL:
            eval_indices.append(idx)
            eval_labels.append(label)

    if not fit_indices or not eval_indices:
        return None
    return fit_and_score_linear_probe(
        embeddings[fit_indices],
        fit_labels,
        embeddings[eval_indices],
        eval_labels,
        seed=seed,
    )


def evaluate_pillar1_and_5(
    backbone     : DinoVisionTransformer,
    val_pack_dir : Path,
    *,
    device     : torch.device | str = "cpu",
    image_size : int                = PHASE1_GLOBAL_SIZE,
    batch_size : int                = 8,
    seed       : int                = EVAL_PROBE_SEED,
) -> Pillar1And5Metrics:
    """Evaluate Pillar 1 representation geometry and Pillar 5 healthy-only invariance probes."""
    _validate_eval_args(backbone, image_size, batch_size)
    pillar_dir, entries = _load_pillar_manifest(val_pack_dir, VAL_PACK_PILLAR1_5_DIRNAME)
    if not entries:
        return Pillar1And5Metrics(
            per_seq_rankme    = {},
            seq_1nn_acc       = None,
            seq_linear_acc    = None,
            plane_linear_acc  = None,
            vendor_linear_acc = None,
            field_linear_acc  = None,
        )

    images_hw    : list[NDArray[np.float32]] = []
    seqs         : list[str]                 = []
    planes       : list[str]                 = []
    vendors      : list[str | None]          = []
    fields       : list[str | None]          = []
    is_pathology : list[bool]                = []
    split_halves : list[str]                 = []

    for idx, entry in enumerate(entries):
        ctx       = f"pillar1_5_probes[{idx}]"
        relpath   = _require_str(entry, "image_relpath", ctx)
        seq       = _require_str(entry, "seq", ctx)
        plane     = _require_str(entry, "plane", ctx)
        is_adc    = _require_bool(entry, "is_adc", ctx)
        norm_mode = _require_str(entry, "norm_mode", ctx)
        _validate_norm_mode(norm_mode, is_adc, ctx)
        path_flag    = _require_bool(entry, "is_pathology", ctx)
        vendor       = _read_optional_str(entry, "manufacturer_clean", ctx)
        field_bucket = _read_optional_str(entry, "field_strength_bucket", ctx)
        split_half   = _require_split_half(entry, ctx)

        img_path = _resolve_relative_path(pillar_dir, relpath, ctx)
        images_hw.append(_load_slice_f32(img_path, is_adc=is_adc, image_size=image_size))
        seqs.append(seq)
        planes.append(plane)
        vendors.append(vendor)
        fields.append(field_bucket)
        is_pathology.append(path_flag)
        split_halves.append(split_half)

    _patch_maps, cls_tokens = _extract_features(backbone, images_hw, device=device, batch_size=batch_size)

    by_seq: dict[str, list[int]] = {}
    for idx, seq in enumerate(seqs):
        by_seq.setdefault(seq, []).append(idx)
    per_seq_rankme = {seq: compute_rankme(cls_tokens[indices]) for seq, indices in sorted(by_seq.items())}

    fit_idx  = [idx for idx, split in enumerate(split_halves) if split == _SPLIT_FIT]
    eval_idx = [idx for idx, split in enumerate(split_halves) if split == _SPLIT_EVAL]
    x_fit    = cls_tokens[fit_idx] if fit_idx else np.empty((0, cls_tokens.shape[1]), dtype=np.float32)
    x_eval   = cls_tokens[eval_idx] if eval_idx else np.empty((0, cls_tokens.shape[1]), dtype=np.float32)

    seq_fit    = [seqs[idx] for idx in fit_idx]
    seq_eval   = [seqs[idx] for idx in eval_idx]
    plane_fit  = [planes[idx] for idx in fit_idx]
    plane_eval = [planes[idx] for idx in eval_idx]

    return Pillar1And5Metrics(
        per_seq_rankme    = per_seq_rankme,
        seq_1nn_acc       = compute_1nn_accuracy(x_fit, seq_fit, x_eval, seq_eval),
        seq_linear_acc    = fit_and_score_linear_probe(x_fit, seq_fit, x_eval, seq_eval, seed=seed),
        plane_linear_acc  = fit_and_score_linear_probe(x_fit, plane_fit, x_eval, plane_eval, seed=seed),
        vendor_linear_acc = _score_healthy_only_probe(cls_tokens, vendors, is_pathology, split_halves, seed=seed),
        field_linear_acc  = _score_healthy_only_probe(cls_tokens, fields, is_pathology, split_halves, seed=seed),
    )


def _evaluate_pillar2_per_plane(
    backbone     : DinoVisionTransformer,
    val_pack_dir : Path,
    *,
    device     : torch.device | str = "cpu",
    image_size : int                = PHASE1_GLOBAL_SIZE,
    batch_size : int                = 8,
) -> dict[str, float]:
    """Compute mean Spearman correlation per plane between slice separation and embedding distance."""
    _validate_eval_args(backbone, image_size, batch_size)
    pillar_dir, entries = _load_pillar_manifest(val_pack_dir, VAL_PACK_PILLAR2_DIRNAME)
    if not entries:
        return {}

    per_plane_scores: dict[str, list[float]] = {plane: [] for plane in PLANES}

    for idx, entry in enumerate(entries):
        ctx   = f"pillar2_continuity[{idx}]"
        seq   = _require_str(entry, "seq", ctx).strip().upper()
        plane = _require_str(entry, "plane", ctx)
        if plane not in PLANES:
            raise ValueError(f"{ctx}['plane'] is invalid: {plane!r}")
        raw_slices = _require_json_list(entry["slices"], f"{ctx}['slices']")
        if len(raw_slices) < _MIN_CONTINUITY_SLICES:
            continue

        is_adc = seq in ADC_SEQUENCES
        parsed_slices: list[tuple[float, str]] = []
        for s_idx, raw_slice in enumerate(raw_slices):
            s_ctx    = f"{ctx}.slices[{s_idx}]"
            s_obj    = _require_json_dict(raw_slice, s_ctx)
            coord_mm = _require_float(s_obj, "physical_coord_mm", s_ctx)
            relpath  = _require_str(s_obj, "image_relpath", s_ctx)
            parsed_slices.append((coord_mm, relpath))
        parsed_slices.sort(key=lambda item: item[0])

        images_hw = [
            _load_slice_f32(_resolve_relative_path(pillar_dir, relpath, ctx), is_adc=is_adc, image_size=image_size)
            for _coord, relpath in parsed_slices
        ]
        _patch_maps, cls_tokens = _extract_features(backbone, images_hw, device=device, batch_size=batch_size)
        normed       = _l2_normalize_rows(cls_tokens.astype(np.float64))
        center_idx   = len(parsed_slices) // 2
        center_coord = parsed_slices[center_idx][0]
        center_vec   = normed[center_idx]

        phys_dists = np.asarray([abs(coord - center_coord) for coord, _rel in parsed_slices], dtype=np.float64)
        emb_dists  = np.asarray([1.0 - float(np.dot(vec, center_vec)) for vec in normed], dtype=np.float64)
        if float(np.std(phys_dists)) == 0.0 or float(np.std(emb_dists)) == 0.0:
            continue

        stat_result = spearmanr(phys_dists, emb_dists)
        rho         = float(stat_result.statistic)
        if math.isfinite(rho):
            per_plane_scores[plane].append(rho)

    summary: dict[str, float] = {}
    for plane in PLANES:
        scores = per_plane_scores[plane]
        if scores:
            summary[plane] = float(np.mean(scores))
    return summary


def evaluate_pillar2_continuity(
    backbone     : DinoVisionTransformer,
    val_pack_dir : Path,
    *,
    device     : torch.device | str = "cpu",
    image_size : int                = PHASE1_GLOBAL_SIZE,
    batch_size : int                = 8,
) -> float | None:
    """Compute mean 3-axis Spearman correlation across Pillar 2 continuity stacks."""
    per_plane = _evaluate_pillar2_per_plane(
        backbone,
        val_pack_dir,
        device     = device,
        image_size = image_size,
        batch_size = batch_size,
    )
    if not per_plane:
        return None
    mean_rho = float(np.mean(list(per_plane.values())))
    if not math.isfinite(mean_rho):
        raise ValueError(f"Mean Pillar 2 Spearman correlation is non-finite: {mean_rho}")
    return mean_rho


def evaluate_pillar3_cka(
    backbone     : DinoVisionTransformer,
    val_pack_dir : Path,
    *,
    device     : torch.device | str = "cpu",
    image_size : int                = PHASE1_GLOBAL_SIZE,
    batch_size : int                = 8,
    seed       : int                = EVAL_PROBE_SEED,
) -> float | None:
    """Compute mean linear CKA between clean and deterministically corrupted Pillar 3 slices."""
    _validate_eval_args(backbone, image_size, batch_size)
    pillar_dir, entries = _load_pillar_manifest(val_pack_dir, VAL_PACK_PILLAR3_DIRNAME)
    if len(entries) < _MIN_CKA_SAMPLES:
        return None

    clean_images : list[NDArray[np.float32]] = []
    adc_flags    : list[bool]                = []
    slice_seeds  : list[int]                 = []

    for idx, entry in enumerate(entries):
        ctx       = f"pillar3_cka[{idx}]"
        relpath   = _require_str(entry, "image_relpath", ctx)
        is_adc    = _require_bool(entry, "is_adc", ctx)
        norm_mode = _require_str(entry, "norm_mode", ctx)
        _validate_norm_mode(norm_mode, is_adc, ctx)
        corruption_seed = _require_int(entry, "corruption_seed", ctx)

        img_path = _resolve_relative_path(pillar_dir, relpath, ctx)
        clean_images.append(_load_slice_f32(img_path, is_adc=is_adc, image_size=image_size))
        adc_flags.append(is_adc)
        slice_seeds.append(corruption_seed)

    _clean_patches, clean_cls = _extract_features(backbone, clean_images, device=device, batch_size=batch_size)

    cka_scores: list[float] = []
    for corr_name in _CORRUPTION_NAMES:
        offset = _CORRUPTION_SEED_OFFSETS[corr_name]
        corrupt_images: list[NDArray[np.float32]] = []
        for image, is_adc, entry_seed in zip(clean_images, adc_flags, slice_seeds, strict=True):
            rng = np.random.default_rng(entry_seed + seed + offset)
            corrupt_images.append(_apply_corruption(image, corr_name, is_adc=is_adc, rng=rng))
        _corr_patches, corr_cls = _extract_features(backbone, corrupt_images, device=device, batch_size=batch_size)
        score = compute_linear_cka(clean_cls, corr_cls)
        if math.isfinite(score):
            cka_scores.append(score)

    if not cka_scores:
        return None
    return float(np.mean(cka_scores))


def _compute_patch_mask_overlap(
    strip_mask_u8: NDArray[np.uint8], patch_grid_hw: tuple[int, int]
) -> NDArray[np.float64]:
    """Compute foreground mask fraction inside every spatial patch cell."""
    grid_h, grid_w = patch_grid_hw
    patch_h  = int(strip_mask_u8.shape[0]) // grid_h
    patch_w  = int(strip_mask_u8.shape[1]) // grid_w
    reshaped = strip_mask_u8.reshape(grid_h, patch_h, grid_w, patch_w)
    return np.asarray(reshaped.mean(axis=(1, 3)), dtype=np.float64)


def _compute_patch_majority_labels(seg_u8: NDArray[np.uint8], patch_grid_hw: tuple[int, int]) -> NDArray[np.int64]:
    """Assign each spatial patch cell the majority uint8 parcellation label ID."""
    grid_h, grid_w = patch_grid_hw
    patch_h  = int(seg_u8.shape[0]) // grid_h
    patch_w  = int(seg_u8.shape[1]) // grid_w
    majority = np.zeros((grid_h, grid_w), dtype=np.int64)
    for row in range(grid_h):
        r0 = row * patch_h
        for col in range(grid_w):
            c0     = col * patch_w
            block  = seg_u8[r0 : r0 + patch_h, c0 : c0 + patch_w].ravel()
            counts = np.bincount(block)
            majority[row, col] = int(np.argmax(counts))
    return majority


def _compute_twin_recall_at_1(
    raw_cls      : NDArray[np.float32],
    strip_cls    : NDArray[np.float32],
    split_halves : Sequence[str],
) -> float | None:
    """Compute Recall@1 across matched raw and skull-stripped twin CLS embeddings."""
    eval_indices = [idx for idx, split in enumerate(split_halves) if split == _SPLIT_EVAL]
    if len(eval_indices) >= _MIN_RECALL_PAIRS:
        raw_sub   = raw_cls[eval_indices]
        strip_sub = strip_cls[eval_indices]
    elif raw_cls.shape[0] >= _MIN_RECALL_PAIRS:
        raw_sub   = raw_cls
        strip_sub = strip_cls
    else:
        return None

    raw_norm   = _l2_normalize_rows(raw_sub.astype(np.float64))
    strip_norm = _l2_normalize_rows(strip_sub.astype(np.float64))
    sim        = raw_norm @ strip_norm.T
    matches    = np.argmax(sim, axis=1) == np.arange(raw_norm.shape[0])
    return float(np.mean(matches))


def _compute_synthseg_macro_dice(
    raw_patches  : NDArray[np.float32],
    seg_maps_u8  : Sequence[NDArray[np.uint8]],
    split_halves : Sequence[str],
    *,
    seed: int,
) -> float | None:
    """Fit a frozen linear patch classifier on probe_fit and return non-background macro Dice."""
    grid_hw = (int(raw_patches.shape[2]), int(raw_patches.shape[3]))
    fit_tokens  : list[NDArray[np.float32]] = []
    fit_labels  : list[int]                 = []
    eval_tokens : list[NDArray[np.float32]] = []
    eval_labels : list[int]                 = []

    for idx, (seg_u8, split) in enumerate(zip(seg_maps_u8, split_halves, strict=True)):
        majority  = _compute_patch_majority_labels(seg_u8, grid_hw)
        patch_chw = raw_patches[idx]
        for row in range(grid_hw[0]):
            for col in range(grid_hw[1]):
                label = int(majority[row, col])
                if label == _BACKGROUND_LABEL_ID:
                    continue
                token = patch_chw[:, row, col]
                if split == _SPLIT_FIT:
                    fit_tokens.append(token)
                    fit_labels.append(label)
                elif split == _SPLIT_EVAL:
                    eval_tokens.append(token)
                    eval_labels.append(label)

    if not fit_tokens or not eval_tokens:
        return None
    fit_classes  = set(fit_labels)
    eval_classes = set(eval_labels)
    if len(fit_classes) < _MIN_PROBE_CLASSES or not (fit_classes & eval_classes):
        return None

    x_fit  = np.stack(fit_tokens, axis=0).astype(np.float64)
    x_eval = np.stack(eval_tokens, axis=0).astype(np.float64)
    y_fit  = np.asarray(fit_labels, dtype=np.int64)
    y_eval = np.asarray(eval_labels, dtype=np.int64)

    scaler        = StandardScaler()
    x_fit_scaled  = scaler.fit_transform(x_fit)
    x_eval_scaled = scaler.transform(x_eval)

    clf = LogisticRegression(max_iter=_PROBE_MAX_ITER, random_state=seed)
    clf.fit(x_fit_scaled, y_fit)
    preds = np.asarray(clf.predict(x_eval_scaled), dtype=np.int64)

    dices: list[float] = []
    for class_id in sorted(eval_classes):
        pred_mask = preds == class_id
        true_mask = y_eval == class_id
        denom     = int(np.sum(pred_mask) + np.sum(true_mask))
        tp        = int(np.sum(pred_mask & true_mask))
        dices.append((2.0 * float(tp)) / float(denom))

    macro_dice = float(np.mean(dices))
    if not math.isfinite(macro_dice):
        raise ValueError(f"SynthSeg macro Dice is non-finite: {macro_dice}")
    return macro_dice


def evaluate_pillar4_synth_twins(
    backbone     : DinoVisionTransformer,
    val_pack_dir : Path,
    *,
    device     : torch.device | str = "cpu",
    image_size : int                = PHASE1_GLOBAL_SIZE,
    batch_size : int                = 8,
    seed       : int                = EVAL_PROBE_SEED,
) -> tuple[float | None, float | None, float | None]:
    """Evaluate brain-interior twin patch cosine, twin Recall@1, and SynthSeg macro Dice."""
    _validate_eval_args(backbone, image_size, batch_size)
    pillar_dir, entries = _load_pillar_manifest(val_pack_dir, VAL_PACK_PILLAR4_DIRNAME)
    if not entries:
        return None, None, None

    raw_images   : list[NDArray[np.float32]] = []
    strip_images : list[NDArray[np.float32]] = []
    strip_masks  : list[NDArray[np.uint8]]   = []
    seg_maps     : list[NDArray[np.uint8]]   = []
    split_halves : list[str]                 = []

    for idx, entry in enumerate(entries):
        ctx       = f"pillar4_synth_twins[{idx}]"
        raw_rel   = _require_str(entry, "raw_relpath", ctx)
        strip_rel = _require_str(entry, "strip_relpath", ctx)
        seg_rel   = _require_str(entry, "seg_relpath", ctx)
        is_adc    = _require_bool(entry, "is_adc", ctx)
        norm_mode = _require_str(entry, "norm_mode", ctx)
        _validate_norm_mode(norm_mode, is_adc, ctx)
        split_half = _require_split_half(entry, ctx)

        raw_path   = _resolve_relative_path(pillar_dir, raw_rel, ctx)
        strip_path = _resolve_relative_path(pillar_dir, strip_rel, ctx)
        seg_path   = _resolve_relative_path(pillar_dir, seg_rel, ctx)

        raw_f32  = _decode_uint16_to_float32(_decode_uint16_png(raw_path), is_adc=is_adc)
        strip_u8 = _decode_uint8_png(strip_path, binary=True)
        seg_u8   = _decode_uint8_png(seg_path, binary=False)
        if raw_f32.shape != strip_u8.shape or raw_f32.shape != seg_u8.shape:
            raise ValueError(f"{ctx} shape mismatch: raw={raw_f32.shape}, strip={strip_u8.shape}, seg={seg_u8.shape}")

        bg_val       = np.float32(ADC_BG_VALUE if is_adc else ZSCORE_MIN)
        stripped_f32 = raw_f32.copy()
        stripped_f32[strip_u8 == 0] = bg_val

        raw_images.append(_resize_image_f32(raw_f32, image_size))
        strip_images.append(_resize_image_f32(stripped_f32, image_size))
        strip_masks.append(_resize_label_u8(strip_u8, image_size))
        seg_maps.append(_resize_label_u8(seg_u8, image_size))
        split_halves.append(split_half)

    raw_patches, raw_cls = _extract_features(backbone, raw_images, device=device, batch_size=batch_size)
    strip_patches, strip_cls = _extract_features(backbone, strip_images, device=device, batch_size=batch_size)

    grid_hw = (int(raw_patches.shape[2]), int(raw_patches.shape[3]))
    cosine_values: list[float] = []
    for idx, strip_mask in enumerate(strip_masks):
        overlap   = _compute_patch_mask_overlap(strip_mask, grid_hw)
        keep_mask = overlap >= EVAL_PATCH_COSINE_MIN_OVERLAP
        if not bool(np.any(keep_mask)):
            continue
        raw_vecs   = raw_patches[idx][:, keep_mask].T.astype(np.float64)
        strip_vecs = strip_patches[idx][:, keep_mask].T.astype(np.float64)
        raw_norm   = _l2_normalize_rows(raw_vecs)
        strip_norm = _l2_normalize_rows(strip_vecs)
        cos_scores = np.sum(raw_norm * strip_norm, axis=1)
        cosine_values.extend(float(val) for val in cos_scores if math.isfinite(float(val)))

    twin_patch_cosine   = float(np.mean(cosine_values)) if cosine_values else None
    twin_recall_at_1    = _compute_twin_recall_at_1(raw_cls, strip_cls, split_halves)
    synthseg_macro_dice = _compute_synthseg_macro_dice(raw_patches, seg_maps, split_halves, seed=seed)
    return twin_patch_cosine, twin_recall_at_1, synthseg_macro_dice


def save_patch_pca_grid(
    backbone     : DinoVisionTransformer,
    val_pack_dir : Path,
    out_png_path : Path,
    *,
    device     : torch.device | str = "cpu",
    image_size : int                = PHASE1_GLOBAL_SIZE,
    max_images : int                = _PCA_DEFAULT_MAX_IMAGES,
    batch_size : int                = 8,
) -> Path:
    """Project patch tokens to 3-component PCA RGB tiles and write one PNG grid atomically."""
    _validate_eval_args(backbone, image_size, batch_size)
    if max_images < 1:
        raise ValueError(f"max_images must be >= 1, found {max_images}")

    pillar_dir, entries = _load_pillar_manifest(val_pack_dir, VAL_PACK_PILLAR1_5_DIRNAME)
    if not entries:
        raise ValueError("pillar1_5_probes manifest is empty; cannot save patch PCA grid")

    selected = entries[:max_images]
    images_hw: list[NDArray[np.float32]] = []
    for idx, entry in enumerate(selected):
        ctx       = f"pillar1_5_probes[{idx}]"
        relpath   = _require_str(entry, "image_relpath", ctx)
        is_adc    = _require_bool(entry, "is_adc", ctx)
        norm_mode = _require_str(entry, "norm_mode", ctx)
        _validate_norm_mode(norm_mode, is_adc, ctx)
        img_path = _resolve_relative_path(pillar_dir, relpath, ctx)
        images_hw.append(_load_slice_f32(img_path, is_adc=is_adc, image_size=image_size))

    patch_maps, _cls_tokens = _extract_features(backbone, images_hw, device=device, batch_size=batch_size)
    count, dim, grid_h, grid_w = (int(s) for s in patch_maps.shape)
    tokens   = np.transpose(patch_maps, (0, 2, 3, 1)).reshape(-1, dim).astype(np.float64)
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
        if span > _UNIT_NORM_EPS:
            projected[:, ch] = (col - low) / span
        else:
            projected[:, ch] = 0.0

    rgb_grid  = np.rint(np.clip(projected, 0.0, 1.0) * _UINT8_SCALE).astype(np.uint8)
    rgb_tiles = rgb_grid.reshape(count, grid_h, grid_w, _PCA_COMPONENTS)

    cols     = min(_PCA_MAX_COLS, count)
    rows     = math.ceil(count / cols)
    pad      = _PCA_TILE_PADDING_PX
    canvas_h = rows * image_size + (rows + 1) * pad
    canvas_w = cols * image_size + (cols + 1) * pad
    canvas   = np.zeros((canvas_h, canvas_w, _PCA_COMPONENTS), dtype=np.uint8)

    for idx in range(count):
        tile_row = idx // cols
        tile_col = idx % cols
        tile_img = Image.fromarray(rgb_tiles[idx], mode="RGB").resize(
            (image_size, image_size),
            resample=Image.Resampling.NEAREST,
        )
        y0 = pad + tile_row * (image_size + pad)
        x0 = pad + tile_col * (image_size + pad)
        canvas[y0 : y0 + image_size, x0 : x0 + image_size, :] = np.asarray(tile_img, dtype=np.uint8)

    _write_png_atomic(out_png_path, Image.fromarray(canvas, mode="RGB"))
    return out_png_path


def _serialize_report(report: LiveEvalReport) -> dict[str, object]:
    """Convert one LiveEvalReport into a JSON-serializable dictionary."""
    return {
        "step": report.step,
        "checkpoint_path": str(report.checkpoint_path),
        "zero_leakage_pass": report.zero_leakage_pass,
        "per_seq_rankme": dict(report.per_seq_rankme),
        "seq_1nn_acc": report.seq_1nn_acc,
        "seq_linear_acc": report.seq_linear_acc,
        "plane_linear_acc": report.plane_linear_acc,
        "vendor_linear_acc": report.vendor_linear_acc,
        "field_linear_acc": report.field_linear_acc,
        "continuity_spearman": dict(report.continuity_spearman),
        "cka_clean_vs_corrupt": report.cka_clean_vs_corrupt,
        "twin_patch_cosine": report.twin_patch_cosine,
        "twin_recall_at_1": report.twin_recall_at_1,
        "synthseg_macro_dice": report.synthseg_macro_dice,
        "pca_png_path": str(report.pca_png_path) if report.pca_png_path is not None else None,
        "elapsed_seconds": report.elapsed_seconds,
    }


def run_live_eval(
    backbone     : DinoVisionTransformer,
    val_pack_dir : Path,
    output_dir   : Path,
    *,
    step            : int,
    checkpoint_path : str | None         = None,
    device          : torch.device | str = "cpu",
    image_size      : int                = PHASE1_GLOBAL_SIZE,
    batch_size      : int                = 8,
    seed            : int                = EVAL_PROBE_SEED,
) -> LiveEvalReport:
    """Execute Pillars 1 through 5 on val_pack, save report JSON and PCA PNG atomically.

    Toggles backbone to eval mode under torch.inference_mode() and restores the prior
    training flag upon exit.
    """
    if step < 0:
        raise ValueError(f"step must be >= 0, found {step}")
    _validate_eval_args(backbone, image_size, batch_size)
    top_manifest      = _load_top_manifest(val_pack_dir)
    zero_leakage_pass = _require_bool(top_manifest, "zero_leakage_pass", "val_pack manifest")

    start_time   = time.perf_counter()
    was_training = bool(backbone.training)
    backbone.eval()
    try:
        with torch.inference_mode():
            p15 = evaluate_pillar1_and_5(
                backbone,
                val_pack_dir,
                device     = device,
                image_size = image_size,
                batch_size = batch_size,
                seed       = seed,
            )
            continuity_map = _evaluate_pillar2_per_plane(
                backbone,
                val_pack_dir,
                device     = device,
                image_size = image_size,
                batch_size = batch_size,
            )
            cka_score = evaluate_pillar3_cka(
                backbone,
                val_pack_dir,
                device     = device,
                image_size = image_size,
                batch_size = batch_size,
                seed       = seed,
            )
            twin_cosine, twin_recall, synthseg_dice = evaluate_pillar4_synth_twins(
                backbone,
                val_pack_dir,
                device     = device,
                image_size = image_size,
                batch_size = batch_size,
                seed       = seed,
            )
            pca_out_path = output_dir / f"patch_pca_step_{step:07d}.png"
            pca_png_path = save_patch_pca_grid(
                backbone,
                val_pack_dir,
                pca_out_path,
                device     = device,
                image_size = image_size,
                max_images = _PCA_DEFAULT_MAX_IMAGES,
                batch_size = batch_size,
            )
    finally:
        backbone.train(was_training)

    elapsed   = float(max(0.0, time.perf_counter() - start_time))
    ckpt_path = Path(checkpoint_path) if checkpoint_path is not None else Path(_UNCHECKPOINTED_LABEL)
    report = LiveEvalReport(
        step                 = step,
        checkpoint_path      = ckpt_path,
        zero_leakage_pass    = zero_leakage_pass,
        per_seq_rankme       = p15.per_seq_rankme,
        seq_1nn_acc          = p15.seq_1nn_acc,
        seq_linear_acc       = p15.seq_linear_acc,
        plane_linear_acc     = p15.plane_linear_acc,
        vendor_linear_acc    = p15.vendor_linear_acc,
        field_linear_acc     = p15.field_linear_acc,
        continuity_spearman  = continuity_map,
        cka_clean_vs_corrupt = cka_score,
        twin_patch_cosine    = twin_cosine,
        twin_recall_at_1     = twin_recall,
        synthseg_macro_dice  = synthseg_dice,
        pca_png_path         = pca_png_path,
        elapsed_seconds      = elapsed,
    )

    json_path = output_dir / f"live_eval_step_{step:07d}.json"
    _write_json_atomic(json_path, _serialize_report(report))
    return report
