"""Clean-Teacher and Corrupted-Student MRI physics augmentations."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

import numpy as np
import torch
from numpy.typing import NDArray
from torch.nn import functional

from dinov3.mri.constants import (
    ADC_BG_VALUE,
    ADC_MAX_VALUE,
    ADC_MIN_VALUE,
    ADC_SEQUENCES,
    AUG_ADC_NOISE_STD_MAX,
    AUG_BIAS_FIELD_PROB_STUDENT,
    AUG_GAMMA_MAX,
    AUG_GAMMA_MIN,
    AUG_GAMMA_PROB_STUDENT,
    AUG_GIBBS_PROB_STUDENT,
    AUG_HFLIP_PROB,
    AUG_LOWRES_BLUR_PROB_STUDENT,
    AUG_LOWRES_TARGET_SIZE,
    AUG_MOTION_PROB_STUDENT,
    AUG_QUAL_NOISE_STD_MAX,
    AUG_RICIAN_PROB_STUDENT,
    AUG_ROTATE_MAX_DEG,
    AUG_SKULL_STRIP_DROP_PROB,
    EVAL_PROBE_SEED,
    GLOBAL_CROP_SCALE_MAX,
    GLOBAL_CROP_SCALE_MIN,
    GLOBAL_CROPS_NUMBER,
    LOCAL_CROP_MAX_ATTEMPTS,
    LOCAL_CROP_MIN_FG_FRACTION,
    LOCAL_CROP_SCALE_MAX,
    LOCAL_CROP_SCALE_MIN,
    LOCAL_CROPS_NUMBER,
    MRI_IN_CHANS,
    NORM_MODE_ADC,
    PHASE1_GLOBAL_SIZE,
    PHASE1_LOCAL_SIZE,
    SAGITTAL_PLANE,
    ZSCORE_MAX,
    ZSCORE_MIN,
)
from dinov3.mri.schemas import DecodedMriSample, SliceMetadata

# Module-level physics corruption bounds (Source: Doc 03 Section 3 & Doc 06 Pillar 3, 2026-12-25)
_BIAS_COEFF_STD          : Final[float]           = 0.12
_BIAS_FIELD_MIN          : Final[float]           = 0.75
_BIAS_FIELD_MAX          : Final[float]           = 1.25
_GIBBS_TRUNC_FRAC_MIN    : Final[float]           = 0.35
_GIBBS_TRUNC_FRAC_MAX    : Final[float]           = 0.70
_GIBBS_ELLIPSE_PROB      : Final[float]           = 0.50
_MOTION_STRIDE_CHOICES   : Final[tuple[int, ...]] = (2, 3, 4)
_MOTION_ALPHA_MIN        : Final[float]           = 0.15
_MOTION_ALPHA_MAX        : Final[float]           = 0.45
_MOTION_PHASE_JITTER_STD : Final[float]           = 0.15
_RICIAN_MIN_FRAC         : Final[float]           = 0.25
_GAMMA_CONTRAST_MIN      : Final[float]           = 0.90
_GAMMA_CONTRAST_MAX      : Final[float]           = 1.10
_GAMMA_BRIGHTNESS_MAX    : Final[float]           = 0.05
_LOWRES_SMALL_FRAC_MIN   : Final[float]           = 0.45
_LOWRES_SMALL_FRAC_MAX   : Final[float]           = 0.75
_LOWRES_MIN_SIDE_LARGE   : Final[int]             = 16
_LOWRES_MIN_SIDE_TINY    : Final[int]             = 2
_CROP_ASPECT_MIN         : Final[float]           = 0.75
_CROP_ASPECT_MAX         : Final[float]           = 1.3333333333333333
_CROP_BOX_ATTEMPTS       : Final[int]             = 10
_FG_BG_EPS               : Final[float]           = 1e-3
_DEGREES_TO_RAD          : Final[float]           = math.pi / 180.0
_TWO_PI                  : Final[float]           = 2.0 * math.pi
_MID_NORM                : Final[float]           = 0.5


@dataclass(frozen=True, slots=True, eq=False)
class MriAugmentedSample:
    """Hold clean teacher views, corrupted student views, and slice metadata."""

    global_crops_teacher : tuple[torch.Tensor, ...]
    global_crops         : tuple[torch.Tensor, ...]
    local_crops          : tuple[torch.Tensor, ...]
    gram_teacher_crops   : tuple[torch.Tensor, ...] | None
    metadata             : SliceMetadata


def _validate_image_array(image: NDArray[np.float32]) -> tuple[NDArray[np.float32], bool]:
    """Validate shape, float dtype, and finiteness and return a 2D HW view."""
    if not np.issubdtype(image.dtype, np.floating):
        raise ValueError(f"Expected floating image dtype, found {image.dtype}")
    if image.ndim == 2:
        hw      = np.asarray(image, dtype=np.float32)
        has_chw = False
    elif image.ndim == 3 and image.shape[0] == MRI_IN_CHANS:
        hw      = np.asarray(image[0], dtype=np.float32)
        has_chw = True
    else:
        raise ValueError(f"Expected shape (H, W) or ({MRI_IN_CHANS}, H, W), found {image.shape}")

    if hw.shape[0] < 1 or hw.shape[1] < 1:
        raise ValueError(f"Image spatial dimensions must be positive, found {hw.shape}")
    if not bool(np.all(np.isfinite(hw))):
        raise ValueError("Input image contains non-finite values")
    return hw, has_chw


def _restore_image_shape(hw: NDArray[np.float32], has_chw: bool) -> NDArray[np.float32]:
    """Restore optional leading channel axis and validate output finiteness."""
    out = np.asarray(hw, dtype=np.float32)
    if not bool(np.all(np.isfinite(out))):
        raise ValueError("Augmented image contains non-finite values")
    if has_chw:
        return out[np.newaxis, :, :]
    return out


def _resolve_value_bounds(is_adc: bool) -> tuple[float, float, float]:
    """Return background value, lower clip, and upper clip for ADC or qualitative MRI."""
    if is_adc:
        return ADC_BG_VALUE, ADC_MIN_VALUE, ADC_MAX_VALUE
    return ZSCORE_MIN, ZSCORE_MIN, ZSCORE_MAX


def _validate_bounds(val_min: float, val_max: float) -> None:
    """Refuse non-finite or inverted numeric clipping bounds."""
    if not (math.isfinite(val_min) and math.isfinite(val_max)) or val_max <= val_min:
        raise ValueError(f"Invalid value bounds: [{val_min}, {val_max}]")


def _validate_probability(probability: float, field_name: str) -> None:
    """Refuse non-finite or out-of-range probabilities."""
    if not math.isfinite(probability) or not (0.0 <= probability <= 1.0):
        raise ValueError(f"{field_name} must lie in [0, 1], found {probability}")


def apply_bias_field(
    image : NDArray[np.float32],
    rng   : np.random.Generator,
    *,
    fg_mask : NDArray[np.uint8] | None = None,
    val_min : float                    = ZSCORE_MIN,
    val_max : float                    = ZSCORE_MAX,
) -> NDArray[np.float32]:
    """Multiply foreground intensities by a smooth second-order 2D polynomial field."""
    hw, has_chw = _validate_image_array(image)
    _validate_bounds(val_min, val_max)

    height, width = hw.shape
    ys = np.linspace(-1.0, 1.0, height, dtype=np.float64)
    xs = np.linspace(-1.0, 1.0, width, dtype=np.float64)
    grid_y, grid_x = np.meshgrid(ys, xs, indexing="ij")

    coeffs = rng.normal(0.0, _BIAS_COEFF_STD, size=5)
    field = (
        1.0
        + coeffs[0] * grid_x
        + coeffs[1] * grid_y
        + coeffs[2] * (grid_x * grid_x)
        + coeffs[3] * (grid_x * grid_y)
        + coeffs[4] * (grid_y * grid_y)
    )
    field = np.clip(field, _BIAS_FIELD_MIN, _BIAS_FIELD_MAX)

    shifted  = np.maximum(hw.astype(np.float64) - val_min, 0.0)
    modified = np.clip(shifted * field + val_min, val_min, val_max).astype(np.float32)

    if fg_mask is not None:
        if fg_mask.ndim != 2 or fg_mask.shape != hw.shape:
            raise ValueError(f"fg_mask shape {fg_mask.shape} does not match image HW {hw.shape}")
        out = np.where(fg_mask > 0, modified, hw).astype(np.float32)
    else:
        out = modified

    return _restore_image_shape(out, has_chw)


def apply_gibbs_ringing(
    image : NDArray[np.float32],
    rng   : np.random.Generator,
    *,
    val_min : float = ZSCORE_MIN,
    val_max : float = ZSCORE_MAX,
) -> NDArray[np.float32]:
    """Truncate high-frequency 2D k-space components to introduce Gibbs ringing."""
    hw, has_chw = _validate_image_array(image)
    _validate_bounds(val_min, val_max)

    height, width = hw.shape
    trunc_frac = float(rng.uniform(_GIBBS_TRUNC_FRAC_MIN, _GIBBS_TRUNC_FRAC_MAX))
    radius_h   = max(1, round(height * trunc_frac * _MID_NORM))
    radius_w   = max(1, round(width * trunc_frac * _MID_NORM))
    center_h   = height // 2
    center_w   = width // 2

    if float(rng.random()) < _GIBBS_ELLIPSE_PROB:
        y_coords = np.arange(height, dtype=np.float64) - float(center_h)
        x_coords = np.arange(width, dtype=np.float64) - float(center_w)
        grid_y, grid_x = np.meshgrid(y_coords, x_coords, indexing="ij")
        norm_dist = (grid_y / float(radius_h)) ** 2 + (grid_x / float(radius_w)) ** 2
        keep_mask = norm_dist <= 1.0
    else:
        keep_mask = np.zeros((height, width), dtype=bool)
        top       = max(0, center_h - radius_h)
        bottom    = min(height, center_h + radius_h + 1)
        left      = max(0, center_w - radius_w)
        right     = min(width, center_w + radius_w + 1)
        keep_mask[top:bottom, left:right] = True

    kspace      = np.fft.fftshift(np.fft.fft2(hw.astype(np.float64)))
    masked_k    = kspace * keep_mask
    rebuilt     = np.fft.ifft2(np.fft.ifftshift(masked_k)).real
    clipped_out = np.clip(rebuilt, val_min, val_max).astype(np.float32)
    return _restore_image_shape(clipped_out, has_chw)


def apply_motion_ghosting(
    image : NDArray[np.float32],
    rng   : np.random.Generator,
    *,
    val_min : float = ZSCORE_MIN,
    val_max : float = ZSCORE_MAX,
) -> NDArray[np.float32]:
    """Modulate periodic 1D k-space phase-encode lines to simulate motion ghosting."""
    hw, has_chw = _validate_image_array(image)
    _validate_bounds(val_min, val_max)

    axis         = int(rng.integers(0, 2))
    stride_idx   = int(rng.integers(0, len(_MOTION_STRIDE_CHOICES)))
    stride       = _MOTION_STRIDE_CHOICES[stride_idx]
    offset       = int(rng.integers(0, stride))
    alpha        = float(rng.uniform(_MOTION_ALPHA_MIN, _MOTION_ALPHA_MAX))
    phase_global = float(rng.uniform(0.0, _TWO_PI))

    kspace   = np.fft.fftshift(np.fft.fft2(hw.astype(np.float64)))
    n_lines  = hw.shape[axis]
    line_mod = np.ones(n_lines, dtype=np.complex128)
    jitter: NDArray[np.float64] = np.asarray(
        rng.normal(0.0, _MOTION_PHASE_JITTER_STD, size=(n_lines,)), dtype=np.float64
    )
    for line_idx in range(offset, n_lines, stride):
        line_mod[line_idx] = 1.0 + alpha * np.exp(1j * (phase_global + jitter[line_idx]))

    if axis == 0:
        modulated_k = kspace * line_mod[:, np.newaxis]
    else:
        modulated_k = kspace * line_mod[np.newaxis, :]

    rebuilt     = np.fft.ifft2(np.fft.ifftshift(modulated_k)).real
    clipped_out = np.clip(rebuilt, val_min, val_max).astype(np.float32)
    return _restore_image_shape(clipped_out, has_chw)


def apply_rician_noise(
    image : NDArray[np.float32],
    rng   : np.random.Generator,
    *,
    bg_value      : float,
    noise_std_max : float | None = None,
    val_min       : float | None = None,
    val_max       : float | None = None,
) -> NDArray[np.float32]:
    """Add Rician noise shifted relative to the slice background intensity."""
    hw, has_chw = _validate_image_array(image)
    if not math.isfinite(bg_value):
        raise ValueError(f"bg_value is non-finite: {bg_value}")

    is_adc_bg = math.isclose(bg_value, ADC_BG_VALUE, abs_tol=_FG_BG_EPS)
    eff_std_max = (
        noise_std_max if noise_std_max is not None else (AUG_ADC_NOISE_STD_MAX if is_adc_bg else AUG_QUAL_NOISE_STD_MAX)
    )
    eff_val_min = val_min if val_min is not None else (ADC_MIN_VALUE if is_adc_bg else ZSCORE_MIN)
    eff_val_max = val_max if val_max is not None else (ADC_MAX_VALUE if is_adc_bg else ZSCORE_MAX)
    _validate_bounds(eff_val_min, eff_val_max)
    if not math.isfinite(eff_std_max) or eff_std_max <= 0.0:
        raise ValueError(f"noise_std_max must be finite and positive, found {eff_std_max}")

    sigma     = float(rng.uniform(eff_std_max * _RICIAN_MIN_FRAC, eff_std_max))
    x_shifted = np.maximum(hw.astype(np.float64) - bg_value, 0.0)
    noise_re  = rng.normal(0.0, sigma, size=hw.shape)
    noise_im  = rng.normal(0.0, sigma, size=hw.shape)
    noisy     = np.sqrt((x_shifted + noise_re) ** 2 + noise_im**2) + bg_value
    clipped   = np.clip(noisy, eff_val_min, eff_val_max).astype(np.float32)
    return _restore_image_shape(clipped, has_chw)


def apply_gamma_contrast(
    image : NDArray[np.float32],
    rng   : np.random.Generator,
    *,
    is_adc   : bool,
    bg_value : float,
    val_min  : float = ZSCORE_MIN,
    val_max  : float = ZSCORE_MAX,
) -> NDArray[np.float32]:
    """Apply power-law gamma and mild contrast scaling to qualitative MRI slices.

    Raises:
        ValueError: Called with is_adc=True or invalid numeric bounds.
    """
    if is_adc:
        raise ValueError("Gamma contrast augmentation is banned when is_adc is True")
    hw, has_chw = _validate_image_array(image)
    if not math.isfinite(bg_value):
        raise ValueError(f"bg_value is non-finite: {bg_value}")
    _validate_bounds(val_min, val_max)
    if val_max <= bg_value:
        raise ValueError(f"val_max ({val_max}) must exceed bg_value ({bg_value})")

    span       = val_max - bg_value
    gamma      = float(rng.uniform(AUG_GAMMA_MIN, AUG_GAMMA_MAX))
    contrast   = float(rng.uniform(_GAMMA_CONTRAST_MIN, _GAMMA_CONTRAST_MAX))
    brightness = float(rng.uniform(-_GAMMA_BRIGHTNESS_MAX, _GAMMA_BRIGHTNESS_MAX))

    unit     = np.clip((hw.astype(np.float64) - bg_value) / span, 0.0, 1.0)
    curved   = np.power(unit, gamma)
    adjusted = np.clip((curved - _MID_NORM) * contrast + _MID_NORM + brightness, 0.0, 1.0)
    restored = np.clip(adjusted * span + bg_value, val_min, val_max).astype(np.float32)
    return _restore_image_shape(restored, has_chw)


def apply_low_res_downsample_blur(
    image : NDArray[np.float32],
    rng   : np.random.Generator,
    *,
    low_res_side : int   = AUG_LOWRES_TARGET_SIZE,
    val_min      : float = ZSCORE_MIN,
    val_max      : float = ZSCORE_MAX,
) -> NDArray[np.float32]:
    """Downsample to low resolution and interpolate back to simulate thick-slice blur."""
    hw, has_chw = _validate_image_array(image)
    _validate_bounds(val_min, val_max)
    if low_res_side < _LOWRES_MIN_SIDE_TINY:
        raise ValueError(f"low_res_side must be >= {_LOWRES_MIN_SIDE_TINY}, found {low_res_side}")

    height, width = hw.shape
    short_side  = min(height, width)
    min_allowed = _LOWRES_MIN_SIDE_LARGE if short_side >= _LOWRES_MIN_SIDE_LARGE else _LOWRES_MIN_SIDE_TINY
    if short_side > low_res_side:
        target_short = max(min_allowed, low_res_side)
    else:
        scale = float(rng.uniform(_LOWRES_SMALL_FRAC_MIN, _LOWRES_SMALL_FRAC_MAX))
        target_short = max(
            min_allowed, min(short_side - 1 if short_side > min_allowed else short_side, round(short_side * scale))
        )

    ratio     = float(target_short) / float(short_side)
    down_h    = max(1, round(height * ratio))
    down_w    = max(1, round(width * ratio))
    tensor_in = torch.from_numpy(hw).unsqueeze(0).unsqueeze(0)
    down = functional.interpolate(
        tensor_in, size=(down_h, down_w), mode="bilinear", align_corners=False, antialias=True
    )
    up      = functional.interpolate(down, size=(height, width), mode="bilinear", align_corners=False)
    blurred = np.clip(up.squeeze(0).squeeze(0).numpy(), val_min, val_max).astype(np.float32)
    return _restore_image_shape(blurred, has_chw)


def apply_skull_strip_drop(
    image   : NDArray[np.float32],
    mask_u8 : NDArray[np.uint8] | None,
    rng     : np.random.Generator,
    *,
    bg_value    : float,
    probability : float = AUG_SKULL_STRIP_DROP_PROB,
) -> NDArray[np.float32]:
    """Zero out non-brain pixels to exact bg_value when triggered with mask_u8."""
    hw, has_chw = _validate_image_array(image)
    if not math.isfinite(bg_value):
        raise ValueError(f"bg_value is non-finite: {bg_value}")
    _validate_probability(probability, "probability")

    out = hw.copy()
    if mask_u8 is None:
        return _restore_image_shape(out, has_chw)
    if mask_u8.ndim != 2 or mask_u8.shape != hw.shape:
        raise ValueError(f"mask_u8 shape {mask_u8.shape} does not match image HW {hw.shape}")

    if float(rng.random()) < probability:
        out[mask_u8 == 0] = np.float32(bg_value)
    return _restore_image_shape(out, has_chw)


def _compute_foreground_mask(
    hw       : NDArray[np.float32],
    mask_u8  : NDArray[np.uint8] | None,
    bg_value : float,
) -> NDArray[np.bool_]:
    """Build a boolean foreground map from mask_u8 or intensity above background."""
    if mask_u8 is not None and bool(np.any(mask_u8 > 0)):
        return mask_u8 > 0
    return hw > np.float32(bg_value + _FG_BG_EPS)


def _sample_crop_box(
    height : int,
    width  : int,
    scale  : tuple[float, float],
    rng    : np.random.Generator,
) -> tuple[int, int, int, int]:
    """Sample (top, left, crop_h, crop_w) inside image bounds."""
    area    = float(height * width)
    log_min = math.log(_CROP_ASPECT_MIN)
    log_max = math.log(_CROP_ASPECT_MAX)
    for _ in range(_CROP_BOX_ATTEMPTS):
        target_area = float(rng.uniform(scale[0], scale[1])) * area
        aspect      = math.exp(float(rng.uniform(log_min, log_max)))
        crop_w      = round(math.sqrt(target_area * aspect))
        crop_h      = round(math.sqrt(target_area / aspect))
        if 1 <= crop_h <= height and 1 <= crop_w <= width:
            top  = int(rng.integers(0, height - crop_h + 1))
            left = int(rng.integers(0, width - crop_w + 1))
            return top, left, crop_h, crop_w

    side = max(1, min(height, width, round(min(height, width) * math.sqrt(float(rng.uniform(scale[0], scale[1]))))))
    top  = int(rng.integers(0, height - side + 1))
    left = int(rng.integers(0, width - side + 1))
    return top, left, side, side


def _rotate_hw(
    hw         : NDArray[np.float32],
    angle_deg  : float,
    fill_value : float,
    *,
    nearest: bool = False,
) -> NDArray[np.float32]:
    """Rotate a 2D array around its center and pad borders with fill_value."""
    if math.isclose(angle_deg, 0.0, abs_tol=1e-6):
        return hw.copy()

    height, width = hw.shape
    theta_rad = angle_deg * _DEGREES_TO_RAD
    cos_t     = math.cos(theta_rad)
    sin_t     = math.sin(theta_rad)
    matrix    = torch.tensor([[[cos_t, -sin_t, 0.0], [sin_t, cos_t, 0.0]]], dtype=torch.float32)
    grid      = functional.affine_grid(matrix, size=[1, 1, height, width], align_corners=False)

    shifted = torch.from_numpy(hw - np.float32(fill_value)).unsqueeze(0).unsqueeze(0)
    mode    = "nearest" if nearest else "bilinear"
    rotated = functional.grid_sample(shifted, grid, mode=mode, padding_mode="zeros", align_corners=False)
    return np.asarray(rotated.squeeze(0).squeeze(0).numpy() + np.float32(fill_value), dtype=np.float32)


def _resize_hw(hw: NDArray[np.float32], out_size: int, *, nearest: bool = False) -> NDArray[np.float32]:
    """Resize a 2D array to a square output resolution."""
    height, width = hw.shape
    if height == out_size and width == out_size:
        return hw.copy()

    tensor_in = torch.from_numpy(hw).unsqueeze(0).unsqueeze(0)
    if nearest:
        resized = functional.interpolate(tensor_in, size=(out_size, out_size), mode="nearest")
    else:
        resized = functional.interpolate(tensor_in, size=(out_size, out_size), mode="bilinear", align_corners=False)
    return np.asarray(resized.squeeze(0).squeeze(0).numpy(), dtype=np.float32)


def _crop_and_transform_view(
    hw       : NDArray[np.float32],
    mask_u8  : NDArray[np.uint8] | None,
    box      : tuple[int, int, int, int],
    out_size : int,
    *,
    allow_flip : bool,
    bg_value   : float,
    val_min    : float,
    val_max    : float,
    rng        : np.random.Generator,
) -> tuple[NDArray[np.float32], NDArray[np.uint8] | None]:
    """Crop, apply optional non-sagittal flip and mild rotation, and resize to out_size."""
    top, left, crop_h, crop_w = box
    crop_hw = np.asarray(hw[top : top + crop_h, left : left + crop_w], dtype=np.float32).copy()
    crop_mask = (
        np.asarray(mask_u8[top : top + crop_h, left : left + crop_w], dtype=np.uint8).copy()
        if mask_u8 is not None
        else None
    )

    if allow_flip and float(rng.random()) < AUG_HFLIP_PROB:
        crop_hw = np.flip(crop_hw, axis=1).copy()
        if crop_mask is not None:
            crop_mask = np.flip(crop_mask, axis=1).copy()

    angle_deg = float(rng.uniform(-AUG_ROTATE_MAX_DEG, AUG_ROTATE_MAX_DEG))
    crop_hw   = _rotate_hw(crop_hw, angle_deg, fill_value=bg_value, nearest=False)
    crop_hw   = _resize_hw(crop_hw, out_size, nearest=False)
    crop_hw   = np.clip(crop_hw, val_min, val_max).astype(np.float32)

    if crop_mask is not None:
        mask_f    = crop_mask.astype(np.float32)
        mask_rot  = _rotate_hw(mask_f, angle_deg, fill_value=0.0, nearest=True)
        mask_res  = _resize_hw(mask_rot, out_size, nearest=True)
        crop_mask = (mask_res > _MID_NORM).astype(np.uint8)

    return crop_hw, crop_mask


def _apply_student_corruptions(
    crop_hw   : NDArray[np.float32],
    crop_mask : NDArray[np.uint8] | None,
    *,
    is_adc           : bool,
    bg_value         : float,
    val_min          : float,
    val_max          : float,
    apply_skull_drop : bool,
    rng              : np.random.Generator,
) -> NDArray[np.float32]:
    """Apply physics corruptions and optional skull-strip drop to one student crop."""
    out = crop_hw.copy()
    if not is_adc and float(rng.random()) < AUG_BIAS_FIELD_PROB_STUDENT:
        out = apply_bias_field(out, rng, fg_mask=crop_mask, val_min=val_min, val_max=val_max)
    if not is_adc and float(rng.random()) < AUG_GAMMA_PROB_STUDENT:
        out = apply_gamma_contrast(out, rng, is_adc=False, bg_value=bg_value, val_min=val_min, val_max=val_max)
    if float(rng.random()) < AUG_GIBBS_PROB_STUDENT:
        out = apply_gibbs_ringing(out, rng, val_min=val_min, val_max=val_max)
    if float(rng.random()) < AUG_MOTION_PROB_STUDENT:
        out = apply_motion_ghosting(out, rng, val_min=val_min, val_max=val_max)
    if float(rng.random()) < AUG_LOWRES_BLUR_PROB_STUDENT:
        out = apply_low_res_downsample_blur(
            out,
            rng,
            low_res_side = AUG_LOWRES_TARGET_SIZE,
            val_min      = val_min,
            val_max      = val_max,
        )
    if float(rng.random()) < AUG_RICIAN_PROB_STUDENT:
        out = apply_rician_noise(out, rng, bg_value=bg_value, val_min=val_min, val_max=val_max)
    if apply_skull_drop:
        out = apply_skull_strip_drop(out, crop_mask, rng, bg_value=bg_value, probability=AUG_SKULL_STRIP_DROP_PROB)
    return np.clip(out, val_min, val_max).astype(np.float32)


def _to_chw_tensor(hw: NDArray[np.float32]) -> torch.Tensor:
    """Convert a finite 2D float32 array to a contiguous (1, H, W) torch tensor."""
    if not bool(np.all(np.isfinite(hw))):
        raise ValueError("Cannot convert non-finite array to tensor")
    return torch.from_numpy(np.ascontiguousarray(hw, dtype=np.float32)).unsqueeze(0)


class MriDataAugmentationDINO:
    """Produce clean teacher global views and corrupted student global and local views."""

    def __init__(
        self,
        global_crops_size         : int                 = PHASE1_GLOBAL_SIZE,
        local_crops_size          : int                 = PHASE1_LOCAL_SIZE,
        local_crops_number        : int                 = LOCAL_CROPS_NUMBER,
        global_crops_scale        : tuple[float, float] = (GLOBAL_CROP_SCALE_MIN, GLOBAL_CROP_SCALE_MAX),
        local_crops_scale         : tuple[float, float] = (LOCAL_CROP_SCALE_MIN, LOCAL_CROP_SCALE_MAX),
        gram_teacher_crops_size   : int | None          = None,
        apply_physics_corruptions : bool                = True,
        rng_seed                  : int                 = EVAL_PROBE_SEED,
    ) -> None:
        """Initialize MRI augmentation parameters and a local random generator."""
        if global_crops_size < 1 or local_crops_size < 1:
            raise ValueError("Crop sizes must be positive integers")
        if local_crops_number < 0:
            raise ValueError(f"local_crops_number must be >= 0, found {local_crops_number}")
        if gram_teacher_crops_size is not None and gram_teacher_crops_size < 1:
            raise ValueError(f"gram_teacher_crops_size must be positive, found {gram_teacher_crops_size}")
        for name, scale in (("global_crops_scale", global_crops_scale), ("local_crops_scale", local_crops_scale)):
            if not (math.isfinite(scale[0]) and math.isfinite(scale[1])) or not (0.0 < scale[0] <= scale[1] <= 1.0):
                raise ValueError(f"{name} must lie in (0, 1] with min <= max, found {scale}")

        self.global_crops_size         = global_crops_size
        self.local_crops_size          = local_crops_size
        self.local_crops_number        = local_crops_number
        self.global_crops_scale        = global_crops_scale
        self.local_crops_scale         = local_crops_scale
        self.gram_teacher_crops_size   = gram_teacher_crops_size
        self.apply_physics_corruptions = apply_physics_corruptions
        self.rng_seed                  = rng_seed
        self._rng                      = np.random.default_rng(rng_seed)
        self._worker_id: int | None = None

    def _resolve_active_rng(
        self,
        *,
        rng  : np.random.Generator | None,
        seed : int | None,
    ) -> np.random.Generator:
        """Select caller RNG or reseed worker-local RNG inside forked DataLoader workers."""
        if seed is not None:
            return np.random.default_rng(seed)
        if rng is not None:
            return rng
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None and self._worker_id != worker_info.id:
            self._worker_id = worker_info.id
            self._rng       = np.random.default_rng(int(worker_info.seed))
        return self._rng

    def _select_local_crop_box(
        self,
        fg_map : NDArray[np.bool_],
        rng    : np.random.Generator,
    ) -> tuple[int, int, int, int]:
        """Rejection-sample a local crop box to satisfy the minimum foreground fraction."""
        height, width = fg_map.shape
        best_box = _sample_crop_box(height, width, self.local_crops_scale, rng)
        best_fg = float(
            np.mean(fg_map[best_box[0] : best_box[0] + best_box[2], best_box[1] : best_box[1] + best_box[3]])
        )
        if best_fg >= LOCAL_CROP_MIN_FG_FRACTION:
            return best_box

        for _ in range(LOCAL_CROP_MAX_ATTEMPTS - 1):
            candidate = _sample_crop_box(height, width, self.local_crops_scale, rng)
            top, left, crop_h, crop_w = candidate
            fg_frac = float(np.mean(fg_map[top : top + crop_h, left : left + crop_w]))
            if fg_frac > best_fg:
                best_fg  = fg_frac
                best_box = candidate
            if fg_frac >= LOCAL_CROP_MIN_FG_FRACTION:
                return candidate
        return best_box

    def __call__(
        self,
        sample: DecodedMriSample,
        *,
        rng  : np.random.Generator | None = None,
        seed : int | None                 = None,
    ) -> MriAugmentedSample:
        """Transform one decoded MRI slice into clean teacher and corrupted student views."""
        active_rng = self._resolve_active_rng(rng=rng, seed=seed)

        hw      = np.asarray(sample.image_chw[0], dtype=np.float32)
        mask_u8 = sample.mask_u8
        is_adc = (
            sample.metadata.is_adc or sample.metadata.seq in ADC_SEQUENCES or sample.metadata.norm_mode == NORM_MODE_ADC
        )
        bg_value, val_min, val_max = _resolve_value_bounds(is_adc)
        allow_flip = sample.metadata.plane != SAGITTAL_PLANE
        height, width = hw.shape
        fg_map   = _compute_foreground_mask(hw, mask_u8, bg_value)
        drop_idx = int(active_rng.integers(0, GLOBAL_CROPS_NUMBER))

        teacher_globals : list[torch.Tensor] = []
        student_globals : list[torch.Tensor] = []
        gram_globals    : list[torch.Tensor] = []

        for view_idx in range(GLOBAL_CROPS_NUMBER):
            box = _sample_crop_box(height, width, self.global_crops_scale, active_rng)
            clean_hw, crop_mask = _crop_and_transform_view(
                hw,
                mask_u8,
                box,
                self.global_crops_size,
                allow_flip = allow_flip,
                bg_value   = bg_value,
                val_min    = val_min,
                val_max    = val_max,
                rng        = active_rng,
            )
            teacher_globals.append(_to_chw_tensor(clean_hw))

            if self.gram_teacher_crops_size is not None:
                gram_hw = _resize_hw(clean_hw, self.gram_teacher_crops_size, nearest=False)
                gram_hw = np.clip(gram_hw, val_min, val_max).astype(np.float32)
                gram_globals.append(_to_chw_tensor(gram_hw))

            if self.apply_physics_corruptions:
                student_hw = _apply_student_corruptions(
                    clean_hw,
                    crop_mask,
                    is_adc           = is_adc,
                    bg_value         = bg_value,
                    val_min          = val_min,
                    val_max          = val_max,
                    apply_skull_drop = view_idx == drop_idx,
                    rng              = active_rng,
                )
            else:
                student_hw = clean_hw
            student_globals.append(_to_chw_tensor(student_hw))

        student_locals: list[torch.Tensor] = []
        for _ in range(self.local_crops_number):
            box = self._select_local_crop_box(fg_map, active_rng)
            local_hw, local_mask = _crop_and_transform_view(
                hw,
                mask_u8,
                box,
                self.local_crops_size,
                allow_flip = allow_flip,
                bg_value   = bg_value,
                val_min    = val_min,
                val_max    = val_max,
                rng        = active_rng,
            )
            if self.apply_physics_corruptions:
                local_hw = _apply_student_corruptions(
                    local_hw,
                    local_mask,
                    is_adc           = is_adc,
                    bg_value         = bg_value,
                    val_min          = val_min,
                    val_max          = val_max,
                    apply_skull_drop = False,
                    rng              = active_rng,
                )
            student_locals.append(_to_chw_tensor(local_hw))

        return MriAugmentedSample(
            global_crops_teacher = tuple(teacher_globals),
            global_crops         = tuple(student_globals),
            local_crops          = tuple(student_locals),
            gram_teacher_crops   = tuple(gram_globals) if self.gram_teacher_crops_size is not None else None,
            metadata             = sample.metadata,
        )
