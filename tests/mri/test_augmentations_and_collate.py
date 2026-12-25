"""Unit tests for MRI physics augmentations and batch collation."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from numpy.typing import NDArray

from dinov3.mri import augmentations as aug_mod
from dinov3.mri.augmentations import (
    MriDataAugmentationDINO,
    apply_bias_field,
    apply_gamma_contrast,
    apply_gibbs_ringing,
    apply_low_res_downsample_blur,
    apply_motion_ghosting,
    apply_rician_noise,
    apply_skull_strip_drop,
)
from dinov3.mri.collate import collate_mri_batch
from dinov3.mri.constants import (
    ABSENT_LABEL_SENTINEL,
    ADC_BG_VALUE,
    ADC_MAX_VALUE,
    ADC_MIN_VALUE,
    IBOT_MASK_RATIO_MAX,
    IBOT_MASK_RATIO_MIN,
    LOCAL_CROP_MIN_FG_FRACTION,
    LOCAL_CROPS_NUMBER,
    MRI_PATCH_SIZE,
    NORM_MODE_ADC,
    NORM_MODE_ZSCORE,
    ZSCORE_MAX,
    ZSCORE_MIN,
)
from dinov3.mri.schemas import DecodedMriSample, MetadataVocab, SliceMetadata


def _make_metadata(
    *,
    seq                   : str        = "T1",
    plane                 : str        = "axial",
    is_adc                : bool       = False,
    is_pathology          : bool       = False,
    manufacturer_clean    : str | None = "Siemens",
    field_strength_bucket : str | None = "3T",
) -> SliceMetadata:
    """Create valid SliceMetadata for augmentation and collation tests."""
    norm_mode = NORM_MODE_ADC if is_adc else NORM_MODE_ZSCORE
    return SliceMetadata(
        seq                   = seq,
        plane                 = plane,
        cohort                = "OpenMind",
        sub_cohort            = "OpenMind_ds000001",
        subject_id            = "sub-001",
        is_adc                = is_adc,
        is_pathology          = is_pathology,
        anisotropy_ratio      = 1.0,
        norm_mode             = norm_mode,
        manufacturer_clean    = manufacturer_clean,
        field_strength_bucket = field_strength_bucket,
        age_bucket            = "20_40",
        sex_clean             = "F",
        has_mask              = True,
    )


def _make_brain_phantom(
    height   : int   = 256,
    width    : int   = 256,
    bg_value : float = ZSCORE_MIN,
    fg_value : float = 1.5,
) -> tuple[NDArray[np.float32], NDArray[np.uint8]]:
    """Build a synthetic elliptical brain slice and matching uint8 foreground mask."""
    yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, height, dtype=np.float32),
        np.linspace(-1.0, 1.0, width, dtype=np.float32),
        indexing="ij",
    )
    ellipse = (yy / 0.55) ** 2 + (xx / 0.45) ** 2 <= 1.0
    stripes = (np.sin(yy * 18.0) * 0.5 + np.cos(xx * 14.0) * 0.5) * 0.8
    image   = np.full((height, width), bg_value, dtype=np.float32)
    image[ellipse] = np.float32(fg_value) + stripes[ellipse]
    mask = ellipse.astype(np.uint8)
    return image, mask


def _make_sample(
    height : int = 256,
    width  : int = 256,
    *,
    seq                   : str        = "T1",
    plane                 : str        = "axial",
    is_adc                : bool       = False,
    is_pathology          : bool       = False,
    manufacturer_clean    : str | None = "Siemens",
    field_strength_bucket : str | None = "3T",
) -> DecodedMriSample:
    """Create a DecodedMriSample backed by a synthetic brain phantom."""
    bg_val = ADC_BG_VALUE if is_adc else ZSCORE_MIN
    fg_val = 1.2 if is_adc else 1.5
    pool   = "ADC" if is_adc else "T1"
    hw, msk = _make_brain_phantom(height, width, bg_value=bg_val, fg_value=fg_val)
    return DecodedMriSample(
        key       = f"{pool}_{plane}_{height}x{width}",
        pool      = pool,
        image_chw = hw[np.newaxis, :, :].copy(),
        mask_u8   = msk.copy(),
        metadata=_make_metadata(
            seq                   = seq,
            plane                 = plane,
            is_adc                = is_adc,
            is_pathology          = is_pathology,
            manufacturer_clean    = manufacturer_clean,
            field_strength_bucket = field_strength_bucket,
        ),
    )


def _high_freq_energy(hw: NDArray[np.float32]) -> float:
    """Measure mean absolute adjacent-pixel gradient energy."""
    dx = np.abs(np.diff(hw, axis=1))
    dy = np.abs(np.diff(hw, axis=0))
    return float(np.mean(dx) + np.mean(dy))


def test_bias_field_modifies_foreground_and_preserves_bounds() -> None:
    """Test smooth bias field on 2D and CHW arrays with optional mask."""
    rng = np.random.default_rng(1)
    hw, mask = _make_brain_phantom(128, 128)
    out_2d = apply_bias_field(hw, rng, fg_mask=mask)
    assert out_2d.shape == hw.shape
    assert out_2d.dtype == np.float32
    assert bool(np.all(np.isfinite(out_2d)))
    assert float(out_2d.min()) >= ZSCORE_MIN
    assert float(out_2d.max()) <= ZSCORE_MAX
    assert bool(np.array_equal(out_2d[mask == 0], hw[mask == 0]))
    assert not bool(np.allclose(out_2d[mask > 0], hw[mask > 0]))

    out_chw = apply_bias_field(hw[np.newaxis, :, :], np.random.default_rng(2))
    assert out_chw.shape == (1, 128, 128)
    assert bool(np.all(np.isfinite(out_chw)))


def test_gibbs_and_motion_modify_pixels_and_stay_finite() -> None:
    """Test 2D FFT Gibbs ringing and 1D phase-encode motion ghosting."""
    hw, _ = _make_brain_phantom(128, 128)

    gibbs = apply_gibbs_ringing(hw, np.random.default_rng(3))
    assert gibbs.shape == hw.shape
    assert bool(np.all(np.isfinite(gibbs)))
    assert float(gibbs.min()) >= ZSCORE_MIN
    assert float(gibbs.max()) <= ZSCORE_MAX
    assert float(np.mean(np.abs(gibbs - hw))) > 1e-3

    motion = apply_motion_ghosting(hw, np.random.default_rng(4))
    assert motion.shape == hw.shape
    assert bool(np.all(np.isfinite(motion)))
    assert float(motion.min()) >= ZSCORE_MIN
    assert float(motion.max()) <= ZSCORE_MAX
    assert float(np.mean(np.abs(motion - hw))) > 1e-3


def test_rician_noise_shifts_background_physically() -> None:
    """Test Rician noise shifts qualitative and ADC backgrounds without NaN."""
    qual_bg = np.full((64, 64), ZSCORE_MIN, dtype=np.float32)
    qual_no = apply_rician_noise(qual_bg, np.random.default_rng(5), bg_value=ZSCORE_MIN)
    assert bool(np.all(np.isfinite(qual_no)))
    assert float(qual_no.min()) >= ZSCORE_MIN
    assert float(qual_no.max()) <= ZSCORE_MAX
    assert float(qual_no.mean()) > ZSCORE_MIN

    adc_bg = np.full((64, 64), ADC_BG_VALUE, dtype=np.float32)
    adc_no = apply_rician_noise(adc_bg, np.random.default_rng(6), bg_value=ADC_BG_VALUE)
    assert bool(np.all(np.isfinite(adc_no)))
    assert float(adc_no.min()) >= ADC_MIN_VALUE
    assert float(adc_no.max()) <= ADC_MAX_VALUE
    assert float(adc_no.mean()) > ADC_BG_VALUE


def test_gamma_contrast_refuses_adc_and_modifies_qualitative() -> None:
    """Test gamma contrast raises ValueError for ADC and modifies qualitative slices."""
    adc_hw, _ = _make_brain_phantom(64, 64, bg_value=ADC_BG_VALUE, fg_value=1.0)
    qual_hw, _ = _make_brain_phantom(64, 64, bg_value=ZSCORE_MIN, fg_value=1.5)

    with pytest.raises(ValueError, match="banned"):
        apply_gamma_contrast(adc_hw, np.random.default_rng(7), is_adc=True, bg_value=ADC_BG_VALUE)

    out = apply_gamma_contrast(qual_hw, np.random.default_rng(8), is_adc=False, bg_value=ZSCORE_MIN)
    assert bool(np.all(np.isfinite(out)))
    assert float(out.min()) >= ZSCORE_MIN
    assert float(out.max()) <= ZSCORE_MAX
    assert float(np.mean(np.abs(out - qual_hw))) > 1e-2


def test_low_res_downsample_blur_reduces_high_freq_energy() -> None:
    """Test downsample-upsample blur attenuates high-frequency spatial edges."""
    yy, xx = np.indices((256, 256), dtype=np.int32)
    checker = np.where(((yy // 2 + xx // 2) % 2) == 0, 2.0, -2.0).astype(np.float32)
    blurred = apply_low_res_downsample_blur(checker, np.random.default_rng(9), low_res_side=128)
    assert blurred.shape == checker.shape
    assert bool(np.all(np.isfinite(blurred)))
    assert _high_freq_energy(blurred) < _high_freq_energy(checker)

    small_checker = checker[:128, :128].copy()
    small_blurred = apply_low_res_downsample_blur(small_checker, np.random.default_rng(10), low_res_side=128)
    assert _high_freq_energy(small_blurred) < _high_freq_energy(small_checker)


def test_skull_strip_drop_sets_exact_background_values() -> None:
    """Test skull-strip drop writes exact qualitative and ADC background sentinels."""
    qual_hw, mask = _make_brain_phantom(64, 64, bg_value=0.0, fg_value=1.5)
    dropped_qual = apply_skull_strip_drop(
        qual_hw,
        mask,
        np.random.default_rng(11),
        bg_value    = ZSCORE_MIN,
        probability = 1.0,
    )
    assert bool(np.all(dropped_qual[mask == 0] == np.float32(ZSCORE_MIN)))
    assert bool(np.array_equal(dropped_qual[mask > 0], qual_hw[mask > 0]))

    dropped_adc = apply_skull_strip_drop(
        qual_hw,
        mask,
        np.random.default_rng(12),
        bg_value    = ADC_BG_VALUE,
        probability = 1.0,
    )
    assert bool(np.all(dropped_adc[mask == 0] == np.float32(ADC_BG_VALUE)))

    unchanged = apply_skull_strip_drop(qual_hw, None, np.random.default_rng(13), bg_value=ZSCORE_MIN, probability=1.0)
    assert bool(np.array_equal(unchanged, qual_hw))

    skipped = apply_skull_strip_drop(qual_hw, mask, np.random.default_rng(14), bg_value=ZSCORE_MIN, probability=0.0)
    assert bool(np.array_equal(skipped, qual_hw))


def test_augmentation_never_calls_gamma_or_bias_on_adc(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test MriDataAugmentationDINO skips gamma and bias transforms for ADC slices."""

    def _forbid_gamma(*args: object, **kwargs: object) -> NDArray[np.float32]:
        raise AssertionError("apply_gamma_contrast must not run on ADC slices")

    def _forbid_bias(*args: object, **kwargs: object) -> NDArray[np.float32]:
        raise AssertionError("apply_bias_field must not run on ADC slices")

    monkeypatch.setattr(aug_mod, "apply_gamma_contrast", _forbid_gamma)
    monkeypatch.setattr(aug_mod, "apply_bias_field", _forbid_bias)

    adc_sample = _make_sample(256, 256, seq="ADC", is_adc=True)
    transform  = MriDataAugmentationDINO(global_crops_size=256, local_crops_size=96, apply_physics_corruptions=True)
    for seed in range(25):
        out = transform(adc_sample, seed=seed)
        assert len(out.global_crops) == 2
        assert bool(torch.all(torch.isfinite(out.global_crops[0])))


def test_sagittal_never_flips_while_axial_and_coronal_flip() -> None:
    """Test horizontal flip ban on sagittal plane and active flips on axial and coronal."""
    asym_hw = np.full((128, 128), -2.0, dtype=np.float32)
    asym_hw[:, :64] = 2.0
    asym_mask = np.ones((128, 128), dtype=np.uint8)

    transform = MriDataAugmentationDINO(
        global_crops_size         = 128,
        local_crops_size          = 64,
        local_crops_number        = 0,
        global_crops_scale        = (1.0, 1.0),
        apply_physics_corruptions = False,
    )

    sag_sample = DecodedMriSample(
        key       = "sag_asym",
        pool      = "T1",
        image_chw = asym_hw[np.newaxis, :, :].copy(),
        mask_u8   = asym_mask.copy(),
        metadata  = _make_metadata(plane="sagittal"),
    )
    for seed in range(60):
        out  = transform(sag_sample, seed=seed)
        crop = out.global_crops_teacher[0][0]
        assert float(crop[:, :64].mean()) > float(crop[:, 64:].mean())

    for plane in ("axial", "coronal"):
        sample = DecodedMriSample(
            key       = f"{plane}_asym",
            pool      = "T1",
            image_chw = asym_hw[np.newaxis, :, :].copy(),
            mask_u8   = asym_mask.copy(),
            metadata  = _make_metadata(plane=plane),
        )
        flips  = 0
        trials = 100
        for seed in range(trials):
            out  = transform(sample, seed=seed)
            crop = out.global_crops_teacher[0][0]
            if float(crop[:, 64:].mean()) > float(crop[:, :64].mean()):
                flips += 1
        assert 25 <= flips <= 75


def test_local_crops_rejection_sample_foreground() -> None:
    """Test local crops prioritize foreground regions at or above the minimum fraction."""
    hw   = np.full((256, 256), ZSCORE_MIN, dtype=np.float32)
    mask = np.zeros((256, 256), dtype=np.uint8)
    hw[96:192, 96:192] = 2.0
    mask[96:192, 96:192] = 1
    sample = DecodedMriSample(
        key       = "sparse_fg",
        pool      = "T1",
        image_chw = hw[np.newaxis, :, :].copy(),
        mask_u8   = mask.copy(),
        metadata  = _make_metadata(),
    )
    transform = MriDataAugmentationDINO(
        global_crops_size         = 256,
        local_crops_size          = 96,
        local_crops_number        = LOCAL_CROPS_NUMBER,
        apply_physics_corruptions = False,
    )
    out = transform(sample, seed=42)
    assert len(out.local_crops) == LOCAL_CROPS_NUMBER
    fg_fractions = [float((crop > (ZSCORE_MIN + 0.1)).float().mean().item()) for crop in out.local_crops]
    assert sum(frac >= LOCAL_CROP_MIN_FG_FRACTION for frac in fg_fractions) >= 6

    empty_hw = np.full((128, 128), ZSCORE_MIN, dtype=np.float32)
    empty_sample = DecodedMriSample(
        key       = "empty",
        pool      = "T1",
        image_chw = empty_hw[np.newaxis, :, :].copy(),
        mask_u8   = None,
        metadata  = _make_metadata(),
    )
    empty_out = transform(empty_sample, seed=7)
    assert len(empty_out.local_crops) == LOCAL_CROPS_NUMBER
    assert all(bool(torch.all(torch.isfinite(crop))) for crop in empty_out.local_crops)


@pytest.mark.parametrize("shape", [(128, 128), (256, 256), (512, 384), (768, 768)])
def test_augmentation_handles_diverse_resolutions_and_gram_crops(shape: tuple[int, int]) -> None:
    """Test augmentation across 128 through 768 rectangular and square inputs."""
    sample = _make_sample(shape[0], shape[1])
    transform_clean = MriDataAugmentationDINO(
        global_crops_size         = 256,
        local_crops_size          = 96,
        gram_teacher_crops_size   = 128,
        apply_physics_corruptions = False,
    )
    transform_corrupt = MriDataAugmentationDINO(
        global_crops_size         = 256,
        local_crops_size          = 96,
        gram_teacher_crops_size   = 128,
        apply_physics_corruptions = True,
    )
    clean_out   = transform_clean(sample, seed=123)
    corrupt_out = transform_corrupt(sample, seed=123)

    assert len(corrupt_out.global_crops_teacher) == 2
    assert len(corrupt_out.global_crops) == 2
    assert len(corrupt_out.local_crops) == LOCAL_CROPS_NUMBER
    assert corrupt_out.gram_teacher_crops is not None
    assert len(corrupt_out.gram_teacher_crops) == 2
    for tensor in corrupt_out.global_crops_teacher:
        assert tensor.shape == (1, 256, 256)
        assert bool(torch.all(torch.isfinite(tensor)))
    for tensor in corrupt_out.global_crops:
        assert tensor.shape == (1, 256, 256)
        assert bool(torch.all(torch.isfinite(tensor)))
    for tensor in corrupt_out.local_crops:
        assert tensor.shape == (1, 96, 96)
        assert bool(torch.all(torch.isfinite(tensor)))
    for tensor in corrupt_out.gram_teacher_crops:
        assert tensor.shape == (1, 128, 128)
        assert bool(torch.all(torch.isfinite(tensor)))

    assert clean_out.gram_teacher_crops is not None
    assert bool(torch.equal(clean_out.global_crops_teacher[0], corrupt_out.global_crops_teacher[0]))
    assert bool(torch.equal(clean_out.gram_teacher_crops[0], corrupt_out.gram_teacher_crops[0]))


def test_collate_preserves_teacher_crops_masks_weights_and_fino_labels() -> None:
    """Test batch collation outputs, narrowed iBOT ratios, weights, and absent sentinels."""
    transform = MriDataAugmentationDINO(
        global_crops_size         = 256,
        local_crops_size          = 96,
        gram_teacher_crops_size   = 128,
        apply_physics_corruptions = True,
    )
    samples = [
        transform(
            _make_sample(256, 256, seq="T1", is_adc=False, is_pathology=False, manufacturer_clean="Siemens"), seed=1
        ),
        transform(
            _make_sample(
                256, 256, seq="ADC", is_adc=True, is_pathology=True, manufacturer_clean=None, field_strength_bucket=None
            ),
            seed=2,
        ),
        transform(_make_sample(256, 256, seq="T2", is_adc=False, is_pathology=False, manufacturer_clean="GE"), seed=3),
    ]
    vocab = MetadataVocab(
        {
            "seq": {"T1": 0, "T2": 1, "ADC": 2},
            "manufacturer_clean": {"Siemens": 0, "GE": 1},
            "field_strength_bucket": {"1.5T": 0, "3T": 1},
        }
    )
    batch = collate_mri_batch(
        samples,
        patch_size = MRI_PATCH_SIZE,
        vocab      = vocab,
        fino_keys  = ("seq", "manufacturer_clean", "field_strength_bucket"),
        seed       = 99,
    )

    batch_size = len(samples)
    n_patches  = (256 // MRI_PATCH_SIZE) ** 2
    assert batch["collated_teacher_global_crops"].shape == (2 * batch_size, 1, 256, 256)
    assert batch["collated_global_crops"].shape == (2 * batch_size, 1, 256, 256)
    assert batch["collated_local_crops"].shape == (LOCAL_CROPS_NUMBER * batch_size, 1, 96, 96)
    assert batch["collated_gram_teacher_crops"] is not None
    assert batch["collated_gram_teacher_crops"].shape == (2 * batch_size, 1, 128, 128)
    assert not bool(torch.equal(batch["collated_teacher_global_crops"], batch["collated_global_crops"]))

    masks = batch["collated_masks"]
    assert masks.shape == (2 * batch_size, n_patches)
    assert masks.dtype == torch.bool
    for row_idx in range(2 * batch_size):
        count = int(masks[row_idx].sum().item())
        if count > 0:
            ratio = float(count) / float(n_patches)
            assert IBOT_MASK_RATIO_MIN <= ratio <= IBOT_MASK_RATIO_MAX

    flat_indices = masks.flatten().nonzero().flatten().to(torch.int64)
    assert bool(torch.equal(batch["mask_indices_list"], flat_indices))
    assert int(batch["n_masked_patches"].item()) == int(flat_indices.shape[0])
    assert batch["masks_weight"].shape == flat_indices.shape

    offset = 0
    for row_idx in range(2 * batch_size):
        count = int(masks[row_idx].sum().item())
        if count > 0:
            row_sum = float(batch["masks_weight"][offset : offset + count].sum().item())
            assert math.isclose(row_sum, 1.0, rel_tol=1e-5, abs_tol=1e-5)
            offset += count
    assert offset == int(batch["masks_weight"].shape[0])

    assert bool(torch.equal(batch["is_pathology"], torch.tensor([False, True, False], dtype=torch.bool)))
    assert bool(torch.equal(batch["is_adc"], torch.tensor([False, True, False], dtype=torch.bool)))
    assert bool(torch.equal(batch["fino_labels"]["seq"], torch.tensor([0, 2, 1], dtype=torch.int64)))
    assert bool(
        torch.equal(
            batch["fino_labels"]["manufacturer_clean"],
            torch.tensor([0, ABSENT_LABEL_SENTINEL, 1], dtype=torch.int64),
        )
    )
    assert bool(
        torch.equal(
            batch["fino_labels"]["field_strength_bucket"],
            torch.tensor([1, ABSENT_LABEL_SENTINEL, 1], dtype=torch.int64),
        )
    )


def test_collate_refuses_invalid_inputs() -> None:
    """Test refusal rules for empty batches, missing vocab, and bad mask arguments."""
    transform = MriDataAugmentationDINO(global_crops_size=128, local_crops_size=64, local_crops_number=0)
    sample    = transform(_make_sample(128, 128), seed=1)

    with pytest.raises(ValueError, match="empty"):
        collate_mri_batch([])
    with pytest.raises(ValueError, match="vocab is required"):
        collate_mri_batch([sample], fino_keys=("seq",))
    with pytest.raises(ValueError, match="divisible"):
        collate_mri_batch([sample], patch_size=15)
    with pytest.raises(ValueError, match="mask_ratio_tuple"):
        collate_mri_batch([sample], mask_ratio_tuple=(0.5, 0.2))
    with pytest.raises(ValueError, match="Unsupported FINO"):
        vocab = MetadataVocab({"seq": {"T1": 0}})
        collate_mri_batch([sample], vocab=vocab, fino_keys=("unknown_key",))


def test_augmentation_reseeds_rng_per_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reseed worker-local RNG when torch.utils.data.get_worker_info reports distinct workers."""
    from types import SimpleNamespace

    transform = MriDataAugmentationDINO(global_crops_size=128, local_crops_size=64, rng_seed=42)

    monkeypatch.setattr(torch.utils.data, "get_worker_info", lambda: SimpleNamespace(id=0, seed=1001))
    rng_w0 = transform._resolve_active_rng(rng=None, seed=None)
    val_w0 = float(rng_w0.random())

    monkeypatch.setattr(torch.utils.data, "get_worker_info", lambda: SimpleNamespace(id=1, seed=2002))
    rng_w1 = transform._resolve_active_rng(rng=None, seed=None)
    val_w1 = float(rng_w1.random())

    expected_w0 = float(np.random.default_rng(1001).random())
    expected_w1 = float(np.random.default_rng(2002).random())
    assert val_w0 == pytest.approx(expected_w0)
    assert val_w1 == pytest.approx(expected_w1)
    assert val_w0 != val_w1
