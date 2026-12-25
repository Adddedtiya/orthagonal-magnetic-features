"""Offline CPU unit tests for Experiment 3 robustness and Experiment 4 baselines."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torchvision.models as tvm
from PIL import Image
from torch import nn

from dinov3.models.vision_transformer import DinoVisionTransformer
from dinov3.mri.constants import (
    ADC_MAX_VALUE,
    ADC_MIN_VALUE,
    NORM_MODE_ADC,
    NORM_MODE_ZSCORE,
    UINT16_MAX,
    ZSCORE_MAX,
    ZSCORE_MIN,
    ZSCORE_SCALE,
)
from dinov3.mri.eval.constants import CORRUPTION_NAMES, ROBUSTNESS_RESOLUTIONS, ROBUSTNESS_SEVERITIES
from dinov3.mri.eval.encoder_api import Dinov3MriFrozenEncoder, FrozenMriEncoder
from dinov3.mri.eval.exp3_robustness import (
    apply_eval_perturbation,
    evaluate_any_axis_consistency,
    evaluate_corruption_degradation_curves,
    evaluate_esoteric_contrast_breakdown,
    evaluate_resolution_degradation_curve,
    evaluate_skull_strip_transfer,
)
from dinov3.mri.eval.exp4_baselines import (
    BASELINE_REGISTRY,
    RgbChannelAdapterEncoder,
    build_baseline_encoder,
    list_baseline_specs,
)
from dinov3.mri.eval.schemas import EvalSliceRecord


def _build_tiny_encoder() -> Dinov3MriFrozenEncoder:
    """Create a tiny frozen single-channel ViT encoder for fast offline tests."""
    vit = DinoVisionTransformer(
        img_size            = 128,
        patch_size          = 16,
        in_chans            = 1,
        embed_dim           = 32,
        depth               = 4,
        num_heads           = 4,
        n_storage_tokens    = 2,
        ffn_layer           = "swiglu",
        layerscale_init     = 1e-5,
        pos_embed_rope_base = 100.0,
    )
    vit.init_weights()  # type: ignore[no-untyped-call]
    return Dinov3MriFrozenEncoder(vit, layer_indices=(0, 1, 2, 3), encoder_id="tiny_vit", device="cpu")


def _write_float_as_uint16_png(
    path  : Path,
    arr_f : np.ndarray[tuple[int, ...], np.dtype[np.float32]],
    *,
    is_adc: bool,
) -> Path:
    """Serialize a float32 MRI slice into lossless uint16 PNG space."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if is_adc:
        unit = np.clip((arr_f * 0.25) + 0.25, 0.0, 1.0)
    else:
        unit = np.clip((arr_f - ZSCORE_MIN) / ZSCORE_SCALE, 0.0, 1.0)
    u16 = np.round(unit * UINT16_MAX).astype(np.uint16)
    Image.fromarray(u16).save(path, format="PNG")
    return path


def _write_mask_png(path: Path, mask_u8: np.ndarray[tuple[int, ...], np.dtype[np.uint8]]) -> Path:
    """Write a binary uint8 PNG mask."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask_u8).save(path, format="PNG")
    return path


def _make_paired_dataset(
    tmp_path: Path,
    *,
    prefix : str,
    specs  : list[tuple[str, int, str, str, bool]],
) -> tuple[EvalSliceRecord, ...]:
    """Create paired raw, skull-stripped, and brain-mask records on disk."""
    records: list[EvalSliceRecord] = []
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, 128), np.linspace(-1.0, 1.0, 128), indexing="ij")
    brain_mask = ((yy * yy + xx * xx) <= 0.45).astype(np.uint8)
    mask_path  = _write_mask_png(tmp_path / f"{prefix}_mask.png", brain_mask)

    for idx, (subject_id, label, seq, plane, is_adc) in enumerate(specs):
        rng      = np.random.default_rng(100 + idx + (0 if prefix == "train" else 1000))
        base_val = 2.0 if label == 1 else -1.5
        if is_adc:
            raw_arr = np.clip(0.5 + 0.6 * label + 0.25 * rng.standard_normal((128, 128)), ADC_MIN_VALUE, ADC_MAX_VALUE)
        else:
            pattern = np.sin((yy + xx) * (3.0 + label * 2.0)) * base_val
            raw_arr = np.clip(pattern + 0.2 * rng.standard_normal((128, 128)), ZSCORE_MIN, ZSCORE_MAX)
        raw_f32   = raw_arr.astype(np.float32)
        bg_val    = ADC_MIN_VALUE if is_adc else ZSCORE_MIN
        strip_f32 = np.where(brain_mask > 0, raw_f32, np.float32(bg_val)).astype(np.float32)

        raw_path   = _write_float_as_uint16_png(tmp_path / f"{prefix}_{idx}_raw.png", raw_f32, is_adc=is_adc)
        strip_path = _write_float_as_uint16_png(tmp_path / f"{prefix}_{idx}_strip.png", strip_f32, is_adc=is_adc)
        records.append(
            EvalSliceRecord(
                image_path       = raw_path,
                subject_id       = subject_id,
                seq              = seq,
                plane            = plane,
                cohort           = "IXI",
                is_adc           = is_adc,
                norm_mode        = NORM_MODE_ADC if is_adc else NORM_MODE_ZSCORE,
                is_pathology     = bool(label == 1),
                mask_path        = mask_path,
                label            = label,
                strip_image_path = strip_path,
            )
        )
    return tuple(records)


def test_apply_eval_perturbation_bounds_and_determinism() -> None:
    """Validate severity 0 returns exact copy and positive severities stay bounded and repeatable."""
    rng      = np.random.default_rng(7)
    qual_img = np.clip(rng.normal(0.0, 1.5, size=(64, 64)), ZSCORE_MIN, ZSCORE_MAX).astype(np.float32)
    adc_img  = np.clip(rng.uniform(0.0, 2.5, size=(64, 64)), ADC_MIN_VALUE, ADC_MAX_VALUE).astype(np.float32)

    for perturbation in CORRUPTION_NAMES:
        zero_out = apply_eval_perturbation(qual_img, perturbation=perturbation, severity=0.0, is_adc=False, seed=42)
        assert np.array_equal(zero_out, qual_img)
        assert zero_out is not qual_img

        out_a = apply_eval_perturbation(qual_img, perturbation=perturbation, severity=0.75, is_adc=False, seed=19)
        out_b = apply_eval_perturbation(qual_img, perturbation=perturbation, severity=0.75, is_adc=False, seed=19)
        assert np.array_equal(out_a, out_b)
        assert not np.array_equal(out_a, qual_img)
        assert bool(np.all(np.isfinite(out_a)))
        assert float(out_a.min()) >= ZSCORE_MIN
        assert float(out_a.max()) <= ZSCORE_MAX

        adc_out = apply_eval_perturbation(adc_img, perturbation=perturbation, severity=1.0, is_adc=True, seed=19)
        assert bool(np.all(np.isfinite(adc_out)))
        assert float(adc_out.min()) >= ADC_MIN_VALUE
        assert float(adc_out.max()) <= ADC_MAX_VALUE

    with pytest.raises(ValueError, match="Unsupported perturbation"):
        apply_eval_perturbation(qual_img, perturbation="invalid_fx", severity=0.5, is_adc=False, seed=0)
    with pytest.raises(ValueError, match="severity"):
        apply_eval_perturbation(qual_img, perturbation="gibbs_ringing", severity=1.5, is_adc=False, seed=0)


def test_skull_strip_transfer_metrics_and_leakage_guard(tmp_path: Path) -> None:
    """Validate brain-interior cosine, Recall@1, transfer deltas, and disjoint-subject guard."""
    encoder = _build_tiny_encoder()
    train_records = _make_paired_dataset(
        tmp_path,
        prefix="train",
        specs=[
            ("tr_1", 0, "T1", "axial", False),
            ("tr_2", 0, "T2", "axial", False),
            ("tr_3", 1, "T1", "axial", False),
            ("tr_4", 1, "T2", "axial", False),
        ],
    )
    eval_records = _make_paired_dataset(
        tmp_path,
        prefix="eval",
        specs=[
            ("ev_1", 0, "T1", "axial", False),
            ("ev_2", 0, "FLAIR", "coronal", False),
            ("ev_3", 1, "T1", "sagittal", False),
            ("ev_4", 1, "DWI", "axial", False),
        ],
    )

    report = evaluate_skull_strip_transfer(
        encoder,
        train_records,
        eval_records,
        target_size = 128,
        batch_size  = 2,
        seed        = 42,
    )
    assert math.isfinite(report.brain_patch_cosine)
    assert -1.0 <= report.brain_patch_cosine <= 1.0
    assert 0.0 <= report.recall_at_1_strip_to_raw <= 1.0
    assert math.isclose(
        report.delta_macro_f1_raw_to_strip,
        report.raw_to_strip.macro_f1 - report.raw_to_raw.macro_f1,
        abs_tol=1e-12,
    )
    assert math.isclose(
        report.delta_macro_f1_strip_to_raw,
        report.strip_to_raw.macro_f1 - report.strip_to_strip.macro_f1,
        abs_tol=1e-12,
    )
    if report.raw_to_strip.auroc is not None and report.raw_to_raw.auroc is not None:
        assert report.delta_auroc_raw_to_strip is not None
        assert math.isclose(
            report.delta_auroc_raw_to_strip,
            report.raw_to_strip.auroc - report.raw_to_raw.auroc,
            abs_tol=1e-12,
        )

    with pytest.raises(ValueError, match="Subject leakage"):
        evaluate_skull_strip_transfer(encoder, train_records, train_records, target_size=128)


def test_degradation_curves_and_stratified_breakdowns(tmp_path: Path) -> None:
    """Validate corruption curves, resolution curves, axis stratification, and contrast breakdown."""
    encoder = _build_tiny_encoder()
    train_records = _make_paired_dataset(
        tmp_path,
        prefix="train",
        specs=[
            ("tr_1", 0, "T1", "axial", False),
            ("tr_2", 0, "PD", "coronal", False),
            ("tr_3", 1, "T2", "sagittal", False),
            ("tr_4", 1, "ADC", "axial", True),
        ],
    )
    eval_records = _make_paired_dataset(
        tmp_path,
        prefix="eval",
        specs=[
            ("ev_1", 0, "T1", "axial", False),
            ("ev_2", 1, "T2", "axial", False),
            ("ev_3", 0, "PD", "coronal", False),
            ("ev_4", 1, "ADC", "coronal", True),
        ],
    )

    corr_points = evaluate_corruption_degradation_curves(
        encoder,
        train_records,
        eval_records,
        perturbations = CORRUPTION_NAMES,
        severities    = ROBUSTNESS_SEVERITIES,
        target_size   = 128,
        batch_size    = 2,
    )
    assert len(corr_points) == len(CORRUPTION_NAMES) * len(ROBUSTNESS_SEVERITIES)
    for point in corr_points:
        if point.severity == 0.0:
            assert math.isclose(point.feature_cosine, 1.0, abs_tol=1e-5)
            assert point.metric_delta == 0.0

    res_points = evaluate_resolution_degradation_curve(
        encoder,
        train_records,
        eval_records,
        resolutions = ROBUSTNESS_RESOLUTIONS,
        eval_size   = 128,
        batch_size  = 2,
    )
    assert len(res_points) == len(ROBUSTNESS_RESOLUTIONS)
    for point in res_points:
        assert point.perturbation == "resolution_downsample"
        assert math.isfinite(point.feature_cosine)

    axis_results = evaluate_any_axis_consistency(encoder, train_records, eval_records, target_size=128, batch_size=2)
    assert set(axis_results.keys()) == {"axial", "coronal", "sagittal"}
    assert axis_results["axial"] is not None
    assert axis_results["coronal"] is not None
    assert axis_results["sagittal"] is None

    contrast_results = evaluate_esoteric_contrast_breakdown(
        encoder,
        train_records,
        eval_records,
        target_size = 128,
        batch_size  = 2,
    )
    assert contrast_results["esoteric"] is not None
    assert contrast_results["esoteric"].num_samples == 2
    assert contrast_results["structural"] is not None
    assert contrast_results["structural"].num_samples == 2
    for seq_key in ("ADC", "PD", "T1", "T2"):
        assert contrast_results[seq_key] is not None


def test_baseline_registry_and_offline_rgb_adapter() -> None:
    """Validate all eight baseline specs, weight guards, and offline ResNet-50 RGB adaptation."""
    expected_ids = {
        "mri_vitb16_teacher",
        "dinov3_natural_vitb16",
        "dinov2_natural_vitb14",
        "imagenet_resnet50",
        "imagenet_convnext_small",
        "radimagenet_resnet50",
        "braindino_2d",
        "brainiac_3d",
    }
    assert set(BASELINE_REGISTRY.keys()) == expected_ids
    listed = list_baseline_specs()
    assert len(listed) == 8
    assert [spec.baseline_id for spec in listed] == sorted(expected_ids)
    for spec in listed:
        assert spec.potential_pretrain_overlap_note.strip() != ""

    with pytest.raises(KeyError, match="missing_model"):
        build_baseline_encoder("missing_model", allow_uninitialized=True)
    with pytest.raises(ValueError, match="weights_path"):
        build_baseline_encoder("imagenet_resnet50", allow_uninitialized=False)
    with pytest.raises(NotImplementedError, match="external"):
        build_baseline_encoder("braindino_2d", allow_uninitialized=True)
    with pytest.raises(NotImplementedError, match="external"):
        build_baseline_encoder("brainiac_3d", allow_uninitialized=True)

    enc_resnet = build_baseline_encoder("imagenet_resnet50", allow_uninitialized=True, device="cpu")
    assert isinstance(enc_resnet, FrozenMriEncoder)
    assert isinstance(enc_resnet, RgbChannelAdapterEncoder)
    assert enc_resnet.embed_dim == 2048
    assert enc_resnet.patch_size == 32

    torch.manual_seed(0)
    sample = torch.randn(2, 1, 128, 128, dtype=torch.float32)
    bundle = enc_resnet.extract_features(sample)
    assert bundle.global_gap_gmp.shape == (2, 4096)
    assert bundle.cls_token.shape == (2, 2048)
    assert len(bundle.multiscale_maps) == 4
    assert bundle.anomaly_patch_map.shape == (2, 256 + 512 + 1024 + 2048, 32, 32)
    norms = torch.linalg.vector_norm(bundle.anomaly_patch_map, dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    # Direct wrapping of a custom single-map ResNet-50 stem extractor operates offline.
    raw_resnet = tvm.resnet50(weights=None)
    stem_only = nn.Sequential(
        raw_resnet.conv1,
        raw_resnet.bn1,
        raw_resnet.relu,
        raw_resnet.maxpool,
        raw_resnet.layer1,
    )
    direct_enc = RgbChannelAdapterEncoder(stem_only, encoder_id="resnet50_s1", embed_dim=256, patch_size=4)
    assert isinstance(direct_enc, FrozenMriEncoder)
    direct_bundle = direct_enc.extract_features(sample)
    assert direct_bundle.global_gap_gmp.shape == (2, 512)
    assert direct_bundle.cls_token.shape == (2, 256)
    assert len(direct_bundle.multiscale_maps) == 1
    direct_norms = torch.linalg.vector_norm(direct_bundle.anomaly_patch_map, dim=1)
    assert torch.allclose(direct_norms, torch.ones_like(direct_norms), atol=1e-5)
