"""Unit tests for Paper 1 frozen MRI encoder API, schemas, and clinical metrics."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from dinov3.models.vision_transformer import DinoVisionTransformer
from dinov3.mri.constants import (
    ADC_INVERSE_CENTER,
    ADC_INVERSE_SCALE,
    NORM_MODE_ADC,
    NORM_MODE_ZSCORE,
    UINT16_MAX,
    ZSCORE_MIN,
    ZSCORE_SCALE,
)
from dinov3.mri.eval.constants import (
    EVAL_SCHEMA_VERSION,
    ROBUSTNESS_RESOLUTIONS,
)
from dinov3.mri.eval.encoder_api import (
    Dinov3MriFrozenEncoder,
    FrozenMriEncoder,
    compute_binary_dice,
    compute_classification_metrics,
    compute_hd95,
    compute_multiclass_dice,
    compute_pixel_anomaly_metrics,
    compute_regression_metrics,
    extract_dataset_features,
    iter_encoded_batches,
    load_eval_mask_uint8,
    load_eval_slice_float32,
)
from dinov3.mri.eval.schemas import (
    AblationRow,
    BaselineSpec,
    EvalSliceRecord,
    FewShotPoint,
    HospitalPacsReport,
    RobustnessCurvePoint,
    SegmentationMetrics,
    SkullTransferReport,
    assert_disjoint_eval_subjects,
    parse_eval_manifest_json,
    write_eval_json_atomic,
)


def _build_tiny_vit() -> DinoVisionTransformer:
    """Construct an initialized tiny single-channel ViT for fast single-core CPU tests."""
    vit = DinoVisionTransformer(
        img_size            = 256,
        patch_size          = 16,
        in_chans            = 1,
        embed_dim           = 64,
        depth               = 4,
        num_heads           = 4,
        n_storage_tokens    = 4,
        ffn_layer           = "swiglu",
        layerscale_init     = 1e-5,
        pos_embed_rope_base = 100.0,
    )
    vit.init_weights()  # type: ignore[no-untyped-call]
    return vit


def _write_uint16_png(path: Path, array_u16: np.ndarray[tuple[int, ...], np.dtype[np.uint16]]) -> Path:
    """Write a 2D uint16 grayscale PNG to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(array_u16, dtype=np.uint16)).save(path, format="PNG")
    return path


def _write_uint8_png(path: Path, array_u8: np.ndarray[tuple[int, ...], np.dtype[np.uint8]]) -> Path:
    """Write a 2D uint8 grayscale PNG to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(array_u8, dtype=np.uint8)).save(path, format="PNG")
    return path


def _make_record(
    image_path : Path,
    subject_id : str,
    *,
    seq        : str         = "T1",
    plane      : str         = "axial",
    is_adc     : bool        = False,
    norm_mode  : str         = NORM_MODE_ZSCORE,
    strip_path : Path | None = None,
) -> EvalSliceRecord:
    """Create a valid EvalSliceRecord for unit tests."""
    return EvalSliceRecord(
        image_path       = image_path,
        subject_id       = subject_id,
        seq              = seq,
        plane            = plane,
        cohort           = "IXI",
        is_adc           = is_adc,
        norm_mode        = norm_mode,
        is_pathology     = False,
        strip_image_path = strip_path,
    )


def test_frozen_encoder_protocol_shapes_and_unit_norm() -> None:
    """Validate frozen state, Protocol conformance, shapes across resolutions, and L2 norm."""
    backbone = _build_tiny_vit()
    encoder = Dinov3MriFrozenEncoder(
        backbone,
        layer_indices = (0, 1, 2, 3),
        encoder_id    = "tiny_vit_test",
        device        = "cpu",
    )
    assert isinstance(encoder, FrozenMriEncoder)
    assert encoder.encoder_id == "tiny_vit_test"
    assert encoder.embed_dim == 64
    assert encoder.patch_size == 16
    assert not encoder.backbone.training
    assert all(not param.requires_grad for param in encoder.backbone.parameters())

    torch.manual_seed(0)
    for size in ROBUSTNESS_RESOLUTIONS:
        images = torch.randn(2, 1, size, size, dtype=torch.float32)
        bundle = encoder.extract_features(images)
        grid   = size // 16

        assert bundle.global_gap_gmp.shape == (2, 128)
        assert bundle.cls_token.shape == (2, 64)
        assert len(bundle.multiscale_maps) == 4
        for fmap in bundle.multiscale_maps:
            assert fmap.shape == (2, 64, grid, grid)
        assert bundle.anomaly_patch_map.shape == (2, 256, grid, grid)

        patch_norms = torch.linalg.vector_norm(bundle.anomaly_patch_map, dim=1)
        assert torch.allclose(patch_norms, torch.ones_like(patch_norms), atol=1e-5)


def test_frozen_encoder_from_checkpoint_prefixed_and_bare(tmp_path: Path) -> None:
    """Round-trip both backbone-prefixed teacher checkpoints and bare state dicts."""
    source_vit = _build_tiny_vit()
    source_vit.eval()
    bare_state     = {key: val.detach().cpu().clone() for key, val in source_vit.state_dict().items()}
    prefixed_state = {f"backbone.{key}": val for key, val in bare_state.items()}
    prefixed_state["dino_head.mlp.weight"] = torch.ones(4, 4)
    prefixed_state["ibot_head.last.weight"] = torch.ones(2, 2)

    bare_ckpt     = tmp_path / "bare.pt"
    prefixed_ckpt = tmp_path / "teacher_step_0000010.pt"
    torch.save(bare_state, bare_ckpt)
    torch.save(prefixed_state, prefixed_ckpt)

    enc_bare = Dinov3MriFrozenEncoder.from_checkpoint(
        bare_ckpt,
        layer_indices = (0, 1, 2, 3),
        encoder_id    = "bare",
        backbone      = _build_tiny_vit(),
    )
    enc_prefixed = Dinov3MriFrozenEncoder.from_checkpoint(
        prefixed_ckpt,
        layer_indices = (0, 1, 2, 3),
        encoder_id    = "prefixed",
        backbone      = _build_tiny_vit(),
    )

    torch.manual_seed(7)
    x          = torch.randn(1, 1, 128, 128, dtype=torch.float32)
    b_bare     = enc_bare.extract_features(x)
    b_prefixed = enc_prefixed.extract_features(x)

    assert torch.allclose(b_bare.global_gap_gmp, b_prefixed.global_gap_gmp, atol=1e-6)
    assert torch.allclose(b_bare.cls_token, b_prefixed.cls_token, atol=1e-6)
    assert torch.allclose(b_bare.anomaly_patch_map, b_prefixed.anomaly_patch_map, atol=1e-6)


def test_load_slice_exact_inverse_normalization_and_mask(tmp_path: Path) -> None:
    """Match magnetic-procesing uint16 inverse formulas for z-score and ADC slices."""
    raw_u16 = np.array(
        [[0, 16384], [32768, 65535]],
        dtype=np.uint16,
    )
    z_path   = _write_uint16_png(tmp_path / "zscore.png", raw_u16)
    adc_path = _write_uint16_png(tmp_path / "adc.png", raw_u16)

    expected_unit = raw_u16.astype(np.float32) / np.float32(UINT16_MAX)
    expected_z    = expected_unit * np.float32(ZSCORE_SCALE) + np.float32(ZSCORE_MIN)
    expected_adc  = (expected_unit - np.float32(ADC_INVERSE_CENTER)) / np.float32(ADC_INVERSE_SCALE)

    loaded_z   = load_eval_slice_float32(z_path, is_adc=False, norm_mode=NORM_MODE_ZSCORE)
    loaded_adc = load_eval_slice_float32(adc_path, is_adc=True, norm_mode=NORM_MODE_ADC)
    assert np.array_equal(loaded_z, expected_z)
    assert np.array_equal(loaded_adc, expected_adc)

    resized = load_eval_slice_float32(z_path, is_adc=False, norm_mode=NORM_MODE_ZSCORE, target_size=128)
    assert resized.shape == (128, 128)
    assert resized.dtype == np.float32

    mask_u8   = np.array([[0, 1], [1, 0]], dtype=np.uint8)
    mask_path = _write_uint8_png(tmp_path / "mask.png", mask_u8)
    loaded_m  = load_eval_mask_uint8(mask_path, target_size=16)
    assert loaded_m.shape == (16, 16)
    assert set(np.unique(loaded_m).tolist()) == {0, 1}

    mc_path = _write_uint8_png(tmp_path / "mc.png", np.array([[0, 2], [3, 1]], dtype=np.uint8))
    with pytest.raises(ValueError, match="outside"):
        load_eval_mask_uint8(mc_path, allow_multiclass=False)
    loaded_mc = load_eval_mask_uint8(mc_path, allow_multiclass=True)
    assert set(np.unique(loaded_mc).tolist()) == {0, 1, 2, 3}


def test_batched_dataset_feature_extraction(tmp_path: Path) -> None:
    """Extract aligned global and CLS matrices across raw and skull-stripped paths."""
    raw_u16 = np.full((128, 128), 32768, dtype=np.uint16)
    img_a   = _write_uint16_png(tmp_path / "a.png", raw_u16)
    img_b   = _write_uint16_png(tmp_path / "b.png", raw_u16)
    strip_a = _write_uint16_png(tmp_path / "a_strip.png", raw_u16 // 2)
    records = (
        _make_record(img_a, "sub_1", strip_path=strip_a),
        _make_record(img_b, "sub_2"),
    )
    encoder = Dinov3MriFrozenEncoder(_build_tiny_vit(), layer_indices=(0, 1, 2, 3))

    batches = list(iter_encoded_batches(encoder, records, target_size=128, batch_size=1))
    assert len(batches) == 2

    global_feats, cls_feats = extract_dataset_features(encoder, records, target_size=128, batch_size=2)
    assert global_feats.shape == (2, 128)
    assert cls_feats.shape == (2, 64)

    with pytest.raises(ValueError, match="strip_image_path"):
        extract_dataset_features(encoder, records, target_size=128, batch_size=2, use_strip_image=True)


def test_hd95_geometry_dice_and_multiclass_dice() -> None:
    """Validate analytic HD95 on shifted squares, identical masks, and empty masks."""
    mask_a = np.zeros((64, 64), dtype=np.uint8)
    mask_b = np.zeros((64, 64), dtype=np.uint8)
    mask_a[10:30, 10:30] = 1
    mask_b[10:30, 14:34] = 1

    hd_same  = compute_hd95(mask_a, mask_a)
    hd_empty = compute_hd95(mask_a, np.zeros_like(mask_a))
    hd_shift = compute_hd95(mask_a, mask_b, spacing_mm=(1.0, 1.0))

    assert hd_same == 0.0
    assert hd_empty is None
    assert hd_shift is not None
    assert math.isclose(hd_shift, 4.0, rel_tol=1e-6)

    hd_aniso = compute_hd95(mask_a, mask_b, spacing_mm=(1.0, 2.0))
    assert hd_aniso is not None
    assert math.isclose(hd_aniso, 8.0, rel_tol=1e-6)

    # Identical empty masks return 1.0; single empty mask returns 0.0.
    empty = np.zeros((4, 4), dtype=np.uint8)
    assert compute_binary_dice(empty, empty) == 1.0
    assert compute_binary_dice(empty, np.ones((4, 4), dtype=np.uint8)) == 0.0
    assert math.isclose(compute_binary_dice(mask_a, mask_b), 16.0 / 20.0, rel_tol=1e-6)

    pred_mc = np.array([[0, 1], [2, 2]], dtype=np.int32)
    gt_mc   = np.array([[0, 1], [2, 0]], dtype=np.int32)
    mc_dice = compute_multiclass_dice(pred_mc, gt_mc, class_names={0: "bg", 1: "edema", 2: "core"})
    assert "bg" not in mc_dice
    assert mc_dice["edema"] == 1.0
    assert math.isclose(mc_dice["core"], 2.0 / 3.0, rel_tol=1e-6)


def test_classification_regression_and_anomaly_metrics() -> None:
    """Validate binary/multiclass classification, regression, and pixel anomaly metrics."""
    bin_metrics = compute_classification_metrics(
        y_true = [0, 0, 1, 1],
        y_pred = [0, 0, 1, 1],
        y_prob = np.array([0.1, 0.2, 0.8, 0.9], dtype=np.float64),
    )
    assert bin_metrics.auroc == 1.0
    assert bin_metrics.macro_f1 == 1.0
    assert bin_metrics.accuracy == 1.0

    no_prob = compute_classification_metrics([0, 1, 0, 1], [0, 1, 1, 1], y_prob=None)
    assert no_prob.auroc is None
    assert math.isclose(no_prob.accuracy, 0.75, rel_tol=1e-6)

    mc_probs = np.array(
        [
            [0.9, 0.05, 0.05],
            [0.1, 0.8, 0.1],
            [0.05, 0.05, 0.9],
            [0.8, 0.1, 0.1],
            [0.1, 0.85, 0.05],
            [0.05, 0.1, 0.85],
        ],
        dtype=np.float64,
    )
    mc_metrics = compute_classification_metrics([0, 1, 2, 0, 1, 2], [0, 1, 2, 0, 1, 2], y_prob=mc_probs)
    assert mc_metrics.auroc == 1.0
    assert mc_metrics.num_classes == 3

    reg = compute_regression_metrics([10.0, 20.0, 30.0], [11.0, 19.0, 30.0])
    assert math.isclose(reg.mae, 2.0 / 3.0, rel_tol=1e-6)
    assert reg.r2 > 0.98
    with pytest.raises(ValueError, match="at least 2"):
        compute_regression_metrics([10.0], [10.0])

    gt = np.zeros((4, 4), dtype=np.uint8)
    gt[2:, 2:] = 1
    scores = np.where(gt == 1, 0.9, 0.1).astype(np.float32)
    anom   = compute_pixel_anomaly_metrics(scores, gt)
    assert anom.pixel_auroc == 1.0
    assert anom.auprc == 1.0
    assert anom.max_dice == 1.0
    assert anom.num_pixels == 16

    with pytest.raises(ValueError, match="both normal"):
        compute_pixel_anomaly_metrics(scores, np.zeros_like(gt))


def test_leakage_guard_manifest_parser_and_atomic_json(tmp_path: Path) -> None:
    """Validate subject leakage refusal, relative path resolution, and NaN JSON rejection."""
    rec_fit  = _make_record(tmp_path / "a.png", "sub_001")
    rec_eval = _make_record(tmp_path / "b.png", "sub_002")
    assert_disjoint_eval_subjects([rec_fit], [rec_eval])

    with pytest.raises(ValueError, match="sub_001"):
        assert_disjoint_eval_subjects([rec_fit], [rec_fit], context="unit test")

    manifest_path = tmp_path / "sub" / "manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    payload = [
        {
            "image_path": "slices/s1.png",
            "subject_id": "sub_10",
            "seq": "ADC",
            "plane": "sagittal",
            "cohort": "ISLES",
            "is_adc": True,
            "norm_mode": NORM_MODE_ADC,
            "is_pathology": True,
            "mask_path": "masks/m1.png",
            "age_years": 64.5,
        }
    ]
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    parsed = parse_eval_manifest_json(manifest_path)
    assert len(parsed) == 1
    assert parsed[0].image_path == manifest_path.parent / "slices/s1.png"
    assert parsed[0].mask_path == manifest_path.parent / "masks/m1.png"
    assert parsed[0].age_years == 64.5

    report = HospitalPacsReport(
        schema_version               = EVAL_SCHEMA_VERSION,
        encoder_id                   = "enc",
        retrieval_recall_at_1        = 0.8,
        retrieval_recall_at_5        = 0.95,
        retrieval_mrr                = 0.86,
        seq_linear_acc               = 0.98,
        manufacturer_leakage_acc     = 0.42,
        field_strength_leakage_acc   = 0.51,
        continuity_spearman_by_plane = {"axial": 0.91},
        per_seq_rankme               = {"T1": 210.0},
        triage_manifest_path         = None,
        pca_png_path                 = None,
        precision_at_k_top           = None,
        precision_at_k_bottom        = None,
        enrichment_ratio             = None,
    )
    out_json = write_eval_json_atomic(report, tmp_path / "out" / "report.json")
    loaded   = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["schema_version"] == EVAL_SCHEMA_VERSION
    assert loaded["per_seq_rankme"]["T1"] == 210.0

    with pytest.raises(ValueError, match="non-finite"):
        write_eval_json_atomic({"bad": float("nan")}, tmp_path / "out" / "bad.json")

    # Smoke-construct remaining frozen schemas to validate immutability and validation.
    seg = SegmentationMetrics(0.8, 3.0, {"tumor": 0.8}, {"tumor": 3.0}, 1)
    assert seg.per_class_dice["tumor"] == 0.8
    _     = FewShotPoint(0.1, 42, 5, 20, "macro_f1", 0.75)
    _     = RobustnessCurvePoint("gibbs_ringing", 0.5, 0.9, "dice", 0.7, -0.1)
    _     = BaselineSpec("imgnet", "ImageNet", "supervised", 3, False, True, "none")
    _     = AblationRow("no_gram", "dice", 0.7, -0.05, "ablation")
    cls_m = compute_classification_metrics([0, 1], [0, 1], np.array([0.1, 0.9]))
    _     = SkullTransferReport(0.95, 0.9, cls_m, cls_m, cls_m, cls_m, 0.0, 0.0, 0.0, 0.0)
