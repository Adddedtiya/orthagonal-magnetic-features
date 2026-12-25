"""Offline unit tests for Paper 1 Experiments 5 (ablations) and 7 (hospital PACS)."""

from __future__ import annotations

import csv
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
    PLANES,
    UINT16_MAX,
    ZSCORE_MIN,
    ZSCORE_SCALE,
)
from dinov3.mri.eval.constants import EVAL_SCHEMA_VERSION
from dinov3.mri.eval.encoder_api import Dinov3MriFrozenEncoder
from dinov3.mri.eval.exp5_ablations import (
    apply_naive_zscore_gamma_ablation,
    run_adc_physics_ablation,
    run_checkpoint_progression_ablation,
)
from dinov3.mri.eval.exp7_hospital_pacs import (
    compute_triage_enrichment,
    evaluate_clinical_representation_health,
    evaluate_cross_sequence_retrieval,
    evaluate_dicom_tag_disentanglement,
    evaluate_intra_volume_continuity,
    run_hospital_pacs_suite,
    run_zero_shot_anomaly_triage,
)
from dinov3.mri.eval.schemas import (
    EncoderFeatureBundle,
    EvalSliceRecord,
    HospitalPacsReport,
)

_TEST_IMG_SIZE : int = 128
_TEST_PATCH_SZ : int = 16
_TEST_DIM      : int = 64
_TEST_GRID     : int = _TEST_IMG_SIZE // _TEST_PATCH_SZ


def _build_tiny_encoder(encoder_id: str = "tiny_vit_128", seed: int = 0) -> Dinov3MriFrozenEncoder:
    """Construct an initialized tiny single-channel frozen encoder for CPU tests."""
    torch.manual_seed(seed)
    vit = DinoVisionTransformer(
        img_size            = _TEST_IMG_SIZE,
        patch_size          = _TEST_PATCH_SZ,
        in_chans            = 1,
        embed_dim           = _TEST_DIM,
        depth               = 4,
        num_heads           = 4,
        n_storage_tokens    = 4,
        ffn_layer           = "swiglu",
        layerscale_init     = 1e-5,
        pos_embed_rope_base = 100.0,
    )
    vit.init_weights()  # type: ignore[no-untyped-call]
    return Dinov3MriFrozenEncoder(
        vit,
        layer_indices = (0, 1, 2, 3),
        encoder_id    = encoder_id,
        device        = "cpu",
    )


def _encode_adc_u16(
    adc_f32: np.ndarray[tuple[int, ...], np.dtype[np.float32]],
) -> np.ndarray[tuple[int, ...], np.dtype[np.uint16]]:
    """Map float32 ADC intensities into lossless uint16 PNG storage values."""
    unit = np.clip(adc_f32 * np.float32(ADC_INVERSE_SCALE) + np.float32(ADC_INVERSE_CENTER), 0.0, 1.0)
    return np.asarray(np.rint(unit * np.float32(UINT16_MAX)), dtype=np.uint16)


def _encode_zscore_u16(
    val_f32: np.ndarray[tuple[int, ...], np.dtype[np.float32]],
) -> np.ndarray[tuple[int, ...], np.dtype[np.uint16]]:
    """Map float32 z-score intensities into lossless uint16 PNG storage values."""
    unit = np.clip((val_f32 - np.float32(ZSCORE_MIN)) / np.float32(ZSCORE_SCALE), 0.0, 1.0)
    return np.asarray(np.rint(unit * np.float32(UINT16_MAX)), dtype=np.uint16)


def _write_uint16_png(path: Path, arr_u16: np.ndarray[tuple[int, ...], np.dtype[np.uint16]]) -> Path:
    """Write a 2D uint16 grayscale PNG file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(arr_u16, dtype=np.uint16)).save(path, format="PNG")
    return path


def _write_uint8_png(path: Path, arr_u8: np.ndarray[tuple[int, ...], np.dtype[np.uint8]]) -> Path:
    """Write a 2D uint8 grayscale PNG file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(arr_u8, dtype=np.uint8)).save(path, format="PNG")
    return path


def _make_adc_pattern(seed: int, *, lesion: bool = False) -> np.ndarray[tuple[int, ...], np.dtype[np.uint16]]:
    """Build a synthetic 128x128 ADC slice with an optional focal low-ADC lesion."""
    rng  = np.random.default_rng(seed)
    base = rng.normal(loc=0.8, scale=0.15, size=(_TEST_IMG_SIZE, _TEST_IMG_SIZE)).astype(np.float32)
    base = np.clip(base, -0.5, 2.5)
    if lesion:
        base[32:64, 48:80] = 0.05
    return _encode_adc_u16(base)


def _make_zscore_pattern(base_level: float, seed: int) -> np.ndarray[tuple[int, ...], np.dtype[np.uint16]]:
    """Build a synthetic 128x128 z-score slice centered at base_level."""
    rng  = np.random.default_rng(seed)
    grid = np.linspace(-1.0, 1.0, _TEST_IMG_SIZE, dtype=np.float32)
    ramp = np.outer(grid, grid) * np.float32(base_level)
    arr = np.clip(
        ramp + rng.normal(loc=base_level, scale=0.25, size=(_TEST_IMG_SIZE, _TEST_IMG_SIZE)).astype(np.float32),
        -4.5,
        4.5,
    )
    return _encode_zscore_u16(arr)


def _make_record(
    image_path : Path,
    subject_id : str,
    *,
    seq            : str          = "T1",
    plane          : str          = "axial",
    cohort         : str          = "HOSP_RAW",
    is_adc         : bool         = False,
    is_pathology   : bool         = False,
    mask_path      : Path | None  = None,
    study_id       : str | None   = None,
    series_id      : str | None   = None,
    slice_coord_mm : float | None = None,
    manufacturer   : str | None   = None,
    field_strength : str | None   = None,
) -> EvalSliceRecord:
    """Create a validated EvalSliceRecord for offline tests."""
    return EvalSliceRecord(
        image_path     = image_path,
        subject_id     = subject_id,
        seq            = seq,
        plane          = plane,
        cohort         = cohort,
        is_adc         = is_adc,
        norm_mode      = NORM_MODE_ADC if is_adc else NORM_MODE_ZSCORE,
        is_pathology   = is_pathology,
        mask_path      = mask_path,
        study_id       = study_id,
        series_id      = series_id,
        slice_coord_mm = slice_coord_mm,
        manufacturer   = manufacturer,
        field_strength = field_strength,
    )


class _MeanVectorStubEncoder:
    """Emit deterministic embeddings derived from mean slice intensity for protocol tests."""

    def __init__(self, encoder_id: str = "stub_mean") -> None:
        self._encoder_id = encoder_id
        self._embed_dim  = 4
        self._patch_size = _TEST_PATCH_SZ

    @property
    def encoder_id(self) -> str:
        return self._encoder_id

    @property
    def embed_dim(self) -> int:
        return self._embed_dim

    @property
    def patch_size(self) -> int:
        return self._patch_size

    def extract_features(self, images: torch.Tensor) -> EncoderFeatureBundle:
        """Encode image means as unit-circle angles so matching intensities align."""
        batch = int(images.shape[0])
        means = images.mean(dim=(1, 2, 3), dtype=torch.float32)
        cls_v = torch.stack(
            (
                torch.cos(means),
                torch.sin(means),
                torch.cos(2.0 * means),
                torch.sin(2.0 * means),
            ),
            dim=1,
        )
        global_v = torch.cat((cls_v, cls_v), dim=1)
        fmap     = cls_v[:, :, None, None].expand(batch, self._embed_dim, _TEST_GRID, _TEST_GRID).contiguous()
        norms    = torch.linalg.vector_norm(fmap, dim=1, keepdim=True).clamp(min=1e-12)
        return EncoderFeatureBundle(
            global_gap_gmp    = global_v,
            cls_token         = cls_v,
            multiscale_maps   = (fmap,),
            anomaly_patch_map = fmap / norms,
        )


class _PixelIntensityPatchStubEncoder:
    """Map spatial pixel values directly into L2-normalized anomaly patch vectors."""

    def __init__(self, encoder_id: str = "stub_patch") -> None:
        self._encoder_id = encoder_id
        self._embed_dim  = 2
        self._patch_size = _TEST_PATCH_SZ

    @property
    def encoder_id(self) -> str:
        return self._encoder_id

    @property
    def embed_dim(self) -> int:
        return self._embed_dim

    @property
    def patch_size(self) -> int:
        return self._patch_size

    def extract_features(self, images: torch.Tensor) -> EncoderFeatureBundle:
        """Encode each patch mean as (cos(theta), sin(theta)) for predictable anomaly scores."""
        pooled = torch.nn.functional.avg_pool2d(images, kernel_size=_TEST_PATCH_SZ, stride=_TEST_PATCH_SZ)
        theta  = pooled * 1.5
        p_map  = torch.cat((torch.cos(theta), torch.sin(theta)), dim=1)
        cls_v  = p_map.mean(dim=(2, 3))
        glob_v = torch.cat((cls_v, cls_v), dim=1)
        return EncoderFeatureBundle(
            global_gap_gmp    = glob_v,
            cls_token         = cls_v,
            multiscale_maps   = (p_map,),
            anomaly_patch_map = p_map,
        )


def test_naive_zscore_gamma_ablation_transforms_and_validates() -> None:
    """Transform non-constant slices into [-5, 5], stay finite, and reject invalid input."""
    rng = np.random.default_rng(42)
    slice_arr = np.linspace(0.0, 2.5, _TEST_IMG_SIZE * _TEST_IMG_SIZE, dtype=np.float32).reshape(
        _TEST_IMG_SIZE, _TEST_IMG_SIZE
    )
    out = apply_naive_zscore_gamma_ablation(slice_arr, rng)
    assert out.shape == slice_arr.shape
    assert out.dtype == np.float32
    assert bool(np.all(np.isfinite(out)))
    assert float(np.min(out)) >= -5.0
    assert float(np.max(out)) <= 5.0
    assert not np.allclose(out, slice_arr)

    const_arr = np.full((8, 8), 1.2, dtype=np.float32)
    const_out = apply_naive_zscore_gamma_ablation(const_arr, np.random.default_rng(7))
    assert bool(np.all(np.isfinite(const_out)))

    with pytest.raises(ValueError, match="2D"):
        apply_naive_zscore_gamma_ablation(np.ones((4, 4, 1), dtype=np.float32), rng)
    bad_nan = slice_arr.copy()
    bad_nan[0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        apply_naive_zscore_gamma_ablation(bad_nan, rng)


def test_run_adc_physics_ablation_returns_rows_and_guards_leakage(tmp_path: Path) -> None:
    """Return 3 AblationRow entries with exact deltas, refuse pathology, and write JSON."""
    healthy_a = _write_uint16_png(tmp_path / "h1.png", _make_adc_pattern(1))
    healthy_b = _write_uint16_png(tmp_path / "h2.png", _make_adc_pattern(2))
    test_img  = _write_uint16_png(tmp_path / "t1.png", _make_adc_pattern(3, lesion=True))
    mask_u8   = np.zeros((_TEST_IMG_SIZE, _TEST_IMG_SIZE), dtype=np.uint8)
    mask_u8[32:64, 48:80] = 1
    test_mask = _write_uint8_png(tmp_path / "t1_mask.png", mask_u8)

    healthy_recs = (
        _make_record(healthy_a, "sub_h1", seq="ADC", is_adc=True, is_pathology=False),
        _make_record(healthy_b, "sub_h2", seq="ADC", is_adc=True, is_pathology=False),
    )
    test_recs = (_make_record(test_img, "sub_t1", seq="ADC", is_adc=True, is_pathology=True, mask_path=test_mask),)

    phys_enc  = _build_tiny_encoder("phys", seed=1)
    naive_enc = _build_tiny_encoder("naive", seed=2)
    out_json  = tmp_path / "exp5" / "adc_ablation.json"

    rows = run_adc_physics_ablation(
        phys_enc,
        naive_enc,
        healthy_recs,
        test_recs,
        target_size   = _TEST_IMG_SIZE,
        batch_size    = 2,
        seed          = 11,
        out_json_path = out_json,
    )
    assert len(rows) == 3
    assert [row.metric_name for row in rows] == ["pixel_auroc", "auprc", "max_dice"]
    for row in rows:
        assert row.variant == "adc_physical_clamp"
        assert math.isfinite(row.metric_value)
        assert math.isfinite(row.delta_vs_reference)
        assert 0.0 <= row.metric_value <= 1.0
        assert "adc_naive_zscore_gamma" in row.notes

    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(loaded) == 3
    assert loaded[0]["metric_name"] == "pixel_auroc"

    bad_healthy = (_make_record(healthy_a, "sub_h1", seq="ADC", is_adc=True, is_pathology=True),)
    with pytest.raises(ValueError, match="Pathology"):
        run_adc_physics_ablation(phys_enc, naive_enc, bad_healthy, test_recs, target_size=_TEST_IMG_SIZE)

    overlap_test = (_make_record(test_img, "sub_h1", seq="ADC", is_adc=True, is_pathology=True, mask_path=test_mask),)
    with pytest.raises(ValueError, match="sub_h1"):
        run_adc_physics_ablation(phys_enc, naive_enc, healthy_recs, overlap_test, target_size=_TEST_IMG_SIZE)


def test_run_checkpoint_progression_ablation_deltas_and_key_validation(tmp_path: Path) -> None:
    """Compute exact progression deltas vs reference and reject mismatched metric keys."""
    enc_a = _build_tiny_encoder("ckpt_A_256", seed=1)
    enc_b = _build_tiny_encoder("ckpt_B_512", seed=2)
    enc_c = _build_tiny_encoder("ckpt_C_512_gram_fino", seed=3)

    scores_map = {
        "ckpt_A_256": {"auroc": 0.70, "dice": 0.60},
        "ckpt_B_512": {"auroc": 0.78, "dice": 0.69},
        "ckpt_C_512_gram_fino": {"auroc": 0.85, "dice": 0.76},
    }
    out_json = tmp_path / "exp5" / "progression.json"
    rows = run_checkpoint_progression_ablation(
        [("ckpt_A_256", enc_a), ("ckpt_B_512", enc_b), ("ckpt_C_512_gram_fino", enc_c)],
        lambda enc: scores_map[enc.encoder_id],
        out_json_path=out_json,
    )
    assert len(rows) == 6
    by_key = {(row.variant, row.metric_name): row for row in rows}
    assert by_key[("ckpt_A_256", "auroc")].delta_vs_reference == 0.0
    assert math.isclose(by_key[("ckpt_B_512", "dice")].delta_vs_reference, 0.09, abs_tol=1e-9)
    assert math.isclose(by_key[("ckpt_C_512_gram_fino", "auroc")].delta_vs_reference, 0.15, abs_tol=1e-9)

    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(loaded) == 6

    explicit_rows = run_checkpoint_progression_ablation(
        [("ckpt_A_256", enc_a), ("ckpt_B_512", enc_b)],
        lambda enc: scores_map[enc.encoder_id],
        reference_name="ckpt_B_512",
    )
    exp_map = {(row.variant, row.metric_name): row for row in explicit_rows}
    assert math.isclose(exp_map[("ckpt_A_256", "auroc")].delta_vs_reference, -0.08, abs_tol=1e-9)
    assert exp_map[("ckpt_B_512", "dice")].delta_vs_reference == 0.0

    with pytest.raises(ValueError, match="differ"):
        run_checkpoint_progression_ablation(
            [("ckpt_A_256", enc_a), ("ckpt_B_512", enc_b)],
            lambda enc: {"auroc": 0.7} if enc.encoder_id == "ckpt_A_256" else {"dice": 0.8},
        )

    with pytest.raises(ValueError, match="absent"):
        run_checkpoint_progression_ablation(
            [("ckpt_A_256", enc_a)],
            lambda _enc: {"auroc": 0.7},
            reference_name="missing",
        )


def test_exp7_cross_sequence_retrieval_exclusions(tmp_path: Path) -> None:
    """Match cross-sequence same-patient vectors and return None for single-series cohorts."""
    stub = _MeanVectorStubEncoder()
    # Two patients, each with T1 and T2 slices sharing identical mean intensity per patient.
    p1_t1 = _write_uint16_png(
        tmp_path / "p1_t1.png", _encode_zscore_u16(np.full((_TEST_IMG_SIZE, _TEST_IMG_SIZE), 0.2, dtype=np.float32))
    )
    p1_t2 = _write_uint16_png(
        tmp_path / "p1_t2.png", _encode_zscore_u16(np.full((_TEST_IMG_SIZE, _TEST_IMG_SIZE), 0.2, dtype=np.float32))
    )
    p2_t1 = _write_uint16_png(
        tmp_path / "p2_t1.png", _encode_zscore_u16(np.full((_TEST_IMG_SIZE, _TEST_IMG_SIZE), 2.2, dtype=np.float32))
    )
    p2_t2 = _write_uint16_png(
        tmp_path / "p2_t2.png", _encode_zscore_u16(np.full((_TEST_IMG_SIZE, _TEST_IMG_SIZE), 2.2, dtype=np.float32))
    )

    records = (
        _make_record(p1_t1, "p1", seq="T1", series_id="s1_t1"),
        _make_record(p1_t2, "p1", seq="T2", series_id="s1_t2"),
        _make_record(p2_t1, "p2", seq="T1", series_id="s2_t1"),
        _make_record(p2_t2, "p2", seq="T2", series_id="s2_t2"),
    )
    r1, r5, mrr = evaluate_cross_sequence_retrieval(stub, records, target_size=_TEST_IMG_SIZE, batch_size=2)
    assert r1 == 1.0
    assert r5 == 1.0
    assert mrr == 1.0

    # Single-series cohort has zero valid cross-sequence positives.
    single_series = (
        _make_record(p1_t1, "p1", seq="T1", series_id="only_series"),
        _make_record(p1_t2, "p1", seq="T2", series_id="only_series"),
    )
    assert evaluate_cross_sequence_retrieval(stub, single_series, target_size=_TEST_IMG_SIZE) == (None, None, None)

    # Same (subject_id, seq) with distinct series_id is excluded as well.
    same_seq_only = (
        _make_record(p1_t1, "p1", seq="T1", series_id="ser_a"),
        _make_record(p1_t2, "p1", seq="T1", series_id="ser_b"),
        _make_record(p2_t1, "p2", seq="T1", series_id="ser_c"),
    )
    assert evaluate_cross_sequence_retrieval(stub, same_seq_only, target_size=_TEST_IMG_SIZE) == (None, None, None)


def test_exp7_dicom_tag_disentanglement_and_continuity(tmp_path: Path) -> None:
    """Measure within-sequence DICOM leakage, enforce disjointness, and compute plane rho."""
    encoder = _build_tiny_encoder("enc_pacs", seed=5)

    train_recs : list[EvalSliceRecord] = []
    eval_recs  : list[EvalSliceRecord] = []
    idx = 0
    for split_name, target_list, subj_prefix in (("train", train_recs, "tr"), ("eval", eval_recs, "ev")):
        for seq_idx, seq in enumerate(("T1", "T2")):
            for man_idx, manufacturer in enumerate(("Siemens", "GE")):
                for fld_idx, field in enumerate(("1.5T", "3T")):
                    idx += 1
                    level = float(seq_idx * 1.2 + man_idx * 0.25 + fld_idx * 0.1 - 1.0)
                    img_p = _write_uint16_png(tmp_path / f"{split_name}_{idx}.png", _make_zscore_pattern(level, idx))
                    target_list.append(
                        _make_record(
                            img_p,
                            f"{subj_prefix}_{man_idx}_{fld_idx}",
                            seq            = seq,
                            manufacturer   = manufacturer,
                            field_strength = field,
                        )
                    )

    seq_acc, man_acc, fld_acc = evaluate_dicom_tag_disentanglement(
        encoder,
        train_recs,
        eval_recs,
        target_size = _TEST_IMG_SIZE,
        batch_size  = 4,
    )
    assert seq_acc is not None and 0.0 <= seq_acc <= 1.0
    assert man_acc is not None and 0.0 <= man_acc <= 1.0
    assert fld_acc is not None and 0.0 <= fld_acc <= 1.0

    with pytest.raises(ValueError, match="tr_0_0"):
        evaluate_dicom_tag_disentanglement(encoder, train_recs, [train_recs[0]], target_size=_TEST_IMG_SIZE)

    # Confounded manufacturer (Siemens only in T1, GE only in T2) yields None for within-seq leakage.
    conf_train = [
        _make_record(train_recs[0].image_path, "ct1", seq="T1", manufacturer="Siemens"),
        _make_record(train_recs[4].image_path, "ct2", seq="T2", manufacturer="GE"),
    ]
    conf_eval = [
        _make_record(eval_recs[0].image_path, "ce1", seq="T1", manufacturer="Siemens"),
        _make_record(eval_recs[4].image_path, "ce2", seq="T2", manufacturer="GE"),
    ]
    c_seq, c_man, c_fld = evaluate_dicom_tag_disentanglement(
        encoder,
        conf_train,
        conf_eval,
        target_size=_TEST_IMG_SIZE,
    )
    assert c_seq is not None
    assert c_man is None
    assert c_fld is None

    # 3-axis continuity using monotonic intensity progression per plane.
    stub = _MeanVectorStubEncoder()
    cont_recs: list[EvalSliceRecord] = []
    for p_idx, plane in enumerate(PLANES):
        for s_idx in range(5):
            coord = float(s_idx * 4.0)
            val   = np.full((_TEST_IMG_SIZE, _TEST_IMG_SIZE), float(s_idx) * 0.25, dtype=np.float32)
            path  = _write_uint16_png(tmp_path / f"cont_{p_idx}_{s_idx}.png", _encode_zscore_u16(val))
            cont_recs.append(
                _make_record(
                    path,
                    "cont_sub",
                    seq            = "T1",
                    plane          = plane,
                    series_id      = f"ser_{plane}",
                    slice_coord_mm = coord,
                )
            )
    # Add a short group (< 3 slices) and a missing-coord slice that stay skipped.
    cont_recs.append(_make_record(cont_recs[0].image_path, "short_sub", plane="axial", slice_coord_mm=0.0))
    cont_recs.append(_make_record(cont_recs[0].image_path, "none_sub", plane="axial", slice_coord_mm=None))

    rho_map = evaluate_intra_volume_continuity(stub, cont_recs, target_size=_TEST_IMG_SIZE, batch_size=4)
    assert set(rho_map.keys()) == set(PLANES)
    for plane in PLANES:
        rho = rho_map[plane]
        assert rho is not None
        assert math.isfinite(rho)
        assert rho > 0.9


def test_exp7_representation_health_triage_enrichment_and_suite(tmp_path: Path) -> None:
    """Test RankMe/PCA PNG export, blinded triage CSV/JSON, enrichment ratios, and full suite."""
    encoder = _build_tiny_encoder("enc_suite", seed=9)

    public_healthy: list[EvalSliceRecord] = []
    for idx in range(3):
        p = _write_uint16_png(tmp_path / f"pub_{idx}.png", _make_zscore_pattern(0.0, 100 + idx))
        public_healthy.append(_make_record(p, f"pub_s{idx}", seq="T1", cohort="IXI", is_pathology=False))

    hosp_train : list[EvalSliceRecord] = []
    hosp_eval  : list[EvalSliceRecord] = []
    for split_list, prefix, base_seed in ((hosp_train, "htr", 200), (hosp_eval, "hev", 300)):
        for s_idx, (subj_tag, level) in enumerate((("norm", 0.0), ("anom", 3.5))):
            for seq_idx, seq in enumerate(("T1", "T2")):
                for sl_idx in range(3):
                    img_p = _write_uint16_png(
                        tmp_path / f"{prefix}_{subj_tag}_{seq}_{sl_idx}.png",
                        _make_zscore_pattern(level + sl_idx * 0.2, base_seed + s_idx * 10 + seq_idx * 3 + sl_idx),
                    )
                    split_list.append(
                        _make_record(
                            img_p,
                            f"{prefix}_{subj_tag}",
                            seq            = seq,
                            plane          = PLANES[seq_idx % len(PLANES)],
                            cohort         = "HOSP_RAW",
                            study_id       = f"study_{prefix}_{subj_tag}",
                            series_id      = f"ser_{prefix}_{subj_tag}_{seq}",
                            slice_coord_mm = float(sl_idx * 5.0),
                            manufacturer   = "Siemens" if subj_tag == "norm" else "GE",
                            field_strength = "1.5T" if sl_idx % 2 == 0 else "3T",
                        )
                    )

    # Representation health with RankMe and atomic PCA PNG.
    pca_png = tmp_path / "health" / "pca.png"
    rankme_map, saved_pca = evaluate_clinical_representation_health(
        encoder,
        hosp_train,
        out_pca_png    = pca_png,
        target_size    = _TEST_IMG_SIZE,
        batch_size     = 4,
        max_pca_images = 4,
    )
    assert saved_pca == pca_png
    assert pca_png.exists() and pca_png.stat().st_size > 0
    with Image.open(pca_png) as img:
        assert img.mode == "RGB"
        assert img.size[0] >= _TEST_IMG_SIZE and img.size[1] >= _TEST_IMG_SIZE
    assert set(rankme_map.keys()) == {"T1", "T2"}
    assert all(math.isfinite(val) and val > 0.0 for val in rankme_map.values())

    # Triage with predictable patch encoder: high-intensity anomaly scores above normal.
    patch_stub = _PixelIntensityPatchStubEncoder("stub_triage")
    triage_dir = tmp_path / "triage"
    t_json, t_csv = run_zero_shot_anomaly_triage(
        patch_stub,
        public_healthy,
        hosp_train + hosp_eval,
        out_dir     = triage_dir,
        top_k       = 2,
        target_size = _TEST_IMG_SIZE,
        batch_size  = 4,
        seed        = 13,
    )
    manifest = json.loads(t_json.read_text(encoding="utf-8"))
    assert manifest["effective_k"] == 2
    assert manifest["num_studies"] == 4
    assert all("anom" in entry["study_id"] for entry in manifest["top_k_studies"])
    assert all("norm" in entry["study_id"] for entry in manifest["bottom_k_studies"])

    with t_csv.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 4
    assert set(rows[0].keys()) == {
        "blind_review_id",
        "subject_id",
        "study_id",
        "cohort",
        "slice_count",
        "radiologist_abnormal_0_or_1",
    }
    assert all(row["radiologist_abnormal_0_or_1"] == "" for row in rows)

    bad_pub = [_make_record(public_healthy[0].image_path, "pub_bad", seq="T1", is_pathology=True)]
    with pytest.raises(ValueError, match="Pathology"):
        run_zero_shot_anomaly_triage(patch_stub, bad_pub, hosp_eval, out_dir=triage_dir, target_size=_TEST_IMG_SIZE)

    # Enrichment ratios including zero-bottom None branch.
    p_top, p_bot, ratio = compute_triage_enrichment([1, 1, 1, 0], [1, 0, 0, 0])
    assert math.isclose(p_top, 0.75, rel_tol=1e-9)
    assert math.isclose(p_bot, 0.25, rel_tol=1e-9)
    assert ratio is not None and math.isclose(ratio, 3.0, rel_tol=1e-9)

    p_top_z, p_bot_z, ratio_z = compute_triage_enrichment([1, 1], [0, 0])
    assert p_top_z == 1.0 and p_bot_z == 0.0 and ratio_z is None

    with pytest.raises(ValueError, match="non-binary"):
        compute_triage_enrichment([1, 2], [0, 1])

    # Full suite producing HospitalPacsReport and atomic JSON.
    suite_dir = tmp_path / "suite"
    report = run_hospital_pacs_suite(
        encoder,
        public_healthy,
        hosp_train,
        hosp_eval,
        out_dir         = suite_dir,
        top_k           = 2,
        target_size     = _TEST_IMG_SIZE,
        batch_size      = 4,
        seed            = 42,
        top_k_labels    = [1, 1],
        bottom_k_labels = [0, 1],
    )
    assert isinstance(report, HospitalPacsReport)
    assert report.schema_version == EVAL_SCHEMA_VERSION
    assert report.encoder_id == "enc_suite"
    assert report.precision_at_k_top == 1.0
    assert report.precision_at_k_bottom == 0.5
    assert report.enrichment_ratio == 2.0
    assert (suite_dir / "hospital_pacs_report.json").exists()
    assert (suite_dir / "triage_manifest.json").exists()
    assert (suite_dir / "triage_review.csv").exists()
    assert (suite_dir / "clinical_patch_pca.png").exists()

    saved_report = json.loads((suite_dir / "hospital_pacs_report.json").read_text(encoding="utf-8"))
    assert saved_report["encoder_id"] == "enc_suite"
    assert saved_report["enrichment_ratio"] == 2.0
