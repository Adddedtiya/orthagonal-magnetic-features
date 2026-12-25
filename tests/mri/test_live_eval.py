"""Unit tests for the self-contained zero-NIfTI MRI live evaluator."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
import torch
from numpy.typing import NDArray
from PIL import Image
from torch import nn

from dinov3.models.vision_transformer import DinoVisionTransformer
from dinov3.mri.constants import (
    NORM_MODE_ADC,
    NORM_MODE_ZSCORE,
    PLANES,
    UINT16_MAX,
    VAL_PACK_MANIFEST_FILENAME,
    VAL_PACK_PILLAR1_5_DIRNAME,
    VAL_PACK_PILLAR2_DIRNAME,
    VAL_PACK_PILLAR3_DIRNAME,
    VAL_PACK_PILLAR4_DIRNAME,
    VAL_PACK_SCHEMA_VERSION,
)
from dinov3.mri.live_eval import (
    _decode_uint16_to_float32,
    compute_1nn_accuracy,
    compute_linear_cka,
    compute_rankme,
    evaluate_pillar1_and_5,
    evaluate_pillar2_continuity,
    evaluate_pillar3_cka,
    evaluate_pillar4_synth_twins,
    fit_and_score_linear_probe,
    run_live_eval,
)
from dinov3.mri.schemas import LiveEvalReport


class _DeterministicStatsBackbone(nn.Module):
    """Minimal ViT-compatible module that encodes patch intensity mean and std."""

    def __init__(self, *, patch_size: int = 16, embed_dim: int = 4) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.n_blocks   = 1
        self.embed_dim  = embed_dim
        self._dummy     = nn.Parameter(torch.zeros(1))

    def get_intermediate_layers(
        self,
        images: torch.Tensor,
        *,
        n                  : Any  = 1,
        reshape            : bool = False,
        return_class_token : bool = False,
        norm               : bool = True,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
        """Return spatial statistics as deterministic patch maps and CLS vectors."""
        del n, norm
        batch, _ch, height, width = images.shape
        grid_h    = height // self.patch_size
        grid_w    = width // self.patch_size
        flat      = images.reshape(batch, -1)
        mean_val  = flat.mean(dim=1, keepdim=True)
        std_val   = flat.std(dim=1, keepdim=True, unbiased=False)
        left_val  = images[:, :, :, : width // 2].reshape(batch, -1).mean(dim=1, keepdim=True)
        right_val = images[:, :, :, width // 2 :].reshape(batch, -1).mean(dim=1, keepdim=True)
        cls_token = torch.cat((mean_val, std_val, left_val, right_val), dim=1)
        if not reshape:
            raise ValueError("Expected reshape=True")
        patches   = images.reshape(batch, grid_h, self.patch_size, grid_w, self.patch_size)
        p_mean    = patches.mean(dim=(2, 4))
        p_std     = patches.std(dim=(2, 4), unbiased=False)
        patch_map = torch.stack((p_mean, p_std, p_mean - p_std, p_mean + p_std), dim=1)
        if not return_class_token:
            raise ValueError("Expected return_class_token=True")
        return ((patch_map, cls_token),)


def _write_png_u16(path: Path, data: NDArray[np.uint16]) -> None:
    """Write a lossless 2D uint16 PNG file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", data)
    assert ok
    path.write_bytes(encoded.tobytes())


def _write_png_u8(path: Path, data: NDArray[np.uint8]) -> None:
    """Write a lossless 2D uint8 PNG file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", data)
    assert ok
    path.write_bytes(encoded.tobytes())


def _make_pattern_u16(
    *,
    size   : int   = 128,
    base   : float = 0.5,
    amp    : float = 0.1,
    cx     : float = 0.5,
    cy     : float = 0.5,
    is_adc : bool  = False,
) -> NDArray[np.uint16]:
    """Generate a smooth synthetic 2D uint16 MRI-like slice."""
    ys   = np.linspace(0.0, 1.0, size, dtype=np.float32)[:, np.newaxis]
    xs   = np.linspace(0.0, 1.0, size, dtype=np.float32)[np.newaxis, :]
    blob = np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / 0.08)
    unit = np.clip(base + amp * blob, 0.0, 1.0)
    if is_adc:
        unit = np.clip(0.25 + 0.5 * unit, 0.0, 1.0)
    return np.asarray(np.rint(unit * UINT16_MAX), dtype=np.uint16)


def _write_top_manifest(
    val_pack_dir: Path,
    *,
    schema_version : str  = VAL_PACK_SCHEMA_VERSION,
    zero_leakage   : bool = True,
    p15_count      : int  = 0,
    p2_vol_count   : int  = 0,
    p2_slice_count : int  = 0,
    p3_count       : int  = 0,
    p4_twin_count  : int  = 0,
) -> None:
    """Write top-level val_pack/manifest.json matching val_pack.py."""
    payload = {
        "schema_version": schema_version,
        "zero_leakage_pass": zero_leakage,
        "probe_fit_subject_count": 4,
        "probe_eval_subject_count": 4,
        "pillar1_5_slice_count": p15_count,
        "pillar2_volume_count": p2_vol_count,
        "pillar2_slice_count": p2_slice_count,
        "pillar3_slice_count": p3_count,
        "pillar4_twin_count": p4_twin_count,
        "qc_rejected_twin_count": 0,
        "pillars": {
            VAL_PACK_PILLAR1_5_DIRNAME : f"{VAL_PACK_PILLAR1_5_DIRNAME}/{VAL_PACK_MANIFEST_FILENAME}",
            VAL_PACK_PILLAR2_DIRNAME   : f"{VAL_PACK_PILLAR2_DIRNAME}/{VAL_PACK_MANIFEST_FILENAME}",
            VAL_PACK_PILLAR3_DIRNAME   : f"{VAL_PACK_PILLAR3_DIRNAME}/{VAL_PACK_MANIFEST_FILENAME}",
            VAL_PACK_PILLAR4_DIRNAME   : f"{VAL_PACK_PILLAR4_DIRNAME}/{VAL_PACK_MANIFEST_FILENAME}",
        },
    }
    val_pack_dir.mkdir(parents=True, exist_ok=True)
    (val_pack_dir / VAL_PACK_MANIFEST_FILENAME).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _build_synthetic_val_pack(root: Path, *, size: int = 128) -> Path:
    """Create a complete compact synthetic val_pack matching val_pack.py bit-for-bit."""
    p15_dir = root / VAL_PACK_PILLAR1_5_DIRNAME
    p2_dir  = root / VAL_PACK_PILLAR2_DIRNAME
    p3_dir  = root / VAL_PACK_PILLAR3_DIRNAME
    p4_dir  = root / VAL_PACK_PILLAR4_DIRNAME

    # Pillar 1 & 5 slices
    p15_specs = [
        ("T1", "axial", False, "Siemens", "3T", "probe_fit", 0.25, 0.45, 0.4, 0.5),
        ("T1", "sagittal", False, "GE", "1.5T", "probe_fit", 0.65, 0.15, 0.6, 0.5),
        ("T2", "coronal", False, "Siemens", "3T", "probe_fit", 0.30, 0.40, 0.4, 0.4),
        ("ADC", "axial", False, "GE", "1.5T", "probe_fit", 0.70, 0.10, 0.6, 0.6),
        ("T1", "axial", False, "Siemens", "3T", "probe_eval", 0.27, 0.43, 0.42, 0.5),
        ("T1", "sagittal", False, "GE", "1.5T", "probe_eval", 0.63, 0.17, 0.58, 0.5),
        ("T2", "coronal", False, "Siemens", "3T", "probe_eval", 0.32, 0.38, 0.42, 0.42),
        ("ADC", "axial", False, "GE", "1.5T", "probe_eval", 0.68, 0.12, 0.58, 0.58),
    ]
    p15_entries: list[dict[str, object]] = []
    for idx, (seq, plane, is_path, vendor, field, split, base, amp, cx, cy) in enumerate(p15_specs):
        is_adc    = seq == "ADC"
        norm_mode = NORM_MODE_ADC if is_adc else NORM_MODE_ZSCORE
        relpath   = f"images/slice_{idx:02d}.png"
        _write_png_u16(p15_dir / relpath, _make_pattern_u16(size=size, base=base, amp=amp, cx=cx, cy=cy, is_adc=is_adc))
        p15_entries.append(
            {
                "image_relpath": relpath,
                "seq": seq,
                "plane": plane,
                "cohort": "OpenMind",
                "sub_cohort": "OpenMind_synth",
                "subject_id": f"sub-{idx:02d}",
                "is_adc": is_adc,
                "is_pathology": is_path,
                "norm_mode": norm_mode,
                "manufacturer_clean": vendor,
                "field_strength_bucket": field,
                "age_bucket": "20_40",
                "sex_clean": "F",
                "split_half": split,
            }
        )
    p15_dir.mkdir(parents=True, exist_ok=True)
    (p15_dir / VAL_PACK_MANIFEST_FILENAME).write_text(json.dumps(p15_entries, indent=2), encoding="utf-8")

    # Pillar 2 continuity stacks across all three anatomical planes
    p2_entries: list[dict[str, object]] = []
    total_p2_slices = 0
    for plane in PLANES:
        slices_meta: list[dict[str, object]] = []
        for s_idx in range(5):
            relpath = f"stacks/vol_00/{plane}_{s_idx:04d}.png"
            shift   = 0.25 + 0.12 * float(s_idx)
            _write_png_u16(p2_dir / relpath, _make_pattern_u16(size=size, base=0.2 + 0.1 * s_idx, amp=0.35, cx=shift))
            slices_meta.append(
                {
                    "image_relpath": relpath,
                    "slice_index": s_idx,
                    "physical_coord_mm": float(s_idx * 4.0 - 8.0),
                }
            )
            total_p2_slices += 1
        p2_entries.append(
            {
                "volume_id": "vol_00",
                "seq": "T1",
                "subject_id": "sub-00",
                "cohort": "OpenMind",
                "plane": plane,
                "split_half": "probe_eval",
                "slices": slices_meta,
            }
        )
    p2_dir.mkdir(parents=True, exist_ok=True)
    (p2_dir / VAL_PACK_MANIFEST_FILENAME).write_text(json.dumps(p2_entries, indent=2), encoding="utf-8")

    # Pillar 3 CKA clean reference slices
    p3_entries: list[dict[str, object]] = []
    for idx, (seq, base, amp) in enumerate(
        (("T1", 0.3, 0.4), ("T2", 0.5, 0.3), ("ADC", 0.4, 0.25), ("FLAIR", 0.2, 0.5))
    ):
        is_adc    = seq == "ADC"
        norm_mode = NORM_MODE_ADC if is_adc else NORM_MODE_ZSCORE
        relpath   = f"images/cka_{idx:02d}.png"
        _write_png_u16(p3_dir / relpath, _make_pattern_u16(size=size, base=base, amp=amp, is_adc=is_adc))
        p3_entries.append(
            {
                "image_relpath": relpath,
                "seq": seq,
                "plane": "axial",
                "subject_id": f"sub-{idx:02d}",
                "is_adc": is_adc,
                "norm_mode": norm_mode,
                "corruption_seed": 100 + idx,
            }
        )
    p3_dir.mkdir(parents=True, exist_ok=True)
    (p3_dir / VAL_PACK_MANIFEST_FILENAME).write_text(json.dumps(p3_entries, indent=2), encoding="utf-8")

    # Pillar 4 SynthStrip + SynthSeg twins
    strip_mask = np.zeros((size, size), dtype=np.uint8)
    seg_map    = np.zeros((size, size), dtype=np.uint8)
    margin     = size // 4
    strip_mask[margin : size - margin, margin : size - margin] = 1
    seg_map[margin : size // 2, margin : size - margin] = 1
    seg_map[size // 2 : size - margin, margin : size - margin] = 2

    p4_entries: list[dict[str, object]] = []
    for idx, (split, seq, base, amp) in enumerate(
        (
            ("probe_fit", "T1", 0.3, 0.4),
            ("probe_fit", "T2", 0.6, 0.2),
            ("probe_eval", "T1", 0.32, 0.38),
            ("probe_eval", "T2", 0.58, 0.22),
        )
    ):
        raw_rel   = f"raw/twin_{idx:02d}.png"
        strip_rel = f"strip/twin_{idx:02d}.png"
        seg_rel   = f"seg/twin_{idx:02d}.png"
        _write_png_u16(p4_dir / raw_rel, _make_pattern_u16(size=size, base=base, amp=amp, is_adc=False))
        _write_png_u8(p4_dir / strip_rel, strip_mask)
        _write_png_u8(p4_dir / seg_rel, seg_map)
        p4_entries.append(
            {
                "raw_relpath": raw_rel,
                "strip_relpath": strip_rel,
                "seg_relpath": seg_rel,
                "seq": seq,
                "subject_id": f"twin-{idx:02d}",
                "cohort": "OpenMind",
                "is_adc": False,
                "norm_mode": NORM_MODE_ZSCORE,
                "split_half": split,
                "brain_fraction": 0.25,
                "iou": 0.9,
                "unique_label_count": 3,
            }
        )
    p4_dir.mkdir(parents=True, exist_ok=True)
    (p4_dir / VAL_PACK_MANIFEST_FILENAME).write_text(json.dumps(p4_entries, indent=2), encoding="utf-8")

    _write_top_manifest(
        root,
        p15_count      = len(p15_entries),
        p2_vol_count   = 1,
        p2_slice_count = total_p2_slices,
        p3_count       = len(p3_entries),
        p4_twin_count  = len(p4_entries),
    )
    return root


def test_live_eval_does_not_import_nibabel() -> None:
    """Test that live_eval stays zero-NIfTI with no nibabel import."""
    src_path = Path(__file__).resolve().parents[2] / "dinov3" / "mri" / "live_eval.py"
    text     = src_path.read_text(encoding="utf-8")
    assert "nibabel" not in text
    assert "nib." not in text
    assert "nibabel" not in sys.modules or "dinov3.mri.live_eval" in sys.modules


def test_decode_uint16_to_float32_matches_normalization_inverse() -> None:
    """Test exact boundary values for zscore_m5_p5 and adc_0_3.5e-3 inverse scaling."""
    arr_u16 = np.array([[0, 32768, 65535]], dtype=np.uint16)
    z_out   = _decode_uint16_to_float32(arr_u16, is_adc=False)
    assert z_out[0, 0] == pytest.approx(-5.0, abs=1e-5)
    assert z_out[0, 2] == pytest.approx(5.0, abs=1e-5)

    adc_out = _decode_uint16_to_float32(arr_u16, is_adc=True)
    assert adc_out[0, 0] == pytest.approx(-1.0, abs=1e-5)
    assert adc_out[0, 2] == pytest.approx(3.0, abs=1e-5)


def test_compute_rankme_identity_rank_one_zero_and_refusals() -> None:
    """Test RankMe effective rank on identity, rank-1, zero, and invalid inputs."""
    dim      = 8
    identity = np.eye(dim, dtype=np.float32)
    assert compute_rankme(identity) == pytest.approx(float(dim), rel=1e-4)
    assert compute_rankme(torch.from_numpy(identity)) == pytest.approx(float(dim), rel=1e-4)

    u     = np.arange(1, 10, dtype=np.float32)[:, np.newaxis]
    v     = np.linspace(1.0, 2.0, 6, dtype=np.float32)[np.newaxis, :]
    rank1 = u @ v
    assert compute_rankme(rank1) == pytest.approx(1.0, abs=1e-4)

    zeros = np.zeros((4, 4), dtype=np.float32)
    assert compute_rankme(zeros) == 0.0

    with pytest.raises(ValueError, match="empty"):
        compute_rankme(np.empty((0, 4), dtype=np.float32))
    with pytest.raises(ValueError, match="2D"):
        compute_rankme(np.ones((4,), dtype=np.float32))
    with pytest.raises(ValueError, match="non-finite"):
        compute_rankme(np.array([[1.0, math.nan]], dtype=np.float32))
    with pytest.raises(ValueError, match="eps"):
        compute_rankme(identity, eps=0.0)


def test_compute_linear_cka_properties_and_refusals() -> None:
    """Test linear CKA invariance to orthogonal scaling, orthogonality, and shape refusal."""
    rng = np.random.default_rng(7)
    x   = rng.normal(size=(24, 6)).astype(np.float32)
    q, _r = np.linalg.qr(rng.normal(size=(6, 6)))
    y_rot = (x.astype(np.float64) @ q * 3.5).astype(np.float32)

    assert compute_linear_cka(x, x) == pytest.approx(1.0, abs=1e-6)
    assert compute_linear_cka(x, y_rot) == pytest.approx(1.0, abs=1e-5)

    # Construct perfectly orthogonal zero-mean representations: one symmetric, one antisymmetric.
    x_orth = np.array([[1.0, 0.0], [-1.0, 0.0], [1.0, 0.0], [-1.0, 0.0]], dtype=np.float32)
    y_orth = np.array([[0.0, 1.0], [0.0, 1.0], [0.0, -1.0], [0.0, -1.0]], dtype=np.float32)
    assert compute_linear_cka(x_orth, y_orth) == pytest.approx(0.0, abs=1e-6)

    with pytest.raises(ValueError, match="Row count mismatch"):
        compute_linear_cka(x, x[:10])
    with pytest.raises(ValueError, match="non-finite"):
        compute_linear_cka(x, np.full_like(x, np.inf))


def test_linear_probe_and_1nn_accuracy() -> None:
    """Test linear probe refusal on single class, separable accuracy, and cosine 1-NN."""
    rng    = np.random.default_rng(123)
    fit_a  = rng.normal(loc=-4.0, scale=0.3, size=(10, 4)).astype(np.float32)
    fit_b  = rng.normal(loc=4.0, scale=0.3, size=(10, 4)).astype(np.float32)
    eval_a = rng.normal(loc=-4.0, scale=0.3, size=(6, 4)).astype(np.float32)
    eval_b = rng.normal(loc=4.0, scale=0.3, size=(6, 4)).astype(np.float32)

    x_fit  = np.vstack((fit_a, fit_b))
    x_eval = np.vstack((eval_a, eval_b))
    y_fit  = ["A"] * 10 + ["B"] * 10
    y_eval = ["A"] * 6 + ["B"] * 6

    assert fit_and_score_linear_probe(x_fit, y_fit, x_eval, y_eval) == pytest.approx(1.0)
    assert compute_1nn_accuracy(x_fit, y_fit, x_eval * 10.0, y_eval) == pytest.approx(1.0)

    # Fewer than two unique classes returns None.
    assert fit_and_score_linear_probe(fit_a, ["A"] * 10, eval_a, ["A"] * 6) is None
    assert fit_and_score_linear_probe(x_fit, y_fit, eval_a, ["A"] * 6) is None
    assert fit_and_score_linear_probe(x_fit, y_fit, x_eval, ["C"] * 6 + ["D"] * 6) is None
    assert compute_1nn_accuracy(np.empty((0, 4), dtype=np.float32), [], x_eval, y_eval) is None


def test_pillar5_excludes_pathology_rows_from_vendor_and_field_probes(tmp_path: Path) -> None:
    """Prove pathology rows with conflicting labels stay excluded from Pillar 5 probes."""
    p15_dir = tmp_path / VAL_PACK_PILLAR1_5_DIRNAME
    entries: list[dict[str, object]] = []
    size = 128

    # Healthy rows: Siemens / 3T are dark and flat; GE / 1.5T are bright with high amplitude.
    healthy_specs = [
        ("Siemens", "3T", "probe_fit", 0.15, 0.02),
        ("Siemens", "3T", "probe_fit", 0.18, 0.03),
        ("GE", "1.5T", "probe_fit", 0.72, 0.25),
        ("GE", "1.5T", "probe_fit", 0.75, 0.23),
        ("Siemens", "3T", "probe_eval", 0.16, 0.025),
        ("Siemens", "3T", "probe_eval", 0.19, 0.035),
        ("GE", "1.5T", "probe_eval", 0.71, 0.24),
        ("GE", "1.5T", "probe_eval", 0.76, 0.22),
    ]
    # Pathology rows intentionally invert labels relative to intensity features.
    pathology_specs = [
        ("GE", "1.5T", "probe_fit", 0.14, 0.02),
        ("GE", "1.5T", "probe_fit", 0.16, 0.025),
        ("GE", "1.5T", "probe_fit", 0.17, 0.03),
        ("Siemens", "3T", "probe_fit", 0.73, 0.24),
        ("Siemens", "3T", "probe_fit", 0.74, 0.25),
        ("Siemens", "3T", "probe_fit", 0.76, 0.22),
    ]

    idx = 0
    for is_path, specs in ((False, healthy_specs), (True, pathology_specs)):
        for vendor, field, split, base, amp in specs:
            relpath = f"images/p5_{idx:02d}.png"
            _write_png_u16(p15_dir / relpath, _make_pattern_u16(size=size, base=base, amp=amp, is_adc=False))
            entries.append(
                {
                    "image_relpath": relpath,
                    "seq": "T1",
                    "plane": "axial",
                    "cohort": "LUMIERE" if is_path else "OpenMind",
                    "sub_cohort": "synth",
                    "subject_id": f"sub-{idx:02d}",
                    "is_adc": False,
                    "is_pathology": is_path,
                    "norm_mode": NORM_MODE_ZSCORE,
                    "manufacturer_clean": vendor,
                    "field_strength_bucket": field,
                    "age_bucket": "40_60",
                    "sex_clean": "M",
                    "split_half": split,
                }
            )
            idx += 1

    p15_dir.mkdir(parents=True, exist_ok=True)
    (p15_dir / VAL_PACK_MANIFEST_FILENAME).write_text(json.dumps(entries, indent=2), encoding="utf-8")
    _write_top_manifest(tmp_path, p15_count=len(entries))

    backbone = _DeterministicStatsBackbone(patch_size=16, embed_dim=4)
    metrics  = evaluate_pillar1_and_5(backbone, tmp_path, device="cpu", image_size=size, batch_size=4)  # type: ignore[arg-type]
    assert metrics.vendor_linear_acc == pytest.approx(1.0)
    assert metrics.field_linear_acc == pytest.approx(1.0)

    # Demonstrate that including the conflicting pathology rows destroys vendor accuracy.
    all_features: list[NDArray[np.float32]] = []
    for entry in entries:
        raw = cv2.imdecode(
            np.frombuffer((p15_dir / str(entry["image_relpath"])).read_bytes(), dtype=np.uint8),
            cv2.IMREAD_UNCHANGED,
        )
        assert raw is not None
        f32 = _decode_uint16_to_float32(np.asarray(raw, dtype=np.uint16), is_adc=False)
        all_features.append(np.array([float(f32.mean()), float(f32.std())], dtype=np.float32))
    feat_mat = np.stack(all_features, axis=0)
    fit_idx  = [i for i, e in enumerate(entries) if e["split_half"] == "probe_fit"]
    eval_idx = [i for i, e in enumerate(entries) if e["split_half"] == "probe_eval"]
    leaked_acc = fit_and_score_linear_probe(
        feat_mat[fit_idx],
        [str(entries[i]["manufacturer_clean"]) for i in fit_idx],
        feat_mat[eval_idx],
        [str(entries[i]["manufacturer_clean"]) for i in eval_idx],
    )
    assert leaked_acc is not None
    assert leaked_acc < 0.5


def test_run_live_eval_end_to_end_tiny_vit(tmp_path: Path) -> None:
    """Run all five pillars end-to-end with a tiny single-channel DinoVisionTransformer."""
    val_pack_dir = _build_synthetic_val_pack(tmp_path / "val_pack", size=128)
    output_dir   = tmp_path / "eval_out"

    backbone = DinoVisionTransformer(
        img_size             = 128,
        patch_size           = 16,
        in_chans             = 1,
        embed_dim            = 64,
        depth                = 1,
        num_heads            = 2,
        n_storage_tokens     = 4,
        ffn_layer            = "swiglu",
        layerscale_init      = 1e-5,
        pos_embed_rope_base  = 100.0,
        pos_embed_rope_dtype = "fp32",
    )
    backbone.init_weights()  # type: ignore[no-untyped-call]
    backbone.train()
    assert backbone.training is True

    report = run_live_eval(
        backbone,
        val_pack_dir,
        output_dir,
        step            = 123,
        checkpoint_path = "ckpts/step_123.pt",
        device          = "cpu",
        image_size      = 128,
        batch_size      = 4,
    )

    assert isinstance(report, LiveEvalReport)
    assert backbone.training is True
    assert report.step == 123
    assert report.zero_leakage_pass is True
    assert report.per_seq_rankme
    assert all(math.isfinite(val) for val in report.per_seq_rankme.values())
    assert set(report.continuity_spearman.keys()) == set(PLANES)
    assert all(math.isfinite(val) for val in report.continuity_spearman.values())
    assert report.cka_clean_vs_corrupt is not None
    assert 0.0 <= report.cka_clean_vs_corrupt <= 1.0
    assert report.twin_patch_cosine is not None
    assert -1.0 <= report.twin_patch_cosine <= 1.0
    assert report.twin_recall_at_1 is not None
    assert 0.0 <= report.twin_recall_at_1 <= 1.0
    assert report.synthseg_macro_dice is not None
    assert 0.0 <= report.synthseg_macro_dice <= 1.0

    # Standalone Pillar 2, 3, and 4 entry points stay consistent.
    p2_mean = evaluate_pillar2_continuity(backbone, val_pack_dir, device="cpu", image_size=128, batch_size=4)
    assert p2_mean is not None and math.isfinite(p2_mean)
    p3_score = evaluate_pillar3_cka(backbone, val_pack_dir, device="cpu", image_size=128, batch_size=4)
    assert p3_score is not None and p3_score == pytest.approx(report.cka_clean_vs_corrupt)
    p4_tuple = evaluate_pillar4_synth_twins(backbone, val_pack_dir, device="cpu", image_size=128, batch_size=4)
    assert p4_tuple[0] == pytest.approx(report.twin_patch_cosine)

    json_path = output_dir / "live_eval_step_0000123.json"
    assert json_path.is_file()
    parsed = json.loads(json_path.read_text(encoding="utf-8"))
    assert parsed["step"] == 123
    assert parsed["zero_leakage_pass"] is True
    assert Path(str(parsed["checkpoint_path"])) == Path("ckpts/step_123.pt")

    assert report.pca_png_path is not None
    assert report.pca_png_path.is_file()
    assert report.pca_png_path.stat().st_size > 0
    with Image.open(report.pca_png_path) as pca_img:
        assert pca_img.mode == "RGB"
        assert pca_img.size[0] > 0 and pca_img.size[1] > 0

    nifti_files = list(tmp_path.rglob("*.nii")) + list(tmp_path.rglob("*.nii.gz"))
    assert nifti_files == []


def test_run_live_eval_refuses_bad_manifest_and_restores_mode(tmp_path: Path) -> None:
    """Test refusal on failed zero_leakage_pass and mismatched schema_version."""
    val_pack_dir = tmp_path / "bad_val_pack"
    _write_top_manifest(val_pack_dir, zero_leakage=False)
    backbone = _DeterministicStatsBackbone(patch_size=16, embed_dim=4)
    backbone.train()

    with pytest.raises(ValueError, match="zero_leakage_pass"):
        run_live_eval(backbone, val_pack_dir, tmp_path / "out", step=0, image_size=128)  # type: ignore[arg-type]
    assert backbone.training is True

    _write_top_manifest(val_pack_dir, schema_version="9.9.9", zero_leakage=True)
    with pytest.raises(ValueError, match="schema_version"):
        run_live_eval(backbone, val_pack_dir, tmp_path / "out", step=0, image_size=128)  # type: ignore[arg-type]
    assert backbone.training is True
