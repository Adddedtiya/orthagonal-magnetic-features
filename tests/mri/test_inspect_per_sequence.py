"""Unit tests for scripts/inspect_per_sequence.py."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, cast

import cv2
import numpy as np
import pytest
import torch
from numpy.typing import NDArray
from PIL import Image
from torch import nn

from dinov3.models.vision_transformer import DinoVisionTransformer
from dinov3.mri.backbone_utils import build_mri_vit_backbone
from dinov3.mri.constants import (
    ADC_SEQUENCES,
    NORM_MODE_ADC,
    NORM_MODE_ZSCORE,
    UINT16_MAX,
    VAL_PACK_MANIFEST_FILENAME,
    VAL_PACK_PILLAR1_5_DIRNAME,
    VAL_PACK_PILLAR2_DIRNAME,
    VAL_PACK_PILLAR3_DIRNAME,
    VAL_PACK_PILLAR4_DIRNAME,
    VAL_PACK_SCHEMA_VERSION,
)
from dinov3.mri.eval.encoder_api import Dinov3MriFrozenEncoder
from dinov3.mri.health_gates import rank_gram_anchor_candidates
from scripts.inspect_per_sequence import (
    infer_step_from_checkpoint,
    inspect_checkpoint,
    main,
)


class _FakeStatsBackbone(nn.Module):
    """Minimal ViT-compatible module returning patch intensity statistics."""

    def __init__(self, *, patch_size: int = 16, embed_dim: int = 6) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.n_blocks   = 1
        self.embed_dim  = embed_dim
        self._weight    = nn.Parameter(torch.zeros(1))

    def get_intermediate_layers(
        self,
        images: torch.Tensor,
        *,
        n                  : Any  = 1,
        reshape            : bool = False,
        return_class_token : bool = False,
        norm               : bool = True,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
        """Return deterministic patch maps and CLS vectors from image quadrants."""
        del n, norm
        if not reshape or not return_class_token:
            raise ValueError("Expected reshape=True and return_class_token=True")
        batch, _ch, height, width = images.shape
        grid_h = height // self.patch_size
        grid_w = width // self.patch_size
        flat   = images.reshape(batch, -1)
        half_h = height // 2
        half_w = width // 2
        cls_vec = torch.stack(
            (
                flat.mean(dim=1),
                flat.std(dim=1, unbiased=False),
                images[:, :, :half_h, :half_w].reshape(batch, -1).mean(dim=1),
                images[:, :, :half_h, half_w:].reshape(batch, -1).mean(dim=1),
                images[:, :, half_h:, :half_w].reshape(batch, -1).mean(dim=1),
                images[:, :, half_h:, half_w:].reshape(batch, -1).mean(dim=1),
            ),
            dim=1,
        )
        patches   = images.reshape(batch, grid_h, self.patch_size, grid_w, self.patch_size)
        p_mean    = patches.mean(dim=(2, 4))
        p_std     = patches.std(dim=(2, 4), unbiased=False)
        p_max     = patches.amax(dim=(2, 4))
        p_min     = patches.amin(dim=(2, 4))
        patch_map = torch.stack((p_mean, p_std, p_max, p_min, p_max - p_min, p_mean + p_std), dim=1)
        return ((patch_map, cls_vec),)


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


def _make_synthetic_slice(level: float, seed: int, size: int = 128) -> NDArray[np.uint16]:
    """Create a uint16 synthetic slice with dark background and textured brain disk."""
    rng  = np.random.default_rng(seed)
    grid = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    yy, xx = np.meshgrid(grid, grid, indexing="ij")
    disk   = (yy * yy + xx * xx) <= 0.45
    canvas = np.full((size, size), 0.02, dtype=np.float32)
    canvas[disk] = level + 0.12 * xx[disk] + 0.08 * yy[disk] + rng.uniform(-0.04, 0.04, size=int(np.sum(disk)))
    return np.asarray(np.rint(np.clip(canvas, 0.0, 1.0) * float(UINT16_MAX)), dtype=np.uint16)


def _build_synthetic_val_pack(root: Path, *, size: int = 128) -> Path:
    """Construct a compact multi-sequence val_pack directory for unit tests."""
    seqs_levels = (
        ("T1", 0.25),
        ("T2", 0.40),
        ("ADC", 0.55),
        ("DWI", 0.65),
        ("PD", 0.75),
        ("SWI", 0.85),
    )

    p1_dir = root / VAL_PACK_PILLAR1_5_DIRNAME
    p1_entries: list[dict[str, object]] = []
    for s_idx, (seq, base_level) in enumerate(seqs_levels):
        is_adc    = seq in ADC_SEQUENCES
        norm_mode = NORM_MODE_ADC if is_adc else NORM_MODE_ZSCORE
        for sample_idx in range(4):
            split_half = "probe_fit" if sample_idx < 2 else "probe_eval"
            relpath    = f"images/{seq}_{sample_idx}.png"
            level      = base_level + 0.015 * float(sample_idx)
            _write_png_u16(p1_dir / relpath, _make_synthetic_slice(level, seed=s_idx * 10 + sample_idx, size=size))
            p1_entries.append(
                {
                    "slug": f"{seq}_{sample_idx}",
                    "image_relpath": relpath,
                    "seq": seq,
                    "plane": "axial" if sample_idx % 2 == 0 else "coronal",
                    "is_adc": is_adc,
                    "norm_mode": norm_mode,
                    "is_pathology": False,
                    "manufacturer_clean": "Siemens" if sample_idx % 2 == 0 else "GE",
                    "field_strength_bucket": "3.0T" if sample_idx < 2 else "1.5T",
                    "split_half": split_half,
                }
            )
    (p1_dir / VAL_PACK_MANIFEST_FILENAME).write_text(json.dumps(p1_entries), encoding="utf-8")

    p2_dir = root / VAL_PACK_PILLAR2_DIRNAME
    p2_slices: list[dict[str, object]] = []
    for idx in range(3):
        relpath = f"T1/slice_{idx}.png"
        _write_png_u16(p2_dir / relpath, _make_synthetic_slice(0.25 + 0.1 * idx, seed=500 + idx, size=size))
        p2_slices.append({"physical_coord_mm": float(idx * 2), "image_relpath": relpath})
    p2_entries = [{"seq": "T1", "plane": "axial", "slices": p2_slices}]
    (p2_dir / VAL_PACK_MANIFEST_FILENAME).write_text(json.dumps(p2_entries), encoding="utf-8")

    p3_dir = root / VAL_PACK_PILLAR3_DIRNAME
    p3_entries: list[dict[str, object]] = []
    for s_idx, (seq, base_level) in enumerate(seqs_levels):
        is_adc    = seq in ADC_SEQUENCES
        norm_mode = NORM_MODE_ADC if is_adc else NORM_MODE_ZSCORE
        count     = 2 if seq != "SWI" else 1
        for k in range(count):
            relpath = f"images/{seq}_{k}.png"
            _write_png_u16(
                p3_dir / relpath, _make_synthetic_slice(base_level + 0.05 * k, seed=800 + s_idx * 5 + k, size=size)
            )
            p3_entries.append(
                {
                    "image_relpath": relpath,
                    "seq": seq,
                    "is_adc": is_adc,
                    "norm_mode": norm_mode,
                    "corruption_seed": 100 + s_idx * 10 + k,
                }
            )
    (p3_dir / VAL_PACK_MANIFEST_FILENAME).write_text(json.dumps(p3_entries), encoding="utf-8")

    p4_dir = root / VAL_PACK_PILLAR4_DIRNAME
    mask   = np.zeros((size, size), dtype=np.uint8)
    mask[size // 4 : (3 * size) // 4, size // 4 : (3 * size) // 4] = 1
    seg = mask.copy()
    seg[size // 2 :, size // 2 :] = 2
    p4_entries: list[dict[str, object]] = []
    for idx, (seq, level) in enumerate((("T1", 0.35), ("ADC", 0.60))):
        is_adc    = seq in ADC_SEQUENCES
        norm_mode = NORM_MODE_ADC if is_adc else NORM_MODE_ZSCORE
        raw_rel   = f"raw/{seq}_{idx}.png"
        strip_rel = f"strip/{seq}_{idx}.png"
        seg_rel   = f"seg/{seq}_{idx}.png"
        _write_png_u16(p4_dir / raw_rel, _make_synthetic_slice(level, seed=1200 + idx, size=size))
        _write_png_u8(p4_dir / strip_rel, mask)
        _write_png_u8(p4_dir / seg_rel, seg)
        p4_entries.append(
            {
                "raw_relpath": raw_rel,
                "strip_relpath": strip_rel,
                "seg_relpath": seg_rel,
                "seq": seq,
                "is_adc": is_adc,
                "norm_mode": norm_mode,
                "split_half": "probe_fit" if idx == 0 else "probe_eval",
            }
        )
    (p4_dir / VAL_PACK_MANIFEST_FILENAME).write_text(json.dumps(p4_entries), encoding="utf-8")

    top_manifest = {
        "schema_version": VAL_PACK_SCHEMA_VERSION,
        "zero_leakage_pass": True,
        "pillars": {
            VAL_PACK_PILLAR1_5_DIRNAME : f"{VAL_PACK_PILLAR1_5_DIRNAME}/{VAL_PACK_MANIFEST_FILENAME}",
            VAL_PACK_PILLAR2_DIRNAME   : f"{VAL_PACK_PILLAR2_DIRNAME}/{VAL_PACK_MANIFEST_FILENAME}",
            VAL_PACK_PILLAR3_DIRNAME   : f"{VAL_PACK_PILLAR3_DIRNAME}/{VAL_PACK_MANIFEST_FILENAME}",
            VAL_PACK_PILLAR4_DIRNAME   : f"{VAL_PACK_PILLAR4_DIRNAME}/{VAL_PACK_MANIFEST_FILENAME}",
        },
    }
    (root / VAL_PACK_MANIFEST_FILENAME).write_text(json.dumps(top_manifest), encoding="utf-8")
    return root


def test_infer_step_from_checkpoint() -> None:
    """Validate step parsing from teacher checkpoint filenames."""
    assert infer_step_from_checkpoint(Path("teacher_step_0200000.pt")) == 200000
    assert infer_step_from_checkpoint(Path("/runs/p1/teacher_step_0015000.pt")) == 15000
    with pytest.raises(ValueError, match="Cannot infer training step"):
        infer_step_from_checkpoint(Path("latest.pt"))


def test_inspect_checkpoint_emits_report_pca_and_live_eval(tmp_path: Path) -> None:
    """Produce per-sequence JSON, labeled PCA panel, and rankable live_eval report."""
    val_pack_dir = _build_synthetic_val_pack(tmp_path / "val_pack", size=128)
    out_dir      = tmp_path / "inspect"
    live_dir     = tmp_path / "run"
    ckpt_path    = live_dir / "teacher_step_0200000.pt"
    backbone     = cast(DinoVisionTransformer, _FakeStatsBackbone(patch_size=16, embed_dim=6))

    report = inspect_checkpoint(
        checkpoint_path     = ckpt_path,
        val_pack_dir        = val_pack_dir,
        out_dir             = out_dir,
        image_size          = 128,
        batch_size          = 4,
        device              = "cpu",
        seed                = 42,
        write_live_eval_dir = live_dir,
        phase               = "phase1",
        backbone            = backbone,
    )

    report_path = out_dir / "per_sequence_report.json"
    pca_path    = out_dir / "per_sequence_pca.png"
    assert report_path.is_file()
    assert pca_path.is_file()

    parsed = json.loads(report_path.read_text(encoding="utf-8"))
    assert parsed["step"] == 200000
    per_seq = parsed["pillar1"]["per_sequence"]
    assert set(per_seq.keys()) == {"T1", "T2", "ADC", "DWI", "PD", "SWI"}
    for seq_metrics in per_seq.values():
        assert seq_metrics["n_total"] == 4
        assert seq_metrics["rankme_cap"] == 4
        assert math.isfinite(seq_metrics["rankme"])
        assert math.isfinite(seq_metrics["rankme_util_pct"])
        assert math.isfinite(seq_metrics["f1"])
        assert math.isfinite(seq_metrics["recall"])
        assert math.isfinite(seq_metrics["one_nn_acc"])

    confusion = parsed["pillar1"]["confusion_matrix"]
    assert set(confusion.keys()) == {"T1", "T2", "ADC", "DWI", "PD", "SWI"}

    p3 = parsed["pillar3_per_sequence"]
    assert math.isfinite(p3["T1"]["mean_cka"])
    assert math.isfinite(p3["ADC"]["mean_cka"])
    assert p3["SWI"]["mean_cka"] is None

    p4 = parsed["pillar4_per_sequence"]
    assert p4["T1"]["n_twins"] == 1
    assert math.isfinite(p4["T1"]["twin_patch_cosine"])
    assert p4["ADC"]["n_twins"] == 1
    assert math.isfinite(p4["ADC"]["twin_patch_cosine"])

    with Image.open(pca_path) as panel:
        assert panel.mode == "RGB"
        assert panel.size == (72 + 6 * 128 + 7 * 4, 24 + 3 * 128 + 4 * 4)
        arr       = np.asarray(panel, dtype=np.uint8)
        brain_row = arr[24 + 2 * 128 + 3 * 4 : 24 + 3 * 128 + 3 * 4, 72 + 4 : 72 + 4 + 128, :]
        assert float(np.std(brain_row)) > 0.0

    assert (live_dir / "live_eval_step_0200000.json").is_file()
    assert (live_dir / "patch_pca_step_0200000.png").is_file()
    assert report["live_eval_json"] == str(live_dir / "live_eval_step_0200000.json")

    ranked = rank_gram_anchor_candidates(live_dir, phase="phase1", embed_dim=6)
    assert len(ranked) == 1
    assert ranked[0].step == 200000


def test_cli_main_and_real_vit_small_checkpoint_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Load a tiny real ViT-Small teacher checkpoint through CLI main()."""
    val_pack_dir = _build_synthetic_val_pack(tmp_path / "val_pack", size=128)
    out_dir      = tmp_path / "out"
    ckpt_path    = tmp_path / "teacher_step_0200000.pt"

    vit            = build_mri_vit_backbone(img_size=128, patch_size=16, arch="vit_small", init_model_weights=True)
    prefixed_state = {f"backbone.{key}": val for key, val in vit.state_dict().items()}
    prefixed_state["dino_head.dummy"] = torch.zeros(1)
    torch.save(prefixed_state, ckpt_path)

    orig_from_ckpt = Dinov3MriFrozenEncoder.from_checkpoint

    def _small_from_ckpt(path: Path, **kwargs: Any) -> Dinov3MriFrozenEncoder:
        return orig_from_ckpt(path, arch="vit_small", **kwargs)

    monkeypatch.setattr(Dinov3MriFrozenEncoder, "from_checkpoint", _small_from_ckpt)
    exit_code = main(
        [
            "--checkpoint",
            str(ckpt_path),
            "--val-pack",
            str(val_pack_dir),
            "--out-dir",
            str(out_dir),
            "--image-size",
            "128",
            "--batch-size",
            "8",
            "--device",
            "cpu",
        ]
    )
    assert exit_code == 0
    assert (out_dir / "per_sequence_report.json").is_file()
    assert (out_dir / "per_sequence_pca.png").is_file()
