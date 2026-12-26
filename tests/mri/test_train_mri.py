"""T1 config, schedule, CLI, and T3 CPU end-to-end tests for MRI DINOv3 training."""

from __future__ import annotations

import dataclasses
import functools
import io
import json
import math
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Final

import cv2
import numpy as np
import pytest
import torch
from numpy.typing import NDArray
from PIL import Image

from dinov3.models.vision_transformer import DinoVisionTransformer
from dinov3.mri import train_mri
from dinov3.mri.constants import (
    MRI_IN_CHANS,
    MRI_PATCH_SIZE,
    MRI_REGISTER_TOKENS,
    NORM_MODE_ADC,
    NORM_MODE_ZSCORE,
    PHASE1_GLOBAL_SIZE,
    PHASE1_LOCAL_SIZE,
    PHASE2_GLOBAL_SIZE,
    PHASE2_LOCAL_SIZE,
    PLANES,
    UINT16_MAX,
    VAL_PACK_MANIFEST_FILENAME,
    VAL_PACK_PILLAR1_5_DIRNAME,
    VAL_PACK_PILLAR2_DIRNAME,
    VAL_PACK_PILLAR3_DIRNAME,
    VAL_PACK_PILLAR4_DIRNAME,
    VAL_PACK_SCHEMA_VERSION,
)
from dinov3.mri.meta_arch import MRIGuidedSSLMetaArch
from dinov3.mri.schemas import FinoGuideSpec, MetadataVocab
from dinov3.mri.train_mri import (
    _MriBatchCollator,
    compute_ema_momentum,
    compute_lr,
    compute_teacher_temp,
    compute_wd,
    load_mri_train_config,
    resize_fino_guides_from_vocab,
    run_training,
)
from dinov3.mri.wds_loader import build_mri_dataloader, pin_worker_single_thread

_CONFIG_DIR           : Final[Path] = Path(__file__).resolve().parents[2] / "dinov3" / "mri" / "configs"
_TINY_IMAGE_SIZE      : Final[int]  = 128
_TINY_LOCAL_SIZE      : Final[int]  = 64
_TINY_EMBED_DIM       : Final[int]  = 64
_TINY_DEPTH           : Final[int]  = 2
_TINY_NUM_HEADS       : Final[int]  = 4
_TINY_OUT_DIM         : Final[int]  = 64
_TINY_HIDDEN_DIM      : Final[int]  = 64
_TINY_BOTTLENECK_DIM  : Final[int]  = 32
_TINY_HEAD_NLAYERS    : Final[int]  = 2
_WORLD_SIZE_4_GPU     : Final[int]  = 4
_EXPECTED_SEED        : Final[int]  = 42
_STEP_TWO             : Final[int]  = 2
_STEP_FOUR            : Final[int]  = 4
_BATCH_SIZE_DRY_RUN   : Final[int]  = 2
_MAX_CONSECUTIVE_NANS : Final[int]  = 3


def _encode_uint16_png_bytes(array_u16: NDArray[np.uint16]) -> bytes:
    """Encode a 2D uint16 image into lossless PNG bytes."""
    buf = io.BytesIO()
    Image.fromarray(array_u16).save(buf, format="PNG")
    return buf.getvalue()


def _encode_uint8_png_bytes(array_u8: NDArray[np.uint8]) -> bytes:
    """Encode a 2D uint8 binary mask into lossless PNG bytes."""
    buf = io.BytesIO()
    Image.fromarray(array_u8).save(buf, format="PNG")
    return buf.getvalue()


def _write_png_u16(path: Path, data: NDArray[np.uint16]) -> None:
    """Write a lossless 2D uint16 PNG file to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", data)
    assert ok
    path.write_bytes(encoded.tobytes())


def _write_png_u8(path: Path, data: NDArray[np.uint8]) -> None:
    """Write a lossless 2D uint8 PNG file to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", data)
    assert ok
    path.write_bytes(encoded.tobytes())


def _make_slice_u16(
    *,
    size   : int   = _TINY_IMAGE_SIZE,
    base   : float = 0.45,
    amp    : float = 0.25,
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


def _write_tar_member(tar_writer: tarfile.TarFile, name: str, payload: bytes) -> None:
    """Append one in-memory member to an open tar writer."""
    info      = tarfile.TarInfo(name=name)
    info.size = len(payload)
    tar_writer.addfile(info, io.BytesIO(payload))


def _build_synthetic_shards(shard_root: Path) -> Path:
    """Create flat synthetic WebDataset shards spanning healthy, pathology, and null metadata."""
    shard_root.mkdir(parents=True, exist_ok=True)
    mask_u8 = np.zeros((_TINY_IMAGE_SIZE, _TINY_IMAGE_SIZE), dtype=np.uint8)
    margin  = _TINY_IMAGE_SIZE // 4
    mask_u8[margin : _TINY_IMAGE_SIZE - margin, margin : _TINY_IMAGE_SIZE - margin] = 1

    specs: tuple[tuple[str, str, str, bool, bool, str | None, str | None, str], ...] = (
        ("T1", "T1", "axial", False, False, "Siemens", "3T", "IXI_HH"),
        ("T1", "T1", "sagittal", False, True, "GE", "1.5T", "LUMIERE_sub"),
        ("T1", "T1", "coronal", False, False, None, None, "OpenMind_synth"),
        ("T2", "T2", "axial", False, False, "Philips", "3T", "IXI_Guys"),
        ("ADC", "ADC", "axial", True, False, "Siemens", "1.5T", "OASIS_sub"),
        ("ADC", "ADC", "coronal", True, True, None, "3T", "WMH_sub"),
    )

    by_pool: dict[str, list[tuple[str, NDArray[np.uint16], dict[str, object], NDArray[np.uint8] | None]]] = {}
    for idx, (pool, seq, plane, is_adc, is_path, vendor, field, sub_cohort) in enumerate(specs):
        norm_mode = NORM_MODE_ADC if is_adc else NORM_MODE_ZSCORE
        has_mask  = idx % 2 == 0
        sidecar: dict[str, object] = {
            "seq": seq,
            "plane": plane,
            "cohort": "IXI" if not is_path else "LUMIERE",
            "sub_cohort": sub_cohort,
            "subject_id": f"sub-{idx:03d}",
            "is_adc": is_adc,
            "is_pathology": is_path,
            "anisotropy_ratio": 1.0,
            "norm_mode": norm_mode,
            "manufacturer_clean": vendor,
            "field_strength_bucket": field,
            "age_bucket": "30-40" if idx % 2 == 0 else None,
            "sex_clean": "F" if idx % 2 == 0 else None,
            "has_mask": has_mask,
        }
        img_u16 = _make_slice_u16(base=0.25 + 0.08 * idx, amp=0.35, cx=0.35 + 0.05 * idx, is_adc=is_adc)
        by_pool.setdefault(pool, []).append((f"{pool}_{idx:04d}", img_u16, sidecar, mask_u8 if has_mask else None))

    for pool, items in by_pool.items():
        tar_path = shard_root / f"{pool}_00000.tar"
        with tarfile.open(tar_path, mode="w") as tar_writer:
            for key, img_u16, sidecar, opt_mask in items:
                _write_tar_member(tar_writer, f"{key}.png", _encode_uint16_png_bytes(img_u16))
                _write_tar_member(
                    tar_writer,
                    f"{key}.json",
                    json.dumps(sidecar, separators=(",", ":")).encode("utf-8"),
                )
                if opt_mask is not None:
                    _write_tar_member(tar_writer, f"{key}.mask.png", _encode_uint8_png_bytes(opt_mask))
    return shard_root


def _write_vocab_json(vocab_path: Path) -> Path:
    """Write a metadata vocabulary JSON covering healthy, pathology, and multi-class guides."""
    vocab = {
        "manufacturer_clean": {"Siemens": 0, "GE": 1, "Philips": 2},
        "field_strength_bucket": {"1.5T": 0, "3T": 1},
        "sub_cohort": {"IXI_HH": 0, "IXI_Guys": 1, "LUMIERE_sub": 2, "OpenMind_synth": 3, "OASIS_sub": 4, "WMH_sub": 5},
        "seq": {"T1": 0, "T2": 1, "ADC": 2},
        "plane": {"axial": 0, "coronal": 1, "sagittal": 2},
    }
    vocab_path.write_text(json.dumps(vocab, indent=2), encoding="utf-8")
    return vocab_path


def _build_synthetic_val_pack(root: Path, *, size: int = _TINY_IMAGE_SIZE) -> Path:
    """Build a compact zero-NIfTI val_pack matching val_pack.py manifests."""
    p15_dir = root / VAL_PACK_PILLAR1_5_DIRNAME
    p2_dir  = root / VAL_PACK_PILLAR2_DIRNAME
    p3_dir  = root / VAL_PACK_PILLAR3_DIRNAME
    p4_dir  = root / VAL_PACK_PILLAR4_DIRNAME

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
        _write_png_u16(p15_dir / relpath, _make_slice_u16(size=size, base=base, amp=amp, cx=cx, cy=cy, is_adc=is_adc))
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

    p2_entries: list[dict[str, object]] = []
    total_p2_slices = 0
    for plane in PLANES:
        slices_meta: list[dict[str, object]] = []
        for s_idx in range(4):
            relpath = f"stacks/vol_00/{plane}_{s_idx:04d}.png"
            _write_png_u16(
                p2_dir / relpath,
                _make_slice_u16(size=size, base=0.2 + 0.1 * s_idx, amp=0.35, cx=0.25 + 0.12 * s_idx),
            )
            slices_meta.append(
                {
                    "image_relpath": relpath,
                    "slice_index": s_idx,
                    "physical_coord_mm": float(s_idx * 4.0 - 6.0),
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

    p3_entries: list[dict[str, object]] = []
    for idx, (seq, base, amp) in enumerate((("T1", 0.3, 0.4), ("T2", 0.5, 0.3), ("ADC", 0.4, 0.25))):
        is_adc    = seq == "ADC"
        norm_mode = NORM_MODE_ADC if is_adc else NORM_MODE_ZSCORE
        relpath   = f"images/cka_{idx:02d}.png"
        _write_png_u16(p3_dir / relpath, _make_slice_u16(size=size, base=base, amp=amp, is_adc=is_adc))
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
        _write_png_u16(p4_dir / raw_rel, _make_slice_u16(size=size, base=base, amp=amp, is_adc=False))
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

    top_manifest = {
        "schema_version": VAL_PACK_SCHEMA_VERSION,
        "zero_leakage_pass": True,
        "probe_fit_subject_count": 4,
        "probe_eval_subject_count": 4,
        "pillar1_5_slice_count": len(p15_entries),
        "pillar2_volume_count": 1,
        "pillar2_slice_count": total_p2_slices,
        "pillar3_slice_count": len(p3_entries),
        "pillar4_twin_count": len(p4_entries),
        "qc_rejected_twin_count": 0,
        "pillars": {
            VAL_PACK_PILLAR1_5_DIRNAME : f"{VAL_PACK_PILLAR1_5_DIRNAME}/{VAL_PACK_MANIFEST_FILENAME}",
            VAL_PACK_PILLAR2_DIRNAME   : f"{VAL_PACK_PILLAR2_DIRNAME}/{VAL_PACK_MANIFEST_FILENAME}",
            VAL_PACK_PILLAR3_DIRNAME   : f"{VAL_PACK_PILLAR3_DIRNAME}/{VAL_PACK_MANIFEST_FILENAME}",
            VAL_PACK_PILLAR4_DIRNAME   : f"{VAL_PACK_PILLAR4_DIRNAME}/{VAL_PACK_MANIFEST_FILENAME}",
        },
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / VAL_PACK_MANIFEST_FILENAME).write_text(json.dumps(top_manifest, indent=2), encoding="utf-8")
    return root


def _build_tiny_backbone(**_kwargs: object) -> DinoVisionTransformer:
    """Construct a fast tiny single-channel DinoVisionTransformer for CPU dry runs."""
    model = DinoVisionTransformer(
        img_size                        = _TINY_IMAGE_SIZE,
        patch_size                      = MRI_PATCH_SIZE,
        in_chans                        = MRI_IN_CHANS,
        embed_dim                       = _TINY_EMBED_DIM,
        depth                           = _TINY_DEPTH,
        num_heads                       = _TINY_NUM_HEADS,
        n_storage_tokens                = MRI_REGISTER_TOKENS,
        ffn_layer                       = "swiglu",
        layerscale_init                 = 1e-5,
        pos_embed_rope_base             = 100.0,
        pos_embed_rope_normalize_coords = "separate",
        pos_embed_rope_dtype            = "fp32",
    )
    model.init_weights()  # type: ignore[no-untyped-call]
    return model


def _install_tiny_model_patches(monkeypatch: pytest.MonkeyPatch) -> None:
    """Patch backbone size and DINO head width while keeping real MRIGuidedSSLMetaArch."""
    monkeypatch.setattr(train_mri, "build_mri_vit_backbone", _build_tiny_backbone)
    compact_meta_arch = functools.partial(
        MRIGuidedSSLMetaArch,
        out_dim             = _TINY_OUT_DIM,
        head_hidden_dim     = _TINY_HIDDEN_DIM,
        head_bottleneck_dim = _TINY_BOTTLENECK_DIM,
        head_nlayers        = _TINY_HEAD_NLAYERS,
    )
    monkeypatch.setattr(train_mri, "MRIGuidedSSLMetaArch", compact_meta_arch)


def test_load_all_locked_yaml_configs() -> None:
    """Validate all five locked YAML phase configs against MriTrainConfig contracts."""
    p0 = load_mri_train_config(_CONFIG_DIR / "phase0_preflight.yaml")
    assert p0.phase == "preflight"
    assert p0.global_crops_size == PHASE1_GLOBAL_SIZE
    assert p0.local_crops_size == PHASE1_LOCAL_SIZE
    assert p0.batch_size_per_gpu == 64
    assert p0.grad_accum_steps == 4
    assert p0.use_torch_compile
    assert p0.max_steps == 50
    assert p0.warmup_steps == 5
    assert p0.lr == pytest.approx(5.0e-4)
    assert p0.min_lr == pytest.approx(1.0e-6)
    assert p0.patch_embed_freeze_steps == 5
    assert p0.eval_period_steps == 50
    assert p0.checkpoint_period_steps == 50
    assert p0.log_period_steps == 5
    assert p0.num_workers == 8
    assert not p0.gram_enabled
    assert not p0.fino_enabled
    assert p0.precision_mode == "bf16"

    p0_512 = load_mri_train_config(_CONFIG_DIR / "phase0_preflight_512_fino.yaml")
    assert p0_512.phase == "preflight"
    assert p0_512.global_crops_size == PHASE2_GLOBAL_SIZE
    assert p0_512.local_crops_size == PHASE2_LOCAL_SIZE
    assert p0_512.batch_size_per_gpu == 16
    assert p0_512.grad_accum_steps == 8
    assert p0_512.batch_size_per_gpu * p0_512.grad_accum_steps * _WORLD_SIZE_4_GPU == 512
    assert p0_512.use_torch_compile
    assert p0_512.max_steps == 20
    assert p0_512.warmup_steps == 2
    assert p0_512.lr == pytest.approx(3.0e-5)
    assert p0_512.patch_embed_freeze_steps == 0
    assert p0_512.gram_enabled
    assert p0_512.gram_loss_weight == pytest.approx(1.5)
    assert p0_512.fino_enabled
    assert p0_512.fino_lambda_max == pytest.approx(0.1)
    assert p0_512.fino_info_weight == pytest.approx(0.2)
    assert p0_512.num_workers == 8
    assert p0_512.init_student_from_teacher
    assert p0_512.precision_mode == "bf16"
    assert all(g.healthy_only and g.head_type == "classifier" for g in p0_512.fino_adv_guides)
    assert all((not g.healthy_only) and g.loss_weight == pytest.approx(1.0) for g in p0_512.fino_info_guides)
    expected_guide_classes = {
        "manufacturer_clean": 5,
        "field_strength_bucket": 6,
        "sub_cohort": 767,
        "seq": 7,
        "plane": 3,
    }
    assert {g.key: g.num_classes for g in (*p0_512.fino_adv_guides, *p0_512.fino_info_guides)} == expected_guide_classes

    p1 = load_mri_train_config(_CONFIG_DIR / "phase1_vitb16_256.yaml")
    assert p1.phase == "phase1"
    assert p1.global_crops_size == PHASE1_GLOBAL_SIZE
    assert p1.local_crops_size == PHASE1_LOCAL_SIZE
    assert p1.batch_size_per_gpu == 64
    assert p1.grad_accum_steps == 4
    assert p1.batch_size_per_gpu * p1.grad_accum_steps * _WORLD_SIZE_4_GPU == 1024
    assert p1.use_torch_compile
    assert p1.max_steps == 200_000
    assert p1.warmup_steps == 20_000
    assert p1.lr == pytest.approx(1.5e-3)
    assert p1.min_lr == pytest.approx(1.0e-6)
    assert p1.wd_start == pytest.approx(0.04)
    assert p1.wd_end == pytest.approx(0.4)
    assert p1.ema_start == pytest.approx(0.994)
    assert p1.ema_end == pytest.approx(1.0)
    assert p1.drop_path_rate == pytest.approx(0.1)
    assert p1.patch_embed_freeze_steps == 2500
    assert p1.eval_period_steps == 15_000
    assert p1.checkpoint_period_steps == 5_000
    assert p1.num_workers == 8
    assert not p1.gram_enabled
    assert not p1.fino_enabled

    p2 = load_mri_train_config(_CONFIG_DIR / "phase2_vitb16_512_gram.yaml")
    assert p2.phase == "phase2"
    assert p2.global_crops_size == PHASE2_GLOBAL_SIZE
    assert p2.local_crops_size == PHASE2_LOCAL_SIZE
    assert p2.batch_size_per_gpu == 16
    assert p2.grad_accum_steps == 8
    assert p2.batch_size_per_gpu * p2.grad_accum_steps * _WORLD_SIZE_4_GPU == 512
    assert p2.use_torch_compile
    assert p2.max_steps == 20_000
    assert p2.warmup_steps == 2_000
    assert p2.lr == pytest.approx(5.0e-5)
    assert p2.patch_embed_freeze_steps == 0
    assert p2.num_workers == 8
    assert p2.gram_enabled
    assert p2.gram_loss_weight == pytest.approx(1.5)
    assert not p2.fino_enabled
    assert p2.init_student_from_teacher

    p3 = load_mri_train_config(_CONFIG_DIR / "phase3_vitb16_512_fino.yaml")
    assert p3.phase == "phase3"
    assert p3.global_crops_size == PHASE2_GLOBAL_SIZE
    assert p3.local_crops_size == PHASE2_LOCAL_SIZE
    assert p3.batch_size_per_gpu == 16
    assert p3.grad_accum_steps == 8
    assert p3.batch_size_per_gpu * p3.grad_accum_steps * _WORLD_SIZE_4_GPU == 512
    assert p3.use_torch_compile
    assert p3.max_steps == 20_000
    assert p3.warmup_steps == 1_000
    assert p3.lr == pytest.approx(3.0e-5)
    assert p3.patch_embed_freeze_steps == 0
    assert p3.num_workers == 8
    assert p3.gram_enabled
    assert p3.gram_loss_weight == pytest.approx(1.5)
    assert p3.fino_enabled
    assert p3.fino_lambda_max == pytest.approx(0.1)
    assert p3.fino_info_weight == pytest.approx(0.2)
    assert {g.key for g in p3.fino_adv_guides} == {"manufacturer_clean", "field_strength_bucket", "sub_cohort"}
    assert all(g.healthy_only and g.head_type == "classifier" for g in p3.fino_adv_guides)
    assert {g.key for g in p3.fino_info_guides} == {"seq", "plane"}
    assert all((not g.healthy_only) and g.loss_weight == pytest.approx(1.0) for g in p3.fino_info_guides)
    assert {g.key: g.num_classes for g in (*p3.fino_adv_guides, *p3.fino_info_guides)} == expected_guide_classes


def test_config_rejects_unknown_keys_and_fp16_and_accepts_overrides(tmp_path: Path) -> None:
    """Reject unknown YAML keys and fp16 precision while supporting dotlist overrides."""
    base_yaml  = _CONFIG_DIR / "phase0_preflight.yaml"
    overridden = load_mri_train_config(base_yaml, overrides=["max_steps=12", "warmup_steps=2", "lr=1.0e-4"])
    assert overridden.max_steps == 12
    assert overridden.warmup_steps == 2
    assert overridden.lr == pytest.approx(1.0e-4)

    with pytest.raises(ValueError, match="Unknown MriTrainConfig keys"):
        load_mri_train_config(base_yaml, overrides=["bogus_flag=123"])

    with pytest.raises(ValueError, match="bf16"):
        load_mri_train_config(base_yaml, overrides=["precision_mode=fp16"])

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text(base_yaml.read_text(encoding="utf-8") + "\nunexpected_key: true\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown MriTrainConfig keys"):
        load_mri_train_config(bad_yaml)


def test_training_schedules_endpoints_and_monotonicity() -> None:
    """Test schedule endpoints, warmup peaks, monotonicity, and strict finiteness."""
    lr_vals = [compute_lr(step, 100, 10, 1.5e-3, 1.0e-6) for step in range(101)]
    assert lr_vals[0] == pytest.approx(0.0)
    assert lr_vals[10] == pytest.approx(1.5e-3)
    assert lr_vals[100] == pytest.approx(1.0e-6)
    assert all(math.isfinite(v) for v in lr_vals)
    assert all(lr_vals[i] <= lr_vals[i + 1] for i in range(10))
    assert all(lr_vals[i] >= lr_vals[i + 1] for i in range(10, 100))

    wd_vals = [compute_wd(step, 100, 0.04, 0.4) for step in range(101)]
    assert wd_vals[0] == pytest.approx(0.04)
    assert wd_vals[100] == pytest.approx(0.4)
    assert all(math.isfinite(v) for v in wd_vals)
    assert all(wd_vals[i] <= wd_vals[i + 1] for i in range(100))

    ema_vals = [compute_ema_momentum(step, 100, 0.994, 1.0) for step in range(101)]
    assert ema_vals[0] == pytest.approx(0.994)
    assert ema_vals[100] == pytest.approx(1.0)
    assert all(math.isfinite(v) for v in ema_vals)
    assert all(ema_vals[i] <= ema_vals[i + 1] for i in range(100))

    temp_vals = [compute_teacher_temp(step, 100, 20, 0.04, 0.07) for step in range(101)]
    assert temp_vals[0] == pytest.approx(0.04)
    assert temp_vals[20] == pytest.approx(0.07)
    assert temp_vals[100] == pytest.approx(0.07)
    assert all(math.isfinite(v) for v in temp_vals)
    assert all(temp_vals[i] <= temp_vals[i + 1] for i in range(20))
    assert all(temp_vals[i] == pytest.approx(0.07) for i in range(20, 101))


def test_end_to_end_cpu_phases_and_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run Phase 1 (2 steps), resume to step 4, Phase 2 Gram, and Phase 3 Gram+FINO on CPU."""
    shard_root   = _build_synthetic_shards(tmp_path / "shards")
    val_pack_dir = _build_synthetic_val_pack(tmp_path / "val_pack")
    vocab_path   = _write_vocab_json(tmp_path / "vocab.json")
    _install_tiny_model_patches(monkeypatch)
    monkeypatch.chdir(shard_root)

    # 1. Phase 1: 2-step CPU dry run.
    p1_out = tmp_path / "out_p1"
    p1_cfg = load_mri_train_config(
        _CONFIG_DIR / "phase1_vitb16_256.yaml",
        overrides=[
            "shard_root=.",
            f"val_pack_dir={val_pack_dir.as_posix()}",
            f"output_dir={p1_out.as_posix()}",
            f"global_crops_size={_TINY_IMAGE_SIZE}",
            f"local_crops_size={_TINY_LOCAL_SIZE}",
            "local_crops_number=2",
            f"batch_size_per_gpu={_BATCH_SIZE_DRY_RUN}",
            "grad_accum_steps=1",
            f"max_steps={_STEP_TWO}",
            "warmup_steps=1",
            "patch_embed_freeze_steps=1",
            f"eval_period_steps={_STEP_TWO}",
            f"checkpoint_period_steps={_STEP_TWO}",
            "log_period_steps=1",
            "num_workers=0",
            f"seed={_EXPECTED_SEED}",
            "precision_mode=fp32",
            "use_cpu_override=true",
        ],
    )
    p1_latest  = run_training(p1_cfg, allow_partial_shards=True)
    p1_teacher = p1_out / f"teacher_step_{_STEP_TWO:07d}.pt"
    assert p1_latest.is_file()
    assert (p1_out / f"checkpoint_step_{_STEP_TWO:07d}.pt").is_file()
    assert p1_teacher.is_file()
    assert (p1_out / f"live_eval_step_{_STEP_TWO:07d}.json").is_file()
    assert (p1_out / f"patch_pca_step_{_STEP_TWO:07d}.png").is_file()

    # 2. Resume Phase 1 to step 4 from latest.pt.
    p1_resume_cfg = load_mri_train_config(
        _CONFIG_DIR / "phase1_vitb16_256.yaml",
        overrides=[
            "shard_root=.",
            f"val_pack_dir={val_pack_dir.as_posix()}",
            f"output_dir={p1_out.as_posix()}",
            f"global_crops_size={_TINY_IMAGE_SIZE}",
            f"local_crops_size={_TINY_LOCAL_SIZE}",
            "local_crops_number=2",
            f"batch_size_per_gpu={_BATCH_SIZE_DRY_RUN}",
            "grad_accum_steps=1",
            f"max_steps={_STEP_FOUR}",
            "warmup_steps=1",
            "patch_embed_freeze_steps=1",
            f"eval_period_steps={_STEP_FOUR}",
            f"checkpoint_period_steps={_STEP_FOUR}",
            "log_period_steps=1",
            "num_workers=0",
            f"seed={_EXPECTED_SEED}",
            f"resume_from={p1_latest.as_posix()}",
            "precision_mode=fp32",
            "use_cpu_override=true",
        ],
    )
    p1_resumed_latest = run_training(p1_resume_cfg, allow_partial_shards=True)
    resumed_state     = torch.load(p1_resumed_latest, map_location="cpu", weights_only=False)
    assert resumed_state["next_step"] == _STEP_FOUR
    assert (p1_out / f"checkpoint_step_{_STEP_FOUR:07d}.pt").is_file()

    # 3. Phase 2: 2-step Gram run initialized from Phase 1 teacher checkpoint.
    p2_out = tmp_path / "out_p2"
    p2_cfg = load_mri_train_config(
        _CONFIG_DIR / "phase2_vitb16_512_gram.yaml",
        overrides=[
            "shard_root=.",
            f"val_pack_dir={val_pack_dir.as_posix()}",
            f"output_dir={p2_out.as_posix()}",
            f"global_crops_size={_TINY_IMAGE_SIZE}",
            f"local_crops_size={_TINY_LOCAL_SIZE}",
            "local_crops_number=2",
            f"batch_size_per_gpu={_BATCH_SIZE_DRY_RUN}",
            "grad_accum_steps=1",
            f"max_steps={_STEP_TWO}",
            "warmup_steps=1",
            f"gram_teacher_ckpt={p1_teacher.as_posix()}",
            f"eval_period_steps={_STEP_TWO}",
            f"checkpoint_period_steps={_STEP_TWO}",
            "log_period_steps=1",
            "num_workers=0",
            f"seed={_EXPECTED_SEED}",
            "precision_mode=fp32",
            "use_cpu_override=true",
        ],
    )
    run_training(p2_cfg, init_teacher_ckpt=p1_teacher, allow_partial_shards=True)
    p2_teacher = p2_out / f"teacher_step_{_STEP_TWO:07d}.pt"
    assert p2_teacher.is_file()
    assert (p2_out / f"live_eval_step_{_STEP_TWO:07d}.json").is_file()

    # 4. Phase 3: 2-step Gram + FINO run with healthy, pathology, and null metadata slices.
    p3_out = tmp_path / "out_p3"
    p3_base = load_mri_train_config(
        _CONFIG_DIR / "phase3_vitb16_512_fino.yaml",
        overrides=[
            "shard_root=.",
            f"val_pack_dir={val_pack_dir.as_posix()}",
            f"output_dir={p3_out.as_posix()}",
            f"global_crops_size={_TINY_IMAGE_SIZE}",
            f"local_crops_size={_TINY_LOCAL_SIZE}",
            "local_crops_number=2",
            f"batch_size_per_gpu={_BATCH_SIZE_DRY_RUN}",
            "grad_accum_steps=1",
            f"max_steps={_STEP_TWO}",
            "warmup_steps=1",
            f"gram_teacher_ckpt={p2_teacher.as_posix()}",
            f"eval_period_steps={_STEP_TWO}",
            f"checkpoint_period_steps={_STEP_TWO}",
            "log_period_steps=1",
            "num_workers=0",
            f"seed={_EXPECTED_SEED}",
            "precision_mode=fp32",
            "use_cpu_override=true",
        ],
    )
    p3_cfg = dataclasses.replace(
        p3_base,
        fino_adv_guides=(
            FinoGuideSpec("manufacturer_clean", 3, "adversarial", 1.0, True, "classifier"),
            FinoGuideSpec("field_strength_bucket", 2, "adversarial", 1.0, True, "classifier"),
            FinoGuideSpec("sub_cohort", 6, "adversarial", 1.0, True, "classifier"),
        ),
        fino_info_guides=(
            FinoGuideSpec("seq", 3, "informative", 1.0, False, "classifier"),
            FinoGuideSpec("plane", 3, "informative", 1.0, False, "classifier"),
        ),
    )
    run_training(p3_cfg, metadata_vocab_path=vocab_path, init_teacher_ckpt=p2_teacher, allow_partial_shards=True)
    p3_eval_json = p3_out / f"live_eval_step_{_STEP_TWO:07d}.json"
    assert p3_eval_json.is_file()
    report_payload = json.loads(p3_eval_json.read_text(encoding="utf-8"))
    assert report_payload["zero_leakage_pass"] is True
    assert all(math.isfinite(float(val)) for val in report_payload["per_seq_rankme"].values())


def test_nan_loss_guard_aborts_after_three_consecutive_steps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Abort training with RuntimeError after three consecutive non-finite loss steps."""
    shard_root   = _build_synthetic_shards(tmp_path / "shards")
    val_pack_dir = _build_synthetic_val_pack(tmp_path / "val_pack")
    _install_tiny_model_patches(monkeypatch)
    monkeypatch.chdir(shard_root)

    call_count = 0

    def _nan_forward_loss(
        self  : MRIGuidedSSLMetaArch,
        batch : object,
        *,
        step                  : int,
        teacher_temp          : float,
        fino_lambda           : float = 0.0,
        strict_finite_metrics : bool  = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        nonlocal call_count
        del self, batch, step, teacher_temp, fino_lambda, strict_finite_metrics
        call_count += 1
        return torch.tensor(float("nan"), requires_grad=True), {"total_loss": float("nan")}

    monkeypatch.setattr(MRIGuidedSSLMetaArch, "forward_loss", _nan_forward_loss)

    cfg = load_mri_train_config(
        _CONFIG_DIR / "phase0_preflight.yaml",
        overrides=[
            "shard_root=.",
            f"val_pack_dir={val_pack_dir.as_posix()}",
            f"output_dir={(tmp_path / 'out_nan').as_posix()}",
            f"global_crops_size={_TINY_IMAGE_SIZE}",
            f"local_crops_size={_TINY_LOCAL_SIZE}",
            "local_crops_number=2",
            f"batch_size_per_gpu={_BATCH_SIZE_DRY_RUN}",
            "grad_accum_steps=1",
            "max_steps=5",
            "warmup_steps=1",
            "patch_embed_freeze_steps=0",
            "eval_period_steps=5",
            "checkpoint_period_steps=5",
            "log_period_steps=1",
            "num_workers=0",
            "precision_mode=fp32",
            "use_cpu_override=true",
            f"max_consecutive_nans={_MAX_CONSECUTIVE_NANS}",
        ],
    )
    with pytest.raises(RuntimeError, match="3 consecutive non-finite steps"):
        run_training(cfg, allow_partial_shards=True)
    assert call_count == _MAX_CONSECUTIVE_NANS


def test_cli_help_exits_zero() -> None:
    """Test that the module CLI entrypoint prints help text and exits with status 0 without RuntimeWarning."""
    result = subprocess.run(
        [sys.executable, "-m", "dinov3.mri.train_mri", "--help"],
        capture_output = True,
        text           = True,
        check          = False,
    )
    assert result.returncode == 0
    assert "--config" in result.stdout
    assert "--set" in result.stdout
    assert "RuntimeWarning" not in result.stderr


def test_gram_teacher_initializes_from_init_teacher_or_refuses_random(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Load init_teacher_ckpt into gram_teacher when gram_teacher_ckpt is None and refuse random fallback."""
    _install_tiny_model_patches(monkeypatch)
    val_pack_dir = _build_synthetic_val_pack(tmp_path / "val_pack")

    base_meta = train_mri._build_meta_arch(
        load_mri_train_config(
            _CONFIG_DIR / "phase0_preflight.yaml",
            overrides=[
                f"shard_root={tmp_path.as_posix()}",
                f"val_pack_dir={val_pack_dir.as_posix()}",
                f"output_dir={(tmp_path / 'out_base').as_posix()}",
                f"global_crops_size={_TINY_IMAGE_SIZE}",
                f"local_crops_size={_TINY_LOCAL_SIZE}",
                "use_cpu_override=true",
                "precision_mode=fp32",
            ],
        ),
        init_teacher_ckpt=None,
    )
    teacher_ckpt = tmp_path / "teacher_a.pt"
    exported     = base_meta.export_teacher_state_dict()
    torch.save(exported, teacher_ckpt)

    p2_cfg = load_mri_train_config(
        _CONFIG_DIR / "phase2_vitb16_512_gram.yaml",
        overrides=[
            f"shard_root={tmp_path.as_posix()}",
            f"val_pack_dir={val_pack_dir.as_posix()}",
            f"output_dir={(tmp_path / 'out_p2').as_posix()}",
            f"global_crops_size={_TINY_IMAGE_SIZE}",
            f"local_crops_size={_TINY_LOCAL_SIZE}",
            "use_cpu_override=true",
            "precision_mode=fp32",
        ],
    )
    assert p2_cfg.gram_teacher_ckpt is None
    assert p2_cfg.init_student_from_teacher is True
    loaded_meta = train_mri._build_meta_arch(p2_cfg, init_teacher_ckpt=teacher_ckpt)
    assert loaded_meta.gram_teacher is not None
    for key, val in loaded_meta.gram_teacher.state_dict().items():
        assert bool(torch.equal(val, exported[f"backbone.{key}"]))

    random_gram_cfg = dataclasses.replace(p2_cfg, init_student_from_teacher=False, gram_teacher_ckpt=None)
    with pytest.raises(ValueError, match="refusing random gram_teacher"):
        train_mri._build_meta_arch(random_gram_cfg, init_teacher_ckpt=None)


def test_vocab_validation_refuses_missing_key_and_undersized_guide(tmp_path: Path) -> None:
    """Refuse startup when a FINO guide key is absent or smaller than its vocabulary size."""
    val_pack_dir = _build_synthetic_val_pack(tmp_path / "val_pack")
    p3_cfg = load_mri_train_config(
        _CONFIG_DIR / "phase3_vitb16_512_fino.yaml",
        overrides=[
            f"shard_root={tmp_path.as_posix()}",
            f"val_pack_dir={val_pack_dir.as_posix()}",
            f"output_dir={(tmp_path / 'out_vocab').as_posix()}",
            f"global_crops_size={_TINY_IMAGE_SIZE}",
            f"local_crops_size={_TINY_LOCAL_SIZE}",
            "use_cpu_override=true",
            "precision_mode=fp32",
        ],
    )

    missing_key_path = tmp_path / "vocab_missing.json"
    missing_key_path.write_text(json.dumps({"seq": {"T1": 0, "T2": 1}}), encoding="utf-8")
    with pytest.raises(KeyError, match="absent from metadata vocabulary"):
        run_training(p3_cfg, metadata_vocab_path=missing_key_path, allow_partial_shards=True)

    undersized_path = tmp_path / "vocab_undersized.json"
    undersized_path.write_text(
        json.dumps(
            {
                "manufacturer_clean": {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4, "F": 5},
                "field_strength_bucket": {"1.5T": 0, "3T": 1},
                "sub_cohort": {"s1": 0, "s2": 1},
                "seq": {"T1": 0, "T2": 1},
                "plane": {"axial": 0, "coronal": 1},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="smaller than vocabulary"):
        run_training(p3_cfg, metadata_vocab_path=undersized_path, allow_partial_shards=True)

    sparse_path = tmp_path / "vocab_sparse.json"
    sparse_path.write_text(
        json.dumps(
            {
                "manufacturer_clean": {"A": 0, "B": 9},
                "field_strength_bucket": {"1.5T": 0, "3T": 1},
                "sub_cohort": {"s1": 0, "s2": 1},
                "seq": {"T1": 0, "T2": 1},
                "plane": {"axial": 0, "coronal": 1},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="exceeds guide num_classes"):
        run_training(p3_cfg, metadata_vocab_path=sparse_path, allow_partial_shards=True)


def test_checkpoint_persists_and_restores_gram_teacher_and_rng(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Persist and restore gram_teacher weights and RNG state across save and resume."""
    import random

    _install_tiny_model_patches(monkeypatch)
    val_pack_dir = _build_synthetic_val_pack(tmp_path / "val_pack")
    p2_cfg = load_mri_train_config(
        _CONFIG_DIR / "phase2_vitb16_512_gram.yaml",
        overrides=[
            f"shard_root={tmp_path.as_posix()}",
            f"val_pack_dir={val_pack_dir.as_posix()}",
            f"output_dir={(tmp_path / 'out_ckpt').as_posix()}",
            f"global_crops_size={_TINY_IMAGE_SIZE}",
            f"local_crops_size={_TINY_LOCAL_SIZE}",
            "use_cpu_override=true",
            "precision_mode=fp32",
            "init_student_from_teacher=false",
        ],
    )
    seed_cfg     = dataclasses.replace(p2_cfg, gram_enabled=False)
    seed_meta    = train_mri._build_meta_arch(seed_cfg, init_teacher_ckpt=None)
    teacher_ckpt = tmp_path / "init_teacher.pt"
    torch.save(seed_meta.export_teacher_state_dict(), teacher_ckpt)

    src_cfg  = dataclasses.replace(p2_cfg, gram_teacher_ckpt=teacher_ckpt)
    src_meta = train_mri._build_meta_arch(src_cfg, init_teacher_ckpt=None)
    src_opt  = train_mri.build_optimizer(src_meta, src_cfg)
    assert src_meta.gram_teacher is not None
    expected_gram = {key: val.clone() for key, val in src_meta.gram_teacher.state_dict().items()}

    random.seed(12345)
    np.random.seed(12345)
    torch.manual_seed(12345)
    ckpt_path, _, _ = train_mri.save_training_checkpoint(
        tmp_path / "ckpts", src_meta, src_opt, next_step=7, cfg=src_cfg
    )
    expected_py_rand    = random.random()
    expected_np_rand    = float(np.random.random())
    expected_torch_rand = float(torch.rand(1).item())

    # Scramble RNG and rebuild a distinct gram_teacher before resuming.
    random.seed(999)
    np.random.seed(999)
    torch.manual_seed(999)
    dst_meta = train_mri._build_meta_arch(
        dataclasses.replace(p2_cfg, gram_teacher_ckpt=None, init_student_from_teacher=False, resume_from=ckpt_path),
        init_teacher_ckpt=None,
    )
    dst_opt       = train_mri.build_optimizer(dst_meta, src_cfg)
    restored_step = train_mri.load_resume_checkpoint(ckpt_path, dst_meta, dst_opt, torch.device("cpu"))
    assert restored_step == 7
    assert dst_meta.gram_teacher is not None
    for key, val in dst_meta.gram_teacher.state_dict().items():
        assert bool(torch.equal(val, expected_gram[key]))
    assert random.random() == pytest.approx(expected_py_rand)
    assert float(np.random.random()) == pytest.approx(expected_np_rand)
    assert float(torch.rand(1).item()) == pytest.approx(expected_torch_rand)


def test_resize_fino_guides_and_auto_size_training(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Resize FINO guide class counts from vocab and run auto-sized Phase 3 training cleanly."""
    p3_cfg            = load_mri_train_config(_CONFIG_DIR / "phase3_vitb16_512_fino.yaml")
    large_sub_cohorts = {f"sc_{idx:02d}": idx for idx in range(42)}
    vocab = MetadataVocab(
        {
            "manufacturer_clean": {"GE": 0, "Philips": 1, "Siemens": 2},
            "field_strength_bucket": {"1.5T": 0, "3T": 1},
            "sub_cohort": large_sub_cohorts,
            "seq": {"ADC": 0, "T1": 1, "T2": 2},
            "plane": {"axial": 0, "coronal": 1, "sagittal": 2},
        }
    )
    resized = resize_fino_guides_from_vocab(p3_cfg, vocab)
    adv_map = {g.key: g.num_classes for g in resized.fino_adv_guides}
    assert adv_map["sub_cohort"] == 42
    assert adv_map["manufacturer_clean"] == 3
    assert adv_map["field_strength_bucket"] == 2

    one_class_vocab = MetadataVocab(
        {
            "manufacturer_clean": {"GE": 0},
            "field_strength_bucket": {"1.5T": 0, "3T": 1},
            "sub_cohort": {"s0": 0, "s1": 1},
            "seq": {"T1": 0, "T2": 1},
            "plane": {"axial": 0, "coronal": 1},
        }
    )
    with pytest.raises(ValueError, match="at least 2 classes"):
        resize_fino_guides_from_vocab(p3_cfg, one_class_vocab)

    shard_root   = _build_synthetic_shards(tmp_path / "shards")
    val_pack_dir = _build_synthetic_val_pack(tmp_path / "val_pack")
    _install_tiny_model_patches(monkeypatch)
    monkeypatch.chdir(shard_root)

    # Include >10 sub_cohort labels so default placeholder sub_cohort=10 fails without auto-sizing.
    from scripts.build_metadata_vocab import build_metadata_vocab_from_shards

    vocab_map = build_metadata_vocab_from_shards(shard_root, allow_partial=True, show_progress=False)
    next_idx  = len(vocab_map["sub_cohort"])
    for offset in range(12):
        vocab_map["sub_cohort"][f"extra_sub_{offset:02d}"] = next_idx + offset
    vocab_path = tmp_path / "auto_vocab.json"
    vocab_path.write_text(json.dumps(vocab_map), encoding="utf-8")

    seed_cfg = load_mri_train_config(
        _CONFIG_DIR / "phase0_preflight.yaml",
        overrides=[
            "shard_root=.",
            f"val_pack_dir={val_pack_dir.as_posix()}",
            f"output_dir={(tmp_path / 'out_seed').as_posix()}",
            f"global_crops_size={_TINY_IMAGE_SIZE}",
            f"local_crops_size={_TINY_LOCAL_SIZE}",
            "use_cpu_override=true",
            "precision_mode=fp32",
        ],
    )
    seed_meta = train_mri._build_meta_arch(seed_cfg, init_teacher_ckpt=None)
    init_ckpt = tmp_path / "init_teacher.pt"
    torch.save(seed_meta.export_teacher_state_dict(), init_ckpt)

    auto_cfg = load_mri_train_config(
        _CONFIG_DIR / "phase0_preflight_512_fino.yaml",
        overrides=[
            "shard_root=.",
            f"val_pack_dir={val_pack_dir.as_posix()}",
            f"output_dir={(tmp_path / 'out_auto').as_posix()}",
            f"global_crops_size={_TINY_IMAGE_SIZE}",
            f"local_crops_size={_TINY_LOCAL_SIZE}",
            "local_crops_number=2",
            f"batch_size_per_gpu={_BATCH_SIZE_DRY_RUN}",
            "grad_accum_steps=1",
            "max_steps=1",
            "warmup_steps=0",
            "eval_period_steps=10",
            "checkpoint_period_steps=1",
            "log_period_steps=1",
            "num_workers=0",
            "precision_mode=fp32",
            "use_cpu_override=true",
        ],
    )
    ckpt_path = run_training(
        auto_cfg,
        metadata_vocab_path   = vocab_path,
        init_teacher_ckpt     = init_ckpt,
        allow_partial_shards  = True,
        auto_size_fino_guides = True,
    )
    assert ckpt_path.is_file()


def test_collator_and_augmentation_are_picklable_and_worker_pin_runs() -> None:
    """Test that multi-worker DataLoader helpers pickle cleanly and worker pinning validates arguments."""
    import pickle

    from dinov3.mri.augmentations import MriDataAugmentationDINO
    from dinov3.mri.wds_loader import _PoolSampleDecoder

    augment      = MriDataAugmentationDINO(global_crops_size=128, local_crops_size=64, local_crops_number=2, rng_seed=7)
    restored_aug = pickle.loads(pickle.dumps(augment))
    assert restored_aug.global_crops_size == 128

    vocab = MetadataVocab({"seq": {"T1": 0, "T2": 1}, "plane": {"axial": 0, "coronal": 1}})
    collator = _MriBatchCollator(
        patch_size       = MRI_PATCH_SIZE,
        mask_ratio_tuple = (0.15, 0.40),
        mask_probability = 0.5,
        vocab            = vocab,
        fino_keys        = ("seq", "plane"),
    )
    restored_col = pickle.loads(pickle.dumps(collator))
    assert restored_col.patch_size == MRI_PATCH_SIZE
    assert restored_col.vocab is not None
    assert restored_col.vocab.encode("seq", "T2") == 1
    with pytest.raises(TypeError):
        restored_col.vocab.key_to_label_index["seq"]["FLAIR"] = 2

    decoder      = _PoolSampleDecoder(pool="T1", sample_transform=augment)
    restored_dec = pickle.loads(pickle.dumps(decoder))
    assert restored_dec.pool == "T1"

    pin_worker_single_thread(0)
    with pytest.raises(ValueError, match="worker_init_fn requires num_workers > 0"):
        build_mri_dataloader(
            [],
            batch_size     = 1,
            num_workers    = 0,
            worker_init_fn = pin_worker_single_thread,
        )


def test_compile_helper_refuses_missing_compiler_and_preserves_state_dict_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Require a C compiler and compile student, teacher, and Gram backbones in-place."""
    meta_arch = MRIGuidedSSLMetaArch(
        student_backbone    = _build_tiny_backbone(),
        gram_enabled        = True,
        gram_loss_weight    = 1.5,
        fino_enabled        = False,
        out_dim             = _TINY_OUT_DIM,
        head_hidden_dim     = _TINY_HIDDEN_DIM,
        head_bottleneck_dim = _TINY_BOTTLENECK_DIM,
        head_nlayers        = _TINY_HEAD_NLAYERS,
    )

    import shutil

    monkeypatch.setattr(shutil, "which", lambda _name: None)
    monkeypatch.delenv("CC", raising=False)
    with pytest.raises(RuntimeError, match="requires a C compiler"):
        train_mri._compile_meta_arch_backbones(meta_arch)

    compile_calls: list[str] = []

    def _make_recorder(tag: str) -> object:
        def _record(**_kwargs: object) -> None:
            compile_calls.append(tag)

        return _record

    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/gcc" if name == "gcc" else None)
    monkeypatch.setattr(meta_arch.student["backbone"], "compile", _make_recorder("student"))
    monkeypatch.setattr(meta_arch.teacher["backbone"], "compile", _make_recorder("teacher"))
    assert meta_arch.gram_teacher is not None
    monkeypatch.setattr(meta_arch.gram_teacher, "compile", _make_recorder("gram"))

    train_mri._compile_meta_arch_backbones(meta_arch)
    assert compile_calls == ["student", "teacher", "gram"]
    exported = meta_arch.export_teacher_state_dict()
    assert not any("_orig_mod." in key for key in exported)

    def _fail_if_init_called(_use_cpu_override: bool) -> object:
        raise AssertionError("init_distributed must not run before C compiler gate")

    p1_cfg = load_mri_train_config(_CONFIG_DIR / "phase1_vitb16_256.yaml")
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    monkeypatch.delenv("CC", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(train_mri, "init_distributed", _fail_if_init_called)
    with pytest.raises(RuntimeError, match="apt-get install -y gcc"):
        run_training(p1_cfg)
