"""Unit tests for the WebDataset sequence-balanced MRI loader."""

from __future__ import annotations

import io
import json
import random
import tarfile
from collections import Counter
from pathlib import Path
from typing import Final

import numpy as np
import pytest
from numpy.typing import NDArray
from PIL import Image

from dinov3.mri.constants import (
    ADC_INVERSE_CENTER,
    ADC_INVERSE_SCALE,
    NORM_MODE_ADC,
    NORM_MODE_ZSCORE,
    POOL_SHARD_COUNTS,
    SHARD_DIVISOR,
    UINT16_MAX,
    ZSCORE_MIN,
    ZSCORE_SCALE,
)
from dinov3.mri.schemas import DecodedMriSample
from dinov3.mri.wds_loader import (
    build_metadata_vocab_from_json,
    build_mri_dataloader,
    build_sequence_balanced_dataset,
    decode_optional_mask_png,
    decode_uint16_png_to_float32,
    discover_pool_shards,
    parse_slice_sidecar_json,
)

_SLICE_H          : Final[int]   = 16
_SLICE_W          : Final[int]   = 16
_UINT16_ZERO      : Final[int]   = 0
_UINT16_MID       : Final[int]   = 32768
_UINT16_MAX_INT   : Final[int]   = 65535
_MIX_DRAW_COUNT   : Final[int]   = 240
_MIX_SEED         : Final[int]   = 123
_MIX_WEIGHT_HIGH  : Final[float] = 0.8
_MIX_WEIGHT_LOW   : Final[float] = 0.2
_MIN_HIGH_FRAC    : Final[float] = 0.65
_MAX_HIGH_FRAC    : Final[float] = 0.95
_EXPECTED_T1_LOW  : Final[int]   = 0
_BATCH_SIZE_SMALL : Final[int]   = 2


def _encode_uint16_png(array_u16: NDArray[np.uint16]) -> bytes:
    """Encode a 2D uint16 array into lossless PNG bytes."""
    buf = io.BytesIO()
    Image.fromarray(array_u16).save(buf, format="PNG")
    return buf.getvalue()


def _encode_uint8_png(array_u8: NDArray[np.uint8]) -> bytes:
    """Encode a 2D uint8 array into lossless PNG bytes."""
    buf = io.BytesIO()
    Image.fromarray(array_u8).save(buf, format="PNG")
    return buf.getvalue()


def _make_sidecar_dict(
    *,
    seq                   : str        = "T1",
    plane                 : str        = "axial",
    cohort                : str        = "IXI",
    sub_cohort            : str        = "IXI_HH",
    subject_id            : str        = "sub-001",
    is_adc                : bool       = False,
    is_pathology          : bool       = False,
    anisotropy_ratio      : float      = 1.0,
    norm_mode             : str        = NORM_MODE_ZSCORE,
    manufacturer_clean    : str | None = "Siemens",
    field_strength_bucket : str | None = "3T",
    age_bucket            : str | None = "30-40",
    sex_clean             : str | None = "F",
    has_mask              : bool       = False,
) -> dict[str, str | bool | float | None]:
    """Build a strict SliceSidecar JSON dictionary matching magnetic-procesing."""
    return {
        "seq": seq,
        "plane": plane,
        "cohort": cohort,
        "sub_cohort": sub_cohort,
        "subject_id": subject_id,
        "is_adc": is_adc,
        "is_pathology": is_pathology,
        "anisotropy_ratio": anisotropy_ratio,
        "norm_mode": norm_mode,
        "manufacturer_clean": manufacturer_clean,
        "field_strength_bucket": field_strength_bucket,
        "age_bucket": age_bucket,
        "sex_clean": sex_clean,
        "has_mask": has_mask,
    }


def _write_tar_member(tar_writer: tarfile.TarFile, name: str, payload: bytes) -> None:
    """Append one in-memory byte member into an open uncompressed tar file."""
    info      = tarfile.TarInfo(name=name)
    info.size = len(payload)
    tar_writer.addfile(info, io.BytesIO(payload))


def _write_synthetic_shard(
    tar_path : Path,
    samples  : list[tuple[str, NDArray[np.uint16], dict[str, str | bool | float | None], NDArray[np.uint8] | None]],
) -> None:
    """Write an uncompressed WebDataset .tar shard containing MRI slices."""
    with tarfile.open(tar_path, mode="w") as tar_writer:
        for key, image_u16, sidecar, mask_u8 in samples:
            _write_tar_member(tar_writer, f"{key}.png", _encode_uint16_png(image_u16))
            json_bytes = json.dumps(sidecar, separators=(",", ":")).encode("utf-8")
            _write_tar_member(tar_writer, f"{key}.json", json_bytes)
            if mask_u8 is not None:
                _write_tar_member(tar_writer, f"{key}.mask.png", _encode_uint8_png(mask_u8))


def _passthrough_collate(batch: list[DecodedMriSample]) -> list[DecodedMriSample]:
    """Return batch list unchanged for DataLoader tests over DecodedMriSample objects."""
    return batch


def test_decode_uint16_zscore_and_adc_round_trip() -> None:
    """Invert 0, mid, and 65535 uint16 values accurately for z-score and ADC modes."""
    values    = np.array([[_UINT16_ZERO, _UINT16_MID, _UINT16_MAX_INT]], dtype=np.uint16)
    png_bytes = _encode_uint16_png(values)

    zscore_out = decode_uint16_png_to_float32(png_bytes, norm_mode=NORM_MODE_ZSCORE, is_adc=False)
    expected_z = np.array(
        [
            [
                np.float32(_UINT16_ZERO / UINT16_MAX) * np.float32(ZSCORE_SCALE) + np.float32(ZSCORE_MIN),
                np.float32(_UINT16_MID / UINT16_MAX) * np.float32(ZSCORE_SCALE) + np.float32(ZSCORE_MIN),
                np.float32(_UINT16_MAX_INT / UINT16_MAX) * np.float32(ZSCORE_SCALE) + np.float32(ZSCORE_MIN),
            ]
        ],
        dtype=np.float32,
    )
    assert zscore_out.dtype == np.float32
    assert np.allclose(zscore_out, expected_z, atol=1e-6)
    assert float(zscore_out[0, 0]) == pytest.approx(-5.0)
    assert float(zscore_out[0, 2]) == pytest.approx(5.0)

    adc_out = decode_uint16_png_to_float32(png_bytes, norm_mode=NORM_MODE_ADC, is_adc=True)
    expected_adc = np.array(
        [
            [
                (np.float32(_UINT16_ZERO / UINT16_MAX) - np.float32(ADC_INVERSE_CENTER))
                / np.float32(ADC_INVERSE_SCALE),
                (np.float32(_UINT16_MID / UINT16_MAX) - np.float32(ADC_INVERSE_CENTER)) / np.float32(ADC_INVERSE_SCALE),
                (np.float32(_UINT16_MAX_INT / UINT16_MAX) - np.float32(ADC_INVERSE_CENTER))
                / np.float32(ADC_INVERSE_SCALE),
            ]
        ],
        dtype=np.float32,
    )
    assert adc_out.dtype == np.float32
    assert np.allclose(adc_out, expected_adc, atol=1e-6)
    assert float(adc_out[0, 0]) == pytest.approx(-1.0)
    assert float(adc_out[0, 2]) == pytest.approx(3.0)


def test_decode_uint16_refuses_mismatch_and_invalid_png() -> None:
    """Refuse mismatched (is_adc, norm_mode), unknown norm_mode, empty bytes, and 8-bit PNGs."""
    u16_png = _encode_uint16_png(np.zeros((4, 4), dtype=np.uint16))
    u8_png  = _encode_uint8_png(np.zeros((4, 4), dtype=np.uint8))

    with pytest.raises(ValueError, match="Mismatched"):
        decode_uint16_png_to_float32(u16_png, norm_mode=NORM_MODE_ZSCORE, is_adc=True)
    with pytest.raises(ValueError, match="Mismatched"):
        decode_uint16_png_to_float32(u16_png, norm_mode=NORM_MODE_ADC, is_adc=False)
    with pytest.raises(ValueError, match="Unknown norm_mode"):
        decode_uint16_png_to_float32(u16_png, norm_mode="invalid", is_adc=False)
    with pytest.raises(ValueError, match="empty"):
        decode_uint16_png_to_float32(b"", norm_mode=NORM_MODE_ZSCORE, is_adc=False)
    with pytest.raises(ValueError, match="16-bit grayscale"):
        decode_uint16_png_to_float32(u8_png, norm_mode=NORM_MODE_ZSCORE, is_adc=False)


def test_decode_optional_mask_png_valid_and_refusals() -> None:
    """Accept None and binary {0, 1} masks; refuse non-binary masks."""
    assert decode_optional_mask_png(None) is None

    valid_mask = np.array([[0, 1], [1, 0]], dtype=np.uint8)
    decoded    = decode_optional_mask_png(_encode_uint8_png(valid_mask))
    assert decoded is not None
    assert decoded.dtype == np.uint8
    assert np.array_equal(decoded, valid_mask)

    invalid_mask = np.array([[0, 2], [1, 0]], dtype=np.uint8)
    with pytest.raises(ValueError, match="outside \\{0, 1\\}"):
        decode_optional_mask_png(_encode_uint8_png(invalid_mask))


def test_parse_slice_sidecar_json_strict_contract() -> None:
    """Preserve None optionals and refuse missing, unknown, wrong-typed, or non-finite keys."""
    valid_dict = _make_sidecar_dict(
        seq                   = "ADC",
        is_adc                = True,
        norm_mode             = NORM_MODE_ADC,
        manufacturer_clean    = None,
        field_strength_bucket = None,
        age_bucket            = None,
        sex_clean             = None,
        has_mask              = True,
    )
    parsed = parse_slice_sidecar_json(json.dumps(valid_dict).encode("utf-8"))
    assert parsed.seq == "ADC"
    assert parsed.is_adc is True
    assert parsed.manufacturer_clean is None
    assert parsed.field_strength_bucket is None
    assert parsed.age_bucket is None
    assert parsed.sex_clean is None
    assert parsed.has_mask is True

    missing_key = dict(valid_dict)
    del missing_key["cohort"]
    with pytest.raises(ValueError, match="missing required keys"):
        parse_slice_sidecar_json(json.dumps(missing_key).encode("utf-8"))

    unknown_key = dict(valid_dict)
    unknown_key["extra_field"] = "bad"
    with pytest.raises(ValueError, match="unknown keys"):
        parse_slice_sidecar_json(json.dumps(unknown_key).encode("utf-8"))

    bad_bool = dict(valid_dict)
    bad_bool["is_pathology"] = "false"
    with pytest.raises(TypeError, match="expected bool"):
        parse_slice_sidecar_json(json.dumps(bad_bool).encode("utf-8"))

    bad_nan_bytes = json.dumps(valid_dict).replace("1.0", "NaN").encode("utf-8")
    with pytest.raises(ValueError, match="non-finite"):
        parse_slice_sidecar_json(bad_nan_bytes)


def test_discover_pool_shards_partial_and_strict_counts(tmp_path: Path) -> None:
    """Match flat <pool>_*.tar layout and enforce exact counts when allow_partial is False."""
    for pool in ("T1", "PD_SWI"):
        (tmp_path / f"{pool}_00000.tar").write_bytes(b"")
    (tmp_path / "T1_00001.tar.tmp").write_bytes(b"")

    partial = discover_pool_shards(tmp_path, expected_pools=("T1", "PD_SWI"), allow_partial=True)
    assert partial["T1"] == ((tmp_path / "T1_00000.tar").as_posix(),)
    assert partial["PD_SWI"] == ((tmp_path / "PD_SWI_00000.tar").as_posix(),)

    with pytest.raises(ValueError, match="shard count mismatch"):
        discover_pool_shards(tmp_path, expected_pools=("T1",), allow_partial=False)

    with pytest.raises(ValueError, match="No \\.tar shards"):
        discover_pool_shards(tmp_path, expected_pools=("ADC",), allow_partial=True)

    # Full 640-shard flat layout passes strict validation.
    full_dir = tmp_path / "full_640"
    full_dir.mkdir()
    for pool, count in POOL_SHARD_COUNTS.items():
        assert count % SHARD_DIVISOR == 0
        for idx in range(count):
            (full_dir / f"{pool}_{idx:05d}.tar").write_bytes(b"")
    strict = discover_pool_shards(full_dir, allow_partial=False)
    assert sum(len(paths) for paths in strict.values()) == sum(POOL_SHARD_COUNTS.values())


def test_dataset_and_dataloader_decode_read_only_and_mask_consistency(
    tmp_path    : Path,
    monkeypatch : pytest.MonkeyPatch,
) -> None:
    """Stream DecodedMriSample objects with read-only arrays and never call len(dataset)."""
    image_t1 = np.full((_SLICE_H, _SLICE_W), _UINT16_MID, dtype=np.uint16)
    mask_t1  = np.zeros((_SLICE_H, _SLICE_W), dtype=np.uint8)
    mask_t1[4:12, 4:12] = 1
    image_adc = np.full((_SLICE_H, _SLICE_W), _UINT16_ZERO, dtype=np.uint16)

    _write_synthetic_shard(
        tmp_path / "T1_00000.tar",
        [
            (
                "T1_IXI_sub001_0000000_s000",
                image_t1,
                _make_sidecar_dict(seq="T1", is_adc=False, norm_mode=NORM_MODE_ZSCORE, has_mask=True),
                mask_t1,
            ),
            (
                "T1_IXI_sub002_0000001_s000",
                image_t1,
                _make_sidecar_dict(
                    seq                = "T1",
                    cohort             = "LUMIERE",
                    is_pathology       = True,
                    is_adc             = False,
                    norm_mode          = NORM_MODE_ZSCORE,
                    manufacturer_clean = None,
                    has_mask           = False,
                ),
                None,
            ),
        ],
    )
    _write_synthetic_shard(
        tmp_path / "ADC_00000.tar",
        [
            (
                "ADC_IXI_sub003_0000000_s000",
                image_adc,
                _make_sidecar_dict(
                    seq       = "ADC",
                    is_adc    = True,
                    norm_mode = NORM_MODE_ADC,
                    has_mask  = False,
                ),
                None,
            ),
        ],
    )

    # Windows WebDataset StreamingOpen rejects absolute drive-letter paths; use relative shard paths.
    monkeypatch.chdir(tmp_path)
    pool_shards = discover_pool_shards(Path("."), expected_pools=("T1", "ADC"), allow_partial=True)
    dataset = build_sequence_balanced_dataset(
        pool_shards,
        pool_mix_weights = {"T1": 0.5, "ADC": 0.5},
        resampled        = False,
        seed             = _MIX_SEED,
        shuffle_buffer   = 0,
    )
    with pytest.raises(TypeError):
        _ = len(dataset)

    loader = build_mri_dataloader(
        dataset,
        batch_size  = _BATCH_SIZE_SMALL,
        num_workers = 0,
        collate_fn  = _passthrough_collate,
        drop_last   = False,
    )
    collected: list[DecodedMriSample] = []
    for batch in loader:
        collected.extend(batch)

    assert len(collected) == 3
    by_key = {sample.key: sample for sample in collected}
    masked = by_key["T1_IXI_sub001_0000000_s000"]
    assert masked.image_chw.shape == (1, _SLICE_H, _SLICE_W)
    assert masked.image_chw.dtype == np.float32
    assert masked.image_chw.flags.writeable is False
    assert masked.mask_u8 is not None
    assert masked.mask_u8.flags.writeable is False
    assert np.array_equal(masked.mask_u8, mask_t1)

    unmasked_path = by_key["T1_IXI_sub002_0000001_s000"]
    assert unmasked_path.mask_u8 is None
    assert unmasked_path.metadata.is_pathology is True
    assert unmasked_path.metadata.manufacturer_clean is None

    adc_sample = by_key["ADC_IXI_sub003_0000000_s000"]
    assert adc_sample.pool == "ADC"
    assert float(adc_sample.image_chw.min()) == pytest.approx(-1.0)


def test_loader_refuses_has_mask_and_shape_mismatches(
    tmp_path    : Path,
    monkeypatch : pytest.MonkeyPatch,
) -> None:
    """Refuse sidecar has_mask conflicts and image/mask shape mismatches."""
    image_u16  = np.zeros((_SLICE_H, _SLICE_W), dtype=np.uint16)
    small_mask = np.zeros((_SLICE_H // 2, _SLICE_W // 2), dtype=np.uint8)

    _write_synthetic_shard(
        tmp_path / "T1_00000.tar",
        [("k1", image_u16, _make_sidecar_dict(has_mask=True), None)],
    )
    _write_synthetic_shard(
        tmp_path / "T2_00000.tar",
        [("k2", image_u16, _make_sidecar_dict(seq="T2", has_mask=True), small_mask)],
    )
    monkeypatch.chdir(tmp_path)

    ds_missing_mask = build_sequence_balanced_dataset(
        {"T1": ("T1_00000.tar",)},
        pool_mix_weights = {"T1": 1.0},
        resampled        = False,
        shuffle_buffer   = 0,
    )
    with pytest.raises(ValueError, match="has_mask"):
        next(iter(ds_missing_mask))

    ds_shape_mismatch = build_sequence_balanced_dataset(
        {"T2": ("T2_00000.tar",)},
        pool_mix_weights = {"T2": 1.0},
        resampled        = False,
        shuffle_buffer   = 0,
    )
    with pytest.raises(ValueError, match="does not match image HW"):
        next(iter(ds_shape_mismatch))


def test_random_mix_respects_weights_deterministically(
    tmp_path    : Path,
    monkeypatch : pytest.MonkeyPatch,
) -> None:
    """Sample pools proportionally to normalized RandomMix weights with deterministic seed."""
    image_u16 = np.zeros((_SLICE_H, _SLICE_W), dtype=np.uint16)
    _write_synthetic_shard(
        tmp_path / "T1_00000.tar",
        [("t1_0", image_u16, _make_sidecar_dict(seq="T1"), None)],
    )
    _write_synthetic_shard(
        tmp_path / "ADC_00000.tar",
        [("adc_0", image_u16, _make_sidecar_dict(seq="ADC", is_adc=True, norm_mode=NORM_MODE_ADC), None)],
    )
    monkeypatch.chdir(tmp_path)

    dataset = build_sequence_balanced_dataset(
        {"T1": ("T1_00000.tar",), "ADC": ("ADC_00000.tar",)},
        pool_mix_weights = {"T1": _MIX_WEIGHT_HIGH, "ADC": _MIX_WEIGHT_LOW},
        resampled        = True,
        seed             = _MIX_SEED,
        shuffle_buffer   = 4,
    )

    random.seed(_MIX_SEED)
    iterator = iter(dataset)
    counts: Counter[str] = Counter()
    for _ in range(_MIX_DRAW_COUNT):
        sample = next(iterator)
        assert isinstance(sample, DecodedMriSample)
        counts[sample.pool] += 1

    t1_fraction = counts["T1"] / _MIX_DRAW_COUNT
    assert counts["ADC"] > _EXPECTED_T1_LOW
    assert _MIN_HIGH_FRAC <= t1_fraction <= _MAX_HIGH_FRAC


def test_build_dataloader_validation_and_metadata_vocab_loader(tmp_path: Path) -> None:
    """Validate DataLoader option guards and strict MetadataVocab JSON parsing."""
    with pytest.raises(ValueError, match="batch_size"):
        build_mri_dataloader([], batch_size=0, num_workers=0)
    with pytest.raises(ValueError, match="num_workers"):
        build_mri_dataloader([], batch_size=1, num_workers=-1)
    with pytest.raises(ValueError, match="prefetch_factor"):
        build_mri_dataloader([], batch_size=1, num_workers=0, prefetch_factor=2)
    with pytest.raises(ValueError, match="persistent_workers"):
        build_mri_dataloader([], batch_size=1, num_workers=0, persistent_workers=True)

    vocab_path = tmp_path / "vocab.json"
    vocab_path.write_text(
        json.dumps({"seq": {"T1": 0, "ADC": 1}, "plane": {"axial": 0, "sagittal": 1}}),
        encoding="utf-8",
    )
    vocab = build_metadata_vocab_from_json(vocab_path)
    assert vocab.encode("seq", "ADC") == 1
    assert vocab.encode("seq", None) == -1
    assert vocab.count_classes("plane") == 2

    bad_vocab = tmp_path / "bad_vocab.json"
    bad_vocab.write_text(json.dumps({"seq": {"T1": True}}), encoding="utf-8")
    with pytest.raises(TypeError, match="expected int"):
        build_metadata_vocab_from_json(bad_vocab)
