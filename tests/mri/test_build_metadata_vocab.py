"""Unit tests for scripts.build_metadata_vocab."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from dinov3.mri.constants import NORM_MODE_ZSCORE
from dinov3.mri.wds_loader import build_metadata_vocab_from_json
from scripts.build_metadata_vocab import (
    build_metadata_vocab_from_shards,
    write_metadata_vocab_json,
)


def _write_synthetic_shard(shard_path: Path, entries: list[tuple[str, dict[str, object]]]) -> None:
    """Create one uncompressed synthetic .tar shard containing uint16 PNG and JSON sidecars."""
    png_buf = io.BytesIO()
    Image.fromarray(np.full((16, 16), 32768, dtype=np.uint16)).save(png_buf, format="PNG")
    png_bytes = png_buf.getvalue()

    with tarfile.open(shard_path, mode="w") as archive:
        for key, sidecar in entries:
            img_info      = tarfile.TarInfo(name=f"{key}.png")
            img_info.size = len(png_bytes)
            archive.addfile(img_info, io.BytesIO(png_bytes))

            json_bytes     = json.dumps(sidecar).encode("utf-8")
            json_info      = tarfile.TarInfo(name=f"{key}.json")
            json_info.size = len(json_bytes)
            archive.addfile(json_info, io.BytesIO(json_bytes))


def _make_sidecar(
    *,
    seq                   : str,
    plane                 : str,
    sub_cohort            : str,
    is_pathology          : bool,
    manufacturer_clean    : str | None,
    field_strength_bucket : str | None,
) -> dict[str, object]:
    """Return one valid SliceSidecar dictionary."""
    return {
        "seq": seq,
        "plane": plane,
        "cohort": "OpenMind" if not is_pathology else "LUMIERE",
        "sub_cohort": sub_cohort,
        "subject_id": f"sub_{sub_cohort}",
        "is_adc": False,
        "is_pathology": is_pathology,
        "anisotropy_ratio": 1.0,
        "norm_mode": NORM_MODE_ZSCORE,
        "manufacturer_clean": manufacturer_clean,
        "field_strength_bucket": field_strength_bucket,
        "age_bucket": None,
        "sex_clean": None,
        "has_mask": False,
    }


def test_build_metadata_vocab_sorted_includes_pathology_and_round_trips(tmp_path: Path) -> None:
    """Include healthy and pathology labels, skip nulls, sort lexicographically, and round-trip."""
    shard_root = tmp_path / "shards"
    shard_root.mkdir()
    _write_synthetic_shard(
        shard_root / "T1_00000.tar",
        [
            (
                "s1",
                _make_sidecar(
                    seq                   = "T1",
                    plane                 = "axial",
                    sub_cohort            = "ds_b",
                    is_pathology          = False,
                    manufacturer_clean    = "Siemens",
                    field_strength_bucket = "3T",
                ),
            ),
            (
                "s2",
                _make_sidecar(
                    seq                   = "T1",
                    plane                 = "sagittal",
                    sub_cohort            = "LUMIERE_path",
                    is_pathology          = True,
                    manufacturer_clean    = "GE",
                    field_strength_bucket = None,
                ),
            ),
        ],
    )
    _write_synthetic_shard(
        shard_root / "T2_00000.tar",
        [
            (
                "s3",
                _make_sidecar(
                    seq                   = "T2",
                    plane                 = "coronal",
                    sub_cohort            = "ds_a",
                    is_pathology          = False,
                    manufacturer_clean    = None,
                    field_strength_bucket = "1.5T",
                ),
            ),
        ],
    )

    vocab_map = build_metadata_vocab_from_shards(shard_root, allow_partial=True, show_progress=False)
    assert vocab_map["manufacturer_clean"] == {"GE": 0, "Siemens": 1}
    assert vocab_map["field_strength_bucket"] == {"1.5T": 0, "3T": 1}
    assert vocab_map["sub_cohort"] == {"LUMIERE_path": 0, "ds_a": 1, "ds_b": 2}
    assert vocab_map["seq"] == {"T1": 0, "T2": 1}
    assert vocab_map["plane"] == {"axial": 0, "coronal": 1, "sagittal": 2}

    out_path = write_metadata_vocab_json(vocab_map, tmp_path / "out" / "metadata_vocab.json")
    loaded   = build_metadata_vocab_from_json(out_path)
    assert loaded.count_classes("sub_cohort") == 3
    assert loaded.encode("sub_cohort", "LUMIERE_path") == 0
    assert loaded.encode("manufacturer_clean", None) == -1


def test_build_metadata_vocab_refuses_empty_key_and_unknown_key(tmp_path: Path) -> None:
    """Refuse keys with zero non-null values and keys absent from SIDECAR_KEYS."""
    shard_root = tmp_path / "shards"
    shard_root.mkdir()
    _write_synthetic_shard(
        shard_root / "T1_00000.tar",
        [
            (
                "s1",
                _make_sidecar(
                    seq                   = "T1",
                    plane                 = "axial",
                    sub_cohort            = "ds_a",
                    is_pathology          = False,
                    manufacturer_clean    = None,
                    field_strength_bucket = "3T",
                ),
            ),
        ],
    )

    with pytest.raises(ValueError, match="zero non-null values"):
        build_metadata_vocab_from_shards(shard_root, keys=("manufacturer_clean",), allow_partial=True)
    with pytest.raises(ValueError, match="Unknown sidecar key"):
        build_metadata_vocab_from_shards(shard_root, keys=("not_a_real_key",), allow_partial=True)


def test_build_metadata_vocab_cli_help_exits_zero() -> None:
    """Test that python -m scripts.build_metadata_vocab --help exits with status 0."""
    result = subprocess.run(
        [sys.executable, "-m", "scripts.build_metadata_vocab", "--help"],
        capture_output = True,
        text           = True,
        check          = False,
    )
    assert result.returncode == 0
    assert "--shard-root" in result.stdout
    assert "--out" in result.stdout
