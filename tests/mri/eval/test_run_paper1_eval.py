"""End-to-end offline tests for the unified Paper 1 evaluation CLI runner."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from numpy.typing import NDArray
from PIL import Image

from dinov3.models.vision_transformer import DinoVisionTransformer
from dinov3.mri.constants import NORM_MODE_ZSCORE
from dinov3.mri.eval import BASELINE_REGISTRY, EVAL_SCHEMA_VERSION
from dinov3.mri.eval import run_paper1_eval as cli_module
from dinov3.mri.eval.encoder_api import Dinov3MriFrozenEncoder

_TEST_IMG_SIZE   : int  = 128
_TEST_PATCH_SIZE : int  = 16
_TEST_EMBED_DIM  : int  = 64
_REPO_ROOT       : Path = Path(__file__).resolve().parents[3]


def _build_tiny_encoder(encoder_id: str = "tiny_cli_vit") -> Dinov3MriFrozenEncoder:
    """Build a deterministic frozen single-channel tiny ViT encoder on CPU."""
    torch.manual_seed(0)
    vit = DinoVisionTransformer(
        img_size            = _TEST_IMG_SIZE,
        patch_size          = _TEST_PATCH_SIZE,
        in_chans            = 1,
        embed_dim           = _TEST_EMBED_DIM,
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


def _write_uint16_png(path: Path, array_u16: NDArray[np.uint16]) -> Path:
    """Write a 2D uint16 grayscale PNG image."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(array_u16, dtype=np.uint16)).save(path, format="PNG")
    return path


def _make_slice(base_level: int, seed: int) -> NDArray[np.uint16]:
    """Generate a synthetic 128x128 uint16 slice centered near base_level."""
    rng   = np.random.default_rng(seed)
    noise = rng.integers(-600, 601, size=(_TEST_IMG_SIZE, _TEST_IMG_SIZE), dtype=np.int32)
    arr   = np.clip(base_level + noise, 0, 65535)
    return np.asarray(arr, dtype=np.uint16)


def _write_manifest(path: Path, entries: list[dict[str, object]]) -> Path:
    """Write a JSON array manifest file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")
    return path


def test_cli_help_exits_cleanly_without_runtime_warning() -> None:
    """Invoke the CLI module with --help and expect zero RuntimeWarning lines."""
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"
    env["TORCH_NUM_THREADS"] = "1"

    result = subprocess.run(
        [sys.executable, "-m", "dinov3.mri.eval.run_paper1_eval", "--help"],
        cwd            = _REPO_ROOT,
        env            = env,
        capture_output = True,
        text           = True,
        check          = False,
    )
    assert result.returncode == 0
    assert "--experiment" in result.stdout
    assert "RuntimeWarning" not in result.stderr


def test_exp4_list_outputs_all_eight_baselines(
    tmp_path : Path,
    capsys   : pytest.CaptureFixture[str],
) -> None:
    """Report all 8 registered baseline IDs on stdout and in exp4_baselines.json."""
    expected_ids = sorted(BASELINE_REGISTRY.keys())
    assert len(expected_ids) == 8

    exit_code = cli_module.main(["--experiment", "exp4_list"])
    assert exit_code == 0
    captured  = capsys.readouterr()
    json_line = captured.out.split("[run_paper1_eval] start")[1]
    json_body = json_line.split("\n", maxsplit=1)[1].split("[run_paper1_eval] done")[0]
    parsed    = json.loads(json_body)
    assert [row["baseline_id"] for row in parsed] == expected_ids

    out_dir      = tmp_path / "exp4_out"
    exit_code_wr = cli_module.main(["--experiment", "exp4_list", "--out-dir", str(out_dir)])
    assert exit_code_wr == 0
    saved_path = out_dir / "exp4_baselines.json"
    assert saved_path.is_file()
    saved_payload = json.loads(saved_path.read_text(encoding="utf-8"))
    assert [row["baseline_id"] for row in saved_payload] == expected_ids


def test_exp1_linear_probe_cli_writes_valid_report(
    tmp_path    : Path,
    monkeypatch : pytest.MonkeyPatch,
) -> None:
    """Dispatch exp1 linear_probe through main with a tiny encoder and inspect JSON output."""
    train_entries : list[dict[str, object]] = []
    eval_entries  : list[dict[str, object]] = []

    for idx in range(6):
        label      = idx % 2
        base_level = 16000 if label == 0 else 48000
        img_path   = _write_uint16_png(tmp_path / "imgs" / f"tr_{idx}.png", _make_slice(base_level, seed=10 + idx))
        train_entries.append(
            {
                "image_path": img_path.as_posix(),
                "subject_id": f"train_subj_{idx}",
                "seq": "T1",
                "plane": "axial",
                "cohort": "SYNTH",
                "is_adc": False,
                "norm_mode": NORM_MODE_ZSCORE,
                "is_pathology": bool(label),
                "label": label,
            }
        )

    for idx in range(4):
        label      = idx % 2
        base_level = 16500 if label == 0 else 47500
        img_path   = _write_uint16_png(tmp_path / "imgs" / f"ev_{idx}.png", _make_slice(base_level, seed=50 + idx))
        eval_entries.append(
            {
                "image_path": img_path.as_posix(),
                "subject_id": f"eval_subj_{idx}",
                "seq": "T1",
                "plane": "axial",
                "cohort": "SYNTH",
                "is_adc": False,
                "norm_mode": NORM_MODE_ZSCORE,
                "is_pathology": bool(label),
                "label": label,
            }
        )

    train_manifest = _write_manifest(tmp_path / "train.json", train_entries)
    eval_manifest  = _write_manifest(tmp_path / "eval.json", eval_entries)
    out_dir        = tmp_path / "exp1_out"
    tiny_encoder   = _build_tiny_encoder()

    def _fake_builder(_args: object) -> Dinov3MriFrozenEncoder:
        return tiny_encoder

    monkeypatch.setattr(cli_module, "_build_encoder_from_args", _fake_builder)

    exit_code = cli_module.main(
        [
            "--experiment",
            "exp1",
            "--task",
            "linear_probe",
            "--train-manifest",
            str(train_manifest),
            "--eval-manifest",
            str(eval_manifest),
            "--out-dir",
            str(out_dir),
            "--image-size",
            str(_TEST_IMG_SIZE),
            "--batch-size",
            "4",
            "--seed",
            "0",
        ]
    )
    assert exit_code == 0

    report_path = out_dir / "exp1_linear_probe_report.json"
    assert report_path.is_file()
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == EVAL_SCHEMA_VERSION
    assert payload["experiment"] == "exp1"
    assert payload["task"] == "linear_probe"
    assert payload["encoder_id"] == "tiny_cli_vit"
    metrics = payload["metrics"]
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert 0.0 <= metrics["macro_f1"] <= 1.0
    assert metrics["num_samples"] == 4
    assert metrics["num_classes"] == 2


def test_exp7_hospital_pacs_cli_writes_expected_artifacts(
    tmp_path    : Path,
    monkeypatch : pytest.MonkeyPatch,
) -> None:
    """Dispatch exp7 through main and inspect report, triage files, and PCA PNG."""
    healthy_entries : list[dict[str, object]] = []
    train_entries   : list[dict[str, object]] = []
    eval_entries    : list[dict[str, object]] = []

    for idx in range(2):
        img_path = _write_uint16_png(tmp_path / "pacs" / f"healthy_{idx}.png", _make_slice(30000, seed=100 + idx))
        healthy_entries.append(
            {
                "image_path": img_path.as_posix(),
                "subject_id": f"healthy_{idx}",
                "seq": "T1",
                "plane": "axial",
                "cohort": "PUBLIC",
                "is_adc": False,
                "norm_mode": NORM_MODE_ZSCORE,
                "is_pathology": False,
            }
        )

    def _populate_hospital(
        prefix : str,
        target : list[dict[str, object]],
        count  : int,
        seed0  : int,
    ) -> None:
        manufacturers = ("Siemens", "GE")
        fields        = ("1.5T", "3.0T")
        for s_idx in range(count):
            subj_id = f"{prefix}_{s_idx}"
            mfr     = manufacturers[s_idx % 2]
            fld     = fields[s_idx % 2]
            for seq_name, base_val in (("T1", 28000), ("T2", 42000)):
                for slice_idx in range(3):
                    img_path = _write_uint16_png(
                        tmp_path / "pacs" / f"{subj_id}_{seq_name}_{slice_idx}.png",
                        _make_slice(base_val + slice_idx * 300, seed=seed0 + s_idx * 10 + slice_idx),
                    )
                    target.append(
                        {
                            "image_path": img_path.as_posix(),
                            "subject_id": subj_id,
                            "seq": seq_name,
                            "plane": "axial",
                            "cohort": "HOSP",
                            "is_adc": False,
                            "norm_mode": NORM_MODE_ZSCORE,
                            "is_pathology": False,
                            "study_id": f"study_{subj_id}",
                            "series_id": f"ser_{subj_id}_{seq_name}",
                            "slice_coord_mm": float(slice_idx * 5.0),
                            "manufacturer": mfr,
                            "field_strength": fld,
                        }
                    )

    _populate_hospital("htr", train_entries, count=2, seed0=200)
    _populate_hospital("hev", eval_entries, count=2, seed0=300)

    healthy_manifest = _write_manifest(tmp_path / "healthy.json", healthy_entries)
    train_manifest   = _write_manifest(tmp_path / "hosp_train.json", train_entries)
    eval_manifest    = _write_manifest(tmp_path / "hosp_eval.json", eval_entries)
    out_dir          = tmp_path / "exp7_out"
    tiny_encoder     = _build_tiny_encoder()

    def _fake_builder(_args: object) -> Dinov3MriFrozenEncoder:
        return tiny_encoder

    monkeypatch.setattr(cli_module, "_build_encoder_from_args", _fake_builder)

    exit_code = cli_module.main(
        [
            "--experiment",
            "exp7",
            "--healthy-manifest",
            str(healthy_manifest),
            "--train-manifest",
            str(train_manifest),
            "--eval-manifest",
            str(eval_manifest),
            "--out-dir",
            str(out_dir),
            "--image-size",
            str(_TEST_IMG_SIZE),
            "--batch-size",
            "4",
            "--top-k",
            "2",
            "--seed",
            "0",
        ]
    )
    assert exit_code == 0

    report_path = out_dir / "hospital_pacs_report.json"
    triage_json = out_dir / "triage_manifest.json"
    triage_csv  = out_dir / "triage_review.csv"
    pca_png     = out_dir / "clinical_patch_pca.png"

    assert report_path.is_file()
    assert triage_json.is_file()
    assert triage_csv.is_file()
    assert pca_png.is_file()

    report_payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert report_payload["schema_version"] == EVAL_SCHEMA_VERSION
    assert report_payload["encoder_id"] == "tiny_cli_vit"


def test_missing_required_manifest_returns_exit_code_one(
    tmp_path : Path,
    capsys   : pytest.CaptureFixture[str],
) -> None:
    """Refuse missing required manifest arguments with exit code 1."""
    exit_exp1 = cli_module.main(
        [
            "--experiment",
            "exp1",
            "--task",
            "linear_probe",
            "--out-dir",
            str(tmp_path / "exp1_missing"),
        ]
    )
    assert exit_exp1 == 1
    assert "error:" in capsys.readouterr().err

    exit_exp7 = cli_module.main(
        [
            "--experiment",
            "exp7",
            "--out-dir",
            str(tmp_path / "exp7_missing"),
        ]
    )
    assert exit_exp7 == 1
    assert "error:" in capsys.readouterr().err
