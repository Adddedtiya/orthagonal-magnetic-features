"""Unit tests for automated checkpoint health gates, Gram selector, and bundle auditor."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from dinov3.mri.constants import (
    FINO_ADV_KEYS,
    FINO_INFO_KEYS,
    VAL_PACK_MANIFEST_FILENAME,
    VAL_PACK_PILLAR1_5_DIRNAME,
    VAL_PACK_PILLAR2_DIRNAME,
    VAL_PACK_PILLAR3_DIRNAME,
    VAL_PACK_PILLAR4_DIRNAME,
    VAL_PACK_SCHEMA_VERSION,
)
from dinov3.mri.health_gates import (
    audit_dgx_bundle,
    evaluate_checkpoint_health,
    parse_live_eval_report_json,
    rank_gram_anchor_candidates,
)
from dinov3.mri.schemas import LiveEvalReport
from scripts import audit_dgx_bundle as audit_cli
from scripts import select_gram_anchor as select_cli


def _make_report(
    *,
    step                 : int                     = 15_000,
    checkpoint_path      : str                     = "/runs/phase1/teacher_step_0015000.pt",
    zero_leakage_pass    : bool                    = True,
    per_seq_rankme       : dict[str, float] | None = None,
    seq_1nn_acc          : float | None            = 0.97,
    seq_linear_acc       : float | None            = 0.98,
    plane_linear_acc     : float | None            = 0.97,
    vendor_linear_acc    : float | None            = 0.80,
    field_linear_acc     : float | None            = 0.82,
    continuity_spearman  : dict[str, float] | None = None,
    cka_clean_vs_corrupt : float | None            = 0.90,
    twin_patch_cosine    : float | None            = 0.86,
    twin_recall_at_1     : float | None            = 0.92,
    synthseg_macro_dice  : float | None            = 0.72,
) -> LiveEvalReport:
    """Create a LiveEvalReport with strong default values for targeted overrides."""
    rankme = (
        {"T1": 560.0, "T2": 530.0, "FLAIR": 510.0, "DWI": 480.0, "ADC": 470.0}
        if per_seq_rankme is None
        else per_seq_rankme
    )
    continuity = (
        {"axial": 0.91, "coronal": 0.88, "sagittal": 0.89} if continuity_spearman is None else continuity_spearman
    )
    return LiveEvalReport(
        step                 = step,
        checkpoint_path      = Path(checkpoint_path),
        zero_leakage_pass    = zero_leakage_pass,
        per_seq_rankme       = rankme,
        seq_1nn_acc          = seq_1nn_acc,
        seq_linear_acc       = seq_linear_acc,
        plane_linear_acc     = plane_linear_acc,
        vendor_linear_acc    = vendor_linear_acc,
        field_linear_acc     = field_linear_acc,
        continuity_spearman  = continuity,
        cka_clean_vs_corrupt = cka_clean_vs_corrupt,
        twin_patch_cosine    = twin_patch_cosine,
        twin_recall_at_1     = twin_recall_at_1,
        synthseg_macro_dice  = synthseg_macro_dice,
        pca_png_path         = None,
        elapsed_seconds      = 12.5,
    )


def _write_report_json(path: Path, report: LiveEvalReport) -> None:
    """Serialize one LiveEvalReport into live_eval_step_*.json format."""
    payload = {
        "step": report.step,
        "checkpoint_path": str(report.checkpoint_path),
        "zero_leakage_pass": report.zero_leakage_pass,
        "per_seq_rankme": dict(report.per_seq_rankme),
        "seq_1nn_acc": report.seq_1nn_acc,
        "seq_linear_acc": report.seq_linear_acc,
        "plane_linear_acc": report.plane_linear_acc,
        "vendor_linear_acc": report.vendor_linear_acc,
        "field_linear_acc": report.field_linear_acc,
        "continuity_spearman": dict(report.continuity_spearman),
        "cka_clean_vs_corrupt": report.cka_clean_vs_corrupt,
        "twin_patch_cosine": report.twin_patch_cosine,
        "twin_recall_at_1": report.twin_recall_at_1,
        "synthseg_macro_dice": report.synthseg_macro_dice,
        "pca_png_path": str(report.pca_png_path) if report.pca_png_path is not None else None,
        "elapsed_seconds": report.elapsed_seconds,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _build_valid_synthetic_bundle(bundle_root: Path) -> None:
    """Create a minimal valid partial DGX bundle for auditor unit tests."""
    shards_dir = bundle_root / "shards"
    shards_dir.mkdir(parents=True)
    (shards_dir / "T1_00000.tar").write_bytes(b"tar")
    (shards_dir / "shard_manifest.json").write_text(json.dumps({"zero_leakage_pass": True}), encoding="utf-8")
    vocab = {key: {"a": 0, "b": 1} for key in (*FINO_ADV_KEYS, *FINO_INFO_KEYS)}
    (shards_dir / "metadata_vocab.json").write_text(json.dumps(vocab), encoding="utf-8")

    vp_dir = bundle_root / "val_pack"
    vp_dir.mkdir(parents=True)
    (vp_dir / VAL_PACK_MANIFEST_FILENAME).write_text(
        json.dumps(
            {
                "schema_version": VAL_PACK_SCHEMA_VERSION,
                "zero_leakage_pass": True,
                "pillars": {
                    VAL_PACK_PILLAR1_5_DIRNAME : VAL_PACK_PILLAR1_5_DIRNAME,
                    VAL_PACK_PILLAR2_DIRNAME   : VAL_PACK_PILLAR2_DIRNAME,
                    VAL_PACK_PILLAR3_DIRNAME   : VAL_PACK_PILLAR3_DIRNAME,
                    VAL_PACK_PILLAR4_DIRNAME   : VAL_PACK_PILLAR4_DIRNAME,
                },
            }
        ),
        encoding="utf-8",
    )
    for pillar in (
        VAL_PACK_PILLAR1_5_DIRNAME,
        VAL_PACK_PILLAR2_DIRNAME,
        VAL_PACK_PILLAR3_DIRNAME,
        VAL_PACK_PILLAR4_DIRNAME,
    ):
        pillar_dir = vp_dir / pillar
        pillar_dir.mkdir()
        (pillar_dir / VAL_PACK_MANIFEST_FILENAME).write_text(json.dumps([{"ok": True}]), encoding="utf-8")


def test_evaluate_checkpoint_health_pass_warn_fail_skip() -> None:
    """Grade strong reports PASS, weak coronal WARN, collapse/drop FAIL, and absent SKIP."""
    strong = _make_report()
    res_ok = evaluate_checkpoint_health(strong, phase="phase1", embed_dim=768)
    assert res_ok.overall_status == "PASS"
    assert "status=PASS" in res_ok.summary_line

    weak_coronal = _make_report(continuity_spearman={"axial": 0.92, "coronal": 0.78, "sagittal": 0.89})
    res_warn     = evaluate_checkpoint_health(weak_coronal, phase="phase1", embed_dim=768)
    assert res_warn.overall_status == "WARN"
    by_name_warn = {rule.name: rule for rule in res_warn.rules}
    assert by_name_warn["continuity_3_axes"].status == "WARN"

    collapsed = _make_report(per_seq_rankme={"T1": 520.0, "ADC": 200.0})
    res_fail  = evaluate_checkpoint_health(collapsed, phase="phase1", embed_dim=768)
    assert res_fail.overall_status == "FAIL"
    by_name_fail = {rule.name: rule for rule in res_fail.rules}
    assert by_name_fail["rankme_min"].status == "FAIL"

    dropped  = _make_report(per_seq_rankme={"T1": 400.0, "ADC": 380.0})
    res_drop = evaluate_checkpoint_health(dropped, phase="phase1", embed_dim=768, prior_report=strong)
    assert res_drop.overall_status == "FAIL"
    by_name_drop = {rule.name: rule for rule in res_drop.rules}
    assert by_name_drop["rankme_collapse_delta"].status == "FAIL"

    sparse = _make_report(
        seq_1nn_acc          = None,
        seq_linear_acc       = None,
        cka_clean_vs_corrupt = None,
        twin_patch_cosine    = None,
        twin_recall_at_1     = None,
    )
    res_skip     = evaluate_checkpoint_health(sparse, phase="phase1", embed_dim=768)
    by_name_skip = {rule.name: rule for rule in res_skip.rules}
    assert by_name_skip["seq_accuracy"].status == "SKIP"
    assert by_name_skip["cka_clean_vs_corrupt"].status == "SKIP"

    mid_rank  = _make_report(per_seq_rankme={"T1": 500.0, "ADC": 300.0})
    res_mid   = evaluate_checkpoint_health(mid_rank, phase="phase1", embed_dim=768)
    rules_mid = {rule.name: rule.status for rule in res_mid.rules}
    assert rules_mid["rankme_min"] == "WARN"

    disjoint_prior = _make_report(per_seq_rankme={"PD": 500.0})
    res_disjoint = evaluate_checkpoint_health(
        _make_report(per_seq_rankme={"T1": 520.0}),
        phase        = "phase1",
        embed_dim    = 768,
        prior_report = disjoint_prior,
    )
    rules_disjoint = {rule.name: rule.status for rule in res_disjoint.rules}
    assert rules_disjoint["rankme_collapse_delta"] == "SKIP"

    res_p3_noref = evaluate_checkpoint_health(strong, phase="phase3", embed_dim=768, reference_ckpt_b_report=None)
    rules_noref  = {rule.name: rule.status for rule in res_p3_noref.rules}
    assert rules_noref["fino_spurious_drop"] == "SKIP"
    assert rules_noref["fino_anatomy_retention"] == "SKIP"
    assert rules_noref["fino_cka_retention"] == "SKIP"


def test_evaluate_checkpoint_health_phase3_fino_rules() -> None:
    """Pass clean FINO debiasing and fail informative drop or anatomy regression."""
    ckpt_b = _make_report(
        step                = 20_000,
        vendor_linear_acc   = 0.85,
        field_linear_acc    = 0.88,
        synthseg_macro_dice = 0.75,
    )
    good_c = _make_report(
        step                 = 20_000,
        seq_linear_acc       = 0.97,
        plane_linear_acc     = 0.96,
        vendor_linear_acc    = 0.62,
        field_linear_acc     = 0.68,
        synthseg_macro_dice  = 0.76,
        cka_clean_vs_corrupt = 0.91,
    )
    res_good = evaluate_checkpoint_health(good_c, phase="phase3", embed_dim=768, reference_ckpt_b_report=ckpt_b)
    assert res_good.overall_status == "PASS"

    bad_c = _make_report(
        step                = 20_000,
        seq_linear_acc      = 0.91,
        plane_linear_acc    = 0.90,
        vendor_linear_acc   = 0.86,
        field_linear_acc    = 0.89,
        synthseg_macro_dice = 0.70,
    )
    res_bad = evaluate_checkpoint_health(bad_c, phase="phase3", embed_dim=768, reference_ckpt_b_report=ckpt_b)
    assert res_bad.overall_status == "FAIL"
    rules = {rule.name: rule.status for rule in res_bad.rules}
    assert rules["fino_informative_retention"] == "FAIL"
    assert rules["fino_spurious_drop"] == "FAIL"
    assert rules["fino_anatomy_retention"] == "FAIL"


def test_parse_report_and_rank_gram_anchor_candidates(tmp_path: Path) -> None:
    """Rank sharpest mid-run dense checkpoint first and place collapsed checkpoints last."""
    run_dir = tmp_path / "phase1"
    run_dir.mkdir()

    mid_sharp = _make_report(
        step                 = 120_000,
        checkpoint_path      = "/runs/phase1/teacher_step_0120000.pt",
        synthseg_macro_dice  = 0.78,
        twin_patch_cosine    = 0.89,
        cka_clean_vs_corrupt = 0.92,
    )
    late_drift = _make_report(
        step                 = 200_000,
        checkpoint_path      = "/runs/phase1/teacher_step_0200000.pt",
        synthseg_macro_dice  = 0.70,
        twin_patch_cosine    = 0.81,
        cka_clean_vs_corrupt = 0.86,
    )
    collapsed = _make_report(
        step                 = 180_000,
        checkpoint_path      = "/runs/phase1/teacher_step_0180000.pt",
        per_seq_rankme       = {"T1": 150.0, "ADC": 120.0},
        synthseg_macro_dice  = 0.99,
        twin_patch_cosine    = 0.99,
        cka_clean_vs_corrupt = 0.99,
    )
    _write_report_json(run_dir / "live_eval_step_0120000.json", mid_sharp)
    _write_report_json(run_dir / "live_eval_step_0180000.json", collapsed)
    _write_report_json(run_dir / "live_eval_step_0200000.json", late_drift)

    parsed = parse_live_eval_report_json(run_dir / "live_eval_step_0120000.json")
    assert parsed.step == 120_000

    ranked = rank_gram_anchor_candidates(run_dir, embed_dim=768)
    assert [cand.step for cand in ranked] == [120_000, 200_000, 180_000]
    assert ranked[0].health_status == "PASS"
    assert ranked[-1].health_status == "FAIL"

    out_json  = tmp_path / "ranked.json"
    exit_code = select_cli.main(["--run-dir", str(run_dir), "--out", str(out_json)])
    assert exit_code == 0
    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert saved["recommended_step"] == 120_000

    bad_json = tmp_path / "bad.json"
    bad_json.write_text('{"step": 1}', encoding="utf-8")
    with pytest.raises(ValueError, match="missing required keys"):
        parse_live_eval_report_json(bad_json)

    nan_json    = tmp_path / "nan.json"
    nan_payload = json.loads((run_dir / "live_eval_step_0120000.json").read_text(encoding="utf-8"))
    nan_payload["cka_clean_vs_corrupt"] = float("nan")
    nan_json.write_text(json.dumps(nan_payload, allow_nan=True), encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite"):
        parse_live_eval_report_json(nan_json)

    extra_json    = tmp_path / "extra.json"
    extra_payload = json.loads((run_dir / "live_eval_step_0120000.json").read_text(encoding="utf-8"))
    extra_payload["unexpected_key"] = 123
    extra_json.write_text(json.dumps(extra_payload), encoding="utf-8")
    with pytest.raises(ValueError, match="unexpected unknown keys"):
        parse_live_eval_report_json(extra_json)


def test_audit_dgx_bundle_pass_and_failure_modes(tmp_path: Path) -> None:
    """Pass a valid synthetic bundle and report failures for every corrupted condition."""
    good_root = tmp_path / "good_bundle"
    _build_valid_synthetic_bundle(good_root)
    ok_report = audit_dgx_bundle(good_root, allow_partial_shards=True)
    assert ok_report.passed is True
    assert ok_report.errors == ()

    out_json = tmp_path / "audit.json"
    assert audit_cli.main(["--bundle", str(good_root), "--allow-partial-shards", "--out", str(out_json)]) == 0
    assert json.loads(out_json.read_text(encoding="utf-8"))["passed"] is True

    # Introduce multiple failures: stray .tar.tmp, <2 vocab classes, leakage=false, missing pillar.
    bad_root = tmp_path / "bad_bundle"
    _build_valid_synthetic_bundle(bad_root)
    (bad_root / "shards" / "T1_00001.tar.tmp").write_bytes(b"tmp")
    (bad_root / "shards" / "metadata_vocab.json").write_text(
        json.dumps({"seq": {"T1": 0}}),
        encoding="utf-8",
    )
    (bad_root / "shards" / "shard_manifest.json").write_text(
        json.dumps({"zero_leakage_pass": False}),
        encoding="utf-8",
    )
    (bad_root / "val_pack" / VAL_PACK_PILLAR4_DIRNAME / VAL_PACK_MANIFEST_FILENAME).unlink()

    bad_report = audit_dgx_bundle(bad_root, allow_partial_shards=True)
    assert bad_report.passed is False
    joined = "\n".join(bad_report.errors)
    assert ".tar.tmp" in joined
    assert "zero_leakage_pass" in joined
    assert "missing required FINO key" in joined or "requires >= 2" in joined
    assert "Missing pillar manifest" in joined
    assert audit_cli.main(["--bundle", str(bad_root), "--allow-partial-shards"]) == 1

    # Invalid vocab duplicate index and missing val_pack pillars mapping must fail loudly.
    idx_root = tmp_path / "bad_idx_bundle"
    _build_valid_synthetic_bundle(idx_root)
    (idx_root / "shards" / "metadata_vocab.json").write_text(
        json.dumps({"seq": {"T1": 0, "T2": 0}}),
        encoding="utf-8",
    )
    (idx_root / "val_pack" / VAL_PACK_MANIFEST_FILENAME).write_text(
        json.dumps({"schema_version": VAL_PACK_SCHEMA_VERSION, "zero_leakage_pass": True}),
        encoding="utf-8",
    )
    idx_report = audit_dgx_bundle(idx_root, allow_partial_shards=True)
    assert idx_report.passed is False
    idx_errors = "\n".join(idx_report.errors)
    assert "Invalid metadata_vocab.json" in idx_errors
    assert "missing required 'pillars'" in idx_errors


@pytest.mark.parametrize("module_name", ("scripts.select_gram_anchor", "scripts.audit_dgx_bundle"))
def test_health_cli_entrypoints_help_without_warning(module_name: str) -> None:
    """Test that new CLI entrypoints exit 0 without RuntimeWarning."""
    result = subprocess.run(
        [sys.executable, "-m", module_name, "--help"],
        capture_output = True,
        text           = True,
        check          = False,
    )
    assert result.returncode == 0
    assert "RuntimeWarning" not in result.stderr
