"""Automated health gates, Gram anchor ranking, and DGX bundle auditing."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Final, Literal, NoReturn

from dinov3.mri.constants import (
    FINO_ADV_KEYS,
    FINO_INFO_KEYS,
    MRI_EMBED_DIM,
    POOL_NAMES,
    POOL_SHARD_COUNTS,
    SHARD_DIVISOR,
    TOTAL_SHARDS,
    VAL_PACK_MANIFEST_FILENAME,
    VAL_PACK_PILLAR1_5_DIRNAME,
    VAL_PACK_PILLAR2_DIRNAME,
    VAL_PACK_PILLAR3_DIRNAME,
    VAL_PACK_PILLAR4_DIRNAME,
    VAL_PACK_SCHEMA_VERSION,
)
from dinov3.mri.schemas import LiveEvalReport
from dinov3.mri.wds_loader import build_metadata_vocab_from_json

HealthStatus = Literal["PASS", "WARN", "FAIL"]
RuleStatus   = Literal["PASS", "WARN", "FAIL", "SKIP"]

# Health-gate thresholds (Source: Doc 03 Section 3 & Doc 06 Pillars 1-5, 2026-12-25)
HEALTH_RANKME_PASS_FRAC       : Final[float] = 450.0 / 768.0
HEALTH_RANKME_FAIL_FRAC       : Final[float] = 250.0 / 768.0
HEALTH_RANKME_MINORITY_RATIO  : Final[float] = 0.80
HEALTH_RANKME_MINORITY_FAIL   : Final[float] = 0.60
HEALTH_RANKME_DROP_WARN_FRAC  : Final[float] = 0.12
HEALTH_RANKME_DROP_FAIL_FRAC  : Final[float] = 0.20
HEALTH_SEQ_ACC_PASS           : Final[float] = 0.95
HEALTH_SEQ_ACC_WARN           : Final[float] = 0.90
HEALTH_PLANE_ACC_PASS         : Final[float] = 0.95
HEALTH_PLANE_ACC_WARN         : Final[float] = 0.93
HEALTH_CONTINUITY_RHO_PASS    : Final[float] = 0.85
HEALTH_CONTINUITY_RHO_WARN    : Final[float] = 0.75
HEALTH_CKA_PASS               : Final[float] = 0.85
HEALTH_CKA_WARN               : Final[float] = 0.70
HEALTH_TWIN_COSINE_PASS       : Final[float] = 0.80
HEALTH_TWIN_COSINE_WARN       : Final[float] = 0.70
HEALTH_TWIN_RECALL_PASS       : Final[float] = 0.85
HEALTH_TWIN_RECALL_WARN       : Final[float] = 0.75
HEALTH_FINO_SPURIOUS_MIN_DROP : Final[float] = 0.05
HEALTH_FINO_DICE_MAX_REGRESS  : Final[float] = 0.015
HEALTH_FINO_CKA_MAX_REGRESS   : Final[float] = 0.02

# Gram anchor composite weights (Source: Doc 03 & Doc 06 dense sharpness priority, 2026-12-25)
ANCHOR_WEIGHT_SYNTHSEG_DICE : Final[float] = 0.45
ANCHOR_WEIGHT_TWIN_COSINE   : Final[float] = 0.30
ANCHOR_WEIGHT_CKA           : Final[float] = 0.15
ANCHOR_WEIGHT_RANKME        : Final[float] = 0.10

# Bundle audit layout constants (Source: magnetic-procesing sharding & val_pack contracts, 2026-12-25)
HEALTH_STATUS_CODES: Final[Mapping[HealthStatus, float]] = MappingProxyType(
    {
        "PASS": 1.0,
        "WARN": 0.5,
        "FAIL": 0.0,
    }
)
_SHARDS_DIRNAME          : Final[str]             = "shards"
_VAL_PACK_DIRNAME        : Final[str]             = "val_pack"
_SHARD_MANIFEST_FILENAME : Final[str]             = "shard_manifest.json"
_METADATA_VOCAB_FILENAME : Final[str]             = "metadata_vocab.json"
_TAR_SUFFIX              : Final[str]             = ".tar"
_TAR_TMP_SUFFIX          : Final[str]             = ".tar.tmp"
_LIVE_EVAL_GLOB          : Final[str]             = "live_eval_step_*.json"
_MIN_VOCAB_CLASSES       : Final[int]             = 2
_REQUIRED_VOCAB_KEYS     : Final[tuple[str, ...]] = (*FINO_ADV_KEYS, *FINO_INFO_KEYS)
_PILLAR_DIRNAMES: Final[tuple[str, ...]] = (
    VAL_PACK_PILLAR1_5_DIRNAME,
    VAL_PACK_PILLAR2_DIRNAME,
    VAL_PACK_PILLAR3_DIRNAME,
    VAL_PACK_PILLAR4_DIRNAME,
)
_REQUIRED_EVAL_JSON_KEYS: Final[frozenset[str]] = frozenset(
    {
        "step",
        "checkpoint_path",
        "zero_leakage_pass",
        "per_seq_rankme",
        "seq_1nn_acc",
        "seq_linear_acc",
        "plane_linear_acc",
        "vendor_linear_acc",
        "field_linear_acc",
        "continuity_spearman",
        "cka_clean_vs_corrupt",
        "twin_patch_cosine",
        "twin_recall_at_1",
        "synthseg_macro_dice",
        "pca_png_path",
        "elapsed_seconds",
    }
)
_PHASE3_NAME   : Final[str]             = "phase3"
_T1_SEQ_KEY    : Final[str]             = "T1"
_CONTINUITY_AX : Final[tuple[str, ...]] = ("axial", "coronal", "sagittal")


@dataclass(frozen=True, slots=True)
class HealthRuleResult:
    """Store one evaluated pillar or safety gate outcome."""

    name      : str
    status    : RuleStatus
    value     : float | None
    threshold : str
    detail    : str

    def __post_init__(self) -> None:
        """Refuse non-finite metric values when present."""
        if self.value is not None and not math.isfinite(self.value):
            raise ValueError(f"HealthRuleResult.{self.name} value is non-finite: {self.value}")


@dataclass(frozen=True, slots=True)
class CheckpointHealthReport:
    """Store overall and per-rule health verdicts for one live evaluation step."""

    step           : int
    phase          : str
    overall_status : HealthStatus
    rules          : tuple[HealthRuleResult, ...]
    summary_line   : str

    def __post_init__(self) -> None:
        """Refuse negative step numbers."""
        if self.step < 0:
            raise ValueError(f"CheckpointHealthReport.step must be >= 0, found {self.step}")


@dataclass(frozen=True, slots=True)
class GramAnchorCandidate:
    """Describe one ranked Phase 1 checkpoint candidate for Phase 2 Gram Anchoring."""

    step                 : int
    report_path          : Path
    checkpoint_path      : str | None
    composite_score      : float
    min_seq_rankme       : float
    synthseg_macro_dice  : float | None
    twin_patch_cosine    : float | None
    cka_clean_vs_corrupt : float | None
    health_status        : HealthStatus

    def __post_init__(self) -> None:
        """Refuse non-finite numeric scores."""
        if not math.isfinite(self.composite_score):
            raise ValueError(f"GramAnchorCandidate.composite_score is non-finite: {self.composite_score}")
        if not math.isfinite(self.min_seq_rankme):
            raise ValueError(f"GramAnchorCandidate.min_seq_rankme is non-finite: {self.min_seq_rankme}")


@dataclass(frozen=True, slots=True)
class BundleAuditReport:
    """Summarize pre-upload readiness status for one DGX transfer bundle directory."""

    bundle_root           : Path
    passed                : bool
    total_shards          : int
    shard_counts_by_pool  : Mapping[str, int]
    vocab_class_counts    : Mapping[str, int]
    zero_leakage_shards   : bool
    zero_leakage_val_pack : bool
    errors                : tuple[str, ...]

    def __post_init__(self) -> None:
        """Freeze mapping fields with MappingProxyType copies."""
        object.__setattr__(self, "shard_counts_by_pool", MappingProxyType(dict(self.shard_counts_by_pool)))
        object.__setattr__(self, "vocab_class_counts", MappingProxyType(dict(self.vocab_class_counts)))


def _reject_json_constant(token: str) -> NoReturn:
    """Refuse non-standard NaN or Infinity tokens inside JSON files."""
    raise ValueError(f"JSON payload contains non-finite token: {token}")


def _require_mapping(raw: object, context: str) -> dict[str, object]:
    """Narrow a parsed JSON value to a string-keyed dictionary."""
    if not isinstance(raw, dict):
        raise TypeError(f"{context}: expected JSON object, found {type(raw).__name__}")
    out: dict[str, object] = {}
    for key, val in raw.items():
        if not isinstance(key, str):
            raise TypeError(f"{context}: expected string key, found {type(key).__name__}")
        out[key] = val
    return out


def _require_optional_finite_float(mapping: Mapping[str, object], key: str, context: str) -> float | None:
    """Read an optional finite float field from a JSON mapping."""
    value = mapping[key]
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{context}.{key}: expected number or null, found {type(value).__name__}")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"{context}.{key}: value is non-finite: {num}")
    return num


def _require_float_mapping(mapping: Mapping[str, object], key: str, context: str) -> dict[str, float]:
    """Read a JSON object mapping string keys to finite floats."""
    nested = _require_mapping(mapping[key], f"{context}.{key}")
    out: dict[str, float] = {}
    for inner_key, inner_val in nested.items():
        if isinstance(inner_val, bool) or not isinstance(inner_val, (int, float)):
            raise TypeError(f"{context}.{key}.{inner_key}: expected number, found {type(inner_val).__name__}")
        num = float(inner_val)
        if not math.isfinite(num):
            raise ValueError(f"{context}.{key}.{inner_key}: value is non-finite: {num}")
        out[inner_key] = num
    return out


def parse_live_eval_report_json(path: Path) -> LiveEvalReport:
    """Parse one live_eval_step_*.json file strictly into a LiveEvalReport.

    Raises:
        FileNotFoundError: The report JSON file does not exist.
        TypeError: Field types do not match the LiveEvalReport contract.
        ValueError: Required keys are missing or numeric values are non-finite.
    """
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Live eval report does not exist: {path}")
    payload = _require_mapping(
        json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant),
        path.name,
    )
    missing = _REQUIRED_EVAL_JSON_KEYS - frozenset(payload.keys())
    if missing:
        raise ValueError(f"{path.name}: missing required keys {sorted(missing)}")
    unknown = frozenset(payload.keys()) - _REQUIRED_EVAL_JSON_KEYS
    if unknown:
        raise ValueError(f"{path.name}: unexpected unknown keys {sorted(unknown)}")

    step_raw = payload["step"]
    if isinstance(step_raw, bool) or not isinstance(step_raw, int):
        raise TypeError(f"{path.name}.step: expected int, found {type(step_raw).__name__}")
    ckpt_raw = payload["checkpoint_path"]
    if not isinstance(ckpt_raw, str):
        raise TypeError(f"{path.name}.checkpoint_path: expected str, found {type(ckpt_raw).__name__}")
    leak_raw = payload["zero_leakage_pass"]
    if not isinstance(leak_raw, bool):
        raise TypeError(f"{path.name}.zero_leakage_pass: expected bool, found {type(leak_raw).__name__}")
    elapsed_raw = payload["elapsed_seconds"]
    if isinstance(elapsed_raw, bool) or not isinstance(elapsed_raw, (int, float)):
        raise TypeError(f"{path.name}.elapsed_seconds: expected number, found {type(elapsed_raw).__name__}")
    elapsed_val = float(elapsed_raw)
    if not math.isfinite(elapsed_val):
        raise ValueError(f"{path.name}.elapsed_seconds: value is non-finite: {elapsed_val}")
    pca_raw = payload["pca_png_path"]
    if pca_raw is not None and not isinstance(pca_raw, str):
        raise TypeError(f"{path.name}.pca_png_path: expected str or null, found {type(pca_raw).__name__}")

    return LiveEvalReport(
        step                 = step_raw,
        checkpoint_path      = Path(ckpt_raw),
        zero_leakage_pass    = leak_raw,
        per_seq_rankme       = _require_float_mapping(payload, "per_seq_rankme", path.name),
        seq_1nn_acc          = _require_optional_finite_float(payload, "seq_1nn_acc", path.name),
        seq_linear_acc       = _require_optional_finite_float(payload, "seq_linear_acc", path.name),
        plane_linear_acc     = _require_optional_finite_float(payload, "plane_linear_acc", path.name),
        vendor_linear_acc    = _require_optional_finite_float(payload, "vendor_linear_acc", path.name),
        field_linear_acc     = _require_optional_finite_float(payload, "field_linear_acc", path.name),
        continuity_spearman  = _require_float_mapping(payload, "continuity_spearman", path.name),
        cka_clean_vs_corrupt = _require_optional_finite_float(payload, "cka_clean_vs_corrupt", path.name),
        twin_patch_cosine    = _require_optional_finite_float(payload, "twin_patch_cosine", path.name),
        twin_recall_at_1     = _require_optional_finite_float(payload, "twin_recall_at_1", path.name),
        synthseg_macro_dice  = _require_optional_finite_float(payload, "synthseg_macro_dice", path.name),
        pca_png_path         = Path(pca_raw) if pca_raw is not None else None,
        elapsed_seconds      = elapsed_val,
    )


def _grade_min_threshold(
    name  : str,
    value : float | None,
    *,
    pass_min  : float,
    warn_min  : float,
    precision : int = 3,
) -> HealthRuleResult:
    """Grade one higher-is-better metric against pass and warn floors."""
    threshold = f"pass>={pass_min:.{precision}f}, warn>={warn_min:.{precision}f}"
    if value is None:
        return HealthRuleResult(name=name, status="SKIP", value=None, threshold=threshold, detail="metric absent")
    if value >= pass_min:
        return HealthRuleResult(name=name, status="PASS", value=value, threshold=threshold, detail="meets target")
    if value >= warn_min:
        return HealthRuleResult(name=name, status="WARN", value=value, threshold=threshold, detail="below pass target")
    return HealthRuleResult(name=name, status="FAIL", value=value, threshold=threshold, detail="below warn floor")


def _evaluate_rankme_rules(
    report       : LiveEvalReport,
    prior_report : LiveEvalReport | None,
    embed_dim    : int,
) -> list[HealthRuleResult]:
    """Evaluate RankMe level, minority-to-T1 ratio, and mid-run collapse drop."""
    results: list[HealthRuleResult] = []
    if not report.per_seq_rankme:
        results.append(
            HealthRuleResult(
                name      = "rankme_min",
                status    = "SKIP",
                value     = None,
                threshold = f"pass>={HEALTH_RANKME_PASS_FRAC * embed_dim:.1f}",
                detail    = "no per-sequence RankMe entries",
            )
        )
        return results

    min_seq, min_val = min(report.per_seq_rankme.items(), key=lambda pair: pair[1])
    pass_floor = HEALTH_RANKME_PASS_FRAC * float(embed_dim)
    fail_floor = HEALTH_RANKME_FAIL_FRAC * float(embed_dim)
    rank_status: RuleStatus
    if min_val >= pass_floor:
        rank_status = "PASS"
    elif min_val >= fail_floor:
        rank_status = "WARN"
    else:
        rank_status = "FAIL"
    results.append(
        HealthRuleResult(
            name      = "rankme_min",
            status    = rank_status,
            value     = min_val,
            threshold = f"pass>={pass_floor:.1f}, warn>={fail_floor:.1f}",
            detail    = f"lowest sequence={min_seq}",
        )
    )

    if _T1_SEQ_KEY in report.per_seq_rankme and report.per_seq_rankme[_T1_SEQ_KEY] > 0.0:
        t1_val = report.per_seq_rankme[_T1_SEQ_KEY]
        ratio  = min_val / t1_val
        results.append(
            _grade_min_threshold(
                "rankme_minority_ratio",
                ratio,
                pass_min = HEALTH_RANKME_MINORITY_RATIO,
                warn_min = HEALTH_RANKME_MINORITY_FAIL,
            )
        )
    else:
        results.append(
            HealthRuleResult(
                name      = "rankme_minority_ratio",
                status    = "SKIP",
                value     = None,
                threshold = f"pass>={HEALTH_RANKME_MINORITY_RATIO:.2f}",
                detail    = "T1 RankMe absent",
            )
        )

    if prior_report is not None and prior_report.per_seq_rankme:
        shared_count = 0
        worst_drop   = 0.0
        worst_seq    = ""
        for seq_name, cur_val in report.per_seq_rankme.items():
            if seq_name in prior_report.per_seq_rankme and prior_report.per_seq_rankme[seq_name] > 0.0:
                shared_count += 1
                prev_val = prior_report.per_seq_rankme[seq_name]
                drop     = (prev_val - cur_val) / prev_val
                if drop > worst_drop:
                    worst_drop = drop
                    worst_seq  = seq_name
        if shared_count == 0:
            results.append(
                HealthRuleResult(
                    name      = "rankme_collapse_delta",
                    status    = "SKIP",
                    value     = None,
                    threshold = f"drop<={HEALTH_RANKME_DROP_FAIL_FRAC:.2f}",
                    detail    = "no shared positive RankMe sequences",
                )
            )
        else:
            drop_status: RuleStatus = "PASS"
            if worst_drop > HEALTH_RANKME_DROP_FAIL_FRAC:
                drop_status = "FAIL"
            elif worst_drop > HEALTH_RANKME_DROP_WARN_FRAC:
                drop_status = "WARN"
            results.append(
                HealthRuleResult(
                    name      = "rankme_collapse_delta",
                    status    = drop_status,
                    value     = worst_drop,
                    threshold = f"drop<={HEALTH_RANKME_DROP_FAIL_FRAC:.2f}",
                    detail    = f"worst={worst_seq}" if worst_seq else "no RankMe drop",
                )
            )
    return results


def _evaluate_continuity_rule(report: LiveEvalReport) -> HealthRuleResult:
    """Evaluate minimum Spearman continuity across axial, coronal, and sagittal planes."""
    if not report.continuity_spearman:
        return HealthRuleResult(
            name      = "continuity_3_axes",
            status    = "SKIP",
            value     = None,
            threshold = f"all_axes>={HEALTH_CONTINUITY_RHO_PASS:.2f}",
            detail    = "continuity metrics absent",
        )
    available = {
        plane: report.continuity_spearman[plane] for plane in _CONTINUITY_AX if plane in report.continuity_spearman
    }
    if not available:
        available = dict(report.continuity_spearman)
    min_plane, min_rho = min(available.items(), key=lambda pair: pair[1])
    base = _grade_min_threshold(
        "continuity_3_axes",
        min_rho,
        pass_min = HEALTH_CONTINUITY_RHO_PASS,
        warn_min = HEALTH_CONTINUITY_RHO_WARN,
    )
    return HealthRuleResult(
        name      = base.name,
        status    = base.status,
        value     = base.value,
        threshold = base.threshold,
        detail    = f"lowest plane={min_plane} ({len(available)} axes)",
    )


def _evaluate_fino_rules(
    report   : LiveEvalReport,
    ref_ckpt : LiveEvalReport | None,
) -> list[HealthRuleResult]:
    """Evaluate Phase 3 FINO informative retention, spurious drop, and dense stability."""
    rules: list[HealthRuleResult] = []
    info_vals = [val for val in (report.seq_linear_acc, report.plane_linear_acc) if val is not None]
    if info_vals:
        rules.append(
            _grade_min_threshold(
                "fino_informative_retention",
                min(info_vals),
                pass_min = HEALTH_PLANE_ACC_PASS,
                warn_min = HEALTH_PLANE_ACC_WARN,
            )
        )
    else:
        rules.append(
            HealthRuleResult(
                name      = "fino_informative_retention",
                status    = "SKIP",
                value     = None,
                threshold = f"seq,plane>={HEALTH_PLANE_ACC_PASS:.2f}",
                detail    = "informative probes absent",
            )
        )

    if ref_ckpt is None:
        rules.append(
            HealthRuleResult(
                name      = "fino_spurious_drop",
                status    = "SKIP",
                value     = None,
                threshold = f"drop>={HEALTH_FINO_SPURIOUS_MIN_DROP:.2f}",
                detail    = "Checkpoint B reference report absent",
            )
        )
        rules.append(
            HealthRuleResult(
                name      = "fino_anatomy_retention",
                status    = "SKIP",
                value     = None,
                threshold = f"dice_regress<={HEALTH_FINO_DICE_MAX_REGRESS:.3f}",
                detail    = "Checkpoint B reference report absent",
            )
        )
        rules.append(
            HealthRuleResult(
                name      = "fino_cka_retention",
                status    = "SKIP",
                value     = None,
                threshold = f"cka_regress<={HEALTH_FINO_CKA_MAX_REGRESS:.3f}",
                detail    = "Checkpoint B reference report absent",
            )
        )
        return rules

    spurious_drops: list[float] = []
    if report.vendor_linear_acc is not None and ref_ckpt.vendor_linear_acc is not None:
        spurious_drops.append(ref_ckpt.vendor_linear_acc - report.vendor_linear_acc)
    if report.field_linear_acc is not None and ref_ckpt.field_linear_acc is not None:
        spurious_drops.append(ref_ckpt.field_linear_acc - report.field_linear_acc)
    if spurious_drops:
        worst_drop = min(spurious_drops)
        drop_status: RuleStatus = (
            "PASS" if worst_drop >= HEALTH_FINO_SPURIOUS_MIN_DROP else ("WARN" if worst_drop > 0.0 else "FAIL")
        )
        rules.append(
            HealthRuleResult(
                name      = "fino_spurious_drop",
                status    = drop_status,
                value     = worst_drop,
                threshold = f"drop>={HEALTH_FINO_SPURIOUS_MIN_DROP:.2f}",
                detail    = f"minimum drop across {len(spurious_drops)} spurious probes",
            )
        )
    else:
        rules.append(
            HealthRuleResult(
                name      = "fino_spurious_drop",
                status    = "SKIP",
                value     = None,
                threshold = f"drop>={HEALTH_FINO_SPURIOUS_MIN_DROP:.2f}",
                detail    = "spurious reference probes absent",
            )
        )

    if report.synthseg_macro_dice is not None and ref_ckpt.synthseg_macro_dice is not None:
        regress = ref_ckpt.synthseg_macro_dice - report.synthseg_macro_dice
        dice_status: RuleStatus = (
            "PASS" if regress <= 0.0 else ("WARN" if regress <= HEALTH_FINO_DICE_MAX_REGRESS else "FAIL")
        )
        rules.append(
            HealthRuleResult(
                name      = "fino_anatomy_retention",
                status    = dice_status,
                value     = regress,
                threshold = f"dice_regress<={HEALTH_FINO_DICE_MAX_REGRESS:.3f}",
                detail    = "SynthSeg macro Dice delta vs Checkpoint B",
            )
        )
    else:
        rules.append(
            HealthRuleResult(
                name      = "fino_anatomy_retention",
                status    = "SKIP",
                value     = None,
                threshold = f"dice_regress<={HEALTH_FINO_DICE_MAX_REGRESS:.3f}",
                detail    = "SynthSeg Dice absent",
            )
        )

    if report.cka_clean_vs_corrupt is not None and ref_ckpt.cka_clean_vs_corrupt is not None:
        cka_regress = ref_ckpt.cka_clean_vs_corrupt - report.cka_clean_vs_corrupt
        cka_status: RuleStatus = (
            "PASS" if cka_regress <= 0.0 else ("WARN" if cka_regress <= HEALTH_FINO_CKA_MAX_REGRESS else "FAIL")
        )
        rules.append(
            HealthRuleResult(
                name      = "fino_cka_retention",
                status    = cka_status,
                value     = cka_regress,
                threshold = f"cka_regress<={HEALTH_FINO_CKA_MAX_REGRESS:.3f}",
                detail    = "CKA delta vs Checkpoint B",
            )
        )
    else:
        rules.append(
            HealthRuleResult(
                name      = "fino_cka_retention",
                status    = "SKIP",
                value     = None,
                threshold = f"cka_regress<={HEALTH_FINO_CKA_MAX_REGRESS:.3f}",
                detail    = "CKA metric absent",
            )
        )
    return rules


def _aggregate_overall_status(rules: tuple[HealthRuleResult, ...]) -> HealthStatus:
    """Reduce per-rule outcomes to one overall PASS, WARN, or FAIL verdict."""
    if any(rule.status == "FAIL" for rule in rules):
        return "FAIL"
    if any(rule.status == "WARN" for rule in rules):
        return "WARN"
    return "PASS"


def evaluate_checkpoint_health(
    report: LiveEvalReport,
    *,
    phase                   : str                   = "phase1",
    embed_dim               : int                   = MRI_EMBED_DIM,
    prior_report            : LiveEvalReport | None = None,
    reference_ckpt_b_report : LiveEvalReport | None = None,
) -> CheckpointHealthReport:
    """Evaluate all Doc 06 live health gates for one validation report.

    Raises:
        ValueError: embed_dim is not positive.
    """
    if embed_dim < 1:
        raise ValueError(f"embed_dim must be >= 1, found {embed_dim}")

    rules: list[HealthRuleResult] = [
        HealthRuleResult(
            name      = "zero_leakage",
            status    = "PASS" if report.zero_leakage_pass else "FAIL",
            value     = 1.0 if report.zero_leakage_pass else 0.0,
            threshold = "must equal true",
            detail    = "val_pack zero-leakage flag",
        )
    ]
    rules.extend(_evaluate_rankme_rules(report, prior_report, embed_dim))

    seq_values = [val for val in (report.seq_1nn_acc, report.seq_linear_acc) if val is not None]
    seq_min    = min(seq_values) if seq_values else None
    rules.append(
        _grade_min_threshold("seq_accuracy", seq_min, pass_min=HEALTH_SEQ_ACC_PASS, warn_min=HEALTH_SEQ_ACC_WARN)
    )
    rules.append(_evaluate_continuity_rule(report))
    rules.append(
        _grade_min_threshold(
            "cka_clean_vs_corrupt",
            report.cka_clean_vs_corrupt,
            pass_min = HEALTH_CKA_PASS,
            warn_min = HEALTH_CKA_WARN,
        )
    )
    rules.append(
        _grade_min_threshold(
            "twin_patch_cosine",
            report.twin_patch_cosine,
            pass_min = HEALTH_TWIN_COSINE_PASS,
            warn_min = HEALTH_TWIN_COSINE_WARN,
        )
    )
    rules.append(
        _grade_min_threshold(
            "twin_recall_at_1",
            report.twin_recall_at_1,
            pass_min = HEALTH_TWIN_RECALL_PASS,
            warn_min = HEALTH_TWIN_RECALL_WARN,
        )
    )

    if phase == _PHASE3_NAME:
        rules.extend(_evaluate_fino_rules(report, reference_ckpt_b_report))

    rule_tuple = tuple(rules)
    overall    = _aggregate_overall_status(rule_tuple)
    n_pass     = sum(1 for r in rule_tuple if r.status == "PASS")
    n_warn     = sum(1 for r in rule_tuple if r.status == "WARN")
    n_fail     = sum(1 for r in rule_tuple if r.status == "FAIL")
    n_skip     = sum(1 for r in rule_tuple if r.status == "SKIP")
    summary = (
        f"[health] step={report.step} phase={phase} status={overall} "
        f"pass={n_pass} warn={n_warn} fail={n_fail} skip={n_skip}"
    )
    return CheckpointHealthReport(
        step           = report.step,
        phase          = phase,
        overall_status = overall,
        rules          = rule_tuple,
        summary_line   = summary,
    )


def _compute_anchor_composite(report: LiveEvalReport, embed_dim: int) -> tuple[float, float]:
    """Compute a normalized weighted dense-sharpness score and minimum sequence RankMe."""
    min_rankme = min(report.per_seq_rankme.values()) if report.per_seq_rankme else 0.0
    rank_norm  = min(1.0, max(0.0, min_rankme / float(embed_dim)))

    weighted_terms: list[tuple[float, float]] = [(ANCHOR_WEIGHT_RANKME, rank_norm)]
    if report.synthseg_macro_dice is not None:
        weighted_terms.append((ANCHOR_WEIGHT_SYNTHSEG_DICE, report.synthseg_macro_dice))
    if report.twin_patch_cosine is not None:
        weighted_terms.append((ANCHOR_WEIGHT_TWIN_COSINE, report.twin_patch_cosine))
    if report.cka_clean_vs_corrupt is not None:
        weighted_terms.append((ANCHOR_WEIGHT_CKA, report.cka_clean_vs_corrupt))

    total_weight = sum(weight for weight, _score in weighted_terms)
    composite    = sum(weight * score for weight, score in weighted_terms) / total_weight
    return float(composite), float(min_rankme)


def rank_gram_anchor_candidates(
    run_dir: Path,
    *,
    phase                   : str         = "phase1",
    embed_dim               : int         = MRI_EMBED_DIM,
    reference_ckpt_b_report : Path | None = None,
) -> tuple[GramAnchorCandidate, ...]:
    """Scan live_eval_step_*.json reports in run_dir and rank Gram Anchor candidates.

    Places PASS and WARN candidates ahead of FAIL candidates, ordered by descending
    composite score over SynthSeg Dice, twin patch cosine, CKA, and min RankMe.

    Raises:
        FileNotFoundError: run_dir does not exist or contains no live eval reports.
    """
    if not run_dir.exists() or not run_dir.is_dir():
        raise FileNotFoundError(f"Run directory does not exist: {run_dir}")
    report_paths = sorted(run_dir.glob(_LIVE_EVAL_GLOB))
    if not report_paths:
        raise FileNotFoundError(f"No {_LIVE_EVAL_GLOB} files found in {run_dir}")

    ref_report = parse_live_eval_report_json(reference_ckpt_b_report) if reference_ckpt_b_report is not None else None
    parsed     = [(path, parse_live_eval_report_json(path)) for path in report_paths]
    parsed.sort(key=lambda item: item[1].step)

    candidates  : list[GramAnchorCandidate] = []
    prev_report : LiveEvalReport | None     = None
    for path, report in parsed:
        health = evaluate_checkpoint_health(
            report,
            phase                   = phase,
            embed_dim               = embed_dim,
            prior_report            = prev_report,
            reference_ckpt_b_report = ref_report,
        )
        composite, min_rankme = _compute_anchor_composite(report, embed_dim)
        ckpt_str = str(report.checkpoint_path) if report.checkpoint_path.name != "uncheckpointed" else None
        candidates.append(
            GramAnchorCandidate(
                step                 = report.step,
                report_path          = path,
                checkpoint_path      = ckpt_str,
                composite_score      = composite,
                min_seq_rankme       = min_rankme,
                synthseg_macro_dice  = report.synthseg_macro_dice,
                twin_patch_cosine    = report.twin_patch_cosine,
                cka_clean_vs_corrupt = report.cka_clean_vs_corrupt,
                health_status        = health.overall_status,
            )
        )
        prev_report = report

    candidates.sort(key=lambda cand: (cand.health_status == "FAIL", -cand.composite_score, -cand.step))
    return tuple(candidates)


def audit_dgx_bundle(
    bundle_root: Path,
    *,
    allow_partial_shards: bool = False,
) -> BundleAuditReport:
    """Inspect a prepared workstation DGX bundle directory without modifying files."""
    errors: list[str] = []
    shards_dir   = bundle_root / _SHARDS_DIRNAME
    val_pack_dir = bundle_root / _VAL_PACK_DIRNAME

    shard_counts : dict[str, int] = {pool: 0 for pool in POOL_NAMES}
    vocab_counts : dict[str, int] = {}
    zero_leakage_shards   = False
    zero_leakage_val_pack = False
    total_shards          = 0

    if not shards_dir.exists() or not shards_dir.is_dir():
        errors.append(f"Missing shards directory: {shards_dir}")
    else:
        stray_tmps = sorted(path.name for path in shards_dir.glob(f"*{_TAR_TMP_SUFFIX}") if path.is_file())
        if stray_tmps:
            errors.append(f"Found {len(stray_tmps)} incomplete .tar.tmp files (first: {stray_tmps[0]})")

        for pool in POOL_NAMES:
            matches = [path for path in shards_dir.glob(f"{pool}_*{_TAR_SUFFIX}") if path.is_file()]
            shard_counts[pool] = len(matches)
            total_shards += len(matches)
            if not allow_partial_shards:
                expected = POOL_SHARD_COUNTS[pool]
                if len(matches) != expected:
                    errors.append(f"Pool {pool} has {len(matches)} shards, expected {expected}")
                if len(matches) % SHARD_DIVISOR != 0:
                    errors.append(f"Pool {pool} shard count {len(matches)} is not divisible by {SHARD_DIVISOR}")

        if not allow_partial_shards and total_shards != TOTAL_SHARDS:
            errors.append(f"Total shard count {total_shards} differs from expected {TOTAL_SHARDS}")
        elif allow_partial_shards and total_shards == 0:
            errors.append(f"Zero shard .tar files found in {shards_dir}")

        shard_manifest_path = shards_dir / _SHARD_MANIFEST_FILENAME
        if not shard_manifest_path.is_file():
            errors.append(f"Missing shard manifest: {shard_manifest_path}")
        else:
            try:
                shard_manifest = _require_mapping(
                    json.loads(shard_manifest_path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant),
                    _SHARD_MANIFEST_FILENAME,
                )
                zero_leakage_shards = shard_manifest["zero_leakage_pass"] is True
                if not zero_leakage_shards:
                    errors.append("shard_manifest.json reports zero_leakage_pass != true")
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                errors.append(f"Invalid shard_manifest.json: {exc}")

        vocab_path = shards_dir / _METADATA_VOCAB_FILENAME
        if not vocab_path.is_file():
            errors.append(f"Missing metadata vocabulary: {vocab_path}")
        else:
            try:
                parsed_vocab = build_metadata_vocab_from_json(vocab_path)
                for key in _REQUIRED_VOCAB_KEYS:
                    if key not in parsed_vocab.key_to_label_index:
                        errors.append(f"metadata_vocab.json missing required FINO key: {key}")
                        continue
                    class_count = parsed_vocab.count_classes(key)
                    vocab_counts[key] = class_count
                    if class_count < _MIN_VOCAB_CLASSES:
                        errors.append(
                            f"metadata_vocab.json key {key} has {class_count} classes, requires >= {_MIN_VOCAB_CLASSES}"
                        )
            except (TypeError, ValueError, json.JSONDecodeError) as exc:
                errors.append(f"Invalid metadata_vocab.json: {exc}")

    if not val_pack_dir.exists() or not val_pack_dir.is_dir():
        errors.append(f"Missing val_pack directory: {val_pack_dir}")
    else:
        vp_manifest_path = val_pack_dir / VAL_PACK_MANIFEST_FILENAME
        if not vp_manifest_path.is_file():
            errors.append(f"Missing val_pack manifest: {vp_manifest_path}")
        else:
            try:
                vp_manifest = _require_mapping(
                    json.loads(vp_manifest_path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant),
                    f"val_pack/{VAL_PACK_MANIFEST_FILENAME}",
                )
                if vp_manifest["schema_version"] != VAL_PACK_SCHEMA_VERSION:
                    errors.append(
                        f"val_pack schema_version={vp_manifest['schema_version']!r}, expected {VAL_PACK_SCHEMA_VERSION!r}"
                    )
                zero_leakage_val_pack = vp_manifest["zero_leakage_pass"] is True
                if not zero_leakage_val_pack:
                    errors.append("val_pack/manifest.json reports zero_leakage_pass != true")
                if "pillars" not in vp_manifest:
                    errors.append("val_pack/manifest.json missing required 'pillars' mapping")
                else:
                    pillars_map = _require_mapping(vp_manifest["pillars"], "val_pack/manifest.json.pillars")
                    for pillar_name in _PILLAR_DIRNAMES:
                        if pillar_name not in pillars_map:
                            errors.append(f"val_pack/manifest.json.pillars missing entry: {pillar_name}")
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                errors.append(f"Invalid val_pack/manifest.json: {exc}")

        for pillar_name in _PILLAR_DIRNAMES:
            pillar_manifest = val_pack_dir / pillar_name / VAL_PACK_MANIFEST_FILENAME
            if not pillar_manifest.is_file():
                errors.append(f"Missing pillar manifest: {pillar_manifest}")
                continue
            try:
                entries = json.loads(pillar_manifest.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
                if not isinstance(entries, list) or not entries:
                    errors.append(f"Pillar manifest {pillar_name}/{VAL_PACK_MANIFEST_FILENAME} is empty or not a list")
            except (ValueError, json.JSONDecodeError) as exc:
                errors.append(f"Invalid pillar manifest {pillar_name}/{VAL_PACK_MANIFEST_FILENAME}: {exc}")

    return BundleAuditReport(
        bundle_root           = bundle_root,
        passed                = len(errors) == 0,
        total_shards          = total_shards,
        shard_counts_by_pool  = shard_counts,
        vocab_class_counts    = vocab_counts,
        zero_leakage_shards   = zero_leakage_shards,
        zero_leakage_val_pack = zero_leakage_val_pack,
        errors                = tuple(errors),
    )
