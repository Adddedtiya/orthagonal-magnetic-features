"""Unified CLI runner for Paper 1 frozen MRI evaluation experiments."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Final, cast

from dinov3.mri.eval.constants import (
    BACKGROUND_LABEL_ID,
    DEFAULT_ENCODER_ID,
    DEFAULT_EVAL_DEVICE,
    DEFAULT_TRIAGE_TOP_K,
    EVAL_DEFAULT_BATCH_SIZE,
    EVAL_DEFAULT_IMAGE_SIZE,
    EVAL_SCHEMA_VERSION,
    EVAL_SEED,
    JSON_INDENT,
    MIN_CLASS_COUNT,
    ROBUSTNESS_RESOLUTIONS,
)
from dinov3.mri.eval.encoder_api import FrozenMriEncoder
from dinov3.mri.eval.exp1_multitask import (
    AnomalyMethod,
    evaluate_brain_age_regression,
    evaluate_dense_segmentation,
    evaluate_patient_attention_mil,
    evaluate_slice_linear_probe,
    evaluate_unsupervised_anomaly,
)
from dinov3.mri.eval.exp2_fewshot import FewShotTask, run_few_shot_sweep
from dinov3.mri.eval.exp3_robustness import (
    evaluate_any_axis_consistency,
    evaluate_corruption_degradation_curves,
    evaluate_esoteric_contrast_breakdown,
    evaluate_resolution_degradation_curve,
    evaluate_skull_strip_transfer,
)
from dinov3.mri.eval.exp4_baselines import build_baseline_encoder, list_baseline_specs
from dinov3.mri.eval.exp5_ablations import (
    run_adc_physics_ablation,
    run_checkpoint_progression_ablation,
)
from dinov3.mri.eval.exp7_hospital_pacs import run_hospital_pacs_suite
from dinov3.mri.eval.schemas import (
    EvalSliceRecord,
    parse_eval_manifest_json,
    write_eval_json_atomic,
)

_EXPERIMENT_CHOICES: Final[tuple[str, ...]] = (
    "exp1",
    "exp2",
    "exp3",
    "exp4_list",
    "exp5",
    "exp7",
)
_TASK_CHOICES: Final[tuple[str, ...]] = (
    "linear_probe",
    "brain_age",
    "attention_mil",
    "segmentation",
    "anomaly",
)
_FEW_SHOT_TASKS: Final[frozenset[str]] = frozenset(
    {
        "linear_probe",
        "brain_age",
        "attention_mil",
        "segmentation",
    }
)
_ANOMALY_METHODS: Final[tuple[str, ...]] = ("patchcore", "mahalanobis")

_EXP2_REPORT_NAME : Final[str] = "exp2_fewshot_report.json"
_EXP3_REPORT_NAME : Final[str] = "exp3_robustness_report.json"
_EXP4_REPORT_NAME : Final[str] = "exp4_baselines.json"
_EXP5_REPORT_NAME : Final[str] = "exp5_ablations_report.json"
_EXP7_REPORT_NAME : Final[str] = "hospital_pacs_report.json"


def _build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for Paper 1 evaluation runs."""
    parser = argparse.ArgumentParser(
        prog        = "dinov3.mri.eval.run_paper1_eval",
        description = "Run Paper 1 frozen MRI evaluation benchmarks and write JSON reports.",
    )
    parser.add_argument(
        "--experiment",
        required = True,
        choices  = _EXPERIMENT_CHOICES,
        help     = "Evaluation experiment identifier.",
    )
    parser.add_argument(
        "--out-dir",
        type    = Path,
        default = None,
        help    = "Output directory for JSON, CSV, and PNG reports.",
    )
    parser.add_argument(
        "--baseline",
        type    = str,
        default = DEFAULT_ENCODER_ID,
        help    = "Registered baseline encoder identifier.",
    )
    parser.add_argument(
        "--weights",
        type    = Path,
        default = None,
        help    = "Local checkpoint path for the primary encoder.",
    )
    parser.add_argument(
        "--allow-uninitialized",
        action = "store_true",
        help   = "Allow random initialization for offline smoke runs.",
    )
    parser.add_argument(
        "--train-manifest",
        type    = Path,
        default = None,
        help    = "JSON manifest path for fitting slices.",
    )
    parser.add_argument(
        "--eval-manifest",
        type    = Path,
        default = None,
        help    = "JSON manifest path for held-out evaluation slices.",
    )
    parser.add_argument(
        "--healthy-manifest",
        type    = Path,
        default = None,
        help    = "JSON manifest path for healthy-only reference slices.",
    )
    parser.add_argument(
        "--task",
        choices = _TASK_CHOICES,
        default = None,
        help    = "Benchmark task name for exp1 or exp2.",
    )
    parser.add_argument(
        "--num-classes",
        type    = int,
        default = None,
        help    = "Class count for attention_mil or segmentation tasks.",
    )
    parser.add_argument(
        "--image-size",
        type    = int,
        default = EVAL_DEFAULT_IMAGE_SIZE,
        help    = "Square evaluation resolution in pixels.",
    )
    parser.add_argument(
        "--batch-size",
        type    = int,
        default = EVAL_DEFAULT_BATCH_SIZE,
        help    = "Batch size for frozen feature extraction.",
    )
    parser.add_argument(
        "--device",
        type    = str,
        default = DEFAULT_EVAL_DEVICE,
        help    = "PyTorch execution device string.",
    )
    parser.add_argument(
        "--seed",
        type    = int,
        default = EVAL_SEED,
        help    = "Deterministic random seed.",
    )
    parser.add_argument(
        "--top-k",
        type    = int,
        default = DEFAULT_TRIAGE_TOP_K,
        help    = "Top-K and Bottom-K study count for exp7 triage.",
    )
    parser.add_argument(
        "--secondary-weights",
        type    = Path,
        default = None,
        help    = "Local checkpoint path for the secondary encoder in exp5.",
    )
    parser.add_argument(
        "--anomaly-method",
        choices = _ANOMALY_METHODS,
        default = "patchcore",
        help    = "Anomaly detector method for exp1 anomaly evaluation.",
    )
    return parser


def _require_path(value: Path | None, flag_name: str, experiment: str) -> Path:
    """Refuse a missing required Path argument for an experiment."""
    if value is None:
        raise ValueError(f"{experiment} requires {flag_name}")
    return value


def _require_optional_path(value: object) -> Path | None:
    """Narrow an optional argparse attribute to Path or None."""
    if value is None:
        return None
    if not isinstance(value, Path):
        raise TypeError(f"Expected Path or None, found {type(value).__name__}")
    return value


def _require_optional_int(value: object) -> int | None:
    """Narrow an optional argparse attribute to a non-boolean int or None."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"Expected int or None, found {type(value).__name__}")
    return value


def _require_optional_str(value: object) -> str | None:
    """Narrow an optional argparse attribute to str or None."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"Expected str or None, found {type(value).__name__}")
    return value


def _require_positive_int(value: int, flag_name: str) -> int:
    """Refuse a non-positive integer CLI argument."""
    if isinstance(value, bool) or value < 1:
        raise ValueError(f"{flag_name} must be a positive integer, found {value}")
    return value


def _build_default_class_names(num_classes: int) -> dict[int, str]:
    """Build deterministic class names starting from background index 0."""
    if num_classes < MIN_CLASS_COUNT:
        raise ValueError(f"--num-classes must be >= {MIN_CLASS_COUNT}, found {num_classes}")
    names: dict[int, str] = {BACKGROUND_LABEL_ID: "background"}
    for class_id in range(1, num_classes):
        names[class_id] = f"class_{class_id}"
    return names


def _build_encoder_from_args(args: argparse.Namespace) -> FrozenMriEncoder:
    """Build the primary frozen encoder from parsed CLI arguments."""
    baseline            = str(args.baseline)
    weights_path        = _require_optional_path(args.weights)
    device              = str(args.device)
    allow_uninitialized = bool(args.allow_uninitialized)
    return build_baseline_encoder(
        baseline,
        weights_path        = weights_path,
        device              = device,
        allow_uninitialized = allow_uninitialized,
    )


def _build_secondary_encoder_from_args(args: argparse.Namespace) -> FrozenMriEncoder:
    """Build the secondary frozen encoder for exp5 comparison runs."""
    baseline            = str(args.baseline)
    secondary_weights   = _require_optional_path(args.secondary_weights)
    device              = str(args.device)
    allow_uninitialized = bool(args.allow_uninitialized)
    return build_baseline_encoder(
        baseline,
        weights_path        = secondary_weights,
        device              = device,
        allow_uninitialized = allow_uninitialized,
    )


def _load_manifest(path: Path | None, flag_name: str, experiment: str) -> tuple[EvalSliceRecord, ...]:
    """Load and parse a required evaluation JSON manifest."""
    resolved = _require_path(path, flag_name, experiment)
    return parse_eval_manifest_json(resolved)


def _has_paired_skull_transfer_inputs(
    train_records : Sequence[EvalSliceRecord],
    eval_records  : Sequence[EvalSliceRecord],
) -> bool:
    """Report whether all records include paired skull-stripped slices and eval masks."""
    train_ready = all(record.strip_image_path is not None for record in train_records)
    eval_ready  = all(record.strip_image_path is not None and record.mask_path is not None for record in eval_records)
    return bool(train_records) and bool(eval_records) and train_ready and eval_ready


def _run_exp1(args: argparse.Namespace) -> Path:
    """Execute Experiment 1 multi-task evaluation and save the JSON report."""
    out_dir    = _require_path(_require_optional_path(args.out_dir), "--out-dir", "exp1")
    task       = _require_optional_str(args.task)
    image_size = _require_positive_int(int(args.image_size), "--image-size")
    batch_size = _require_positive_int(int(args.batch_size), "--batch-size")
    seed       = int(args.seed)
    device     = str(args.device)
    if task is None:
        raise ValueError("exp1 requires --task")

    train_path   = _require_optional_path(args.train_manifest)
    eval_path    = _require_optional_path(args.eval_manifest)
    healthy_path = _require_optional_path(args.healthy_manifest)
    num_classes  = _require_optional_int(args.num_classes)
    eval_records = _load_manifest(eval_path, "--eval-manifest", "exp1")

    encoder = _build_encoder_from_args(args)
    metrics: object
    if task == "linear_probe":
        train_records = _load_manifest(train_path, "--train-manifest", "exp1")
        metrics = evaluate_slice_linear_probe(
            encoder,
            train_records,
            eval_records,
            target_size = image_size,
            batch_size  = batch_size,
            seed        = seed,
            device      = device,
        )
    elif task == "brain_age":
        train_records = _load_manifest(train_path, "--train-manifest", "exp1")
        metrics = evaluate_brain_age_regression(
            encoder,
            train_records,
            eval_records,
            target_size = image_size,
            batch_size  = batch_size,
            device      = device,
        )
    elif task == "attention_mil":
        if num_classes is None:
            raise ValueError("exp1 --task attention_mil requires --num-classes")
        train_records = _load_manifest(train_path, "--train-manifest", "exp1")
        metrics = evaluate_patient_attention_mil(
            encoder,
            train_records,
            eval_records,
            num_classes = num_classes,
            target_size = image_size,
            batch_size  = batch_size,
            seed        = seed,
            device      = device,
        )
    elif task == "segmentation":
        if num_classes is None:
            raise ValueError("exp1 --task segmentation requires --num-classes")
        class_names   = _build_default_class_names(num_classes)
        train_records = _load_manifest(train_path, "--train-manifest", "exp1")
        metrics = evaluate_dense_segmentation(
            encoder,
            train_records,
            eval_records,
            num_classes = num_classes,
            class_names = class_names,
            target_size = image_size,
            batch_size  = batch_size,
            seed        = seed,
            device      = device,
        )
    elif task == "anomaly":
        healthy_records = _load_manifest(healthy_path, "--healthy-manifest", "exp1")
        anomaly_method  = cast(AnomalyMethod, str(args.anomaly_method))
        metrics = evaluate_unsupervised_anomaly(
            encoder,
            healthy_records,
            eval_records,
            method      = anomaly_method,
            target_size = image_size,
            batch_size  = batch_size,
            seed        = seed,
            device      = device,
        )
    else:
        raise ValueError(f"Unsupported exp1 task: {task!r}")

    payload: dict[str, object] = {
        "schema_version": EVAL_SCHEMA_VERSION,
        "experiment": "exp1",
        "task": task,
        "encoder_id": encoder.encoder_id,
        "image_size": image_size,
        "seed": seed,
        "metrics": metrics,
    }
    return write_eval_json_atomic(payload, out_dir / f"exp1_{task}_report.json")


def _run_exp2(args: argparse.Namespace) -> Path:
    """Execute Experiment 2 few-shot label-efficiency sweep and save the JSON report."""
    out_dir       = _require_path(_require_optional_path(args.out_dir), "--out-dir", "exp2")
    task          = _require_optional_str(args.task)
    image_size    = _require_positive_int(int(args.image_size), "--image-size")
    batch_size    = _require_positive_int(int(args.batch_size), "--batch-size")
    seed          = int(args.seed)
    device        = str(args.device)
    num_classes   = _require_optional_int(args.num_classes)
    train_records = _load_manifest(_require_optional_path(args.train_manifest), "--train-manifest", "exp2")
    eval_records  = _load_manifest(_require_optional_path(args.eval_manifest), "--eval-manifest", "exp2")

    if task is None or task not in _FEW_SHOT_TASKS:
        raise ValueError(f"exp2 requires --task in {sorted(_FEW_SHOT_TASKS)}")
    class_names: dict[int, str] | None = None
    if task == "segmentation":
        if num_classes is None:
            raise ValueError("exp2 --task segmentation requires --num-classes")
        class_names = _build_default_class_names(num_classes)

    encoder = _build_encoder_from_args(args)
    points = run_few_shot_sweep(
        encoder,
        train_records,
        eval_records,
        task        = cast(FewShotTask, task),
        seeds       = (seed,),
        num_classes = num_classes,
        class_names = class_names,
        target_size = image_size,
        batch_size  = batch_size,
        device      = device,
    )
    payload: dict[str, object] = {
        "schema_version": EVAL_SCHEMA_VERSION,
        "experiment": "exp2",
        "task": task,
        "encoder_id": encoder.encoder_id,
        "image_size": image_size,
        "seed": seed,
        "points": points,
    }
    return write_eval_json_atomic(payload, out_dir / _EXP2_REPORT_NAME)


def _run_exp3(args: argparse.Namespace) -> Path:
    """Execute Experiment 3 robustness stress tests and save the JSON report."""
    out_dir       = _require_path(_require_optional_path(args.out_dir), "--out-dir", "exp3")
    image_size    = _require_positive_int(int(args.image_size), "--image-size")
    batch_size    = _require_positive_int(int(args.batch_size), "--batch-size")
    seed          = int(args.seed)
    device        = str(args.device)
    train_records = _load_manifest(_require_optional_path(args.train_manifest), "--train-manifest", "exp3")
    eval_records  = _load_manifest(_require_optional_path(args.eval_manifest), "--eval-manifest", "exp3")

    encoder = _build_encoder_from_args(args)
    corruption_points = evaluate_corruption_degradation_curves(
        encoder,
        train_records,
        eval_records,
        target_size = image_size,
        batch_size  = batch_size,
        seed        = seed,
        device      = device,
    )
    valid_resolutions = tuple(res for res in ROBUSTNESS_RESOLUTIONS if res <= image_size)
    if not valid_resolutions:
        valid_resolutions = (image_size,)
    resolution_points = evaluate_resolution_degradation_curve(
        encoder,
        train_records,
        eval_records,
        resolutions = valid_resolutions,
        eval_size   = image_size,
        batch_size  = batch_size,
        seed        = seed,
        device      = device,
    )
    axis_metrics = evaluate_any_axis_consistency(
        encoder,
        train_records,
        eval_records,
        target_size = image_size,
        batch_size  = batch_size,
        seed        = seed,
        device      = device,
    )
    contrast_metrics = evaluate_esoteric_contrast_breakdown(
        encoder,
        train_records,
        eval_records,
        target_size = image_size,
        batch_size  = batch_size,
        seed        = seed,
        device      = device,
    )

    skull_transfer: object = None
    if _has_paired_skull_transfer_inputs(train_records, eval_records):
        skull_transfer = evaluate_skull_strip_transfer(
            encoder,
            train_records,
            eval_records,
            target_size = image_size,
            batch_size  = batch_size,
            seed        = seed,
            device      = device,
        )

    payload: dict[str, object] = {
        "schema_version": EVAL_SCHEMA_VERSION,
        "experiment": "exp3",
        "encoder_id": encoder.encoder_id,
        "image_size": image_size,
        "seed": seed,
        "corruption_curves": corruption_points,
        "resolution_curve": resolution_points,
        "axis_consistency": axis_metrics,
        "esoteric_contrast_transfer": contrast_metrics,
        "skull_strip_transfer": skull_transfer,
    }
    return write_eval_json_atomic(payload, out_dir / _EXP3_REPORT_NAME)


def _run_exp4_list(args: argparse.Namespace) -> Path | None:
    """Print registered baseline specifications as JSON and optionally save a file."""
    specs = list_baseline_specs()
    serialized = [
        {
            "baseline_id": spec.baseline_id,
            "display_name": spec.display_name,
            "family": spec.family,
            "input_channels": spec.input_channels,
            "is_3d": spec.is_3d,
            "requires_external_weights": spec.requires_external_weights,
            "potential_pretrain_overlap_note": spec.potential_pretrain_overlap_note,
        }
        for spec in specs
    ]
    print(json.dumps(serialized, indent=JSON_INDENT, allow_nan=False), flush=True)

    out_dir = _require_optional_path(args.out_dir)
    if out_dir is None:
        return None
    return write_eval_json_atomic(serialized, out_dir / _EXP4_REPORT_NAME)


def _run_exp5(args: argparse.Namespace) -> Path:
    """Execute Experiment 5 ablations and save the JSON report."""
    out_dir           = _require_path(_require_optional_path(args.out_dir), "--out-dir", "exp5")
    image_size        = _require_positive_int(int(args.image_size), "--image-size")
    batch_size        = _require_positive_int(int(args.batch_size), "--batch-size")
    seed              = int(args.seed)
    device            = str(args.device)
    healthy_path      = _require_optional_path(args.healthy_manifest)
    train_path        = _require_optional_path(args.train_manifest)
    eval_path         = _require_optional_path(args.eval_manifest)
    secondary_weights = _require_optional_path(args.secondary_weights)

    eval_records = _load_manifest(eval_path, "--eval-manifest", "exp5")
    if secondary_weights is None:
        raise ValueError("exp5 requires --secondary-weights")

    primary_encoder   = _build_encoder_from_args(args)
    secondary_encoder = _build_secondary_encoder_from_args(args)

    if healthy_path is not None:
        healthy_records = parse_eval_manifest_json(healthy_path)
        ablation_mode   = "adc_physics"
        rows = run_adc_physics_ablation(
            primary_encoder,
            secondary_encoder,
            healthy_records,
            eval_records,
            target_size = image_size,
            batch_size  = batch_size,
            seed        = seed,
            device      = device,
        )
    else:
        train_records = _load_manifest(train_path, "--train-manifest", "exp5")
        ablation_mode = "checkpoint_progression"

        def _score_probe(encoder: FrozenMriEncoder) -> dict[str, float]:
            probe_metrics = evaluate_slice_linear_probe(
                encoder,
                train_records,
                eval_records,
                target_size = image_size,
                batch_size  = batch_size,
                seed        = seed,
                device      = device,
            )
            return {
                "accuracy": probe_metrics.accuracy,
                "macro_f1": probe_metrics.macro_f1,
            }

        rows = run_checkpoint_progression_ablation(
            named_encoders=(
                ("secondary_reference", secondary_encoder),
                ("primary", primary_encoder),
            ),
            eval_fn        = _score_probe,
            reference_name = "secondary_reference",
        )

    payload: dict[str, object] = {
        "schema_version": EVAL_SCHEMA_VERSION,
        "experiment": "exp5",
        "mode": ablation_mode,
        "encoder_id": primary_encoder.encoder_id,
        "image_size": image_size,
        "seed": seed,
        "rows": rows,
    }
    return write_eval_json_atomic(payload, out_dir / _EXP5_REPORT_NAME)


def _run_exp7(args: argparse.Namespace) -> Path:
    """Execute Experiment 7 unlabeled hospital PACS validation suite."""
    out_dir         = _require_path(_require_optional_path(args.out_dir), "--out-dir", "exp7")
    image_size      = _require_positive_int(int(args.image_size), "--image-size")
    batch_size      = _require_positive_int(int(args.batch_size), "--batch-size")
    top_k           = _require_positive_int(int(args.top_k), "--top-k")
    seed            = int(args.seed)
    device          = str(args.device)
    healthy_records = _load_manifest(_require_optional_path(args.healthy_manifest), "--healthy-manifest", "exp7")
    train_records   = _load_manifest(_require_optional_path(args.train_manifest), "--train-manifest", "exp7")
    eval_records    = _load_manifest(_require_optional_path(args.eval_manifest), "--eval-manifest", "exp7")

    encoder = _build_encoder_from_args(args)
    run_hospital_pacs_suite(
        encoder,
        healthy_records,
        train_records,
        eval_records,
        out_dir     = out_dir,
        top_k       = top_k,
        target_size = image_size,
        batch_size  = batch_size,
        seed        = seed,
        device      = device,
    )
    return out_dir / _EXP7_REPORT_NAME


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch Paper 1 evaluation CLI arguments and return process exit code."""
    parser     = _build_parser()
    args       = parser.parse_args(argv)
    experiment = str(args.experiment)

    print(f"[run_paper1_eval] start experiment={experiment}", flush=True)
    try:
        out_path: Path | None
        if experiment == "exp1":
            out_path = _run_exp1(args)
        elif experiment == "exp2":
            out_path = _run_exp2(args)
        elif experiment == "exp3":
            out_path = _run_exp3(args)
        elif experiment == "exp4_list":
            out_path = _run_exp4_list(args)
        elif experiment == "exp5":
            out_path = _run_exp5(args)
        elif experiment == "exp7":
            out_path = _run_exp7(args)
        else:
            raise ValueError(f"Unsupported experiment: {experiment!r}")
    except (ValueError, TypeError, KeyError, FileNotFoundError, RuntimeError, NotImplementedError) as exc:
        print(f"[run_paper1_eval] error: {exc}", file=sys.stderr, flush=True)
        return 1

    out_label = out_path.as_posix() if out_path is not None else "stdout"
    print(f"[run_paper1_eval] done out={out_label}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
