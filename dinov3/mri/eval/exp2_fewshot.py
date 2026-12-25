"""Implement Experiment 2 patient-disjoint few-shot label-efficiency curves."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Final, Literal

import numpy as np
import torch

from dinov3.mri.eval.constants import (
    DEFAULT_EVAL_DEVICE,
    EVAL_DEFAULT_BATCH_SIZE,
    EVAL_DEFAULT_IMAGE_SIZE,
    EVAL_SEED,
    FEW_SHOT_FRACTIONS,
    UNIT_FRACTION_MAX,
    UNIT_FRACTION_MIN,
)
from dinov3.mri.eval.encoder_api import FrozenMriEncoder
from dinov3.mri.eval.exp1_multitask import (
    evaluate_brain_age_regression,
    evaluate_dense_segmentation,
    evaluate_patient_attention_mil,
    evaluate_slice_linear_probe,
)
from dinov3.mri.eval.schemas import (
    EvalSliceRecord,
    FewShotPoint,
    assert_disjoint_eval_subjects,
)

LabelMode   = Literal["label", "age", "seg"]
FewShotTask = Literal["linear_probe", "brain_age", "attention_mil", "segmentation"]

_MIN_SELECTED_SUBJECTS : Final[int]            = 1
_METRIC_MACRO_F1       : Final[str]            = "macro_f1"
_METRIC_MAE            : Final[str]            = "mae"
_METRIC_MEAN_DICE      : Final[str]            = "mean_dice"
_VALID_LABEL_MODES     : Final[frozenset[str]] = frozenset({"label", "age", "seg"})
_TASK_LABEL_MODES: Final[Mapping[FewShotTask, LabelMode]] = {
    "linear_probe": "label",
    "brain_age": "age",
    "attention_mil": "label",
    "segmentation": "seg",
}


def _validate_fraction(fraction: float) -> None:
    """Refuse a fraction outside (0, 1] or any non-finite value."""
    if not math.isfinite(fraction) or not (UNIT_FRACTION_MIN < fraction <= UNIT_FRACTION_MAX):
        raise ValueError(f"fraction must lie in ({UNIT_FRACTION_MIN}, {UNIT_FRACTION_MAX}], found {fraction}")


def _collect_subject_order(records: Sequence[EvalSliceRecord]) -> list[str]:
    """Return unique subject identifiers in first-appearance order."""
    seen: dict[str, None] = {}
    for record in records:
        if record.subject_id not in seen:
            seen[record.subject_id] = None
    return list(seen.keys())


def _collect_subject_labels(records: Sequence[EvalSliceRecord]) -> dict[str, int]:
    """Map each subject to its single classification label and refuse conflicts."""
    subject_labels: dict[str, int] = {}
    for record in records:
        if record.label is None:
            raise ValueError(f"Record for subject {record.subject_id!r} lacks label")
        if record.subject_id in subject_labels:
            if subject_labels[record.subject_id] != record.label:
                raise ValueError(
                    f"Conflicting labels ({subject_labels[record.subject_id]} vs {record.label}) "
                    f"for subject {record.subject_id!r}"
                )
        else:
            subject_labels[record.subject_id] = record.label
    return subject_labels


def _select_stratified_subjects(
    subjects_by_class : Mapping[int, Sequence[str]],
    target_total      : int,
    rng               : np.random.Generator,
) -> set[str]:
    """Select whole subjects stratified by class with at least one per class when feasible."""
    class_ids = sorted(subjects_by_class.keys())
    shuffled: dict[int, list[str]] = {}
    for cls_id in class_ids:
        members = list(subjects_by_class[cls_id])
        order   = rng.permutation(len(members))
        shuffled[cls_id] = [members[int(idx)] for idx in order.tolist()]

    if target_total < len(class_ids):
        cls_order = rng.permutation(len(class_ids))
        chosen: set[str] = set()
        for pos in cls_order[:target_total].tolist():
            chosen.add(shuffled[class_ids[int(pos)]][0])
        return chosen

    total_available = sum(len(members) for members in shuffled.values())
    allocations: dict[int, int] = {}
    for cls_id in class_ids:
        share = (len(shuffled[cls_id]) * target_total) / float(total_available)
        allocations[cls_id] = min(len(shuffled[cls_id]), max(_MIN_SELECTED_SUBJECTS, round(share)))

    while sum(allocations.values()) < target_total:
        candidates = [cls_id for cls_id in class_ids if allocations[cls_id] < len(shuffled[cls_id])]
        if not candidates:
            break
        best_cls = max(
            candidates,
            key=lambda cid: (len(shuffled[cid]) / float(total_available)) * target_total - allocations[cid],
        )
        allocations[best_cls] += 1

    while sum(allocations.values()) > target_total:
        candidates = [cls_id for cls_id in class_ids if allocations[cls_id] > _MIN_SELECTED_SUBJECTS]
        if not candidates:
            break
        best_cls = max(
            candidates,
            key=lambda cid: allocations[cid] - (len(shuffled[cid]) / float(total_available)) * target_total,
        )
        allocations[best_cls] -= 1

    selected: set[str] = set()
    for cls_id in class_ids:
        selected.update(shuffled[cls_id][: allocations[cls_id]])
    return selected


def sample_patient_stratified_subset(
    records  : Sequence[EvalSliceRecord],
    fraction : float,
    *,
    seed       : int       = EVAL_SEED,
    label_mode : LabelMode = "label",
) -> tuple[EvalSliceRecord, ...]:
    """Subsample complete subjects deterministically without splitting any patient across slices."""
    if not records:
        raise ValueError("records is empty")
    _validate_fraction(fraction)
    if label_mode not in _VALID_LABEL_MODES:
        raise ValueError(f"Unsupported label_mode {label_mode!r}; expected one of {sorted(_VALID_LABEL_MODES)}")

    subjects     = _collect_subject_order(records)
    num_subjects = len(subjects)
    target_total = max(_MIN_SELECTED_SUBJECTS, math.ceil(num_subjects * fraction))
    rng          = np.random.default_rng(seed)

    if label_mode == "label":
        subject_labels = _collect_subject_labels(records)
        if math.isclose(fraction, UNIT_FRACTION_MAX):
            return tuple(records)
        subjects_by_class: dict[int, list[str]] = {}
        for subject_id in subjects:
            cls_id = subject_labels[subject_id]
            if cls_id not in subjects_by_class:
                subjects_by_class[cls_id] = []
            subjects_by_class[cls_id].append(subject_id)
        selected_subjects = _select_stratified_subjects(subjects_by_class, target_total, rng)
    elif label_mode == "age":
        for record in records:
            if record.age_years is None or not math.isfinite(record.age_years):
                raise ValueError(f"Record for subject {record.subject_id!r} lacks finite age_years")
        if math.isclose(fraction, UNIT_FRACTION_MAX):
            return tuple(records)
        order             = rng.permutation(num_subjects)
        selected_subjects = {subjects[int(idx)] for idx in order[:target_total].tolist()}
    else:
        for record in records:
            if record.seg_path is None:
                raise ValueError(f"Record for subject {record.subject_id!r} lacks seg_path")
        if math.isclose(fraction, UNIT_FRACTION_MAX):
            return tuple(records)
        order             = rng.permutation(num_subjects)
        selected_subjects = {subjects[int(idx)] for idx in order[:target_total].tolist()}

    return tuple(record for record in records if record.subject_id in selected_subjects)


def run_few_shot_sweep(
    encoder       : FrozenMriEncoder,
    train_records : Sequence[EvalSliceRecord],
    eval_records  : Sequence[EvalSliceRecord],
    *,
    task        : FewShotTask,
    fractions   : Sequence[float]          = FEW_SHOT_FRACTIONS,
    seeds       : Sequence[int]            = (EVAL_SEED,),
    num_classes : int | None               = None,
    class_names : Mapping[int, str] | None = None,
    target_size : int                      = EVAL_DEFAULT_IMAGE_SIZE,
    batch_size  : int                      = EVAL_DEFAULT_BATCH_SIZE,
    device      : str | torch.device       = DEFAULT_EVAL_DEVICE,
) -> tuple[FewShotPoint, ...]:
    """Run a patient-disjoint few-shot sweep across fractions and random seeds."""
    assert_disjoint_eval_subjects(train_records, eval_records, context="few-shot sweep")
    if not train_records:
        raise ValueError("train_records is empty")
    if not eval_records:
        raise ValueError("eval_records is empty")
    if not fractions:
        raise ValueError("fractions is empty")
    if not seeds:
        raise ValueError("seeds is empty")
    if task not in _TASK_LABEL_MODES:
        raise ValueError(f"Unsupported task {task!r}; expected one of {sorted(_TASK_LABEL_MODES)}")

    label_mode = _TASK_LABEL_MODES[task]
    if task in {"attention_mil", "segmentation"} and num_classes is None:
        raise ValueError(f"task {task!r} requires num_classes")
    if task == "segmentation" and class_names is None:
        raise ValueError("task 'segmentation' requires class_names")

    points: list[FewShotPoint] = []
    for fraction in fractions:
        _validate_fraction(fraction)
        for seed in seeds:
            subset = sample_patient_stratified_subset(
                train_records,
                fraction,
                seed       = seed,
                label_mode = label_mode,
            )
            num_subjects = len({record.subject_id for record in subset})
            num_slices   = len(subset)

            if task == "linear_probe":
                cls_metrics = evaluate_slice_linear_probe(
                    encoder,
                    subset,
                    eval_records,
                    target_size = target_size,
                    batch_size  = batch_size,
                    seed        = seed,
                    device      = device,
                )
                metric_name  = _METRIC_MACRO_F1
                metric_value = cls_metrics.macro_f1
            elif task == "brain_age":
                reg_metrics = evaluate_brain_age_regression(
                    encoder,
                    subset,
                    eval_records,
                    target_size = target_size,
                    batch_size  = batch_size,
                    device      = device,
                )
                metric_name  = _METRIC_MAE
                metric_value = reg_metrics.mae
            elif task == "attention_mil":
                if num_classes is None:
                    raise ValueError("num_classes is required for attention_mil")
                mil_metrics = evaluate_patient_attention_mil(
                    encoder,
                    subset,
                    eval_records,
                    num_classes = num_classes,
                    target_size = target_size,
                    batch_size  = batch_size,
                    seed        = seed,
                    device      = device,
                )
                metric_name  = _METRIC_MACRO_F1
                metric_value = mil_metrics.macro_f1
            else:
                if num_classes is None or class_names is None:
                    raise ValueError("num_classes and class_names are required for segmentation")
                seg_metrics = evaluate_dense_segmentation(
                    encoder,
                    subset,
                    eval_records,
                    num_classes = num_classes,
                    class_names = class_names,
                    target_size = target_size,
                    batch_size  = batch_size,
                    seed        = seed,
                    device      = device,
                )
                metric_name  = _METRIC_MEAN_DICE
                metric_value = seg_metrics.mean_dice

            points.append(
                FewShotPoint(
                    fraction           = fraction,
                    seed               = seed,
                    num_train_subjects = num_subjects,
                    num_train_slices   = num_slices,
                    metric_name        = metric_name,
                    metric_value       = metric_value,
                )
            )
    return tuple(points)
