"""Unit tests for Experiment 1 multi-task benchmarks and Experiment 2 few-shot sweeps."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
from numpy.typing import NDArray
from PIL import Image

from dinov3.models.vision_transformer import DinoVisionTransformer
from dinov3.mri.constants import NORM_MODE_ZSCORE
from dinov3.mri.eval.encoder_api import Dinov3MriFrozenEncoder
from dinov3.mri.eval.exp1_multitask import (
    AttentionMilHead,
    LightweightFpnDecoder,
    MahalanobisAnomalyDetector,
    PatchCoreAnomalyDetector,
    evaluate_brain_age_regression,
    evaluate_dense_segmentation,
    evaluate_patient_attention_mil,
    evaluate_slice_linear_probe,
    evaluate_unsupervised_anomaly,
)
from dinov3.mri.eval.exp2_fewshot import (
    run_few_shot_sweep,
    sample_patient_stratified_subset,
)
from dinov3.mri.eval.schemas import EvalSliceRecord

_IMG_SIZE   = 128
_PATCH_SIZE = 16
_EMBED_DIM  = 64


def _build_tiny_encoder() -> Dinov3MriFrozenEncoder:
    """Build a deterministic frozen single-channel tiny ViT encoder on CPU."""
    torch.manual_seed(0)
    vit = DinoVisionTransformer(
        img_size            = _IMG_SIZE,
        patch_size          = _PATCH_SIZE,
        in_chans            = 1,
        embed_dim           = _EMBED_DIM,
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
        encoder_id    = "tiny_eval_vit",
        device        = "cpu",
    )


def _write_uint16_png(path: Path, array_u16: NDArray[np.uint16]) -> Path:
    """Save a 2D uint16 grayscale PNG image."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(array_u16, dtype=np.uint16)).save(path, format="PNG")
    return path


def _write_uint8_png(path: Path, array_u8: NDArray[np.uint8]) -> Path:
    """Save a 2D uint8 grayscale PNG mask."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(array_u8, dtype=np.uint8)).save(path, format="PNG")
    return path


def _make_record(
    image_path : Path,
    subject_id : str,
    *,
    is_pathology : bool         = False,
    label        : int | None   = None,
    age_years    : float | None = None,
    seg_path     : Path | None  = None,
    mask_path    : Path | None  = None,
) -> EvalSliceRecord:
    """Construct a synthetic z-score EvalSliceRecord."""
    return EvalSliceRecord(
        image_path   = image_path,
        subject_id   = subject_id,
        seq          = "T1",
        plane        = "axial",
        cohort       = "SYNTH",
        is_adc       = False,
        norm_mode    = NORM_MODE_ZSCORE,
        is_pathology = is_pathology,
        label        = label,
        age_years    = age_years,
        seg_path     = seg_path,
        mask_path    = mask_path,
    )


def _make_class_slice(base_level: int, rng: np.random.Generator) -> NDArray[np.uint16]:
    """Generate a synthetic slice with distinct base intensity and light noise."""
    noise = rng.integers(-600, 601, size=(_IMG_SIZE, _IMG_SIZE), dtype=np.int32)
    arr   = np.clip(base_level + noise, 0, 65535)
    return np.asarray(arr, dtype=np.uint16)


def _build_classification_cohort(tmp_path: Path) -> tuple[list[EvalSliceRecord], list[EvalSliceRecord]]:
    """Build patient-disjoint binary train and eval cohorts with two slices per subject."""
    rng = np.random.default_rng(11)
    train_records : list[EvalSliceRecord] = []
    eval_records  : list[EvalSliceRecord] = []
    for subj_idx in range(8):
        label      = subj_idx % 2
        base_level = 16000 if label == 0 else 49000
        subj_id    = f"train_{subj_idx:02d}"
        for slice_idx in range(2):
            img = _write_uint16_png(
                tmp_path / f"{subj_id}_s{slice_idx}.png",
                _make_class_slice(base_level, rng),
            )
            train_records.append(_make_record(img, subj_id, label=label, age_years=25.0 + 8.0 * subj_idx))

    for subj_idx in range(4):
        label      = subj_idx % 2
        base_level = 16000 if label == 0 else 49000
        subj_id    = f"eval_{subj_idx:02d}"
        for slice_idx in range(2):
            img = _write_uint16_png(
                tmp_path / f"{subj_id}_s{slice_idx}.png",
                _make_class_slice(base_level, rng),
            )
            eval_records.append(_make_record(img, subj_id, label=label, age_years=28.0 + 14.0 * subj_idx))
    return train_records, eval_records


def test_regime_a_linear_probe_age_and_attention_mil(tmp_path: Path) -> None:
    """Validate Regime A linear probe, brain age regression, and patient attention MIL."""
    encoder = _build_tiny_encoder()
    train_records, eval_records = _build_classification_cohort(tmp_path)

    probe_metrics = evaluate_slice_linear_probe(
        encoder, train_records, eval_records, target_size=_IMG_SIZE, batch_size=4
    )
    assert probe_metrics.num_samples == len(eval_records)
    assert probe_metrics.num_classes == 2
    assert 0.0 <= probe_metrics.macro_f1 <= 1.0
    assert probe_metrics.auroc is not None
    assert 0.0 <= probe_metrics.auroc <= 1.0

    age_metrics = evaluate_brain_age_regression(
        encoder, train_records, eval_records, target_size=_IMG_SIZE, batch_size=4
    )
    assert age_metrics.num_samples == len(eval_records)
    assert math.isfinite(age_metrics.mae) and age_metrics.mae >= 0.0
    assert math.isfinite(age_metrics.r2)

    head   = AttentionMilHead(in_dim=_EMBED_DIM * 2, num_classes=2)
    logits = head(torch.randn(3, _EMBED_DIM * 2))
    assert logits.shape == (2,)

    mil_metrics = evaluate_patient_attention_mil(
        encoder,
        train_records,
        eval_records,
        num_classes = 2,
        target_size = _IMG_SIZE,
        batch_size  = 4,
        epochs      = 5,
    )
    assert mil_metrics.num_samples == 4
    assert 0.0 <= mil_metrics.macro_f1 <= 1.0

    # Refuse conflicting slice labels inside one patient bag.
    first = train_records[0]
    assert first.label is not None
    conflicted = _make_record(first.image_path, first.subject_id, label=1 - first.label)
    bad_train  = [conflicted, *train_records[1:]]
    with pytest.raises(ValueError, match="conflicting labels"):
        evaluate_patient_attention_mil(
            encoder,
            bad_train,
            eval_records,
            num_classes = 2,
            target_size = _IMG_SIZE,
            epochs      = 1,
        )

    # Refuse subject overlap across fit and eval cohorts.
    with pytest.raises(ValueError, match="leakage"):
        evaluate_slice_linear_probe(encoder, train_records, train_records[:2], target_size=_IMG_SIZE)


def test_regime_b_fpn_decoder_and_frozen_dense_segmentation(tmp_path: Path) -> None:
    """Validate FPN forward shapes, finite Dice/HD95 metrics, and frozen encoder weights."""
    encoder = _build_tiny_encoder()
    before  = {name: param.detach().clone() for name, param in encoder.backbone.named_parameters()}

    decoder = LightweightFpnDecoder(in_channels=(_EMBED_DIM, _EMBED_DIM, _EMBED_DIM, _EMBED_DIM), num_classes=2)
    maps    = [torch.randn(2, _EMBED_DIM, 8, 8) for _ in range(4)]
    logits  = decoder(maps, (_IMG_SIZE, _IMG_SIZE))
    assert logits.shape == (2, 2, _IMG_SIZE, _IMG_SIZE)

    rng = np.random.default_rng(23)
    train_records : list[EvalSliceRecord] = []
    eval_records  : list[EvalSliceRecord] = []
    for split, prefix, count in (("train", "seg_tr", 4), ("eval", "seg_ev", 2)):
        target_list = train_records if split == "train" else eval_records
        for idx in range(count):
            img_arr = np.clip(20000 + rng.integers(-400, 401, size=(_IMG_SIZE, _IMG_SIZE)), 0, 65535).astype(np.uint16)
            seg_arr = np.zeros((_IMG_SIZE, _IMG_SIZE), dtype=np.uint8)
            img_arr[32:80, 32:80] = 60000
            seg_arr[32:80, 32:80] = 1
            img_path = _write_uint16_png(tmp_path / f"{prefix}_{idx}.png", img_arr)
            seg_path = _write_uint8_png(tmp_path / f"{prefix}_{idx}_seg.png", seg_arr)
            target_list.append(_make_record(img_path, f"{prefix}_{idx}", is_pathology=True, seg_path=seg_path))

    metrics = evaluate_dense_segmentation(
        encoder,
        train_records,
        eval_records,
        num_classes = 2,
        class_names = {0: "bg", 1: "lesion"},
        target_size = _IMG_SIZE,
        batch_size  = 2,
        epochs      = 4,
    )
    assert metrics.num_samples == 2
    assert 0.0 <= metrics.mean_dice <= 1.0
    assert "lesion" in metrics.per_class_dice
    assert metrics.mean_hd95 is None or metrics.mean_hd95 >= 0.0

    for name, param in encoder.backbone.named_parameters():
        assert torch.equal(before[name], param)


def test_regime_c_patchcore_and_mahalanobis_lesion_localization(tmp_path: Path) -> None:
    """Validate synthetic lesion localization and healthy-only / leakage refusals."""
    encoder = _build_tiny_encoder()
    rng     = np.random.default_rng(31)

    healthy_fit: list[EvalSliceRecord] = []
    for idx in range(4):
        arr  = np.clip(32768 + rng.integers(-150, 151, size=(_IMG_SIZE, _IMG_SIZE)), 0, 65535).astype(np.uint16)
        mask = np.ones((_IMG_SIZE, _IMG_SIZE), dtype=np.uint8)
        img  = _write_uint16_png(tmp_path / f"healthy_{idx}.png", arr)
        msk  = _write_uint8_png(tmp_path / f"healthy_{idx}_fg.png", mask)
        healthy_fit.append(_make_record(img, f"h_{idx}", is_pathology=False, mask_path=msk))

    lesion_eval: list[EvalSliceRecord] = []
    for idx in range(2):
        arr  = np.clip(32768 + rng.integers(-150, 151, size=(_IMG_SIZE, _IMG_SIZE)), 0, 65535).astype(np.uint16)
        mask = np.zeros((_IMG_SIZE, _IMG_SIZE), dtype=np.uint8)
        arr[32:64, 32:64] = 65535
        mask[32:64, 32:64] = 1
        img = _write_uint16_png(tmp_path / f"lesion_{idx}.png", arr)
        seg = _write_uint8_png(tmp_path / f"lesion_{idx}_seg.png", mask)
        lesion_eval.append(_make_record(img, f"p_{idx}", is_pathology=True, seg_path=seg))

    pc_metrics = evaluate_unsupervised_anomaly(
        encoder,
        healthy_fit,
        lesion_eval,
        method      = "patchcore",
        target_size = _IMG_SIZE,
        batch_size  = 2,
        coreset_max = 128,
        k_neighbors = 5,
    )
    assert pc_metrics.pixel_auroc > 0.85
    assert pc_metrics.num_pixels == 2 * _IMG_SIZE * _IMG_SIZE

    mh_metrics = evaluate_unsupervised_anomaly(
        encoder,
        healthy_fit,
        lesion_eval,
        method      = "mahalanobis",
        target_size = _IMG_SIZE,
        batch_size  = 2,
    )
    assert mh_metrics.pixel_auroc > 0.85
    assert mh_metrics.num_pixels == 2 * _IMG_SIZE * _IMG_SIZE

    # Direct unit test for detector coreset capping and score map shapes.
    synth_bank = rng.normal(size=(40, 16)).astype(np.float32)
    synth_map  = rng.normal(size=(16, 4, 4)).astype(np.float32)
    pc_det     = PatchCoreAnomalyDetector(k_neighbors=3)
    pc_det.fit(synth_bank, coreset_max=10, seed=7)
    assert pc_det.score_map(synth_map, out_hw=(32, 32)).shape == (32, 32)
    mh_det = MahalanobisAnomalyDetector()
    mh_det.fit(synth_bank)
    assert mh_det.score_map(synth_map, out_hw=(32, 32)).shape == (32, 32)

    # Refuse pathology slice inside healthy_fit_records.
    with pytest.raises(ValueError, match="pathology"):
        evaluate_unsupervised_anomaly(encoder, [lesion_eval[0], *healthy_fit], lesion_eval[1:], target_size=_IMG_SIZE)

    # Refuse overlapping subjects between fit and eval.
    with pytest.raises(ValueError, match="leakage"):
        evaluate_unsupervised_anomaly(encoder, healthy_fit, healthy_fit[:1], target_size=_IMG_SIZE)


def test_exp2_whole_patient_subset_and_few_shot_sweep(tmp_path: Path) -> None:
    """Validate whole-patient integrity, class coverage, and few-shot sweep outputs."""
    encoder = _build_tiny_encoder()
    train_records, eval_records = _build_classification_cohort(tmp_path)

    full_counts: dict[str, int] = {}
    for record in train_records:
        if record.subject_id in full_counts:
            full_counts[record.subject_id] += 1
        else:
            full_counts[record.subject_id] = 1

    subset = sample_patient_stratified_subset(train_records, 0.25, seed=42, label_mode="label")
    sub_counts : dict[str, int] = {}
    sub_labels : set[int]       = set()
    for record in subset:
        if record.subject_id in sub_counts:
            sub_counts[record.subject_id] += 1
        else:
            sub_counts[record.subject_id] = 1
        assert record.label is not None
        sub_labels.add(record.label)

    # Every selected patient keeps all of its slices with zero partial patients.
    for subj_id, count in sub_counts.items():
        assert count == full_counts[subj_id]
    assert sub_labels == {0, 1}
    assert len(sub_counts) == 2

    with pytest.raises(ValueError, match="fraction"):
        sample_patient_stratified_subset(train_records, 0.0)

    points = run_few_shot_sweep(
        encoder,
        train_records,
        eval_records,
        task        = "linear_probe",
        fractions   = (0.25, 0.50, 1.00),
        seeds       = (7,),
        target_size = _IMG_SIZE,
        batch_size  = 4,
    )
    assert len(points) == 3
    assert [pt.num_train_subjects for pt in points] == [2, 4, 8]
    assert [pt.num_train_slices for pt in points] == [4, 8, 16]
    assert all(pt.metric_name == "macro_f1" and math.isfinite(pt.metric_value) for pt in points)
