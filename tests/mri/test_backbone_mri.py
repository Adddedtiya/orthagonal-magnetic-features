"""Unit tests for in_chans=1 model wiring, MRI schemas, and ViT-Base/16 backbone utilities."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from dinov3.models import build_model
from dinov3.models.vision_transformer import DinoVisionTransformer
from dinov3.mri.backbone_utils import (
    build_mri_vit_backbone,
    extract_multilayer_features,
    set_patch_embed_trainable,
)
from dinov3.mri.constants import (
    ABSENT_LABEL_SENTINEL,
    MRI_EMBED_DIM,
    MRI_IN_CHANS,
    MRI_MULTILAYER_INDICES,
    MRI_PATCH_SIZE,
    NORM_MODE_ZSCORE,
    POOL_MIX_WEIGHTS,
    POOL_SHARD_COUNTS,
    SHARD_DIVISOR,
    TOTAL_SHARDS,
)
from dinov3.mri.schemas import (
    DecodedMriSample,
    FinoGuideSpec,
    LiveEvalReport,
    MetadataVocab,
    MriTrainConfig,
    SliceMetadata,
)


def _make_build_args(arch: str, in_chans: int) -> SimpleNamespace:
    """Build minimal args namespace for dinov3.models.build_model."""
    return SimpleNamespace(
        arch                            = arch,
        patch_size                      = 16,
        in_chans                        = in_chans,
        pos_embed_rope_base             = 100.0,
        pos_embed_rope_min_period       = None,
        pos_embed_rope_max_period       = None,
        pos_embed_rope_normalize_coords = "separate",
        pos_embed_rope_shift_coords     = None,
        pos_embed_rope_jitter_coords    = None,
        pos_embed_rope_rescale_coords   = None,
        qkv_bias                        = True,
        layerscale                      = 1e-5,
        norm_layer                      = "layernorm",
        ffn_layer                       = "swiglu",
        ffn_bias                        = True,
        proj_bias                       = True,
        n_storage_tokens                = 4,
        mask_k_bias                     = False,
        untie_cls_and_patch_norms       = False,
        untie_global_and_local_cls_norm = False,
        drop_path_rate                  = 0.0,
        fp8_enabled                     = False,
        fp8_filter                      = "blocks",
    )


def _make_sample_metadata(
    *,
    plane            : str   = "axial",
    norm_mode        : str   = NORM_MODE_ZSCORE,
    anisotropy_ratio : float = 1.0,
) -> SliceMetadata:
    """Create valid SliceMetadata for schema tests."""
    return SliceMetadata(
        seq                   = "T1",
        plane                 = plane,
        cohort                = "OpenMind",
        sub_cohort            = "OpenMind_ds000001",
        subject_id            = "sub-001",
        is_adc                = False,
        is_pathology          = False,
        anisotropy_ratio      = anisotropy_ratio,
        norm_mode             = norm_mode,
        manufacturer_clean    = "Siemens",
        field_strength_bucket = "3T",
        age_bucket            = "20_40",
        sex_clean             = "F",
        has_mask              = True,
    )


def _make_train_config(
    *,
    in_chans : int   = 1,
    ibot_min : float = 0.15,
    ibot_max : float = 0.40,
    lr       : float = 1.5e-3,
) -> MriTrainConfig:
    """Create a valid Phase 1 MriTrainConfig instance for tests."""
    return MriTrainConfig(
        run_name                  = "test_run",
        phase                     = "phase1",
        shard_root                = Path("shards"),
        val_pack_dir              = Path("val_pack"),
        output_dir                = Path("outputs"),
        arch                      = "vit_base",
        in_chans                  = in_chans,
        patch_size                = 16,
        n_storage_tokens          = 4,
        ffn_layer                 = "swiglu",
        layerscale_init           = 1e-5,
        drop_path_rate            = 0.1,
        pos_embed_rope_base       = 100.0,
        pos_embed_rope_dtype      = "fp32",
        global_crops_size         = 256,
        local_crops_size          = 96,
        global_crops_number       = 2,
        local_crops_number        = 8,
        physics_aug_enabled       = True,
        batch_size_per_gpu        = 64,
        grad_accum_steps          = 1,
        max_steps                 = 100,
        warmup_steps              = 10,
        lr                        = lr,
        min_lr                    = 1e-6,
        wd_start                  = 0.04,
        wd_end                    = 0.40,
        ema_start                 = 0.994,
        ema_end                   = 1.0,
        patch_embed_freeze_steps  = 10,
        dino_loss_weight          = 1.0,
        ibot_loss_weight          = 1.0,
        koleo_loss_weight         = 0.1,
        ibot_mask_ratio_min       = ibot_min,
        ibot_mask_ratio_max       = ibot_max,
        ibot_mask_prob            = 0.5,
        grad_clip_norm            = 3.0,
        gram_enabled              = False,
        gram_teacher_ckpt         = None,
        gram_loss_weight          = 1.5,
        gram_start_step           = 0,
        gram_update_freq          = 1000,
        fino_enabled              = False,
        fino_lambda_max           = 0.1,
        fino_info_weight          = 0.2,
        fino_adv_guides           = (),
        fino_info_guides          = (),
        eval_period_steps         = 50,
        checkpoint_period_steps   = 50,
        log_period_steps          = 10,
        num_workers               = 0,
        seed                      = 42,
        resume_from               = None,
        init_student_from_teacher = False,
        precision_mode            = "bf16",
        use_cpu_override          = True,
    )


def test_shard_and_pool_constants_match_contract() -> None:
    """Test shard totals, divisor alignment, and mix weight normalization."""
    assert sum(POOL_SHARD_COUNTS.values()) == TOTAL_SHARDS
    assert all(count % SHARD_DIVISOR == 0 for count in POOL_SHARD_COUNTS.values())
    assert set(POOL_MIX_WEIGHTS.keys()) == set(POOL_SHARD_COUNTS.keys())
    assert sum(POOL_MIX_WEIGHTS.values()) == pytest.approx(1.0)


def test_build_model_passes_in_chans_for_vit_and_convnext() -> None:
    """Test that dinov3.models.build_model forwards in_chans=1 to ViT and ConvNeXt."""
    vit_args = _make_build_args("vit_base", in_chans=1)
    student, teacher, embed_dim = build_model(vit_args, only_teacher=False, img_size=256, device="cpu")  # type: ignore[no-untyped-call]  # upstream build_model lacks annotations
    assert embed_dim == MRI_EMBED_DIM
    assert student.patch_embed.proj.in_channels == MRI_IN_CHANS
    assert teacher.patch_embed.proj.in_channels == MRI_IN_CHANS

    convnext_args = _make_build_args("convnext_tiny", in_chans=1)
    cnx_teacher, _ = build_model(convnext_args, only_teacher=True, img_size=256, device="cpu")  # type: ignore[no-untyped-call]  # upstream build_model lacks annotations
    stem_conv = cnx_teacher.downsample_layers[0][0]
    assert isinstance(stem_conv, nn.Conv2d)
    assert stem_conv.in_channels == MRI_IN_CHANS


@pytest.fixture(scope="module")
def vit_base_backbone() -> DinoVisionTransformer:
    """Create one shared CPU ViT-Base/16 MRI backbone for read-only inference tests."""
    backbone = build_mri_vit_backbone(img_size=256, pos_embed_rope_dtype="fp32")
    backbone.eval()
    return backbone


@pytest.mark.parametrize("size", [128, 256, 512, 768, 896])
def test_vit_base_multilayer_features_across_resolutions(vit_base_backbone: DinoVisionTransformer, size: int) -> None:
    """Test ViT-Base/16 single-channel multilayer extraction from 128px through 896px."""
    images = torch.zeros((1, MRI_IN_CHANS, size, size), dtype=torch.float32)

    with torch.inference_mode():
        outputs = extract_multilayer_features(vit_base_backbone, images, layer_indices=MRI_MULTILAYER_INDICES)

    grid = size // MRI_PATCH_SIZE
    assert len(outputs) == len(MRI_MULTILAYER_INDICES)
    for patch_map, cls_token in outputs:
        assert patch_map.shape == (1, MRI_EMBED_DIM, grid, grid)
        assert cls_token.shape == (1, MRI_EMBED_DIM)
        assert bool(torch.all(torch.isfinite(patch_map)))
        assert bool(torch.all(torch.isfinite(cls_token)))


def test_vit_base_rectangular_input_and_patch_embed_toggle(vit_base_backbone: DinoVisionTransformer) -> None:
    """Test rectangular patch extraction and patch_embed trainability toggling."""
    images = torch.zeros((1, MRI_IN_CHANS, 256, 384), dtype=torch.float32)

    with torch.inference_mode():
        outputs = extract_multilayer_features(vit_base_backbone, images)
    assert outputs[0][0].shape == (1, MRI_EMBED_DIM, 16, 24)
    assert outputs[0][1].shape == (1, MRI_EMBED_DIM)

    frozen_count = set_patch_embed_trainable(vit_base_backbone, False)
    assert frozen_count == 2
    assert all(not param.requires_grad for param in vit_base_backbone.patch_embed.parameters())

    thawed_count = set_patch_embed_trainable(vit_base_backbone, True)
    assert thawed_count == 2
    assert all(param.requires_grad for param in vit_base_backbone.patch_embed.parameters())


def test_backbone_refuses_invalid_inputs(vit_base_backbone: DinoVisionTransformer) -> None:
    """Test refusal rules for channels, resolution bounds, alignment, and layer indices."""
    with pytest.raises(ValueError, match="in_chans"):
        build_mri_vit_backbone(in_chans=3)
    with pytest.raises(ValueError, match="divisible"):
        build_mri_vit_backbone(img_size=250)
    with pytest.raises(ValueError, match="outside"):
        build_mri_vit_backbone(img_size=64)
    with pytest.raises(ValueError, match="outside"):
        build_mri_vit_backbone(img_size=1040)
    with pytest.raises(ValueError, match="Unsupported MRI ViT"):
        build_mri_vit_backbone(arch="vit_unknown")

    with pytest.raises(ValueError, match="4D"):
        extract_multilayer_features(vit_base_backbone, torch.zeros((1, 256, 256)))
    with pytest.raises(ValueError, match="1 channel"):
        extract_multilayer_features(vit_base_backbone, torch.zeros((1, 3, 256, 256)))
    with pytest.raises(ValueError, match="outside"):
        extract_multilayer_features(vit_base_backbone, torch.zeros((1, 1, 64, 64)))
    with pytest.raises(ValueError, match="outside"):
        extract_multilayer_features(vit_base_backbone, torch.zeros((1, 1, 1040, 1040)))
    with pytest.raises(ValueError, match="divisible"):
        extract_multilayer_features(vit_base_backbone, torch.zeros((1, 1, 250, 256)))
    with pytest.raises(ValueError, match="empty"):
        extract_multilayer_features(vit_base_backbone, torch.zeros((1, 1, 256, 256)), layer_indices=())
    with pytest.raises(ValueError, match="outside"):
        extract_multilayer_features(vit_base_backbone, torch.zeros((1, 1, 256, 256)), layer_indices=(12,))
    with pytest.raises(ValueError, match="strictly ascending"):
        extract_multilayer_features(vit_base_backbone, torch.zeros((1, 1, 256, 256)), layer_indices=(5, 2))
    with pytest.raises(ValueError, match="return_class_token"):
        extract_multilayer_features(vit_base_backbone, torch.zeros((1, 1, 256, 256)), return_class_token=False)


def test_schemas_enforce_immutability_finiteness_and_fino_guardrails() -> None:
    """Test schema validation, read-only NumPy buffers, and FINO healthy-only enforcement."""
    with pytest.raises(ValueError, match="healthy_only=True"):
        FinoGuideSpec(
            key          = "manufacturer_clean",
            num_classes  = 3,
            mode         = "adversarial",
            loss_weight  = 0.1,
            healthy_only = False,
            head_type    = "classifier",
        )
    with pytest.raises(ValueError, match="non-finite"):
        FinoGuideSpec(
            key          = "seq",
            num_classes  = 5,
            mode         = "informative",
            loss_weight  = math.nan,
            healthy_only = False,
            head_type    = "prototypical",
        )
    with pytest.raises(ValueError, match=">= 2"):
        FinoGuideSpec(
            key          = "seq",
            num_classes  = 1,
            mode         = "informative",
            loss_weight  = 0.2,
            healthy_only = False,
            head_type    = "classifier",
        )

    with pytest.raises(ValueError, match="non-finite"):
        _make_sample_metadata(anisotropy_ratio=math.inf)
    with pytest.raises(ValueError, match="plane"):
        _make_sample_metadata(plane="oblique")

    vocab = MetadataVocab({"manufacturer_clean": {"Siemens": 0, "GE": 1}})
    assert vocab.encode("manufacturer_clean", None) == ABSENT_LABEL_SENTINEL
    assert vocab.encode("manufacturer_clean", "GE") == 1
    assert vocab.encode("manufacturer_clean", "Philips", allow_unknown=True) == ABSENT_LABEL_SENTINEL
    assert vocab.count_classes("manufacturer_clean") == 2
    with pytest.raises(ValueError, match="does not contain label"):
        vocab.encode("manufacturer_clean", "Philips")
    with pytest.raises(TypeError):
        vocab.key_to_label_index["manufacturer_clean"]["Philips"] = 2  # type: ignore[index]  # intentionally test MappingProxyType immutability

    image = np.zeros((1, 16, 16), dtype=np.float32)
    mask  = np.ones((16, 16), dtype=np.uint8)
    sample = DecodedMriSample(
        key       = "k0",
        pool      = "T1",
        image_chw = image,
        mask_u8   = mask,
        metadata  = _make_sample_metadata(),
    )
    assert not sample.image_chw.flags.writeable
    assert sample.mask_u8 is not None
    assert not sample.mask_u8.flags.writeable

    bad_image = np.full((1, 16, 16), np.nan, dtype=np.float32)
    with pytest.raises(ValueError, match="non-finite"):
        DecodedMriSample(key="k1", pool="T1", image_chw=bad_image, mask_u8=None, metadata=_make_sample_metadata())

    with pytest.raises(ValueError, match="in_chans"):
        _make_train_config(in_chans=3)
    with pytest.raises(ValueError, match="non-finite"):
        _make_train_config(lr=math.inf)
    with pytest.raises(ValueError, match="mask ratio"):
        _make_train_config(ibot_min=0.5, ibot_max=0.3)

    valid_cfg = _make_train_config()
    assert valid_cfg.in_chans == MRI_IN_CHANS

    with pytest.raises(ValueError, match="non-finite"):
        LiveEvalReport(
            step                 = 0,
            checkpoint_path      = Path("ckpt.pt"),
            zero_leakage_pass    = True,
            per_seq_rankme       = {"T1": math.nan},
            seq_1nn_acc          = 0.9,
            seq_linear_acc       = None,
            plane_linear_acc     = None,
            vendor_linear_acc    = None,
            field_linear_acc     = None,
            continuity_spearman  = {"axial": 0.9},
            cka_clean_vs_corrupt = None,
            twin_patch_cosine    = None,
            twin_recall_at_1     = None,
            synthseg_macro_dice  = None,
            pca_png_path         = None,
            elapsed_seconds      = 1.2,
        )
