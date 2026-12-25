"""MRI foundation model extensions for DINOv3 ViT-Base/16."""

from __future__ import annotations

from typing import Final

from dinov3.mri.augmentations import MriAugmentedSample, MriDataAugmentationDINO
from dinov3.mri.backbone_utils import (
    build_mri_vit_backbone,
    extract_multilayer_features,
    set_patch_embed_trainable,
)
from dinov3.mri.collate import MriCollatedBatch, collate_mri_batch
from dinov3.mri.fino_heads import (
    GradientScalingLayer,
    MaskedClassifierHead,
    MaskedPrototypicalHead,
    build_fino_head,
)
from dinov3.mri.live_eval import run_live_eval
from dinov3.mri.meta_arch import MRIGuidedSSLMetaArch
from dinov3.mri.schemas import (
    DecodedMriSample,
    FinoGuideSpec,
    LiveEvalReport,
    MetadataVocab,
    MriTrainConfig,
    SliceMetadata,
)
from dinov3.mri.wds_loader import (
    build_mri_dataloader,
    build_sequence_balanced_dataset,
    discover_pool_shards,
)

__all__: Final[tuple[str, ...]] = (
    "DecodedMriSample",
    "FinoGuideSpec",
    "GradientScalingLayer",
    "LiveEvalReport",
    "MRIGuidedSSLMetaArch",
    "MaskedClassifierHead",
    "MaskedPrototypicalHead",
    "MetadataVocab",
    "MriAugmentedSample",
    "MriCollatedBatch",
    "MriDataAugmentationDINO",
    "MriTrainConfig",
    "SliceMetadata",
    "build_fino_head",
    "build_mri_dataloader",
    "build_mri_vit_backbone",
    "build_sequence_balanced_dataset",
    "collate_mri_batch",
    "discover_pool_shards",
    "extract_multilayer_features",
    "run_live_eval",
    "set_patch_embed_trainable",
)
