"""Utilities to construct and query single-channel MRI DINOv3 ViT backbones."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType
from typing import Final, Literal

import torch

from dinov3.models import vision_transformer as vits
from dinov3.models.vision_transformer import DinoVisionTransformer
from dinov3.mri.constants import (
    MAX_IMAGE_SIZE,
    MIN_IMAGE_SIZE,
    MRI_ARCH_VIT_BASE,
    MRI_FFN_LAYER,
    MRI_IN_CHANS,
    MRI_LAYERSCALE_INIT,
    MRI_MULTILAYER_INDICES,
    MRI_PATCH_SIZE,
    MRI_REGISTER_TOKENS,
    MRI_ROPE_BASE,
    MRI_ROPE_DTYPE_FP32,
    MRI_ROPE_NORM_COORDS,
    PHASE1_GLOBAL_SIZE,
)

RopeNormalizeCoords = Literal["min", "max", "separate"]
RopeDtype           = Literal["fp32", "bf16"]

_VIT_BUILDERS: Final[Mapping[str, Callable[..., DinoVisionTransformer]]] = MappingProxyType(
    {
        "vit_small": vits.vit_small,
        "vit_base": vits.vit_base,
        "vit_large": vits.vit_large,
    }
)


def build_mri_vit_backbone(
    img_size                        : int                       = PHASE1_GLOBAL_SIZE,
    patch_size                      : int                       = MRI_PATCH_SIZE,
    in_chans                        : int                       = MRI_IN_CHANS,
    n_storage_tokens                : int                       = MRI_REGISTER_TOKENS,
    drop_path_rate                  : float                     = 0.0,
    arch                            : str                       = MRI_ARCH_VIT_BASE,
    ffn_layer                       : str                       = MRI_FFN_LAYER,
    layerscale_init                 : float | None              = MRI_LAYERSCALE_INIT,
    pos_embed_rope_base             : float                     = MRI_ROPE_BASE,
    pos_embed_rope_normalize_coords : RopeNormalizeCoords       = MRI_ROPE_NORM_COORDS,
    pos_embed_rope_dtype            : RopeDtype                 = MRI_ROPE_DTYPE_FP32,
    device                          : str | torch.device | None = None,
    init_model_weights              : bool                      = True,
) -> DinoVisionTransformer:
    """Build a single-channel MRI DINOv3 Vision Transformer backbone.

    Raises:
        ValueError: Input parameters violate MRI channel, resolution, or architecture rules.
    """
    if arch not in _VIT_BUILDERS:
        raise ValueError(f"Unsupported MRI ViT architecture {arch!r}; expected one of {sorted(_VIT_BUILDERS)}")
    if in_chans != MRI_IN_CHANS:
        raise ValueError(f"MRI backbone requires in_chans={MRI_IN_CHANS}, received {in_chans}")
    if patch_size <= 0:
        raise ValueError(f"patch_size must be positive, received {patch_size}")
    if not (MIN_IMAGE_SIZE <= img_size <= MAX_IMAGE_SIZE):
        raise ValueError(f"img_size {img_size} is outside [{MIN_IMAGE_SIZE}, {MAX_IMAGE_SIZE}]")
    if img_size % patch_size != 0:
        raise ValueError(f"img_size {img_size} is not divisible by patch_size {patch_size}")
    if n_storage_tokens < 0:
        raise ValueError(f"n_storage_tokens must be >= 0, received {n_storage_tokens}")
    if not math.isfinite(drop_path_rate) or not (0.0 <= drop_path_rate < 1.0):
        raise ValueError(f"drop_path_rate must be finite in [0, 1), received {drop_path_rate}")
    if not math.isfinite(pos_embed_rope_base) or pos_embed_rope_base <= 0.0:
        raise ValueError(f"pos_embed_rope_base must be finite and positive, received {pos_embed_rope_base}")
    if pos_embed_rope_normalize_coords not in ("min", "max", "separate"):
        raise ValueError(f"Invalid pos_embed_rope_normalize_coords: {pos_embed_rope_normalize_coords!r}")
    if pos_embed_rope_dtype not in ("fp32", "bf16"):
        raise ValueError(f"Invalid pos_embed_rope_dtype: {pos_embed_rope_dtype!r}")

    builder = _VIT_BUILDERS[arch]
    model = builder(
        img_size                        = img_size,
        patch_size                      = patch_size,
        in_chans                        = in_chans,
        n_storage_tokens                = n_storage_tokens,
        drop_path_rate                  = drop_path_rate,
        ffn_layer                       = ffn_layer,
        layerscale_init                 = layerscale_init,
        pos_embed_rope_base             = pos_embed_rope_base,
        pos_embed_rope_normalize_coords = pos_embed_rope_normalize_coords,
        pos_embed_rope_dtype            = pos_embed_rope_dtype,
        device                          = device,
    )
    is_meta_device = device is not None and torch.device(device).type == "meta"
    if init_model_weights and not is_meta_device:
        model.init_weights()  # type: ignore[no-untyped-call]  # upstream DinoVisionTransformer.init_weights lacks return annotation
    return model


def extract_multilayer_features(
    backbone           : DinoVisionTransformer,
    images             : torch.Tensor,
    layer_indices      : Sequence[int] = MRI_MULTILAYER_INDICES,
    return_class_token : bool          = True,
    norm               : bool          = True,
) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
    """Extract reshaped spatial patch maps and CLS tokens from selected ViT blocks.

    Raises:
        ValueError: Input tensor shape, resolution, channel count, or layer indices are invalid.
    """
    if not return_class_token:
        raise ValueError("return_class_token must be True for paired (patch_map, cls_token) outputs")
    if images.ndim != 4:
        raise ValueError(f"images must be 4D (B, C, H, W), received shape {tuple(images.shape)}")
    channels = int(images.shape[1])
    height   = int(images.shape[2])
    width    = int(images.shape[3])
    if channels != MRI_IN_CHANS:
        raise ValueError(f"images must have {MRI_IN_CHANS} channel, received {channels}")
    if not (MIN_IMAGE_SIZE <= height <= MAX_IMAGE_SIZE) or not (MIN_IMAGE_SIZE <= width <= MAX_IMAGE_SIZE):
        raise ValueError(f"images HW ({height}, {width}) is outside [{MIN_IMAGE_SIZE}, {MAX_IMAGE_SIZE}]")

    patch_size = int(backbone.patch_size)
    if height % patch_size != 0 or width % patch_size != 0:
        raise ValueError(f"images HW ({height}, {width}) is not divisible by patch_size {patch_size}")

    indices = tuple(layer_indices)
    if not indices:
        raise ValueError("layer_indices is empty")
    n_blocks = int(backbone.n_blocks)
    prev_idx = -1
    for idx in indices:
        if idx < 0 or idx >= n_blocks:
            raise ValueError(f"layer index {idx} is outside [0, {n_blocks - 1}]")
        if idx <= prev_idx:
            raise ValueError(f"layer_indices must be strictly ascending without duplicates: {indices}")
        prev_idx = idx

    raw_outputs = backbone.get_intermediate_layers(
        images,
        n                  = indices,
        reshape            = True,
        return_class_token = True,
        norm               = norm,
    )
    paired_outputs: list[tuple[torch.Tensor, torch.Tensor]] = []
    for entry in raw_outputs:
        if not isinstance(entry, tuple) or len(entry) != 2:
            raise RuntimeError("Unexpected output format from DinoVisionTransformer.get_intermediate_layers")
        patch_map, cls_token = entry
        if not isinstance(patch_map, torch.Tensor) or not isinstance(cls_token, torch.Tensor):
            raise TypeError("Expected tensor pair (patch_map, cls_token) from get_intermediate_layers")
        paired_outputs.append((patch_map, cls_token))
    return tuple(paired_outputs)


def set_patch_embed_trainable(backbone: DinoVisionTransformer, trainable: bool) -> int:
    """Set requires_grad on patch_embed parameters and return the updated tensor count."""
    updated_count = 0
    for param in backbone.patch_embed.parameters():
        param.requires_grad = trainable
        updated_count += 1
    return updated_count
