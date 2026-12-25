"""Experiment 4 baseline registry, RGB channel adapter, and offline encoder builder."""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Final

import torch
import torch.nn.functional as F
import torchvision.models as tvm
from torch import nn

from dinov3.mri.backbone_utils import build_mri_vit_backbone
from dinov3.mri.constants import (
    MRI_ARCH_VIT_BASE,
    MRI_FFN_LAYER,
    MRI_IN_CHANS,
    MRI_LAYERSCALE_INIT,
    MRI_MULTILAYER_INDICES,
    MRI_PATCH_SIZE,
    MRI_REGISTER_TOKENS,
    MRI_ROPE_BASE,
    MRI_ROPE_DTYPE_FP32,
)
from dinov3.mri.eval.constants import (
    DEFAULT_ENCODER_ID,
    DEFAULT_EVAL_DEVICE,
    EVAL_DEFAULT_IMAGE_SIZE,
    EVAL_IMAGENET_MEAN,
    EVAL_IMAGENET_STD,
    EVAL_UNIT_NORM_EPS,
    EXPECTED_NDIM_4D,
)
from dinov3.mri.eval.encoder_api import Dinov3MriFrozenEncoder, FrozenMriEncoder
from dinov3.mri.eval.schemas import BaselineSpec, EncoderFeatureBundle

# Architecture output specs for offline torchvision ConvNet baselines (Source: torchvision models, 2026-12-25)
_RGB_CHANNELS           : Final[int]             = 3
_RESNET50_OUT_DIM       : Final[int]             = 2048
_CONVNEXT_SMALL_OUT_DIM : Final[int]             = 768
_CNN_OUTPUT_STRIDE      : Final[int]             = 32
_CONVNEXT_STAGE_INDICES : Final[tuple[int, ...]] = (1, 3, 5, 7)
_MODULE_PREFIX          : Final[str]             = "module."
_STATE_DICT_KEY         : Final[str]             = "state_dict"
_RESNET_SKIP_PREFIXES   : Final[tuple[str, ...]] = ("fc.",)
_CONVNEXT_SKIP_PREFIXES : Final[tuple[str, ...]] = ("classifier.",)
_EXTERNAL_WRAPPER_IDS: Final[frozenset[str]] = frozenset(
    {
        "dinov3_natural_vitb16",
        "dinov2_natural_vitb14",
        "braindino_2d",
        "brainiac_3d",
    }
)

BASELINE_REGISTRY: Final[Mapping[str, BaselineSpec]] = MappingProxyType(
    {
        "mri_vitb16_teacher": BaselineSpec(
            baseline_id               = DEFAULT_ENCODER_ID,
            display_name              = "MRI DINOv3 ViT-B/16 Teacher",
            family                    = "mri_ssl_vit",
            input_channels            = 1,
            is_3d                     = False,
            requires_external_weights = False,
            potential_pretrain_overlap_note=(
                "Primary internal teacher trained with zero subject or site overlap against held-out cohorts."
            ),
        ),
        "dinov3_natural_vitb16": BaselineSpec(
            baseline_id               = "dinov3_natural_vitb16",
            display_name              = "DINOv3 Natural ViT-B/16",
            family                    = "natural_vfm",
            input_channels            = 3,
            is_3d                     = False,
            requires_external_weights = True,
            potential_pretrain_overlap_note=(
                "Pretrained on curated natural web images (LVD-1689M); zero brain MRI overlap expected."
            ),
        ),
        "dinov2_natural_vitb14": BaselineSpec(
            baseline_id               = "dinov2_natural_vitb14",
            display_name              = "DINOv2 Natural ViT-B/14",
            family                    = "natural_vfm",
            input_channels            = 3,
            is_3d                     = False,
            requires_external_weights = True,
            potential_pretrain_overlap_note=(
                "Pretrained on curated natural web images (LVD-142M); zero brain MRI overlap expected."
            ),
        ),
        "imagenet_resnet50": BaselineSpec(
            baseline_id               = "imagenet_resnet50",
            display_name              = "ImageNet-1K ResNet-50",
            family                    = "natural_supervised_cnn",
            input_channels            = 3,
            is_3d                     = False,
            requires_external_weights = True,
            potential_pretrain_overlap_note=(
                "Supervised ImageNet-1K weights contain natural photographs; zero brain MRI overlap expected."
            ),
        ),
        "imagenet_convnext_small": BaselineSpec(
            baseline_id               = "imagenet_convnext_small",
            display_name              = "ImageNet-1K ConvNeXt-Small",
            family                    = "natural_supervised_cnn",
            input_channels            = 3,
            is_3d                     = False,
            requires_external_weights = True,
            potential_pretrain_overlap_note=(
                "Supervised ImageNet-1K weights contain natural photographs; zero brain MRI overlap expected."
            ),
        ),
        "radimagenet_resnet50": BaselineSpec(
            baseline_id               = "radimagenet_resnet50",
            display_name              = "RadImageNet ResNet-50",
            family                    = "medical_2d_cnn",
            input_channels            = 3,
            is_3d                     = False,
            requires_external_weights = True,
            potential_pretrain_overlap_note=(
                "Pretrained on institutional 2D radiology slices (CT/MR/US); potential modality or site overlap "
                "remains possible for external checkpoints."
            ),
        ),
        "braindino_2d": BaselineSpec(
            baseline_id               = "braindino_2d",
            display_name              = "BrainDINO 2D",
            family                    = "brain_mri_fm_2d",
            input_channels            = 1,
            is_3d                     = False,
            requires_external_weights = True,
            potential_pretrain_overlap_note=(
                "External 2D brain MRI foundation model trained on public and institutional corpora; "
                "potential subject overlap with IXI, ADNI, BraTS, OASIS, or ATLAS cannot be excluded."
            ),
        ),
        "brainiac_3d": BaselineSpec(
            baseline_id               = "brainiac_3d",
            display_name              = "BrainIAC / OpenMind-3D",
            family                    = "brain_mri_fm_3d",
            input_channels            = 1,
            is_3d                     = True,
            requires_external_weights = True,
            potential_pretrain_overlap_note=(
                "External 3D brain MRI foundation model trained on large public brain datasets; "
                "potential subject overlap with IXI, ADNI, BraTS, OASIS, or ATLAS cannot be excluded."
            ),
        ),
    }
)


def list_baseline_specs() -> tuple[BaselineSpec, ...]:
    """Return all registered baseline specifications sorted by baseline identifier."""
    return tuple(BASELINE_REGISTRY[key] for key in sorted(BASELINE_REGISTRY))


class _ResNetMultiScaleExtractor(nn.Module):
    """Extract four spatial feature stages from a torchvision ResNet backbone."""

    def __init__(self, model: tvm.ResNet) -> None:
        """Bind stem and residual stages without the classification head."""
        super().__init__()
        self.conv1   = model.conv1
        self.bn1     = model.bn1
        self.relu    = model.relu
        self.maxpool = model.maxpool
        self.layer1  = model.layer1
        self.layer2  = model.layer2
        self.layer3  = model.layer3
        self.layer4  = model.layer4

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Run RGB input through residual stages 1 to 4 and return spatial feature maps."""
        h  = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        s1 = self.layer1(h)
        s2 = self.layer2(s1)
        s3 = self.layer3(s2)
        s4 = self.layer4(s3)
        return (s1, s2, s3, s4)


class _ConvNeXtMultiScaleExtractor(nn.Module):
    """Extract four spatial feature stages from a torchvision ConvNeXt backbone."""

    def __init__(self, model: tvm.ConvNeXt) -> None:
        """Bind the convolutional feature tower without the classification head."""
        super().__init__()
        self.features = model.features

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Run RGB input through ConvNeXt stages and capture four spatial maps."""
        stages: list[torch.Tensor] = []
        h = x
        for idx, block in enumerate(self.features):
            h = block(h)
            if idx in _CONVNEXT_STAGE_INDICES:
                stages.append(h)
        return tuple(stages)


class RgbChannelAdapterEncoder:
    """Adapt a frozen 3-channel RGB feature extractor to the FrozenMriEncoder protocol."""

    def __init__(
        self,
        backbone: nn.Module,
        *,
        encoder_id                 : str,
        embed_dim                  : int,
        patch_size                 : int,
        normalize_to_unit_interval : bool                       = True,
        input_mean                 : tuple[float, float, float] = EVAL_IMAGENET_MEAN,
        input_std                  : tuple[float, float, float] = EVAL_IMAGENET_STD,
        device                     : str | torch.device         = DEFAULT_EVAL_DEVICE,
    ) -> None:
        """Freeze the RGB extractor and store channel normalization statistics."""
        if not encoder_id.strip():
            raise ValueError("encoder_id is empty")
        if embed_dim < 1:
            raise ValueError(f"embed_dim must be >= 1, found {embed_dim}")
        if patch_size < 1:
            raise ValueError(f"patch_size must be >= 1, found {patch_size}")
        if len(input_mean) != _RGB_CHANNELS or len(input_std) != _RGB_CHANNELS:
            raise ValueError("input_mean and input_std must contain exactly 3 values")
        for idx in range(_RGB_CHANNELS):
            if not math.isfinite(input_mean[idx]):
                raise ValueError(f"input_mean[{idx}] is non-finite: {input_mean[idx]}")
            if not math.isfinite(input_std[idx]) or input_std[idx] <= 0.0:
                raise ValueError(f"input_std[{idx}] must be finite and positive: {input_std[idx]}")

        target_device = torch.device(device)
        backbone.to(target_device)
        backbone.requires_grad_(False)
        backbone.eval()

        self._backbone                   = backbone
        self._encoder_id                 = encoder_id
        self._embed_dim                  = embed_dim
        self._patch_size                 = patch_size
        self._normalize_to_unit_interval = normalize_to_unit_interval
        self._device                     = target_device
        self._mean                       = torch.tensor(input_mean, dtype=torch.float32, device=target_device).view(1, _RGB_CHANNELS, 1, 1)
        self._std                        = torch.tensor(input_std, dtype=torch.float32, device=target_device).view(1, _RGB_CHANNELS, 1, 1)

    @property
    def encoder_id(self) -> str:
        """Return the baseline encoder identifier."""
        return self._encoder_id

    @property
    def embed_dim(self) -> int:
        """Return the final-stage channel dimension."""
        return self._embed_dim

    @property
    def patch_size(self) -> int:
        """Return the effective spatial output stride in pixels."""
        return self._patch_size

    @property
    def backbone(self) -> nn.Module:
        """Return the wrapped frozen RGB feature extractor."""
        return self._backbone

    @property
    def device(self) -> torch.device:
        """Return the execution device."""
        return self._device

    def extract_features(self, images: torch.Tensor) -> EncoderFeatureBundle:
        """Map (B, 1, H, W) MRI slices to normalized RGB and extract frozen feature bundles."""
        if images.ndim != EXPECTED_NDIM_4D:
            raise ValueError(f"images must be 4D (B, 1, H, W), found shape {tuple(images.shape)}")
        if int(images.shape[1]) != MRI_IN_CHANS:
            raise ValueError(f"images must have {MRI_IN_CHANS} channel, found {int(images.shape[1])}")
        if not bool(torch.isfinite(images).all().item()):
            raise ValueError("images contains non-finite values")

        inputs = images.to(device=self._device, dtype=torch.float32)
        if self._normalize_to_unit_interval:
            mins = inputs.amin(dim=(2, 3), keepdim=True)
            maxs = inputs.amax(dim=(2, 3), keepdim=True)
            span = maxs - mins
            unit = torch.where(
                span > EVAL_UNIT_NORM_EPS,
                (inputs - mins) / span.clamp(min=EVAL_UNIT_NORM_EPS),
                torch.zeros_like(inputs),
            )
        else:
            unit = inputs.clamp(0.0, 1.0)

        rgb      = unit.repeat(1, _RGB_CHANNELS, 1, 1)
        norm_rgb = (rgb - self._mean) / self._std

        with torch.inference_mode():
            raw_out = self._backbone(norm_rgb)
            if isinstance(raw_out, torch.Tensor):
                multiscale_maps: tuple[torch.Tensor, ...] = (raw_out,)
            elif isinstance(raw_out, (tuple, list)) and len(raw_out) > 0:
                converted: list[torch.Tensor] = []
                for idx, entry in enumerate(raw_out):
                    if not isinstance(entry, torch.Tensor):
                        raise TypeError(
                            f"RGB backbone output[{idx}] must be torch.Tensor, found {type(entry).__name__}"
                        )
                    converted.append(entry)
                multiscale_maps = tuple(converted)
            else:
                raise TypeError(
                    f"RGB backbone must return a 4D Tensor or non-empty sequence of 4D Tensors, "
                    f"found {type(raw_out).__name__}"
                )

            last_map = multiscale_maps[-1]
            if last_map.ndim != EXPECTED_NDIM_4D:
                raise ValueError(f"Final RGB feature map must be 4D (B, D, H, W), found {tuple(last_map.shape)}")
            if int(last_map.shape[1]) != self._embed_dim:
                raise ValueError(
                    f"Final RGB feature map has {int(last_map.shape[1])} channels, expected {self._embed_dim}"
                )

            gap            = last_map.mean(dim=(2, 3))
            gmp            = last_map.amax(dim=(2, 3))
            global_gap_gmp = torch.cat((gap, gmp), dim=1)
            cls_token      = gap

            max_h = max(int(fmap.shape[2]) for fmap in multiscale_maps)
            max_w = max(int(fmap.shape[3]) for fmap in multiscale_maps)
            aligned: list[torch.Tensor] = []
            for fmap in multiscale_maps:
                if int(fmap.shape[2]) == max_h and int(fmap.shape[3]) == max_w:
                    aligned.append(fmap)
                else:
                    aligned.append(F.interpolate(fmap, size=(max_h, max_w), mode="bilinear", align_corners=False))
            concat_map  = torch.cat(aligned, dim=1)
            patch_norms = torch.linalg.vector_norm(concat_map, dim=1, keepdim=True).clamp(min=EVAL_UNIT_NORM_EPS)
            anomaly_map = concat_map / patch_norms

        return EncoderFeatureBundle(
            global_gap_gmp    = global_gap_gmp,
            cls_token         = cls_token,
            multiscale_maps   = multiscale_maps,
            anomaly_patch_map = anomaly_map,
        )


def _load_local_cnn_state_dict(
    weights_path  : Path,
    skip_prefixes : tuple[str, ...],
) -> dict[str, torch.Tensor]:
    """Load a local tensor-only CNN state dict using weights_only=True."""
    if not weights_path.exists() or not weights_path.is_file():
        raise FileNotFoundError(f"Baseline weights file does not exist: {weights_path}")

    raw_obj = torch.load(weights_path, map_location="cpu", weights_only=True)
    if not isinstance(raw_obj, dict):
        raise TypeError(f"Weights file {weights_path} must contain a dict, found {type(raw_obj).__name__}")

    if _STATE_DICT_KEY in raw_obj and isinstance(raw_obj[_STATE_DICT_KEY], dict):
        source: Mapping[object, object] = raw_obj[_STATE_DICT_KEY]
    else:
        source = raw_obj

    cleaned: dict[str, torch.Tensor] = {}
    for key, value in source.items():
        if not isinstance(key, str) or not isinstance(value, torch.Tensor):
            raise TypeError(f"Weights file {weights_path} contains non-tensor entry for key {key!r}")
        stripped = key.removeprefix(_MODULE_PREFIX)
        if any(stripped.startswith(prefix) for prefix in skip_prefixes):
            continue
        cleaned[stripped] = value
    if not cleaned:
        raise ValueError(f"Weights file {weights_path} yielded an empty state dict")
    return cleaned


def build_baseline_encoder(
    name: str,
    *,
    weights_path        : Path | None = None,
    device              : str         = DEFAULT_EVAL_DEVICE,
    allow_uninitialized : bool        = False,
) -> FrozenMriEncoder:
    """Build a frozen offline baseline encoder without any network weight downloads."""
    if name not in BASELINE_REGISTRY:
        raise KeyError(f"Unknown baseline encoder {name!r}; available: {sorted(BASELINE_REGISTRY)}")
    if weights_path is None and not allow_uninitialized:
        raise ValueError(f"Baseline {name!r} requires a local weights_path when allow_uninitialized is False")

    if name == DEFAULT_ENCODER_ID:
        if weights_path is not None:
            return Dinov3MriFrozenEncoder.from_checkpoint(
                weights_path,
                device     = device,
                encoder_id = name,
            )
        backbone = build_mri_vit_backbone(
            img_size             = EVAL_DEFAULT_IMAGE_SIZE,
            patch_size           = MRI_PATCH_SIZE,
            in_chans             = MRI_IN_CHANS,
            n_storage_tokens     = MRI_REGISTER_TOKENS,
            arch                 = MRI_ARCH_VIT_BASE,
            ffn_layer            = MRI_FFN_LAYER,
            layerscale_init      = MRI_LAYERSCALE_INIT,
            pos_embed_rope_base  = MRI_ROPE_BASE,
            pos_embed_rope_dtype = MRI_ROPE_DTYPE_FP32,
            init_model_weights   = True,
        )
        return Dinov3MriFrozenEncoder(
            backbone,
            layer_indices = MRI_MULTILAYER_INDICES,
            encoder_id    = name,
            device        = device,
        )

    if name in ("imagenet_resnet50", "radimagenet_resnet50"):
        extractor: nn.Module = _ResNetMultiScaleExtractor(tvm.resnet50(weights=None))
        if weights_path is not None:
            state = _load_local_cnn_state_dict(weights_path, _RESNET_SKIP_PREFIXES)
            extractor.load_state_dict(state, strict=True)
        return RgbChannelAdapterEncoder(
            extractor,
            encoder_id = name,
            embed_dim  = _RESNET50_OUT_DIM,
            patch_size = _CNN_OUTPUT_STRIDE,
            device     = device,
        )

    if name == "imagenet_convnext_small":
        extractor = _ConvNeXtMultiScaleExtractor(tvm.convnext_small(weights=None))
        if weights_path is not None:
            state = _load_local_cnn_state_dict(weights_path, _CONVNEXT_SKIP_PREFIXES)
            extractor.load_state_dict(state, strict=True)
        return RgbChannelAdapterEncoder(
            extractor,
            encoder_id = name,
            embed_dim  = _CONVNEXT_SMALL_OUT_DIM,
            patch_size = _CNN_OUTPUT_STRIDE,
            device     = device,
        )

    if name in _EXTERNAL_WRAPPER_IDS:
        raise NotImplementedError(
            f"Baseline {name!r} requires an external architecture wrapper and local checkpoint; "
            "automatic downloads are disabled"
        )

    raise KeyError(f"Unhandled baseline encoder {name!r}")
