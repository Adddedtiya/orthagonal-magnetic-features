"""Strictly masked FINO metadata guidance heads for MRI DINOv3 training.

Adapts Meta's dinov3-FINO gradient reversal, lambda scheduling, classification,
and prototypical heads with Doc 06 pathology and absent-label masking.
"""

from __future__ import annotations

import math
from typing import Any, Final, cast

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from dinov3.mri.constants import (
    ABSENT_LABEL_SENTINEL,
    FINO_ADV_WARMUP_FRAC,
    FINO_DEFAULT_LAMBDA_MAX,
    FINO_PROTO_EMA_MOMENTUM,
)
from dinov3.mri.schemas import FinoGuideSpec, FinoMode

# Schedule and numerical constants aligned with Meta dinov3-FINO metadata_utils (2026-12-25)
_GRL_SIGMOID_SLOPE    : Final[float] = 10.0
_NORM_EPS             : Final[float] = 1e-12
_DEFAULT_PROTO_TEMP   : Final[float] = 0.07
_DEFAULT_PROJ_DIVISOR : Final[int]   = 2
_MIN_HIDDEN_DIM       : Final[int]   = 1
_MIN_NUM_CLASSES      : Final[int]   = 2
_INT_DTYPES: Final[tuple[torch.dtype, ...]] = (
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.uint8,
)


def _require_finite_scalar(value: float, name: str) -> None:
    """Refuse NaN or infinite scalar values."""
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, received {value}")


def _require_finite_tensor(tensor: torch.Tensor, name: str) -> None:
    """Refuse tensors that contain NaN or infinite entries."""
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError(f"{name} contains non-finite values")


def _validate_valid_labels(valid_labels: torch.Tensor, num_classes: int) -> None:
    """Refuse active class labels outside [0, num_classes - 1]."""
    if bool((valid_labels < 0).any()) or bool((valid_labels >= num_classes).any()):
        raise ValueError(f"Active FINO labels must lie in [0, {num_classes - 1}]")


class _GradientScalingFunction(torch.autograd.Function):
    """Scale backward gradients by a fixed scalar multiplier."""

    @staticmethod
    def forward(ctx: Any, inputs: torch.Tensor, scale: float) -> torch.Tensor:
        """Pass input activations forward without modification."""
        ctx.scale = scale
        return inputs.view_as(inputs)

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor) -> tuple[torch.Tensor, None]:
        """Multiply upstream gradients by the stored scalar factor."""
        return grad_outputs[0] * ctx.scale, None


class GradientScalingLayer(nn.Module):
    """Apply gradient reversal scaling for adversarial FINO heads."""

    def forward(self, features: torch.Tensor, lambd: float = 0.0) -> torch.Tensor:
        """Return features unchanged and scale backward gradients by -lambd or 0.0.

        Raises:
            ValueError: lambd is non-finite or negative.
        """
        _require_finite_scalar(lambd, "GradientScalingLayer.lambd")
        if lambd < 0.0:
            raise ValueError(f"GradientScalingLayer.lambd must be >= 0.0, received {lambd}")
        scale = 0.0 if lambd == 0.0 else -lambd
        return cast(torch.Tensor, _GradientScalingFunction.apply(features, scale))


def compute_lambda(
    step        : int,
    total_steps : int,
    *,
    lambda_max  : float = FINO_DEFAULT_LAMBDA_MAX,
    warmup_frac : float = FINO_ADV_WARMUP_FRAC,
) -> float:
    """Compute a smooth monotonic DANN sigmoid ramp in [0.0, lambda_max].

    Raises:
        ValueError: Step counters, lambda_max, or warmup_frac are invalid.
    """
    if step < 0:
        raise ValueError(f"step must be >= 0, received {step}")
    if total_steps < 1:
        raise ValueError(f"total_steps must be >= 1, received {total_steps}")
    _require_finite_scalar(lambda_max, "lambda_max")
    if lambda_max < 0.0:
        raise ValueError(f"lambda_max must be >= 0.0, received {lambda_max}")
    _require_finite_scalar(warmup_frac, "warmup_frac")
    if not (0.0 <= warmup_frac < 1.0):
        raise ValueError(f"warmup_frac must lie in [0.0, 1.0), received {warmup_frac}")

    if lambda_max == 0.0:
        return 0.0
    warmup_steps = int(total_steps * warmup_frac)
    if step <= warmup_steps:
        return 0.0
    if step >= total_steps:
        return float(lambda_max)

    effective_steps = max(1, total_steps - warmup_steps)
    progress        = min(1.0, max(0.0, (step - warmup_steps) / effective_steps))
    sigmoid_value   = 2.0 / (1.0 + math.exp(-_GRL_SIGMOID_SLOPE * progress)) - 1.0
    bounded         = min(1.0, max(0.0, sigmoid_value))
    value           = float(lambda_max) * bounded
    _require_finite_scalar(value, "compute_lambda output")
    return value


def compute_valid_sample_mask(
    labels       : torch.Tensor,
    is_pathology : torch.Tensor,
    *,
    healthy_only: bool,
) -> torch.Tensor:
    """Compute a boolean mask selecting labeled samples and optional healthy slices.

    Raises:
        ValueError: Tensor ranks, shapes, dtypes, or sentinel bounds are invalid.
    """
    if labels.ndim != 1:
        raise ValueError(f"labels must be 1D (B,), received shape {tuple(labels.shape)}")
    if is_pathology.ndim != 1:
        raise ValueError(f"is_pathology must be 1D (B,), received shape {tuple(is_pathology.shape)}")
    if labels.shape != is_pathology.shape:
        raise ValueError(
            f"labels shape {tuple(labels.shape)} differs from is_pathology shape {tuple(is_pathology.shape)}"
        )
    if labels.dtype not in _INT_DTYPES:
        raise ValueError(f"labels must use an integer dtype, received {labels.dtype}")
    if is_pathology.dtype != torch.bool:
        raise ValueError(f"is_pathology must have dtype bool, received {is_pathology.dtype}")
    if labels.device != is_pathology.device:
        raise ValueError("labels and is_pathology must reside on the same device")
    if bool((labels < ABSENT_LABEL_SENTINEL).any()):
        raise ValueError(f"labels contain values below ABSENT_LABEL_SENTINEL ({ABSENT_LABEL_SENTINEL})")

    valid = labels >= 0
    if healthy_only:
        valid = valid & ~is_pathology
    return valid


class MaskedClassifierHead(nn.Module):
    """Apply an fp32 MLP classifier strictly to valid non-masked samples."""

    def __init__(
        self,
        embed_dim   : int,
        num_classes : int,
        *,
        mode         : FinoMode,
        healthy_only : bool,
        hidden_dim   : int | None = None,
    ) -> None:
        super().__init__()
        if embed_dim < 1:
            raise ValueError(f"embed_dim must be >= 1, received {embed_dim}")
        if num_classes < _MIN_NUM_CLASSES:
            raise ValueError(f"num_classes must be >= {_MIN_NUM_CLASSES}, received {num_classes}")
        if mode not in ("adversarial", "informative"):
            raise ValueError(f"Invalid FINO mode: {mode!r}")
        if mode == "adversarial" and not healthy_only:
            raise ValueError("Adversarial GRL heads require healthy_only=True")

        resolved_hidden = max(_MIN_HIDDEN_DIM, embed_dim // _DEFAULT_PROJ_DIVISOR) if hidden_dim is None else hidden_dim
        if resolved_hidden < 0:
            raise ValueError(f"hidden_dim must be >= 0, received {resolved_hidden}")

        self.embed_dim    : int      = embed_dim
        self.num_classes  : int      = num_classes
        self.mode         : FinoMode = mode
        self.healthy_only : bool     = healthy_only

        self.gradient_scaling = GradientScalingLayer() if mode == "adversarial" else None
        if resolved_hidden == 0:
            self.classifier: nn.Module = nn.Linear(embed_dim, num_classes)
        else:
            self.classifier = nn.Sequential(
                nn.Linear(embed_dim, resolved_hidden),
                nn.GELU(),
                nn.Linear(resolved_hidden, num_classes),
            )

    def forward_loss(
        self,
        features     : torch.Tensor,
        labels       : torch.Tensor,
        is_pathology : torch.Tensor,
        *,
        lambd         : float = 0.0,
        strict_finite : bool  = True,
    ) -> tuple[torch.Tensor, int]:
        """Compute fp32 cross-entropy loss on valid samples and return (loss, valid_count).

        Returns a graph-connected zero tensor when zero samples pass masking.
        """
        if features.ndim != 2 or int(features.shape[1]) != self.embed_dim:
            raise ValueError(f"features must have shape (B, {self.embed_dim}), received {tuple(features.shape)}")
        if int(features.shape[0]) != int(labels.shape[0]):
            raise ValueError(f"features batch size {int(features.shape[0])} differs from labels {int(labels.shape[0])}")
        _require_finite_scalar(lambd, "MaskedClassifierHead.lambd")
        if lambd < 0.0:
            raise ValueError(f"MaskedClassifierHead.lambd must be >= 0.0, received {lambd}")

        with torch.autocast(device_type=features.device.type, enabled=False):
            feats_fp32 = features.float()
            if strict_finite:
                _require_finite_tensor(feats_fp32, "MaskedClassifierHead.features")

            valid   = compute_valid_sample_mask(labels, is_pathology, healthy_only=self.healthy_only)
            n_valid = int(valid.sum().item())
            if n_valid == 0:
                return feats_fp32.sum() * 0.0, 0

            valid_feats  = feats_fp32[valid]
            valid_labels = labels[valid].to(dtype=torch.int64)
            _validate_valid_labels(valid_labels, self.num_classes)

            if self.gradient_scaling is not None:
                valid_feats = self.gradient_scaling(valid_feats, lambd)

            logits = cast(torch.Tensor, self.classifier(valid_feats))
            loss   = F.cross_entropy(logits, valid_labels, reduction="mean")
            if strict_finite:
                _require_finite_tensor(loss, "MaskedClassifierHead.loss")
            return loss, n_valid


class MaskedPrototypicalHead(nn.Module):
    """Apply an fp32 L2-normalized EMA prototype head strictly to valid samples."""

    prototypes       : torch.Tensor
    prototype_counts : torch.Tensor

    def __init__(
        self,
        embed_dim   : int,
        num_classes : int,
        *,
        mode         : FinoMode,
        healthy_only : bool,
        proj_dim     : int | None = None,
        temperature  : float      = _DEFAULT_PROTO_TEMP,
        ema_momentum : float      = FINO_PROTO_EMA_MOMENTUM,
    ) -> None:
        super().__init__()
        if embed_dim < 1:
            raise ValueError(f"embed_dim must be >= 1, received {embed_dim}")
        if num_classes < _MIN_NUM_CLASSES:
            raise ValueError(f"num_classes must be >= {_MIN_NUM_CLASSES}, received {num_classes}")
        if mode not in ("adversarial", "informative"):
            raise ValueError(f"Invalid FINO mode: {mode!r}")
        if mode == "adversarial" and not healthy_only:
            raise ValueError("Adversarial GRL prototypical heads require healthy_only=True")

        resolved_proj = max(_MIN_HIDDEN_DIM, embed_dim // _DEFAULT_PROJ_DIVISOR) if proj_dim is None else proj_dim
        if resolved_proj < 1:
            raise ValueError(f"proj_dim must be >= 1, received {resolved_proj}")
        _require_finite_scalar(temperature, "temperature")
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0.0, received {temperature}")
        _require_finite_scalar(ema_momentum, "ema_momentum")
        if not (0.0 <= ema_momentum < 1.0):
            raise ValueError(f"ema_momentum must lie in [0.0, 1.0), received {ema_momentum}")

        self.embed_dim    : int      = embed_dim
        self.num_classes  : int      = num_classes
        self.proj_dim     : int      = resolved_proj
        self.mode         : FinoMode = mode
        self.healthy_only : bool     = healthy_only
        self.temperature  : float    = temperature
        self.ema_momentum : float    = ema_momentum

        self.gradient_scaling = GradientScalingLayer() if mode == "adversarial" else None
        self.projector        = nn.Linear(embed_dim, resolved_proj, bias=False)

        init_prototypes = F.normalize(
            torch.randn(num_classes, resolved_proj, dtype=torch.float32), dim=-1, eps=_NORM_EPS
        )
        self.register_buffer("prototypes", init_prototypes)
        self.register_buffer("prototype_counts", torch.zeros(num_classes, dtype=torch.int64))

    @torch.no_grad()
    def _update_prototypes(
        self,
        projected    : torch.Tensor,
        valid_labels : torch.Tensor,
        *,
        device: torch.device,
    ) -> None:
        """Update EMA class prototypes from valid L2-normalized features across all ranks."""
        feat_sum = torch.zeros(self.num_classes, self.proj_dim, device=device, dtype=torch.float32)
        counts   = torch.zeros(self.num_classes, device=device, dtype=torch.int64)

        if int(valid_labels.numel()) > 0:
            proto_feats  = projected.detach().float()
            proto_labels = valid_labels.detach().to(dtype=torch.int64)
            counts.add_(torch.bincount(proto_labels, minlength=self.num_classes).to(device=device, dtype=torch.int64))
            feat_sum.scatter_add_(0, proto_labels.unsqueeze(1).expand(-1, self.proj_dim), proto_feats)

        # Use unconditional fixed-shape all_reduce so ranks with zero valid samples never deadlock.
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            dist.all_reduce(feat_sum, op=dist.ReduceOp.SUM)
            dist.all_reduce(counts, op=dist.ReduceOp.SUM)

        active = counts > 0
        if not bool(active.any()):
            return

        batch_means = F.normalize(feat_sum / counts.unsqueeze(1).clamp(min=1).float(), dim=-1, eps=_NORM_EPS)

        first_seen = active & (self.prototype_counts == 0)
        ema_mask   = active & ~first_seen
        if bool(first_seen.any()):
            self.prototypes[first_seen] = batch_means[first_seen]
        if bool(ema_mask.any()):
            blended = self.ema_momentum * self.prototypes[ema_mask] + (1.0 - self.ema_momentum) * batch_means[ema_mask]
            self.prototypes[ema_mask] = F.normalize(blended, dim=-1, eps=_NORM_EPS)
        self.prototype_counts.add_(counts)

    def forward_loss(
        self,
        features     : torch.Tensor,
        labels       : torch.Tensor,
        is_pathology : torch.Tensor,
        *,
        update_prototypes : bool  = True,
        lambd             : float = 0.0,
        strict_finite     : bool  = True,
    ) -> tuple[torch.Tensor, int]:
        """Compute fp32 prototypical cross-entropy loss on valid samples.

        Updates EMA prototypes only when update_prototypes is True and valid samples exist.
        Returns a graph-connected zero tensor when zero samples pass masking.
        """
        if features.ndim != 2 or int(features.shape[1]) != self.embed_dim:
            raise ValueError(f"features must have shape (B, {self.embed_dim}), received {tuple(features.shape)}")
        if int(features.shape[0]) != int(labels.shape[0]):
            raise ValueError(f"features batch size {int(features.shape[0])} differs from labels {int(labels.shape[0])}")
        _require_finite_scalar(lambd, "MaskedPrototypicalHead.lambd")
        if lambd < 0.0:
            raise ValueError(f"MaskedPrototypicalHead.lambd must be >= 0.0, received {lambd}")

        with torch.autocast(device_type=features.device.type, enabled=False):
            feats_fp32 = features.float()
            if strict_finite:
                _require_finite_tensor(feats_fp32, "MaskedPrototypicalHead.features")

            valid   = compute_valid_sample_mask(labels, is_pathology, healthy_only=self.healthy_only)
            n_valid = int(valid.sum().item())
            if n_valid == 0:
                if update_prototypes:
                    empty_feats  = feats_fp32.new_empty((0, self.proj_dim))
                    empty_labels = labels.new_empty((0,), dtype=torch.int64)
                    self._update_prototypes(empty_feats, empty_labels, device=features.device)
                return feats_fp32.sum() * 0.0, 0

            valid_feats  = feats_fp32[valid]
            valid_labels = labels[valid].to(dtype=torch.int64)
            _validate_valid_labels(valid_labels, self.num_classes)

            if self.gradient_scaling is not None:
                valid_feats = self.gradient_scaling(valid_feats, lambd)

            projected = F.normalize(self.projector(valid_feats), dim=-1, eps=_NORM_EPS)
            protos    = F.normalize(self.prototypes.detach().float(), dim=-1, eps=_NORM_EPS)
            logits    = (projected @ protos.T) / self.temperature
            loss      = F.cross_entropy(logits, valid_labels, reduction="mean")
            if strict_finite:
                _require_finite_tensor(loss, "MaskedPrototypicalHead.loss")

            if update_prototypes:
                if bool(torch.isfinite(projected).all()) and bool(torch.isfinite(loss).all()):
                    self._update_prototypes(projected, valid_labels, device=features.device)
                else:
                    empty_feats  = feats_fp32.new_empty((0, self.proj_dim))
                    empty_labels = labels.new_empty((0,), dtype=torch.int64)
                    self._update_prototypes(empty_feats, empty_labels, device=features.device)

            return loss, n_valid


def build_fino_head(spec: FinoGuideSpec, embed_dim: int) -> MaskedClassifierHead | MaskedPrototypicalHead:
    """Build a masked FINO classification or prototypical head from its specification."""
    if spec.head_type == "classifier":
        return MaskedClassifierHead(
            embed_dim    = embed_dim,
            num_classes  = spec.num_classes,
            mode         = spec.mode,
            healthy_only = spec.healthy_only,
        )
    if spec.head_type == "prototypical":
        return MaskedPrototypicalHead(
            embed_dim    = embed_dim,
            num_classes  = spec.num_classes,
            mode         = spec.mode,
            healthy_only = spec.healthy_only,
        )
    raise ValueError(f"Unsupported FINO head_type: {spec.head_type!r}")
