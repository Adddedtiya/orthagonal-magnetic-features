"""Clean-Teacher / Corrupted-Student DINOv3 MRI MetaArch with Gram and FINO heads.

Reuses upstream DINOHead, DINOLoss, iBOTPatchLoss, KoLeoLoss, and GramLoss
without modifying upstream ssl_meta_arch.py.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Final, cast

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from dinov3.distributed.torch_distributed_wrapper import get_process_subgroup
from dinov3.layers.dino_head import DINOHead
from dinov3.loss.dino_clstoken_loss import DINOLoss
from dinov3.loss.gram_loss import GramLoss
from dinov3.loss.ibot_patch_loss import iBOTPatchLoss
from dinov3.loss.koleo_loss import KoLeoLoss
from dinov3.models.vision_transformer import DinoVisionTransformer
from dinov3.mri.backbone_utils import set_patch_embed_trainable as set_backbone_patch_embed_trainable
from dinov3.mri.collate import MriCollatedBatch
from dinov3.mri.constants import (
    DINO_LOSS_WEIGHT,
    FINO_DEFAULT_INFO_WEIGHT,
    GLOBAL_CROPS_NUMBER,
    IBOT_LOSS_WEIGHT,
    KOLEO_LOSS_WEIGHT,
    MRI_IN_CHANS,
    PHASE2_GRAM_WEIGHT,
)
from dinov3.mri.fino_heads import (
    MaskedClassifierHead,
    MaskedPrototypicalHead,
    build_fino_head,
)
from dinov3.mri.schemas import FinoGuideSpec

# Default DINOv3 head and loss hyperparameters matching upstream ssl_meta_arch (2026-12-25)
_DEFAULT_HEAD_OUT_DIM        : Final[int]   = 65_536
_DEFAULT_HEAD_HIDDEN_DIM     : Final[int]   = 2_048
_DEFAULT_HEAD_BOTTLENECK_DIM : Final[int]   = 256
_DEFAULT_HEAD_NLAYERS        : Final[int]   = 3
_DEFAULT_STUDENT_TEMP        : Final[float] = 0.1
_DEFAULT_CENTER_MOMENTUM     : Final[float] = 0.9
_SINKHORN_ITERATIONS         : Final[int]   = 3
_SINKHORN_EPS                : Final[float] = 1e-12
_MIN_KOLEO_BATCH_SIZE        : Final[int]   = 2
_BACKBONE_PREFIX             : Final[str]   = "backbone."
_SKIP_GRAM_PREFIXES: Final[tuple[str, ...]] = (
    "dino_head.",
    "ibot_head.",
    "dino_loss.",
    "ibot_patch_loss.",
)


def _require_finite_scalar(value: float, name: str) -> None:
    """Refuse NaN or infinite scalar values."""
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, received {value}")


def _to_finite_float(tensor: torch.Tensor, name: str, *, strict_finite: bool = True) -> float:
    """Convert a scalar tensor to a Python float, validating finiteness when strict_finite is True."""
    value = float(tensor.detach().float().item())
    if strict_finite:
        _require_finite_scalar(value, name)
    return value


def _validate_single_channel_backbone(backbone: DinoVisionTransformer, name: str) -> None:
    """Refuse backbones whose patch embedding input channel count differs from MRI_IN_CHANS."""
    proj = getattr(backbone.patch_embed, "proj", None)
    if proj is None or not hasattr(proj, "in_channels"):
        raise ValueError(f"{name}.patch_embed.proj is missing in_channels")
    in_channels = int(proj.in_channels)
    if in_channels != MRI_IN_CHANS:
        raise ValueError(f"{name} requires in_chans={MRI_IN_CHANS}, received {in_channels}")


def _current_process_subgroup() -> dist.ProcessGroup | None:
    """Return the active distributed process subgroup with explicit typing."""
    return cast(dist.ProcessGroup | None, get_process_subgroup())  # type: ignore[no-untyped-call]


def _shift_teacher_logits_for_exp(logits: torch.Tensor) -> torch.Tensor:
    """Shift fp32 logits by the global maximum to prevent exp overflow in Sinkhorn-Knopp."""
    logits_fp32 = logits.float()
    max_val     = logits_fp32.max()
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(max_val, op=dist.ReduceOp.MAX, group=_current_process_subgroup())
    return logits_fp32 - max_val


def _sinkhorn_knopp_ibot_guarded(
    teacher_output   : torch.Tensor,
    teacher_temp     : float,
    n_masked_patches : torch.Tensor,
    *,
    n_iterations: int = _SINKHORN_ITERATIONS,
) -> torch.Tensor:
    """Compute fp32 Sinkhorn-Knopp assignments with single-process and distributed guards.

    Upstream iBOTPatchLoss.sinkhorn_knopp_teacher invokes dist.all_reduce without
    testing dist.is_initialized() and triggers torch.compile(). This helper keeps
    single-process CPU execution and multi-GPU DDP execution mathematically aligned.
    """
    shifted = _shift_teacher_logits_for_exp(teacher_output)
    q_mat   = torch.exp(shifted / teacher_temp).t()
    total_b = n_masked_patches.to(device=q_mat.device, dtype=torch.float32).clone()
    group   = _current_process_subgroup()
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(total_b, group=group)
    total_b_scalar = total_b.reshape(())
    n_proto        = float(q_mat.shape[0])

    sum_q = torch.sum(q_mat)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(sum_q, group=group)
    q_mat = q_mat / sum_q.clamp(min=_SINKHORN_EPS)

    for _ in range(n_iterations):
        sum_rows = torch.sum(q_mat, dim=1, keepdim=True)
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(sum_rows, group=group)
        q_mat = q_mat / sum_rows.clamp(min=_SINKHORN_EPS)
        q_mat = q_mat / n_proto
        q_mat = q_mat / torch.sum(q_mat, dim=0, keepdim=True).clamp(min=_SINKHORN_EPS)
        q_mat = q_mat / total_b_scalar.clamp(min=1.0)

    q_mat = q_mat * total_b_scalar
    return q_mat.t()


def _validate_state_dict_keys_and_shapes(
    loaded   : dict[str, torch.Tensor],
    expected : dict[str, torch.Tensor],
    context  : str,
) -> None:
    """Refuse checkpoints with missing keys, unexpected keys, or mismatched tensor shapes."""
    loaded_keys   = set(loaded.keys())
    expected_keys = set(expected.keys())
    missing       = sorted(expected_keys - loaded_keys)
    unexpected    = sorted(loaded_keys - expected_keys)
    if missing or unexpected:
        raise ValueError(f"{context} key mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}")
    for key, exp_tensor in expected.items():
        got_tensor = loaded[key]
        if tuple(got_tensor.shape) != tuple(exp_tensor.shape):
            raise ValueError(
                f"{context} shape mismatch for {key}: loaded={tuple(got_tensor.shape)}, "
                f"expected={tuple(exp_tensor.shape)}"
            )


def _read_checkpoint_tensors(checkpoint_path: Path, map_location: str) -> dict[str, torch.Tensor]:
    """Load a tensor-only checkpoint mapping from disk."""
    raw_obj = torch.load(checkpoint_path, map_location=map_location, weights_only=True)
    if not isinstance(raw_obj, dict):
        raise TypeError(f"Expected checkpoint dict at {checkpoint_path}, received {type(raw_obj).__name__}")
    state: dict[str, torch.Tensor] = {}
    for key, value in raw_obj.items():
        if not isinstance(key, str) or not isinstance(value, torch.Tensor):
            raise TypeError(f"Checkpoint at {checkpoint_path} contains non-tensor entry for key {key!r}")
        state[key] = value
    return state


def _validate_and_repeat_batch_labels(
    tensor         : torch.Tensor,
    batch_size     : int,
    n_global_crops : int,
    name           : str,
) -> torch.Tensor:
    """Repeat view-invariant (B,) sample labels to match view-major (G * B,) global crops."""
    if tensor.ndim != 1 or int(tensor.shape[0]) != batch_size:
        raise ValueError(f"{name} must have shape ({batch_size},), received {tuple(tensor.shape)}")
    return tensor.repeat(n_global_crops)


class MRIGuidedSSLMetaArch(nn.Module):
    """Run Clean-Teacher / Corrupted-Student DINOv3 SSL with optional Gram and FINO guidance.

    View-major convention matches collate_mri_batch:
      - Global tensors have shape (n_global_crops * B, 1, H, W) ordered as
        [view0_sample0..B-1, view1_sample0..B-1, ...].
      - is_pathology and fino_labels have shape (B,) and are repeated across the
        global crop views via tensor.repeat(n_global_crops).
      - FINO heads operate strictly on global-crop student CLS tokens, never on local crops.
    """

    def __init__(
        self,
        student_backbone: DinoVisionTransformer,
        *,
        out_dim               : int                          = _DEFAULT_HEAD_OUT_DIM,
        ibot_out_dim          : int | None                   = None,
        head_hidden_dim       : int                          = _DEFAULT_HEAD_HIDDEN_DIM,
        head_bottleneck_dim   : int                          = _DEFAULT_HEAD_BOTTLENECK_DIM,
        head_nlayers          : int                          = _DEFAULT_HEAD_NLAYERS,
        global_crops_number   : int                          = GLOBAL_CROPS_NUMBER,
        dino_loss_weight      : float                        = DINO_LOSS_WEIGHT,
        ibot_loss_weight      : float                        = IBOT_LOSS_WEIGHT,
        koleo_loss_weight     : float                        = KOLEO_LOSS_WEIGHT,
        gram_enabled          : bool                         = False,
        gram_loss_weight      : float                        = PHASE2_GRAM_WEIGHT,
        gram_start_step       : int                          = 0,
        fino_enabled          : bool                         = False,
        fino_adv_guides       : Sequence[FinoGuideSpec]      = (),
        fino_info_guides      : Sequence[FinoGuideSpec]      = (),
        fino_info_weight      : float                        = FINO_DEFAULT_INFO_WEIGHT,
        student_temp          : float                        = _DEFAULT_STUDENT_TEMP,
        center_momentum       : float                        = _DEFAULT_CENTER_MOMENTUM,
        teacher_backbone      : DinoVisionTransformer | None = None,
        gram_teacher_backbone : DinoVisionTransformer | None = None,
    ) -> None:
        super().__init__()
        _validate_single_channel_backbone(student_backbone, "student_backbone")
        if out_dim < 2:
            raise ValueError(f"out_dim must be >= 2, received {out_dim}")
        resolved_ibot_out_dim = out_dim if ibot_out_dim is None else ibot_out_dim
        if resolved_ibot_out_dim < 2:
            raise ValueError(f"ibot_out_dim must be >= 2, received {resolved_ibot_out_dim}")
        if global_crops_number < 1:
            raise ValueError(f"global_crops_number must be >= 1, received {global_crops_number}")
        if gram_start_step < 0:
            raise ValueError(f"gram_start_step must be >= 0, received {gram_start_step}")

        for weight_name, weight_val in (
            ("dino_loss_weight", dino_loss_weight),
            ("ibot_loss_weight", ibot_loss_weight),
            ("koleo_loss_weight", koleo_loss_weight),
            ("gram_loss_weight", gram_loss_weight),
            ("fino_info_weight", fino_info_weight),
            ("student_temp", student_temp),
            ("center_momentum", center_momentum),
        ):
            _require_finite_scalar(weight_val, weight_name)
        if student_temp <= 0.0:
            raise ValueError(f"student_temp must be > 0.0, received {student_temp}")
        if not (0.0 <= center_momentum < 1.0):
            raise ValueError(f"center_momentum must lie in [0.0, 1.0), received {center_momentum}")
        if (
            dino_loss_weight < 0.0
            or ibot_loss_weight < 0.0
            or koleo_loss_weight < 0.0
            or gram_loss_weight < 0.0
            or fino_info_weight < 0.0
        ):
            raise ValueError("Loss weights must be >= 0.0")

        embed_dim = int(student_backbone.embed_dim)
        student_dino_head = DINOHead(  # type: ignore[no-untyped-call]
            in_dim         = embed_dim,
            out_dim        = out_dim,
            hidden_dim     = head_hidden_dim,
            bottleneck_dim = head_bottleneck_dim,
            nlayers        = head_nlayers,
        )
        student_ibot_head = DINOHead(  # type: ignore[no-untyped-call]
            in_dim         = embed_dim,
            out_dim        = resolved_ibot_out_dim,
            hidden_dim     = head_hidden_dim,
            bottleneck_dim = head_bottleneck_dim,
            nlayers        = head_nlayers,
        )
        student_dino_head.init_weights()
        student_ibot_head.init_weights()

        self.student = nn.ModuleDict(
            {
                "backbone": student_backbone,
                "dino_head": student_dino_head,
                "ibot_head": student_ibot_head,
            }
        )

        if teacher_backbone is None:
            resolved_teacher_backbone = copy.deepcopy(student_backbone)
        else:
            _validate_single_channel_backbone(teacher_backbone, "teacher_backbone")
            resolved_teacher_backbone = teacher_backbone

        teacher_dino_head = DINOHead(  # type: ignore[no-untyped-call]
            in_dim         = embed_dim,
            out_dim        = out_dim,
            hidden_dim     = head_hidden_dim,
            bottleneck_dim = head_bottleneck_dim,
            nlayers        = head_nlayers,
        )
        teacher_ibot_head = DINOHead(  # type: ignore[no-untyped-call]
            in_dim         = embed_dim,
            out_dim        = resolved_ibot_out_dim,
            hidden_dim     = head_hidden_dim,
            bottleneck_dim = head_bottleneck_dim,
            nlayers        = head_nlayers,
        )
        self.teacher = nn.ModuleDict(
            {
                "backbone": resolved_teacher_backbone,
                "dino_head": teacher_dino_head,
                "ibot_head": teacher_ibot_head,
            }
        )
        if teacher_backbone is None:
            self.teacher.load_state_dict(self.student.state_dict(), strict=True)
        else:
            self.teacher["dino_head"].load_state_dict(student_dino_head.state_dict(), strict=True)
            self.teacher["ibot_head"].load_state_dict(student_ibot_head.state_dict(), strict=True)
        self.teacher.requires_grad_(False)
        self.teacher.eval()

        self.dino_loss = DINOLoss(out_dim=out_dim, student_temp=student_temp, center_momentum=center_momentum)  # type: ignore[no-untyped-call]
        self.ibot_patch_loss = iBOTPatchLoss(  # type: ignore[no-untyped-call]
            patch_out_dim   = resolved_ibot_out_dim,
            student_temp    = student_temp,
            center_momentum = center_momentum,
        )
        self.koleo_loss = KoLeoLoss()  # type: ignore[no-untyped-call]
        self.dino_loss.init_weights()
        self.ibot_patch_loss.init_weights()

        self.global_crops_number : int   = global_crops_number
        self.dino_loss_weight    : float = dino_loss_weight
        self.ibot_loss_weight    : float = ibot_loss_weight
        self.koleo_loss_weight   : float = koleo_loss_weight

        self.gram_enabled     : bool  = gram_enabled
        self.gram_loss_weight : float = gram_loss_weight
        self.gram_start_step  : int   = gram_start_step
        self.gram_loss        : GramLoss | None
        self.gram_teacher     : DinoVisionTransformer | None
        if gram_enabled:
            self.gram_loss = GramLoss(  # type: ignore[no-untyped-call]
                apply_norm              = True,
                img_level               = True,
                remove_neg              = True,
                remove_only_teacher_neg = False,
            )
            if gram_teacher_backbone is None:
                self.gram_teacher = copy.deepcopy(resolved_teacher_backbone)
            else:
                _validate_single_channel_backbone(gram_teacher_backbone, "gram_teacher_backbone")
                self.gram_teacher = gram_teacher_backbone
            self.gram_teacher.requires_grad_(False)
            self.gram_teacher.eval()
        else:
            self.gram_loss    = None
            self.gram_teacher = None

        self.fino_enabled     : bool                     = fino_enabled
        self.fino_info_weight : float                    = fino_info_weight
        self.fino_adv_specs   : dict[str, FinoGuideSpec] = {}
        self.fino_info_specs  : dict[str, FinoGuideSpec] = {}
        self.fino_adv_heads  = nn.ModuleDict()
        self.fino_info_heads = nn.ModuleDict()
        if fino_enabled:
            seen_keys: set[str] = set()
            for spec in fino_adv_guides:
                if spec.mode != "adversarial":
                    raise ValueError(f"Expected adversarial FINO guide, received {spec.key!r} with mode={spec.mode!r}")
                if not spec.healthy_only:
                    raise ValueError(f"Adversarial FINO guide {spec.key!r} requires healthy_only=True")
                if spec.key in seen_keys:
                    raise ValueError(f"Duplicate FINO guide key: {spec.key!r}")
                seen_keys.add(spec.key)
                self.fino_adv_specs[spec.key] = spec
                self.fino_adv_heads[spec.key] = build_fino_head(spec, embed_dim)
            for spec in fino_info_guides:
                if spec.mode != "informative":
                    raise ValueError(f"Expected informative FINO guide, received {spec.key!r} with mode={spec.mode!r}")
                if spec.key in seen_keys:
                    raise ValueError(f"Duplicate FINO guide key: {spec.key!r}")
                seen_keys.add(spec.key)
                self.fino_info_specs[spec.key] = spec
                self.fino_info_heads[spec.key] = build_fino_head(spec, embed_dim)

    def _compute_teacher_outputs(
        self,
        teacher_global_crops: torch.Tensor,
        *,
        batch_size        : int,
        mask_indices_list : torch.Tensor,
        n_masked_patches  : torch.Tensor,
        teacher_temp      : float,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run the frozen EMA teacher strictly on clean global crops."""
        self.teacher.eval()
        with torch.no_grad():
            backbone_out = self.teacher["backbone"](teacher_global_crops, is_training=True)
            t_cls        = backbone_out["x_norm_clstoken"]
            t_patch      = backbone_out["x_norm_patchtokens"]
            cls_logits   = self.teacher["dino_head"](t_cls)

            with torch.autocast(device_type=teacher_global_crops.device.type, enabled=False):
                shifted_cls = _shift_teacher_logits_for_exp(cls_logits)
                cls_centered = cast(
                    torch.Tensor,
                    self.dino_loss.sinkhorn_knopp_teacher(shifted_cls, teacher_temp=teacher_temp),  # type: ignore[no-untyped-call]
                )
                cls_centered = cls_centered.reshape(self.global_crops_number, batch_size, *cls_centered.shape[1:])

                masked_patch_centered: torch.Tensor | None = None
                if int(mask_indices_list.numel()) > 0:
                    selected_patches        = torch.index_select(t_patch.flatten(0, 1), dim=0, index=mask_indices_list)
                    masked_patch_after_head = self.teacher["ibot_head"](selected_patches)
                    masked_patch_centered = _sinkhorn_knopp_ibot_guarded(
                        masked_patch_after_head,
                        teacher_temp     = teacher_temp,
                        n_masked_patches = n_masked_patches,
                    )
        return cls_centered, masked_patch_centered

    def _compute_student_outputs(
        self,
        global_crops      : torch.Tensor,
        local_crops       : torch.Tensor,
        masks             : torch.Tensor,
        mask_indices_list : torch.Tensor,
        *,
        batch_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Run the student strictly on corrupted global and local crops."""
        has_local = int(local_crops.shape[0]) > 0
        if has_local:
            global_out, local_out = self.student["backbone"](
                [global_crops, local_crops],
                masks       = [masks, None],
                is_training = True,
            )
            l_cls = local_out["x_norm_clstoken"]
        else:
            global_out = self.student["backbone"](global_crops, masks=masks, is_training=True)
            l_cls      = None

        g_cls   = cast(torch.Tensor, global_out["x_norm_clstoken"])
        g_patch = cast(torch.Tensor, global_out["x_norm_patchtokens"])

        if l_cls is not None:
            l_cls_tensor  = cast(torch.Tensor, l_cls)
            n_local_crops = int(l_cls_tensor.shape[0]) // batch_size
            combined      = torch.cat([g_cls, l_cls_tensor], dim=0)
            projected     = cast(torch.Tensor, self.student["dino_head"](combined))
            g_proj, l_proj = torch.split_with_sizes(
                projected,
                [int(g_cls.shape[0]), int(l_cls_tensor.shape[0])],
                dim=0,
            )
            g_cls_after = g_proj.reshape(self.global_crops_number, batch_size, *g_proj.shape[1:])
            l_cls_after: torch.Tensor | None = l_proj.reshape(n_local_crops, batch_size, *l_proj.shape[1:])
        else:
            g_cls_proj  = cast(torch.Tensor, self.student["dino_head"](g_cls))
            g_cls_after = g_cls_proj.reshape(self.global_crops_number, batch_size, *g_cls_proj.shape[1:])
            l_cls_after = None

        masked_patch_after: torch.Tensor | None = None
        if int(mask_indices_list.numel()) > 0:
            selected_student   = torch.index_select(g_patch.flatten(0, 1), dim=0, index=mask_indices_list)
            masked_patch_after = cast(torch.Tensor, self.student["ibot_head"](selected_student))

        return g_cls, g_patch, g_cls_after, l_cls_after, masked_patch_after

    def _compute_gram_loss(
        self,
        student_patches : torch.Tensor,
        gram_crops      : torch.Tensor,
        *,
        step                : int,
        student_global_size : tuple[int, int],
    ) -> torch.Tensor:
        """Compute fp32 Gram anchoring MSE between student and frozen Gram teacher patches."""
        if self.gram_loss is None or self.gram_teacher is None or step < self.gram_start_step:
            return student_patches.float().sum() * 0.0

        self.gram_teacher.eval()
        with torch.no_grad():
            gram_out     = self.gram_teacher(gram_crops, is_training=True)
            gram_patches = gram_out["x_norm_patchtokens"]

        if int(gram_patches.shape[1]) != int(student_patches.shape[1]):
            student_backbone = cast(DinoVisionTransformer, self.student["backbone"])
            patch_size       = int(student_backbone.patch_size)
            gram_h           = int(gram_crops.shape[2]) // patch_size
            gram_w           = int(gram_crops.shape[3]) // patch_size
            stud_h           = student_global_size[0] // patch_size
            stud_w           = student_global_size[1] // patch_size
            if int(gram_patches.shape[1]) != gram_h * gram_w:
                raise ValueError("Gram teacher patch count differs from crop grid dimensions")
            if int(student_patches.shape[1]) != stud_h * stud_w:
                raise ValueError("Student patch count differs from crop grid dimensions")
            gram_hw      = gram_patches.transpose(-2, -1).unflatten(-1, (gram_h, gram_w))
            gram_hw      = F.interpolate(gram_hw.float(), size=(stud_h, stud_w), mode="bicubic", align_corners=False)
            gram_patches = gram_hw.flatten(-2, -1).transpose(-2, -1)

        loss = cast(torch.Tensor, self.gram_loss(student_patches.float(), gram_patches.float(), img_level=True))
        return loss

    def _compute_fino_losses(
        self,
        global_student_cls : torch.Tensor,
        batch              : MriCollatedBatch,
        *,
        batch_size            : int,
        fino_lambda           : float,
        strict_finite_metrics : bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
        """Compute masked FINO adversarial and informative losses on global student CLS tokens."""
        zero_anchor   = global_student_cls.float().sum() * 0.0
        fino_adv_sum  = zero_anchor
        fino_info_sum = zero_anchor
        metrics: dict[str, float] = {"fino_lambda": float(fino_lambda)}

        is_path_global = _validate_and_repeat_batch_labels(
            batch["is_pathology"].to(device=global_student_cls.device),
            batch_size,
            self.global_crops_number,
            "is_pathology",
        )
        fino_labels = batch["fino_labels"]

        for key, spec in self.fino_adv_specs.items():
            if key not in fino_labels:
                raise KeyError(f"Missing FINO adversarial label tensor for key {key!r}")
            labels_global = _validate_and_repeat_batch_labels(
                fino_labels[key].to(device=global_student_cls.device),
                batch_size,
                self.global_crops_number,
                f"fino_labels[{key}]",
            )
            head = cast(MaskedClassifierHead | MaskedPrototypicalHead, self.fino_adv_heads[key])
            if isinstance(head, MaskedPrototypicalHead):
                head_loss, n_valid = head.forward_loss(
                    global_student_cls,
                    labels_global,
                    is_path_global,
                    update_prototypes = self.training,
                    lambd             = fino_lambda,
                    strict_finite     = strict_finite_metrics,
                )
            else:
                head_loss, n_valid = head.forward_loss(
                    global_student_cls,
                    labels_global,
                    is_path_global,
                    lambd         = fino_lambda,
                    strict_finite = strict_finite_metrics,
                )
            fino_adv_sum = fino_adv_sum + spec.loss_weight * head_loss
            metrics[f"fino_adv_{key}_loss"] = _to_finite_float(
                head_loss, f"fino_adv_{key}_loss", strict_finite=strict_finite_metrics
            )
            metrics[f"fino_adv_{key}_valid"] = float(n_valid)

        for key, spec in self.fino_info_specs.items():
            if key not in fino_labels:
                raise KeyError(f"Missing FINO informative label tensor for key {key!r}")
            labels_global = _validate_and_repeat_batch_labels(
                fino_labels[key].to(device=global_student_cls.device),
                batch_size,
                self.global_crops_number,
                f"fino_labels[{key}]",
            )
            head = cast(MaskedClassifierHead | MaskedPrototypicalHead, self.fino_info_heads[key])
            if isinstance(head, MaskedPrototypicalHead):
                head_loss, n_valid = head.forward_loss(
                    global_student_cls,
                    labels_global,
                    is_path_global,
                    update_prototypes = self.training,
                    strict_finite     = strict_finite_metrics,
                )
            else:
                head_loss, n_valid = head.forward_loss(
                    global_student_cls,
                    labels_global,
                    is_path_global,
                    strict_finite=strict_finite_metrics,
                )
            fino_info_sum = fino_info_sum + spec.loss_weight * head_loss
            metrics[f"fino_info_{key}_loss"] = _to_finite_float(
                head_loss, f"fino_info_{key}_loss", strict_finite=strict_finite_metrics
            )
            metrics[f"fino_info_{key}_valid"] = float(n_valid)

        metrics["fino_adv_loss"] = _to_finite_float(fino_adv_sum, "fino_adv_loss", strict_finite=strict_finite_metrics)
        metrics["fino_info_loss"] = _to_finite_float(
            fino_info_sum, "fino_info_loss", strict_finite=strict_finite_metrics
        )
        return fino_adv_sum, fino_info_sum, metrics

    def forward_loss(
        self,
        batch: MriCollatedBatch,
        *,
        step                  : int,
        teacher_temp          : float,
        fino_lambda           : float = 0.0,
        strict_finite_metrics : bool  = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute total weighted SSL loss and detached metrics without calling backward().

        Raises:
            ValueError: Step, temperatures, batch shapes, or resulting losses are invalid or non-finite.
        """
        if step < 0:
            raise ValueError(f"step must be >= 0, received {step}")
        _require_finite_scalar(teacher_temp, "teacher_temp")
        if teacher_temp <= 0.0:
            raise ValueError(f"teacher_temp must be > 0.0, received {teacher_temp}")
        _require_finite_scalar(fino_lambda, "fino_lambda")
        if fino_lambda < 0.0:
            raise ValueError(f"fino_lambda must be >= 0.0, received {fino_lambda}")

        teacher_global_crops = batch["collated_teacher_global_crops"]
        student_global_crops = batch["collated_global_crops"]
        student_local_crops  = batch["collated_local_crops"]
        masks                = batch["collated_masks"]
        mask_indices_list    = batch["mask_indices_list"]
        masks_weight         = batch["masks_weight"]
        n_masked_patches     = batch["n_masked_patches"]

        if teacher_global_crops.shape != student_global_crops.shape:
            raise ValueError(
                f"teacher global crops shape {tuple(teacher_global_crops.shape)} differs from "
                f"student global crops shape {tuple(student_global_crops.shape)}"
            )
        total_global = int(student_global_crops.shape[0])
        if total_global == 0 or total_global % self.global_crops_number != 0:
            raise ValueError(
                f"Global batch size {total_global} is not divisible by global_crops_number={self.global_crops_number}"
            )
        batch_size = total_global // self.global_crops_number
        if int(student_local_crops.shape[0]) > 0 and int(student_local_crops.shape[0]) % batch_size != 0:
            raise ValueError(
                f"Local crops count {int(student_local_crops.shape[0])} is not divisible by batch_size={batch_size}"
            )

        teacher_cls_centered, teacher_masked_patch_centered = self._compute_teacher_outputs(
            teacher_global_crops,
            batch_size        = batch_size,
            mask_indices_list = mask_indices_list,
            n_masked_patches  = n_masked_patches,
            teacher_temp      = teacher_temp,
        )
        g_cls, g_patch, g_cls_after, l_cls_after, masked_patch_after = self._compute_student_outputs(
            student_global_crops,
            student_local_crops,
            masks,
            mask_indices_list,
            batch_size=batch_size,
        )

        device_type = student_global_crops.device.type
        metrics: dict[str, float] = {}
        with torch.autocast(device_type=device_type, enabled=False):
            n_global = self.global_crops_number
            n_local  = 0 if l_cls_after is None else int(l_cls_after.shape[0])

            dino_global_terms = n_global * (n_global - 1) if n_global > 1 else 1
            dino_local_terms  = n_global * n_local
            dino_global_scale = dino_global_terms / (dino_global_terms + dino_local_terms)
            dino_local_scale  = dino_local_terms / (dino_global_terms + dino_local_terms)

            dino_global_loss = cast(
                torch.Tensor,
                self.dino_loss(
                    student_logits  = g_cls_after.float(),
                    teacher_probs   = teacher_cls_centered.float(),
                    ignore_diagonal = n_global > 1,
                ),
            )
            if l_cls_after is not None:
                dino_local_loss = cast(
                    torch.Tensor,
                    self.dino_loss(
                        student_logits = l_cls_after.float(),
                        teacher_probs  = teacher_cls_centered.float(),
                    ),
                )
            else:
                dino_local_loss = g_cls_after.float().sum() * 0.0

            total_loss = self.dino_loss_weight * (
                dino_global_scale * dino_global_loss + dino_local_scale * dino_local_loss
            )
            metrics["dino_global_loss"] = _to_finite_float(
                dino_global_loss, "dino_global_loss", strict_finite=strict_finite_metrics
            )
            metrics["dino_local_loss"] = _to_finite_float(
                dino_local_loss, "dino_local_loss", strict_finite=strict_finite_metrics
            )

            if masked_patch_after is not None and teacher_masked_patch_centered is not None:
                ibot_loss = cast(
                    torch.Tensor,
                    self.ibot_patch_loss.forward_masked(  # type: ignore[no-untyped-call]
                        masked_patch_after.float(),
                        teacher_masked_patch_centered.float(),
                        student_masks_flat = masks,
                        n_masked_patches   = int(mask_indices_list.shape[0]),
                        masks_weight       = masks_weight.float(),
                    ),
                )
            else:
                ibot_loss = g_patch.float().sum() * 0.0
            total_loss = total_loss + self.ibot_loss_weight * ibot_loss
            metrics["ibot_loss"] = _to_finite_float(ibot_loss, "ibot_loss", strict_finite=strict_finite_metrics)

            g_cls_fp32  = g_cls.float()
            g_cls_views = g_cls_fp32.reshape(n_global, batch_size, *g_cls_fp32.shape[1:])
            if batch_size >= _MIN_KOLEO_BATCH_SIZE:
                koleo_terms = [cast(torch.Tensor, self.koleo_loss(view_cls)) for view_cls in g_cls_views]
                koleo_loss  = torch.stack(koleo_terms).mean()
            else:
                koleo_loss = g_cls_views.sum() * 0.0
            total_loss = total_loss + self.koleo_loss_weight * float(n_global) * koleo_loss
            metrics["koleo_loss"] = _to_finite_float(koleo_loss, "koleo_loss", strict_finite=strict_finite_metrics)

            if self.gram_enabled:
                gram_crops_opt = batch["collated_gram_teacher_crops"]
                gram_crops     = teacher_global_crops if gram_crops_opt is None else gram_crops_opt
                gram_loss = self._compute_gram_loss(
                    g_patch,
                    gram_crops,
                    step                = step,
                    student_global_size = (int(student_global_crops.shape[2]), int(student_global_crops.shape[3])),
                )
                total_loss = total_loss + self.gram_loss_weight * gram_loss
                metrics["gram_loss"] = _to_finite_float(gram_loss, "gram_loss", strict_finite=strict_finite_metrics)

            if self.fino_enabled:
                fino_adv_loss, fino_info_loss, fino_metrics = self._compute_fino_losses(
                    g_cls.float(),
                    batch,
                    batch_size            = batch_size,
                    fino_lambda           = fino_lambda,
                    strict_finite_metrics = strict_finite_metrics,
                )
                total_loss = total_loss + fino_adv_loss + self.fino_info_weight * fino_info_loss
                metrics.update(fino_metrics)

            metrics["total_loss"] = _to_finite_float(total_loss, "total_loss", strict_finite=strict_finite_metrics)
            return total_loss, metrics

    @torch.no_grad()
    def update_ema(self, momentum: float) -> None:
        """Update frozen teacher parameters from student parameters via EMA lerp."""
        _require_finite_scalar(momentum, "momentum")
        if not (0.0 <= momentum <= 1.0):
            raise ValueError(f"momentum must lie in [0.0, 1.0], received {momentum}")
        for teacher_param, student_param in zip(self.teacher.parameters(), self.student.parameters(), strict=True):
            teacher_param.data.mul_(momentum).add_(student_param.data, alpha=1.0 - momentum)

    def load_student_from_teacher_checkpoint(self, checkpoint_path: Path, *, map_location: str = "cpu") -> None:
        """Load consolidated teacher weights into student and sync the frozen EMA teacher."""
        loaded   = _read_checkpoint_tensors(checkpoint_path, map_location)
        expected = self.student.state_dict()
        _validate_state_dict_keys_and_shapes(loaded, expected, f"student checkpoint {checkpoint_path}")

        patch_weight = loaded["backbone.patch_embed.proj.weight"]
        if int(patch_weight.shape[1]) != MRI_IN_CHANS:
            raise ValueError(
                f"Checkpoint patch_embed expects {int(patch_weight.shape[1])} channels, not {MRI_IN_CHANS}"
            )

        self.student.load_state_dict(loaded, strict=True)
        self.teacher.load_state_dict(self.student.state_dict(), strict=True)
        self.teacher.requires_grad_(False)
        self.teacher.eval()

    def load_gram_teacher_checkpoint(self, checkpoint_path: Path, *, map_location: str = "cpu") -> None:
        """Load frozen backbone weights into gram_teacher and disable gradients."""
        if self.gram_teacher is None:
            raise ValueError("gram_teacher is disabled; set gram_enabled=True before loading a checkpoint")

        raw_loaded = _read_checkpoint_tensors(checkpoint_path, map_location)
        backbone_state: dict[str, torch.Tensor] = {}
        for key, value in raw_loaded.items():
            if any(key.startswith(prefix) for prefix in _SKIP_GRAM_PREFIXES):
                continue
            if key.startswith(_BACKBONE_PREFIX):
                backbone_state[key.removeprefix(_BACKBONE_PREFIX)] = value
            else:
                backbone_state[key] = value

        expected = self.gram_teacher.state_dict()
        _validate_state_dict_keys_and_shapes(backbone_state, expected, f"gram_teacher checkpoint {checkpoint_path}")

        patch_weight = backbone_state["patch_embed.proj.weight"]
        if int(patch_weight.shape[1]) != MRI_IN_CHANS:
            raise ValueError(
                f"Gram checkpoint patch_embed expects {int(patch_weight.shape[1])} channels, not {MRI_IN_CHANS}"
            )

        self.gram_teacher.load_state_dict(backbone_state, strict=True)
        self.gram_teacher.requires_grad_(False)
        self.gram_teacher.eval()

    def export_teacher_state_dict(self) -> dict[str, torch.Tensor]:
        """Export detached CPU teacher backbone and head weights for checkpointing."""
        return {key: value.detach().cpu().clone() for key, value in self.teacher.state_dict().items()}

    def set_patch_embed_trainable(self, trainable: bool) -> int:
        """Toggle requires_grad on student.backbone.patch_embed parameters."""
        student_backbone = cast(DinoVisionTransformer, self.student["backbone"])
        return set_backbone_patch_embed_trainable(student_backbone, trainable)
