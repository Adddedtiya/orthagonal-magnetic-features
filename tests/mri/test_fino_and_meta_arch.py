"""Unit tests for masked FINO metadata heads and MRIGuidedSSLMetaArch."""

from __future__ import annotations

import math
from pathlib import Path
from typing import cast

import pytest
import torch

from dinov3.models.vision_transformer import DinoVisionTransformer
from dinov3.mri.collate import MriCollatedBatch
from dinov3.mri.constants import (
    ABSENT_LABEL_SENTINEL,
    FINO_DEFAULT_LAMBDA_MAX,
    MRI_IN_CHANS,
)
from dinov3.mri.fino_heads import (
    GradientScalingLayer,
    MaskedClassifierHead,
    MaskedPrototypicalHead,
    build_fino_head,
    compute_lambda,
    compute_valid_sample_mask,
)
from dinov3.mri.meta_arch import MRIGuidedSSLMetaArch
from dinov3.mri.schemas import FinoGuideSpec

_TINY_IMG_SIZE   = 128
_TINY_LOCAL_SIZE = 64
_TINY_PATCH_SIZE = 16
_TINY_EMBED_DIM  = 64
_TINY_DEPTH      = 2
_TINY_NUM_HEADS  = 4
_TINY_REGISTERS  = 4
_TINY_OUT_DIM    = 32
_TINY_HIDDEN_DIM = 64
_TINY_BOTTLE_DIM = 16
_TINY_NLAYERS    = 2


def _make_tiny_backbone(seed: int = 0) -> DinoVisionTransformer:
    """Create a tiny single-channel DinoVisionTransformer for fast CPU unit tests."""
    torch.manual_seed(seed)
    backbone = DinoVisionTransformer(
        img_size         = _TINY_IMG_SIZE,
        patch_size       = _TINY_PATCH_SIZE,
        in_chans         = MRI_IN_CHANS,
        embed_dim        = _TINY_EMBED_DIM,
        depth            = _TINY_DEPTH,
        num_heads        = _TINY_NUM_HEADS,
        n_storage_tokens = _TINY_REGISTERS,
    )
    backbone.init_weights()  # type: ignore[no-untyped-call]  # upstream DinoVisionTransformer lacks return annotation
    return backbone


def _make_tiny_batch(
    *,
    batch_size           : int                            = 2,
    n_global             : int                            = 2,
    n_local              : int                            = 2,
    teacher_global       : torch.Tensor | None            = None,
    student_global       : torch.Tensor | None            = None,
    is_pathology         : torch.Tensor | None            = None,
    fino_labels          : dict[str, torch.Tensor] | None = None,
    include_gram_crops   : bool                           = False,
    mask_first_n_patches : int                            = 8,
) -> MriCollatedBatch:
    """Construct a valid synthetic MriCollatedBatch matching collate_mri_batch shapes."""
    gen = torch.Generator().manual_seed(123)
    if teacher_global is None:
        teacher_global = torch.randn(
            (n_global * batch_size, MRI_IN_CHANS, _TINY_IMG_SIZE, _TINY_IMG_SIZE),
            generator=gen,
        )
    if student_global is None:
        student_global = torch.randn(
            (n_global * batch_size, MRI_IN_CHANS, _TINY_IMG_SIZE, _TINY_IMG_SIZE),
            generator=gen,
        )
    if n_local > 0:
        local_crops = torch.randn(
            (n_local * batch_size, MRI_IN_CHANS, _TINY_LOCAL_SIZE, _TINY_LOCAL_SIZE),
            generator=gen,
        )
    else:
        local_crops = torch.empty((0, MRI_IN_CHANS, 0, 0), dtype=torch.float32)

    grid_dim   = _TINY_IMG_SIZE // _TINY_PATCH_SIZE
    n_patches  = grid_dim * grid_dim
    total_view = n_global * batch_size
    masks      = torch.zeros((total_view, n_patches), dtype=torch.bool)
    if mask_first_n_patches > 0:
        masks[:, :mask_first_n_patches] = True

    mask_indices = masks.flatten().nonzero().flatten().to(torch.int64)
    inv_counts   = (1.0 / masks.sum(dim=-1).clamp(min=1.0)).to(torch.float32)
    masks_weight = inv_counts.unsqueeze(-1).expand_as(masks)[masks]

    path_flags = torch.zeros((batch_size,), dtype=torch.bool) if is_pathology is None else is_pathology
    gram_crops = teacher_global.clone() if include_gram_crops else None
    labels_map = {} if fino_labels is None else fino_labels

    return MriCollatedBatch(
        collated_teacher_global_crops = teacher_global,
        collated_global_crops         = student_global,
        collated_local_crops          = local_crops,
        collated_gram_teacher_crops   = gram_crops,
        collated_masks                = masks,
        mask_indices_list             = mask_indices,
        masks_weight                  = masks_weight,
        upperbound                    = int(mask_indices.numel()),
        n_masked_patches              = torch.full((1,), fill_value=int(mask_indices.numel()), dtype=torch.int64),
        is_pathology                  = path_flags,
        is_adc                        = torch.zeros((batch_size,), dtype=torch.bool),
        fino_labels                   = labels_map,
    )


def _make_meta_arch(
    *,
    seed             : int                       = 0,
    gram_enabled     : bool                      = False,
    gram_start_step  : int                       = 0,
    fino_enabled     : bool                      = False,
    fino_adv_guides  : tuple[FinoGuideSpec, ...] = (),
    fino_info_guides : tuple[FinoGuideSpec, ...] = (),
) -> MRIGuidedSSLMetaArch:
    """Create a tiny MRIGuidedSSLMetaArch configured for fast CPU tests."""
    return MRIGuidedSSLMetaArch(
        student_backbone    = _make_tiny_backbone(seed=seed),
        out_dim             = _TINY_OUT_DIM,
        head_hidden_dim     = _TINY_HIDDEN_DIM,
        head_bottleneck_dim = _TINY_BOTTLE_DIM,
        head_nlayers        = _TINY_NLAYERS,
        gram_enabled        = gram_enabled,
        gram_start_step     = gram_start_step,
        fino_enabled        = fino_enabled,
        fino_adv_guides     = fino_adv_guides,
        fino_info_guides    = fino_info_guides,
    )


def test_gradient_scaling_layer_identity_and_reversal() -> None:
    """Validate identity forward pass and -lambd / 0.0 backward gradient scaling."""
    layer  = GradientScalingLayer()
    inputs = torch.randn(4, 8, requires_grad=True)
    out    = layer(inputs, lambd=0.25)
    assert torch.equal(out, inputs)

    upstream = torch.randn_like(out)
    out.backward(upstream)
    assert inputs.grad is not None
    assert torch.allclose(inputs.grad, -0.25 * upstream)

    zero_inputs = torch.randn(4, 8, requires_grad=True)
    zero_out    = layer(zero_inputs, lambd=0.0)
    zero_out.backward(torch.ones_like(zero_out))
    assert zero_inputs.grad is not None
    assert bool(torch.equal(zero_inputs.grad, torch.zeros_like(zero_inputs)))

    with pytest.raises(ValueError):
        layer(zero_inputs, lambd=-0.1)
    with pytest.raises(ValueError):
        layer(zero_inputs, lambd=float("nan"))


def test_compute_lambda_monotonic_bounded_ramp() -> None:
    """Validate warmup zeroing, monotonicity, finiteness, and upper bound of compute_lambda."""
    total_steps = 100
    warmup_frac = 0.1
    values = [
        compute_lambda(step, total_steps, lambda_max=FINO_DEFAULT_LAMBDA_MAX, warmup_frac=warmup_frac)
        for step in range(total_steps + 1)
    ]

    assert all(math.isfinite(val) for val in values)
    assert all(0.0 <= val <= FINO_DEFAULT_LAMBDA_MAX for val in values)
    assert all(values[idx] == 0.0 for idx in range(11))
    assert values[-1] == pytest.approx(FINO_DEFAULT_LAMBDA_MAX)
    assert all(values[idx] <= values[idx + 1] for idx in range(total_steps))
    assert values[50] > 0.0
    assert values[80] > values[50]
    assert compute_lambda(50, total_steps, lambda_max=0.0) == 0.0


def test_masked_classifier_doc06_pathology_and_absent_masking() -> None:
    """Enforce zero loss and exact zero gradients on pathology and absent-label rows."""
    torch.manual_seed(7)
    adv_head = MaskedClassifierHead(embed_dim=16, num_classes=3, mode="adversarial", healthy_only=True, hidden_dim=8)
    ref_head = MaskedClassifierHead(embed_dim=16, num_classes=3, mode="informative", healthy_only=True, hidden_dim=8)
    ref_head.classifier.load_state_dict(adv_head.classifier.state_dict())

    # All pathology -> exact 0.0 loss and exact 0.0 input gradient.
    feats_path = torch.randn(3, 16, requires_grad=True)
    labels_all = torch.tensor([0, 1, 2], dtype=torch.int64)
    is_path    = torch.tensor([True, True, True], dtype=torch.bool)
    loss_p, valid_p = adv_head.forward_loss(feats_path, labels_all, is_path, lambd=0.5)
    assert valid_p == 0
    assert float(loss_p.item()) == 0.0
    loss_p.backward()  # type: ignore[no-untyped-call]
    assert feats_path.grad is not None
    assert bool(torch.equal(feats_path.grad, torch.zeros_like(feats_path)))

    # All absent sentinel -> exact 0.0 loss and exact 0.0 input gradient.
    feats_abs  = torch.randn(3, 16, requires_grad=True)
    labels_abs = torch.full((3,), fill_value=ABSENT_LABEL_SENTINEL, dtype=torch.int64)
    is_healthy = torch.zeros((3,), dtype=torch.bool)
    loss_a, valid_a = adv_head.forward_loss(feats_abs, labels_abs, is_healthy, lambd=0.5)
    assert valid_a == 0
    assert float(loss_a.item()) == 0.0
    loss_a.backward()  # type: ignore[no-untyped-call]
    assert feats_abs.grad is not None
    assert bool(torch.equal(feats_abs.grad, torch.zeros_like(feats_abs)))

    # Mixed batch: [healthy_valid, pathology_valid, healthy_absent].
    base_feats   = torch.randn(3, 16)
    feats_adv    = base_feats.clone().requires_grad_(True)
    feats_ref    = base_feats.clone().requires_grad_(True)
    mixed_labels = torch.tensor([1, 2, ABSENT_LABEL_SENTINEL], dtype=torch.int64)
    mixed_path   = torch.tensor([False, True, False], dtype=torch.bool)
    lambd        = 0.4

    loss_adv, valid_adv = adv_head.forward_loss(feats_adv, mixed_labels, mixed_path, lambd=lambd)
    loss_ref, valid_ref = ref_head.forward_loss(feats_ref, mixed_labels, mixed_path)
    assert valid_adv == 1
    assert valid_ref == 1
    loss_adv.backward()  # type: ignore[no-untyped-call]
    loss_ref.backward()  # type: ignore[no-untyped-call]

    assert feats_adv.grad is not None and feats_ref.grad is not None
    # Exact zero gradient on pathology_valid (row 1) and healthy_absent (row 2).
    assert bool(torch.equal(feats_adv.grad[1], torch.zeros(16)))
    assert bool(torch.equal(feats_adv.grad[2], torch.zeros(16)))
    # Non-zero sign-reversed gradient on healthy_valid (row 0).
    assert float(feats_adv.grad[0].abs().sum().item()) > 0.0
    assert torch.allclose(feats_adv.grad[0], -lambd * feats_ref.grad[0], atol=1e-6)

    # Zero lambda gives exact 0.0 gradient even on healthy_valid row.
    feats_zero = base_feats.clone().requires_grad_(True)
    loss_z, _ = adv_head.forward_loss(feats_zero, mixed_labels, mixed_path, lambd=0.0)
    loss_z.backward()  # type: ignore[no-untyped-call]
    assert feats_zero.grad is not None
    assert bool(torch.equal(feats_zero.grad, torch.zeros_like(feats_zero)))

    with pytest.raises(ValueError):
        MaskedClassifierHead(embed_dim=16, num_classes=3, mode="adversarial", healthy_only=False)
    with pytest.raises(ValueError):
        compute_valid_sample_mask(torch.tensor([-2], dtype=torch.int64), torch.tensor([False]), healthy_only=True)


def test_masked_prototypical_head_excludes_invalid_and_keeps_prototypes() -> None:
    """Exclude absent and pathology samples from prototypical loss and EMA prototype updates."""
    torch.manual_seed(11)
    spec = FinoGuideSpec(
        key          = "plane",
        num_classes  = 3,
        mode         = "informative",
        loss_weight  = 1.0,
        healthy_only = True,
        head_type    = "prototypical",
    )
    head = build_fino_head(spec, embed_dim=16)
    assert isinstance(head, MaskedPrototypicalHead)

    init_protos = head.prototypes.clone()
    init_counts = head.prototype_counts.clone()

    # All-invalid batch still invokes _update_prototypes for DDP sync and leaves prototypes unchanged.
    update_calls = 0
    orig_update  = head._update_prototypes

    def _spy_update(projected: torch.Tensor, valid_labels: torch.Tensor, *, device: torch.device) -> None:
        nonlocal update_calls
        update_calls += 1
        orig_update(projected, valid_labels, device=device)

    head._update_prototypes = _spy_update  # type: ignore[method-assign]
    feats_invalid           = torch.randn(2, 16, requires_grad=True)
    labels_invalid          = torch.tensor([0, ABSENT_LABEL_SENTINEL], dtype=torch.int64)
    path_invalid            = torch.tensor([True, False], dtype=torch.bool)
    loss_inv, n_inv = head.forward_loss(feats_invalid, labels_invalid, path_invalid, update_prototypes=True)
    assert update_calls == 1
    assert n_inv == 0
    assert float(loss_inv.item()) == 0.0
    loss_inv.backward()  # type: ignore[no-untyped-call]
    assert feats_invalid.grad is not None
    assert bool(torch.equal(feats_invalid.grad, torch.zeros_like(feats_invalid)))
    assert bool(torch.equal(head.prototypes, init_protos))
    assert bool(torch.equal(head.prototype_counts, init_counts))
    head._update_prototypes = orig_update  # type: ignore[method-assign]

    # Mixed batch updates only class 1 (the sole healthy labeled row).
    feats_mix  = torch.randn(3, 16, requires_grad=True)
    labels_mix = torch.tensor([1, 2, ABSENT_LABEL_SENTINEL], dtype=torch.int64)
    path_mix   = torch.tensor([False, True, False], dtype=torch.bool)
    loss_mix, n_mix = head.forward_loss(feats_mix, labels_mix, path_mix, update_prototypes=True)
    assert n_mix == 1
    assert math.isfinite(float(loss_mix.item()))
    loss_mix.backward()  # type: ignore[no-untyped-call]
    assert feats_mix.grad is not None
    assert bool(torch.equal(feats_mix.grad[1], torch.zeros(16)))
    assert bool(torch.equal(feats_mix.grad[2], torch.zeros(16)))
    assert float(feats_mix.grad[0].abs().sum().item()) > 0.0
    assert head.prototype_counts.tolist() == [0, 1, 0]
    assert bool(torch.equal(head.prototypes[0], init_protos[0]))
    assert bool(torch.equal(head.prototypes[2], init_protos[2]))


def test_meta_arch_phase1_forward_backward_and_ema() -> None:
    """Validate Phase 1 DINO+iBOT+KoLeo loss, frozen teacher, EMA update, and patch_embed toggle."""
    meta  = _make_meta_arch(seed=1, gram_enabled=False, fino_enabled=False)
    batch = _make_tiny_batch(batch_size=2, n_global=2, n_local=2)

    assert all(not param.requires_grad for param in meta.teacher.parameters())
    teacher_snapshot = {key: val.clone() for key, val in meta.teacher.state_dict().items()}

    loss, metrics = meta.forward_loss(batch, step=0, teacher_temp=0.04)
    assert bool(torch.isfinite(loss))
    assert all(math.isfinite(val) for val in metrics.values())
    assert "dino_global_loss" in metrics
    assert "dino_local_loss" in metrics
    assert "ibot_loss" in metrics
    assert "koleo_loss" in metrics
    assert "total_loss" in metrics

    loss.backward()  # type: ignore[no-untyped-call]
    has_student_grad = any(param.grad is not None for param in meta.student.parameters())
    assert has_student_grad
    assert all(param.grad is None for param in meta.teacher.parameters())

    # Perturb student weights so EMA produces a measurable update.
    with torch.no_grad():
        for param in meta.student.parameters():
            param.add_(0.05)

    meta.update_ema(0.5)
    changed = 0
    for key, val in meta.teacher.state_dict().items():
        if not torch.equal(val, teacher_snapshot[key]):
            changed += 1
    assert changed > 0

    toggled = meta.set_patch_embed_trainable(False)
    assert toggled > 0
    student_bb = cast(DinoVisionTransformer, meta.student["backbone"])
    assert all(not param.requires_grad for param in student_bb.patch_embed.parameters())
    meta.set_patch_embed_trainable(True)
    assert all(param.requires_grad for param in student_bb.patch_embed.parameters())


def test_meta_arch_clean_teacher_corrupted_student_routing() -> None:
    """Prove via forward hooks that teacher sees clean crops and student sees corrupted crops."""
    meta           = _make_meta_arch(seed=2)
    clean_global   = torch.full((4, MRI_IN_CHANS, _TINY_IMG_SIZE, _TINY_IMG_SIZE), fill_value=0.25)
    corrupt_global = torch.full((4, MRI_IN_CHANS, _TINY_IMG_SIZE, _TINY_IMG_SIZE), fill_value=-0.75)
    batch = _make_tiny_batch(
        batch_size     = 2,
        n_global       = 2,
        n_local        = 2,
        teacher_global = clean_global,
        student_global = corrupt_global,
    )

    teacher_seen : list[torch.Tensor] = []
    student_seen : list[torch.Tensor] = []

    def _teacher_hook(_module: torch.nn.Module, args: tuple[object, ...]) -> None:
        tensor = args[0]
        assert isinstance(tensor, torch.Tensor)
        teacher_seen.append(tensor.detach().clone())

    def _student_hook(_module: torch.nn.Module, args: tuple[object, ...]) -> None:
        first = args[0]
        if isinstance(first, list):
            tensor = first[0]
        else:
            tensor = first
        assert isinstance(tensor, torch.Tensor)
        student_seen.append(tensor.detach().clone())

    h_t = meta.teacher["backbone"].register_forward_pre_hook(_teacher_hook)
    h_s = meta.student["backbone"].register_forward_pre_hook(_student_hook)
    try:
        loss, _ = meta.forward_loss(batch, step=0, teacher_temp=0.04)
        assert bool(torch.isfinite(loss))
    finally:
        h_t.remove()
        h_s.remove()

    assert len(teacher_seen) == 1
    assert len(student_seen) == 1
    assert bool(torch.equal(teacher_seen[0], clean_global))
    assert bool(torch.equal(student_seen[0], corrupt_global))
    assert not bool(torch.equal(teacher_seen[0], student_seen[0]))


def test_meta_arch_phase2_gram_anchoring_frozen() -> None:
    """Validate Gram loss is positive when student diverges and gram_teacher stays frozen."""
    meta = _make_meta_arch(seed=3, gram_enabled=True, gram_start_step=2)
    assert meta.gram_teacher is not None
    assert all(not param.requires_grad for param in meta.gram_teacher.parameters())

    gram_snapshot = {key: val.clone() for key, val in meta.gram_teacher.state_dict().items()}
    with torch.no_grad():
        for param in meta.student["backbone"].parameters():
            param.add_(0.1 * torch.randn_like(param))

    batch = _make_tiny_batch(batch_size=2, n_global=2, n_local=2, include_gram_crops=True)

    # Before gram_start_step, gram_loss is exact 0.0.
    _, early_metrics = meta.forward_loss(batch, step=1, teacher_temp=0.04)
    assert early_metrics["gram_loss"] == 0.0

    # At gram_start_step, gram_loss is strictly positive and gram_teacher stays untouched.
    loss, metrics = meta.forward_loss(batch, step=2, teacher_temp=0.04)
    assert metrics["gram_loss"] > 0.0
    loss.backward()  # type: ignore[no-untyped-call]
    meta.update_ema(0.5)

    for key, val in meta.gram_teacher.state_dict().items():
        assert bool(torch.equal(val, gram_snapshot[key]))
    assert all(param.grad is None for param in meta.gram_teacher.parameters())


def test_meta_arch_phase3_fino_metrics_and_zero_pathology_grad() -> None:
    """Validate Phase 3 Gram+FINO metrics and exact zero pathology GRL gradient across views."""
    adv_spec = FinoGuideSpec(
        key          = "manufacturer_clean",
        num_classes  = 3,
        mode         = "adversarial",
        loss_weight  = 1.0,
        healthy_only = True,
        head_type    = "classifier",
    )
    seq_spec = FinoGuideSpec(
        key          = "seq",
        num_classes  = 3,
        mode         = "informative",
        loss_weight  = 0.5,
        healthy_only = True,
        head_type    = "classifier",
    )
    plane_spec = FinoGuideSpec(
        key          = "plane",
        num_classes  = 3,
        mode         = "informative",
        loss_weight  = 0.5,
        healthy_only = True,
        head_type    = "prototypical",
    )
    meta = _make_meta_arch(
        seed             = 4,
        gram_enabled     = True,
        gram_start_step  = 0,
        fino_enabled     = True,
        fino_adv_guides  = (adv_spec,),
        fino_info_guides = (seq_spec, plane_spec),
    )

    is_pathology = torch.tensor([False, True], dtype=torch.bool)
    fino_labels = {
        "manufacturer_clean": torch.tensor([0, 2], dtype=torch.int64),
        "seq": torch.tensor([1, 0], dtype=torch.int64),
        "plane": torch.tensor([2, 1], dtype=torch.int64),
    }
    batch = _make_tiny_batch(
        batch_size         = 2,
        n_global           = 2,
        n_local            = 2,
        is_pathology       = is_pathology,
        fino_labels        = fino_labels,
        include_gram_crops = True,
    )

    loss, metrics = meta.forward_loss(batch, step=0, teacher_temp=0.04, fino_lambda=0.2)
    assert bool(torch.isfinite(loss))
    assert "fino_adv_loss" in metrics
    assert "fino_info_loss" in metrics
    assert metrics["fino_adv_manufacturer_clean_valid"] == 2.0
    assert metrics["fino_info_seq_valid"] == 2.0
    assert metrics["fino_info_plane_valid"] == 2.0
    assert math.isfinite(metrics["fino_adv_loss"])
    assert math.isfinite(metrics["fino_info_loss"])
    loss.backward()  # type: ignore[no-untyped-call]

    # Isolate the adversarial FINO loss helper to prove zero gradient on both global views of sample 1.
    global_cls = torch.randn(4, _TINY_EMBED_DIM, requires_grad=True)
    adv_loss, _, _ = meta._compute_fino_losses(global_cls, batch, batch_size=2, fino_lambda=0.2)
    adv_loss.backward()  # type: ignore[no-untyped-call]
    assert global_cls.grad is not None
    # Sample 1 occupies indices 1 (view 0) and 3 (view 1) in view-major layout.
    assert bool(torch.equal(global_cls.grad[1], torch.zeros(_TINY_EMBED_DIM)))
    assert bool(torch.equal(global_cls.grad[3], torch.zeros(_TINY_EMBED_DIM)))
    assert float(global_cls.grad[0].abs().sum().item()) > 0.0
    assert float(global_cls.grad[2].abs().sum().item()) > 0.0


def test_meta_arch_checkpoint_round_trip(tmp_path: Path) -> None:
    """Save teacher state dict and reload into student and frozen gram_teacher cleanly."""
    source_meta = _make_meta_arch(seed=5, gram_enabled=False)
    ckpt_path   = tmp_path / "teacher_state.pt"
    exported    = source_meta.export_teacher_state_dict()
    torch.save(exported, ckpt_path)

    target_meta = _make_meta_arch(seed=99, gram_enabled=True)
    target_meta.load_student_from_teacher_checkpoint(ckpt_path)
    target_meta.load_gram_teacher_checkpoint(ckpt_path)

    for key, src_val in exported.items():
        assert bool(torch.equal(target_meta.student.state_dict()[key], src_val))
        assert bool(torch.equal(target_meta.teacher.state_dict()[key], src_val))
    assert all(not param.requires_grad for param in target_meta.teacher.parameters())

    assert target_meta.gram_teacher is not None
    for key, val in target_meta.gram_teacher.state_dict().items():
        assert bool(torch.equal(val, exported[f"backbone.{key}"]))
    assert all(not param.requires_grad for param in target_meta.gram_teacher.parameters())
