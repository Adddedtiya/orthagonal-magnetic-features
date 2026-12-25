"""Batch collation and narrowed iBOT patch masking for MRI DINOv3 training."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Final, TypedDict

import numpy as np
import torch
from numpy.typing import NDArray

from dinov3.mri.augmentations import MriAugmentedSample
from dinov3.mri.constants import (
    IBOT_MASK_PROB,
    IBOT_MASK_RATIO_MAX,
    IBOT_MASK_RATIO_MIN,
    MRI_IN_CHANS,
    MRI_PATCH_SIZE,
)
from dinov3.mri.schemas import MetadataVocab, SliceMetadata

# Block masking geometry matching upstream dinov3/data/masking.py (2026-12-25)
_MASK_MIN_PATCHES  : Final[int]   = 4
_MASK_MIN_ASPECT   : Final[float] = 0.3
_MASK_MAX_ATTEMPTS : Final[int]   = 10


class MriCollatedBatch(TypedDict):
    """Describe one collated MRI DINOv3 batch preserving clean teacher views."""

    collated_teacher_global_crops : torch.Tensor
    collated_global_crops         : torch.Tensor
    collated_local_crops          : torch.Tensor
    collated_gram_teacher_crops   : torch.Tensor | None
    collated_masks                : torch.Tensor
    mask_indices_list             : torch.Tensor
    masks_weight                  : torch.Tensor
    upperbound                    : int
    n_masked_patches              : torch.Tensor
    is_pathology                  : torch.Tensor
    is_adc                        : torch.Tensor
    fino_labels                   : dict[str, torch.Tensor]


def _extract_metadata_field(metadata: SliceMetadata, key: str) -> str | None:
    """Return one string or optional-string field from SliceMetadata."""
    match key:
        case "seq":
            return metadata.seq
        case "plane":
            return metadata.plane
        case "cohort":
            return metadata.cohort
        case "sub_cohort":
            return metadata.sub_cohort
        case "subject_id":
            return metadata.subject_id
        case "norm_mode":
            return metadata.norm_mode
        case "manufacturer_clean":
            return metadata.manufacturer_clean
        case "field_strength_bucket":
            return metadata.field_strength_bucket
        case "age_bucket":
            return metadata.age_bucket
        case "sex_clean":
            return metadata.sex_clean
        case _:
            raise ValueError(f"Unsupported FINO metadata key: {key!r}")


def _place_mask_block(
    mask             : NDArray[np.bool_],
    max_mask_patches : int,
    rng              : np.random.Generator,
) -> int:
    """Insert one random rectangular block into mask and return the added patch count."""
    height, width = mask.shape
    if max_mask_patches < _MASK_MIN_PATCHES:
        return 0

    log_min = math.log(_MASK_MIN_ASPECT)
    log_max = math.log(1.0 / _MASK_MIN_ASPECT)
    for _ in range(_MASK_MAX_ATTEMPTS):
        target_area  = float(rng.uniform(_MASK_MIN_PATCHES, max_mask_patches))
        aspect_ratio = math.exp(float(rng.uniform(log_min, log_max)))
        block_h      = round(math.sqrt(target_area * aspect_ratio))
        block_w      = round(math.sqrt(target_area / aspect_ratio))
        if 1 <= block_w < width and 1 <= block_h < height:
            top      = int(rng.integers(0, height - block_h + 1))
            left     = int(rng.integers(0, width - block_w + 1))
            region   = mask[top : top + block_h, left : left + block_w]
            existing = int(np.sum(region))
            added    = (block_h * block_w) - existing
            if 0 < added <= max_mask_patches:
                region[:, :] = True
                return added
    return 0


def _generate_block_mask(
    grid_h      : int,
    grid_w      : int,
    num_patches : int,
    rng         : np.random.Generator,
) -> NDArray[np.bool_]:
    """Generate a 2D boolean iBOT block mask with an explicit local random generator."""
    mask = np.zeros((grid_h, grid_w), dtype=bool)
    if num_patches <= 0:
        return mask

    total_cells = grid_h * grid_w
    target      = min(num_patches, total_cells)
    masked_now  = 0
    while masked_now < target:
        remaining = target - masked_now
        added     = _place_mask_block(mask, remaining, rng)
        if added == 0:
            break
        masked_now += added

    deficit = target - int(np.sum(mask))
    if deficit > 0:
        flat       = mask.reshape(-1)
        candidates = np.flatnonzero(~flat)
        selected   = rng.choice(candidates, size=deficit, replace=False)
        flat[selected] = True
    return mask


def _compute_mask_targets(
    n_patches        : int,
    n_samples_masked : int,
    mask_ratio_tuple : tuple[float, float],
) -> list[int]:
    """Compute per-view masked patch counts bounded inside mask_ratio_tuple."""
    if n_samples_masked == 0:
        return []

    ratio_min, ratio_max = mask_ratio_tuple
    min_count = math.ceil(n_patches * ratio_min)
    max_count = math.floor(n_patches * ratio_max)
    lin_probs = np.linspace(ratio_min, ratio_max, n_samples_masked + 1, dtype=np.float64)

    targets: list[int] = []
    for idx in range(n_samples_masked):
        raw_count = round(float(n_patches) * float(lin_probs[idx + 1]))
        if min_count <= max_count:
            bounded = max(min_count, min(max_count, raw_count))
        else:
            bounded = max(0, min(n_patches, raw_count))
        targets.append(bounded)
    return targets


def collate_mri_batch(
    samples: Sequence[MriAugmentedSample],
    *,
    patch_size       : int                  = MRI_PATCH_SIZE,
    mask_ratio_tuple : tuple[float, float]  = (IBOT_MASK_RATIO_MIN, IBOT_MASK_RATIO_MAX),
    mask_probability : float                = IBOT_MASK_PROB,
    vocab            : MetadataVocab | None = None,
    fino_keys        : Sequence[str]        = (),
    dtype            : torch.dtype          = torch.float32,
    seed             : int | None           = None,
    allow_unknown    : bool                 = False,
) -> MriCollatedBatch:
    """Collate augmented MRI slices with clean teacher views, iBOT masks, and FINO labels.

    Raises:
        ValueError: Input samples, shapes, mask parameters, or FINO arguments are invalid.
    """
    if not samples:
        raise ValueError("samples is empty")
    if patch_size <= 0:
        raise ValueError(f"patch_size must be positive, found {patch_size}")
    if not (math.isfinite(mask_ratio_tuple[0]) and math.isfinite(mask_ratio_tuple[1])):
        raise ValueError(f"mask_ratio_tuple contains non-finite values: {mask_ratio_tuple}")
    if not (0.0 <= mask_ratio_tuple[0] <= mask_ratio_tuple[1] <= 1.0):
        raise ValueError(f"mask_ratio_tuple must lie in [0, 1] with min <= max, found {mask_ratio_tuple}")
    if not math.isfinite(mask_probability) or not (0.0 <= mask_probability <= 1.0):
        raise ValueError(f"mask_probability must lie in [0, 1], found {mask_probability}")
    if fino_keys and vocab is None:
        raise ValueError("vocab is required when fino_keys is non-empty")

    first          = samples[0]
    n_global_crops = len(first.global_crops)
    n_local_crops  = len(first.local_crops)
    if n_global_crops < 1:
        raise ValueError("Each sample requires at least one global crop")
    if len(first.global_crops_teacher) != n_global_crops:
        raise ValueError("global_crops_teacher and global_crops lengths differ")

    global_shape = tuple(first.global_crops[0].shape)
    if len(global_shape) != 3 or global_shape[0] != MRI_IN_CHANS:
        raise ValueError(f"Expected global crop shape ({MRI_IN_CHANS}, H, W), found {global_shape}")
    global_h, global_w = int(global_shape[1]), int(global_shape[2])
    if global_h % patch_size != 0 or global_w % patch_size != 0:
        raise ValueError(f"Global crop HW ({global_h}, {global_w}) is not divisible by patch_size {patch_size}")

    has_gram = first.gram_teacher_crops is not None
    for idx, sample in enumerate(samples):
        if len(sample.global_crops) != n_global_crops or len(sample.global_crops_teacher) != n_global_crops:
            raise ValueError(f"Sample {idx} global crop count differs from sample 0")
        if len(sample.local_crops) != n_local_crops:
            raise ValueError(f"Sample {idx} local crop count differs from sample 0")
        if (sample.gram_teacher_crops is not None) != has_gram:
            raise ValueError(f"Sample {idx} gram_teacher_crops presence differs from sample 0")
        if sample.gram_teacher_crops is not None and len(sample.gram_teacher_crops) != n_global_crops:
            raise ValueError(f"Sample {idx} gram_teacher_crops count differs from n_global_crops")

    collated_teacher_global_crops = torch.stack(
        [sample.global_crops_teacher[crop_idx] for crop_idx in range(n_global_crops) for sample in samples]
    ).to(dtype)
    collated_global_crops = torch.stack(
        [sample.global_crops[crop_idx] for crop_idx in range(n_global_crops) for sample in samples]
    ).to(dtype)

    if n_local_crops > 0:
        collated_local_crops = torch.stack(
            [sample.local_crops[crop_idx] for crop_idx in range(n_local_crops) for sample in samples]
        ).to(dtype)
    else:
        collated_local_crops = torch.empty((0, MRI_IN_CHANS, 0, 0), dtype=dtype)

    collated_gram_teacher_crops: torch.Tensor | None = None
    if has_gram:
        gram_list: list[torch.Tensor] = []
        for crop_idx in range(n_global_crops):
            for sample in samples:
                if sample.gram_teacher_crops is None:
                    raise ValueError("Missing gram_teacher_crops inside batch")
                gram_list.append(sample.gram_teacher_crops[crop_idx])
        collated_gram_teacher_crops = torch.stack(gram_list).to(dtype)

    grid_h           = global_h // patch_size
    grid_w           = global_w // patch_size
    n_patches        = grid_h * grid_w
    total_views      = n_global_crops * len(samples)
    n_samples_masked = int(total_views * mask_probability)
    rng              = np.random.default_rng(seed)

    targets    = _compute_mask_targets(n_patches, n_samples_masked, mask_ratio_tuple)
    upperbound = sum(targets)
    masks_list: list[torch.Tensor] = []
    for target_count in targets:
        masks_list.append(torch.from_numpy(_generate_block_mask(grid_h, grid_w, target_count, rng)))
    for _ in range(n_samples_masked, total_views):
        masks_list.append(torch.zeros((grid_h, grid_w), dtype=torch.bool))

    perm           = rng.permutation(total_views)
    shuffled_masks = [masks_list[int(idx)] for idx in perm]
    collated_masks = torch.stack(shuffled_masks).flatten(1)
    mask_indices   = collated_masks.flatten().nonzero().flatten().to(torch.int64)
    inv_counts     = (1.0 / collated_masks.sum(dim=-1).clamp(min=1.0)).to(torch.float32)
    masks_weight   = inv_counts.unsqueeze(-1).expand_as(collated_masks)[collated_masks]

    is_pathology = torch.tensor([sample.metadata.is_pathology for sample in samples], dtype=torch.bool)
    is_adc       = torch.tensor([sample.metadata.is_adc for sample in samples], dtype=torch.bool)

    fino_labels: dict[str, torch.Tensor] = {}
    if fino_keys:
        assert vocab is not None
        for key in fino_keys:
            encoded = [
                vocab.encode(key, _extract_metadata_field(sample.metadata, key), allow_unknown=allow_unknown)
                for sample in samples
            ]
            fino_labels[key] = torch.tensor(encoded, dtype=torch.int64)

    return MriCollatedBatch(
        collated_teacher_global_crops = collated_teacher_global_crops,
        collated_global_crops         = collated_global_crops,
        collated_local_crops          = collated_local_crops,
        collated_gram_teacher_crops   = collated_gram_teacher_crops,
        collated_masks                = collated_masks,
        mask_indices_list             = mask_indices,
        masks_weight                  = masks_weight,
        upperbound                    = upperbound,
        n_masked_patches              = torch.full((1,), fill_value=int(mask_indices.shape[0]), dtype=torch.int64),
        is_pathology                  = is_pathology,
        is_adc                        = is_adc,
        fino_labels                   = fino_labels,
    )
