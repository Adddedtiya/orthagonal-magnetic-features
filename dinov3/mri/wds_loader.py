"""Self-contained WebDataset sequence-balanced loader for uncompressed MRI shards."""

from __future__ import annotations

import io
import json
import math
import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, NoReturn

import cv2
import numpy as np
import torch
import webdataset as wds
from numpy.typing import NDArray
from PIL import Image, UnidentifiedImageError
from torch.utils.data import DataLoader

from dinov3.mri.constants import (
    ADC_INVERSE_CENTER,
    ADC_INVERSE_SCALE,
    EVAL_PROBE_SEED,
    NORM_MODE_ADC,
    NORM_MODE_ZSCORE,
    POOL_MIX_WEIGHTS,
    POOL_NAMES,
    POOL_SHARD_COUNTS,
    SHARD_DIVISOR,
    SIDECAR_KEYS,
    TOTAL_SHARDS,
    UINT16_MAX,
    VALID_NORM_MODES,
    ZSCORE_MIN,
    ZSCORE_SCALE,
)
from dinov3.mri.schemas import DecodedMriSample, MetadataVocab, SliceMetadata

_EXPECTED_2D_NDIM       : Final[int]            = 2
_BINARY_MASK_ZERO       : Final[int]            = 0
_BINARY_MASK_ONE        : Final[int]            = 1
_UINT16_PIL_MODE        : Final[str]            = "I;16"
_TAR_SUFFIX             : Final[str]            = ".tar"
_KEY_FIELD              : Final[str]            = "__key__"
_PNG_EXT                : Final[str]            = "png"
_JSON_EXT               : Final[str]            = "json"
_MASK_PNG_EXT           : Final[str]            = "mask.png"
_DEFAULT_SHUFFLE_BUFFER : Final[int]            = 256
_SINGLE_POOL_COUNT      : Final[int]            = 1
_MINIMUM_BATCH_SIZE     : Final[int]            = 1
_ZERO_WORKERS           : Final[int]            = 0
_POOL_SEED_STRIDE       : Final[int]            = 1009
_SIDECAR_KEY_SET        : Final[frozenset[str]] = frozenset(SIDECAR_KEYS)
_OPTIONAL_STR_KEYS: Final[frozenset[str]] = frozenset(
    {
        "manufacturer_clean",
        "field_strength_bucket",
        "age_bucket",
        "sex_clean",
    }
)


def _reject_json_constant(token: str) -> NoReturn:
    """Refuse non-standard NaN or Infinity tokens inside JSON payloads."""
    raise ValueError(f"JSON payload contains non-finite constant: {token}")


def _validate_norm_contract(*, norm_mode: str, is_adc: bool) -> None:
    """Validate that norm_mode is registered and matches the is_adc branch."""
    if norm_mode not in VALID_NORM_MODES:
        raise ValueError(f"Unknown norm_mode {norm_mode!r}; expected one of {sorted(VALID_NORM_MODES)}")
    expected_mode = NORM_MODE_ADC if is_adc else NORM_MODE_ZSCORE
    if norm_mode != expected_mode:
        raise ValueError(f"Mismatched (is_adc={is_adc}, norm_mode={norm_mode!r}); expected {expected_mode!r}")


def _require_mapping(value: object, context: str) -> dict[str, object]:
    """Narrow a parsed JSON value to a string-keyed dictionary."""
    if not isinstance(value, dict):
        raise TypeError(f"{context}: expected JSON object, found {type(value).__name__}")
    result: dict[str, object] = {}
    for raw_key, raw_val in value.items():
        if not isinstance(raw_key, str):
            raise TypeError(f"{context}: expected string key, found {type(raw_key).__name__}")
        result[raw_key] = raw_val
    return result


def _require_str(mapping: Mapping[str, object], key: str, context: str) -> str:
    """Read a required string value from a JSON mapping."""
    value = mapping[key]
    if not isinstance(value, str):
        raise TypeError(f"{context}.{key}: expected str, found {type(value).__name__}")
    return value


def _require_optional_str(mapping: Mapping[str, object], key: str, context: str) -> str | None:
    """Read an optional string value from a JSON mapping, preserving None strictly."""
    value = mapping[key]
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"{context}.{key}: expected str or null, found {type(value).__name__}")
    return value


def _require_bool(mapping: Mapping[str, object], key: str, context: str) -> bool:
    """Read a required boolean value from a JSON mapping."""
    value = mapping[key]
    if not isinstance(value, bool):
        raise TypeError(f"{context}.{key}: expected bool, found {type(value).__name__}")
    return value


def _require_non_bool_int(value: object, context: str) -> int:
    """Narrow a JSON value to a non-boolean integer."""
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{context}: expected int, found {type(value).__name__}")
    return value


def _require_finite_float(mapping: Mapping[str, object], key: str, context: str) -> float:
    """Read a required finite numeric value from a JSON mapping as float."""
    value = mapping[key]
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"{context}.{key}: expected number, found {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{context}.{key}: value is non-finite: {number}")
    return number


def decode_uint16_png_to_float32(png_bytes: bytes, *, norm_mode: str, is_adc: bool) -> NDArray[np.float32]:
    """Decode a 2D uint16 PNG slice into float32 model space matching magnetic-procesing.

    Raises:
        ValueError: Input bytes are empty, unreadable, non-2D, non-uint16, mismatched, or non-finite.
    """
    _validate_norm_contract(norm_mode=norm_mode, is_adc=is_adc)
    if not png_bytes:
        raise ValueError("Slice PNG byte buffer is empty")

    try:
        with Image.open(io.BytesIO(png_bytes)) as image:
            if image.mode != _UINT16_PIL_MODE:
                raise ValueError(f"Expected 16-bit grayscale PNG mode {_UINT16_PIL_MODE!r}, found {image.mode!r}")
            array_u16 = np.array(image, copy=True)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(f"Failed to decode uint16 slice PNG: {exc}") from exc

    if array_u16.ndim != _EXPECTED_2D_NDIM or array_u16.dtype != np.uint16 or array_u16.size == 0:
        raise ValueError(
            f"Expected non-empty 2D uint16 PNG array, found shape {array_u16.shape} and dtype {array_u16.dtype}"
        )

    unit = array_u16.astype(np.float32) / np.float32(UINT16_MAX)
    if is_adc:
        decoded = (unit - np.float32(ADC_INVERSE_CENTER)) / np.float32(ADC_INVERSE_SCALE)
    else:
        decoded = unit * np.float32(ZSCORE_SCALE) + np.float32(ZSCORE_MIN)

    result = np.asarray(decoded, dtype=np.float32)
    if not bool(np.all(np.isfinite(result))):
        raise ValueError("Decoded float32 slice contains non-finite values")
    return result


def decode_optional_mask_png(mask_bytes: bytes | None) -> NDArray[np.uint8] | None:
    """Decode an optional 2D binary uint8 mask PNG containing only {0, 1}.

    Raises:
        ValueError: Non-None bytes are empty, unreadable, non-2D, non-uint8, or contain values outside {0, 1}.
    """
    if mask_bytes is None:
        return None
    if not mask_bytes:
        raise ValueError("Mask PNG byte buffer is empty")

    try:
        with Image.open(io.BytesIO(mask_bytes)) as image:
            mask_u8 = np.array(image, copy=True)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(f"Failed to decode binary mask PNG: {exc}") from exc

    if mask_u8.ndim != _EXPECTED_2D_NDIM or mask_u8.dtype != np.uint8 or mask_u8.size == 0:
        raise ValueError(
            f"Expected non-empty 2D uint8 mask array, found shape {mask_u8.shape} and dtype {mask_u8.dtype}"
        )
    if not bool(np.all((mask_u8 == _BINARY_MASK_ZERO) | (mask_u8 == _BINARY_MASK_ONE))):
        raise ValueError("Decoded binary mask contains values outside {0, 1}")
    return np.asarray(mask_u8, dtype=np.uint8)


def parse_slice_sidecar_json(json_bytes: bytes) -> SliceMetadata:
    """Decode a strict UTF-8 JSON slice sidecar matching SliceSidecar keys.

    Raises:
        TypeError: A JSON field or root payload has an unexpected type.
        ValueError: Keys are missing or unknown, UTF-8/JSON fails, or numeric fields are invalid.
    """
    if not json_bytes:
        raise ValueError("Sidecar JSON byte buffer is empty")

    try:
        text    = json_bytes.decode("utf-8")
        payload = json.loads(text, parse_constant=_reject_json_constant)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Failed to parse sidecar JSON: {exc}") from exc

    context = "SliceSidecar"
    mapping = _require_mapping(payload, context)
    present = frozenset(mapping.keys())
    missing = _SIDECAR_KEY_SET - present
    if missing:
        raise ValueError(f"{context}: missing required keys {sorted(missing)}")
    unknown = present - _SIDECAR_KEY_SET
    if unknown:
        raise ValueError(f"{context}: unknown keys {sorted(unknown)}")

    is_adc    = _require_bool(mapping, "is_adc", context)
    norm_mode = _require_str(mapping, "norm_mode", context)
    _validate_norm_contract(norm_mode=norm_mode, is_adc=is_adc)

    for opt_key in _OPTIONAL_STR_KEYS:
        _require_optional_str(mapping, opt_key, context)

    return SliceMetadata(
        seq                   = _require_str(mapping, "seq", context),
        plane                 = _require_str(mapping, "plane", context),
        cohort                = _require_str(mapping, "cohort", context),
        sub_cohort            = _require_str(mapping, "sub_cohort", context),
        subject_id            = _require_str(mapping, "subject_id", context),
        is_adc                = is_adc,
        is_pathology          = _require_bool(mapping, "is_pathology", context),
        anisotropy_ratio      = _require_finite_float(mapping, "anisotropy_ratio", context),
        norm_mode             = norm_mode,
        manufacturer_clean    = _require_optional_str(mapping, "manufacturer_clean", context),
        field_strength_bucket = _require_optional_str(mapping, "field_strength_bucket", context),
        age_bucket            = _require_optional_str(mapping, "age_bucket", context),
        sex_clean             = _require_optional_str(mapping, "sex_clean", context),
        has_mask              = _require_bool(mapping, "has_mask", context),
    )


def discover_pool_shards(
    shard_root: Path,
    *,
    expected_pools : Sequence[str] = POOL_NAMES,
    allow_partial  : bool          = False,
) -> dict[str, tuple[str, ...]]:
    """Locate sorted flat `<pool>_*.tar` shards written by magnetic-procesing sharding.

    Raises:
        FileNotFoundError: shard_root does not exist or is not a directory.
        ValueError: Pools are empty, duplicated, unknown, missing shards, or fail exact counts.
    """
    if not shard_root.exists() or not shard_root.is_dir():
        raise FileNotFoundError(f"Shard root directory does not exist: {shard_root}")
    if not expected_pools:
        raise ValueError("expected_pools is empty")
    if len(set(expected_pools)) != len(expected_pools):
        raise ValueError(f"expected_pools contains duplicate names: {tuple(expected_pools)}")

    discovered: dict[str, tuple[str, ...]] = {}
    total_shards = 0

    for pool in expected_pools:
        if pool not in POOL_SHARD_COUNTS:
            raise ValueError(f"Unknown shard pool {pool!r}; expected one of {POOL_NAMES}")
        matched = sorted(
            candidate.as_posix() for candidate in shard_root.glob(f"{pool}_*{_TAR_SUFFIX}") if candidate.is_file()
        )
        if not matched:
            raise ValueError(f"No {_TAR_SUFFIX} shards found for pool {pool!r} in {shard_root}")

        shard_count = len(matched)
        if not allow_partial:
            expected_count = POOL_SHARD_COUNTS[pool]
            if shard_count != expected_count:
                raise ValueError(f"Pool {pool!r} shard count mismatch: found {shard_count}, expected {expected_count}")
            if shard_count % SHARD_DIVISOR != 0:
                raise ValueError(f"Pool {pool!r} shard count {shard_count} is not divisible by {SHARD_DIVISOR}")

        discovered[pool] = tuple(matched)
        total_shards += shard_count

    if not allow_partial and frozenset(expected_pools) == frozenset(POOL_NAMES) and total_shards != TOTAL_SHARDS:
        raise ValueError(f"Total shard count mismatch: found {total_shards}, expected {TOTAL_SHARDS}")

    return discovered


def _validate_and_normalize_weights(
    pool_names       : Sequence[str],
    pool_mix_weights : Mapping[str, float],
) -> list[float]:
    """Validate finite positive mix weights matching pool_names and normalize to sum 1.0."""
    raw_weights: list[float] = []
    for pool in pool_names:
        if pool not in pool_mix_weights:
            raise ValueError(f"Missing mix weight for pool {pool!r}")
        weight = float(pool_mix_weights[pool])
        if not math.isfinite(weight) or weight <= 0.0:
            raise ValueError(f"Mix weight for pool {pool!r} must be finite and positive, found {weight}")
        raw_weights.append(weight)

    total = sum(raw_weights)
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError(f"Sum of mix weights must be finite and positive, found {total}")
    return [weight / total for weight in raw_weights]


def _decode_raw_wds_sample(raw_sample: Mapping[str, Any], *, pool: str) -> DecodedMriSample:
    """Decode one grouped WebDataset member dictionary into an immutable DecodedMriSample."""
    if _KEY_FIELD not in raw_sample:
        raise ValueError(f"WebDataset sample for pool {pool!r} is missing {_KEY_FIELD!r}")
    if _PNG_EXT not in raw_sample:
        raise ValueError(f"WebDataset sample for pool {pool!r} is missing {_PNG_EXT!r}")
    if _JSON_EXT not in raw_sample:
        raise ValueError(f"WebDataset sample for pool {pool!r} is missing {_JSON_EXT!r}")

    key        = str(raw_sample[_KEY_FIELD])
    png_bytes  = raw_sample[_PNG_EXT]
    json_bytes = raw_sample[_JSON_EXT]
    if not isinstance(png_bytes, bytes):
        raise TypeError(f"Sample {key!r}: {_PNG_EXT} payload must be bytes, found {type(png_bytes).__name__}")
    if not isinstance(json_bytes, bytes):
        raise TypeError(f"Sample {key!r}: {_JSON_EXT} payload must be bytes, found {type(json_bytes).__name__}")

    mask_bytes: bytes | None = None
    if _MASK_PNG_EXT in raw_sample:
        raw_mask = raw_sample[_MASK_PNG_EXT]
        if not isinstance(raw_mask, bytes):
            raise TypeError(f"Sample {key!r}: {_MASK_PNG_EXT} payload must be bytes, found {type(raw_mask).__name__}")
        mask_bytes = raw_mask

    metadata         = parse_slice_sidecar_json(json_bytes)
    has_mask_payload = mask_bytes is not None
    if metadata.has_mask != has_mask_payload:
        raise ValueError(
            f"Sample {key!r}: sidecar has_mask={metadata.has_mask} conflicts with "
            f"{_MASK_PNG_EXT} presence={has_mask_payload}"
        )

    image_hw  = decode_uint16_png_to_float32(png_bytes, norm_mode=metadata.norm_mode, is_adc=metadata.is_adc)
    mask_u8   = decode_optional_mask_png(mask_bytes)
    image_chw = np.asarray(image_hw[np.newaxis, :, :], dtype=np.float32)

    return DecodedMriSample(
        key       = key,
        pool      = pool,
        image_chw = image_chw,
        mask_u8   = mask_u8,
        metadata  = metadata,
    )


@dataclass(frozen=True, slots=True)
class _PoolSampleDecoder[T_out]:
    """Picklable per-pool sample decoder for WebDataset map stages across spawn and fork."""

    pool             : str
    sample_transform : Callable[[DecodedMriSample], T_out] | None = None

    def __call__(self, raw_sample: Mapping[str, Any]) -> DecodedMriSample | T_out:
        """Decode one raw WebDataset member mapping and apply an optional transform."""
        sample = _decode_raw_wds_sample(raw_sample, pool=self.pool)
        if self.sample_transform is not None:
            return self.sample_transform(sample)
        return sample


def _build_single_pool_stream[T_out](
    pool       : str,
    shard_urls : Sequence[str],
    *,
    sample_transform : Callable[[DecodedMriSample], T_out] | None,
    resampled        : bool,
    pool_seed        : int,
    shuffle_buffer   : int,
    handler          : Callable[[Exception], bool],
) -> wds.WebDataset:
    """Construct one WebDataset stream for a single MRI sequence pool."""
    urls = list(shard_urls)
    if resampled:
        dataset = wds.WebDataset(
            urls,
            handler        = handler,
            resampled      = True,
            shardshuffle   = False,
            nodesplitter   = wds.split_by_node,
            workersplitter = wds.split_by_worker,
            empty_check    = False,
            seed           = pool_seed,
        )
    else:
        shard_shuffle_size = len(urls) if shuffle_buffer > 0 else False
        dataset = wds.WebDataset(
            urls,
            handler        = handler,
            resampled      = False,
            shardshuffle   = shard_shuffle_size,
            nodesplitter   = wds.split_by_node,
            workersplitter = wds.split_by_worker,
            empty_check    = False,
            seed           = pool_seed,
        )

    if shuffle_buffer > 0:
        dataset = dataset.shuffle(shuffle_buffer, seed=pool_seed)

    decoder = _PoolSampleDecoder(pool=pool, sample_transform=sample_transform)
    return dataset.map(decoder, handler=handler)


def build_sequence_balanced_dataset[T_out](
    pool_shards: Mapping[str, Sequence[str]],
    *,
    pool_mix_weights : Mapping[str, float]                        = POOL_MIX_WEIGHTS,
    sample_transform : Callable[[DecodedMriSample], T_out] | None = None,
    resampled        : bool                                       = True,
    seed             : int                                        = EVAL_PROBE_SEED,
    shuffle_buffer   : int                                        = _DEFAULT_SHUFFLE_BUFFER,
    handler_warn     : bool                                       = False,
) -> wds.WebDataset | wds.DataPipeline:
    """Combine per-pool WebDataset streams via RandomMix with normalized pool weights.

    Windows note: WebDataset StreamingOpen rejects absolute Windows drive paths;
    pass relative POSIX shard paths (for example after chdir to shard_root).

    Raises:
        ValueError: pool_shards is empty, contains invalid pools/empty shard lists,
            negative shuffle_buffer, or invalid mix weights.
    """
    if not pool_shards:
        raise ValueError("pool_shards is empty")
    if shuffle_buffer < 0:
        raise ValueError(f"shuffle_buffer must be >= 0, found {shuffle_buffer}")

    pool_names: list[str] = []
    for pool, shard_list in pool_shards.items():
        if pool not in POOL_SHARD_COUNTS:
            raise ValueError(f"Unknown shard pool {pool!r}; expected one of {POOL_NAMES}")
        if not shard_list:
            raise ValueError(f"Shard list for pool {pool!r} is empty")
        pool_names.append(pool)

    normalized_weights = _validate_and_normalize_weights(pool_names, pool_mix_weights)
    handler            = wds.handlers.warn_and_continue if handler_warn else wds.handlers.reraise_exception

    pool_streams = [
        _build_single_pool_stream(
            pool,
            pool_shards[pool],
            sample_transform = sample_transform,
            resampled        = resampled,
            pool_seed        = seed + idx * _POOL_SEED_STRIDE,
            shuffle_buffer   = shuffle_buffer,
            handler          = handler,
        )
        for idx, pool in enumerate(pool_names)
    ]

    if len(pool_streams) == _SINGLE_POOL_COUNT:
        return pool_streams[0]

    mixer = wds.RandomMix(
        pool_streams,
        probs   = normalized_weights,
        longest = not resampled,
    )
    return wds.DataPipeline(mixer)


def pin_worker_single_thread(worker_id: int) -> None:
    """Pin BLAS, OpenMP, PyTorch, and OpenCV to one thread per DataLoader worker.

    Note: on Linux fork starts, BLAS/OpenMP pools initialized before fork ignore
    post-fork env changes; export OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS=1 before
    launching Python/torchrun.
    """
    del worker_id
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    cv2.setNumThreads(1)


def build_mri_dataloader[T_out, T_batch](
    dataset: Iterable[T_out],
    *,
    batch_size         : int,
    num_workers        : int,
    collate_fn         : Callable[[list[T_out]], T_batch] | None = None,
    pin_memory         : bool                                    = False,
    drop_last          : bool                                    = True,
    prefetch_factor    : int | None                              = None,
    persistent_workers : bool                                    = False,
    worker_init_fn     : Callable[[int], None] | None            = None,
) -> DataLoader[T_batch]:
    """Wrap an IterableDataset in a PyTorch DataLoader without calling len or Sampler.

    Raises:
        ValueError: batch_size < 1, num_workers < 0, or worker-only options are set with num_workers == 0.
    """
    if batch_size < _MINIMUM_BATCH_SIZE:
        raise ValueError(f"batch_size must be >= {_MINIMUM_BATCH_SIZE}, found {batch_size}")
    if num_workers < _ZERO_WORKERS:
        raise ValueError(f"num_workers must be >= {_ZERO_WORKERS}, found {num_workers}")

    if num_workers == _ZERO_WORKERS:
        if prefetch_factor is not None:
            raise ValueError("prefetch_factor requires num_workers > 0")
        if persistent_workers:
            raise ValueError("persistent_workers requires num_workers > 0")
        if worker_init_fn is not None:
            raise ValueError("worker_init_fn requires num_workers > 0")
        return DataLoader(
            dataset,  # type: ignore[arg-type] # IterableDataset lacks Sized protocol required by DataLoader stub.
            batch_size  = batch_size,
            num_workers = _ZERO_WORKERS,
            collate_fn  = collate_fn,
            pin_memory  = pin_memory,
            drop_last   = drop_last,
        )

    # DataLoader kwargs combine heterogeneous option types (int, bool, callable).
    loader_kwargs: dict[str, Any] = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "collate_fn": collate_fn,
        "pin_memory": pin_memory,
        "drop_last": drop_last,
        "persistent_workers": persistent_workers,
    }
    if prefetch_factor is not None:
        loader_kwargs["prefetch_factor"] = prefetch_factor
    if worker_init_fn is not None:
        loader_kwargs["worker_init_fn"] = worker_init_fn
    return DataLoader(dataset, **loader_kwargs)  # type: ignore[arg-type] # IterableDataset lacks Sized protocol.


def build_metadata_vocab_from_json(path: Path) -> MetadataVocab:
    """Load an immutable MetadataVocab from a strict JSON mapping file.

    Raises:
        FileNotFoundError: The vocabulary file does not exist.
        TypeError: JSON structure or index types are invalid.
        ValueError: JSON decoding fails or MetadataVocab invariants are violated.
    """
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Metadata vocabulary file does not exist: {path}")

    try:
        payload = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Failed to parse metadata vocabulary JSON {path}: {exc}") from exc

    outer = _require_mapping(payload, path.name)
    parsed: dict[str, dict[str, int]] = {}
    for field_key, raw_inner in outer.items():
        inner_map = _require_mapping(raw_inner, f"{path.name}.{field_key}")
        label_indices: dict[str, int] = {}
        for label, raw_index in inner_map.items():
            label_indices[label] = _require_non_bool_int(raw_index, f"{path.name}.{field_key}.{label}")
        parsed[field_key] = label_indices

    return MetadataVocab(key_to_label_index=parsed)
