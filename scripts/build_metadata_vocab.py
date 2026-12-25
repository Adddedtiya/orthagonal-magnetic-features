"""Build a deterministic metadata_vocab.json from uncompressed MRI WebDataset shards."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tarfile
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Final

from tqdm import tqdm

from dinov3.mri.constants import FINO_ADV_KEYS, FINO_INFO_KEYS, POOL_NAMES, SIDECAR_KEYS
from dinov3.mri.wds_loader import discover_pool_shards, parse_slice_sidecar_json

_DEFAULT_VOCAB_KEYS : Final[tuple[str, ...]] = (*FINO_ADV_KEYS, *FINO_INFO_KEYS)
_SIDECAR_KEY_SET    : Final[frozenset[str]]  = frozenset(SIDECAR_KEYS)
_JSON_SUFFIX        : Final[str]             = ".json"
_TAR_SUFFIX         : Final[str]             = ".tar"
_EXIT_OK            : Final[int]             = 0
_EXIT_FAILURE       : Final[int]             = 1


def _select_pools(shard_root: Path, *, allow_partial: bool) -> tuple[str, ...]:
    """Select all canonical shard pools or populated pools when partial shards are allowed."""
    if not allow_partial:
        return POOL_NAMES
    found = tuple(
        pool
        for pool in POOL_NAMES
        if any(candidate.is_file() for candidate in shard_root.glob(f"{pool}_*{_TAR_SUFFIX}"))
    )
    if not found:
        raise ValueError(f"No pool shard .tar files found in {shard_root}")
    return found


def build_metadata_vocab_from_shards(
    shard_root: Path,
    *,
    keys          : Sequence[str] = _DEFAULT_VOCAB_KEYS,
    allow_partial : bool          = False,
    show_progress : bool          = False,
) -> dict[str, dict[str, int]]:
    """Scan shard JSON sidecars and return sorted label-to-index maps per requested key.

    Reads healthy and pathology slices alike so strict collation never fails on
    pathology metadata strings before FINO heads apply healthy-only masking.

    Raises:
        ValueError: A requested key is invalid, no shards match, or a key has zero non-null labels.
    """
    if not keys:
        raise ValueError("keys must be non-empty")
    for key in keys:
        if key not in _SIDECAR_KEY_SET:
            raise ValueError(f"Unknown sidecar key {key!r}; expected one of {SIDECAR_KEYS}")

    expected_pools = _select_pools(shard_root, allow_partial=allow_partial)
    pool_shards    = discover_pool_shards(shard_root, expected_pools=expected_pools, allow_partial=allow_partial)
    all_shards     = [Path(path) for pool in expected_pools for path in pool_shards[pool]]
    if not all_shards:
        raise ValueError(f"No shard files discovered in {shard_root}")

    unique_values: dict[str, set[str]] = {key: set() for key in keys}
    shard_iter = (
        tqdm(all_shards, desc="build_metadata_vocab", unit="shard", file=sys.stdout) if show_progress else all_shards
    )
    for shard_path in shard_iter:
        with tarfile.open(shard_path, mode="r:*") as archive:
            for member in archive:
                if not member.isfile() or not member.name.endswith(_JSON_SUFFIX):
                    continue
                extracted = archive.extractfile(member)
                if extracted is None:
                    raise ValueError(f"Failed to read JSON member {member.name!r} from {shard_path}")
                sidecar = parse_slice_sidecar_json(extracted.read())
                for key in keys:
                    raw_value = getattr(sidecar, key)
                    if raw_value is None:
                        continue
                    if not isinstance(raw_value, str):
                        raise TypeError(
                            f"Sidecar field {key!r} in {shard_path}:{member.name} must be str or null, "
                            f"found {type(raw_value).__name__}"
                        )
                    if not raw_value.strip():
                        raise ValueError(
                            f"Sidecar field {key!r} in {shard_path}:{member.name} is empty or whitespace-only"
                        )
                    unique_values[key].add(raw_value)

    vocab_map: dict[str, dict[str, int]] = {}
    for key in keys:
        sorted_labels = sorted(unique_values[key])
        if not sorted_labels:
            raise ValueError(f"Requested metadata key {key!r} has zero non-null values in {shard_root}")
        vocab_map[key] = {label: index for index, label in enumerate(sorted_labels)}
    return vocab_map


def write_metadata_vocab_json(vocab_map: dict[str, dict[str, int]], out_path: Path) -> Path:
    """Write a metadata vocabulary mapping atomically as UTF-8 JSON."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(vocab_map, indent=2, sort_keys=True) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f"{out_path.name}.", suffix=".tmp", dir=str(out_path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_text(payload, encoding="utf-8")
        os.replace(tmp_path, out_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return out_path


def _build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for shard metadata vocabulary extraction."""
    parser = argparse.ArgumentParser(description="Build metadata_vocab.json from MRI WebDataset .tar shards.")
    parser.add_argument("--shard-root", type=Path, required=True, help="Directory holding flat <pool>_*.tar shards.")
    parser.add_argument("--out", type=Path, required=True, help="Destination path for metadata_vocab.json.")
    parser.add_argument(
        "--key",
        dest    = "keys",
        action  = "append",
        default = None,
        help    = "Repeatable sidecar metadata key to include (defaults to FINO adversarial + informative keys).",
    )
    parser.add_argument(
        "--allow-partial-shards",
        action = "store_true",
        help   = "Allow shard directories that hold fewer than 640 total shards.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments, scan shard JSON sidecars, and write metadata_vocab.json atomically."""
    args = _build_arg_parser().parse_args(list(argv) if argv is not None else None)
    keys = tuple(args.keys) if args.keys is not None else _DEFAULT_VOCAB_KEYS

    print(
        f"[build_metadata_vocab] start shard_root={args.shard_root} out={args.out} keys={list(keys)}",
        flush=True,
    )
    try:
        vocab_map = build_metadata_vocab_from_shards(
            args.shard_root,
            keys          = keys,
            allow_partial = bool(args.allow_partial_shards),
            show_progress = True,
        )
        written = write_metadata_vocab_json(vocab_map, args.out)
    except (FileNotFoundError, TypeError, ValueError, OSError, tarfile.TarError) as exc:
        print(f"[build_metadata_vocab] ERROR: {exc}", file=sys.stderr, flush=True)
        return _EXIT_FAILURE

    summary = " ".join(f"{key}={len(label_map)}" for key, label_map in vocab_map.items())
    print(f"[build_metadata_vocab] done out={written} classes: {summary}", flush=True)
    return _EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
