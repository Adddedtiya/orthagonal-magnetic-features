"""CLI utility to audit a workstation DGX bundle before cluster upload."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Final

from dinov3.mri.health_gates import audit_dgx_bundle

_EXIT_OK      : Final[int] = 0
_EXIT_FAILURE : Final[int] = 1


def _write_json_atomic(payload: dict[str, object], out_path: Path) -> None:
    """Write a UTF-8 JSON file atomically via temp file and os.replace."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f"{out_path.name}.", suffix=".tmp", dir=str(out_path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_text(text, encoding="utf-8")
        os.replace(tmp_path, out_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for pre-upload DGX bundle auditing."""
    parser = argparse.ArgumentParser(description="Audit a DGX bundle (shards, vocab, val_pack) before upload.")
    parser.add_argument(
        "--bundle", type=Path, required=True, help="Root bundle directory containing shards/ and val_pack/."
    )
    parser.add_argument(
        "--allow-partial-shards",
        action = "store_true",
        help   = "Allow fewer than 640 shards for smoke tests.",
    )
    parser.add_argument("--out", type=Path, default=None, help="Optional output path for JSON audit report.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Audit one DGX bundle directory, print status summary, and return 0 on PASS."""
    args   = _build_arg_parser().parse_args(list(argv) if argv is not None else None)
    report = audit_dgx_bundle(args.bundle, allow_partial_shards=bool(args.allow_partial_shards))

    status_label = "PASS" if report.passed else "FAIL"
    print(
        f"[audit_dgx_bundle] status={status_label} bundle={report.bundle_root} "
        f"total_shards={report.total_shards} "
        f"zero_leakage_shards={report.zero_leakage_shards} "
        f"zero_leakage_val_pack={report.zero_leakage_val_pack}",
        flush=True,
    )
    print(f"  pool_shards: {dict(report.shard_counts_by_pool)}", flush=True)
    print(f"  vocab_classes: {dict(report.vocab_class_counts)}", flush=True)
    for err in report.errors:
        print(f"  ERROR: {err}", file=sys.stderr, flush=True)

    if args.out is not None:
        _write_json_atomic(
            {
                "bundle_root": str(report.bundle_root),
                "passed": report.passed,
                "total_shards": report.total_shards,
                "shard_counts_by_pool": dict(report.shard_counts_by_pool),
                "vocab_class_counts": dict(report.vocab_class_counts),
                "zero_leakage_shards": report.zero_leakage_shards,
                "zero_leakage_val_pack": report.zero_leakage_val_pack,
                "errors": list(report.errors),
            },
            args.out,
        )
    return _EXIT_OK if report.passed else _EXIT_FAILURE


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
