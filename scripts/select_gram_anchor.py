"""CLI utility to rank Phase 1 live evaluation reports and select a Gram Anchor."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Final

from dinov3.mri.constants import MRI_EMBED_DIM
from dinov3.mri.health_gates import GramAnchorCandidate, rank_gram_anchor_candidates

_EXIT_OK      : Final[int] = 0
_EXIT_FAILURE : Final[int] = 1


def _serialize_candidate(candidate: GramAnchorCandidate) -> dict[str, object]:
    """Convert one GramAnchorCandidate dataclass to a JSON-safe dictionary."""
    return {
        "step": candidate.step,
        "report_path": str(candidate.report_path),
        "checkpoint_path": candidate.checkpoint_path,
        "composite_score": candidate.composite_score,
        "min_seq_rankme": candidate.min_seq_rankme,
        "synthseg_macro_dice": candidate.synthseg_macro_dice,
        "twin_patch_cosine": candidate.twin_patch_cosine,
        "cka_clean_vs_corrupt": candidate.cka_clean_vs_corrupt,
        "health_status": candidate.health_status,
    }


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
    """Build the CLI argument parser for Gram Anchor ranking."""
    parser = argparse.ArgumentParser(description="Rank live_eval_step_*.json reports to select a Gram Anchor.")
    parser.add_argument("--run-dir", type=Path, required=True, help="Directory holding live_eval_step_*.json files.")
    parser.add_argument("--phase", default="phase1", help="Training phase label for health gate evaluation.")
    parser.add_argument("--embed-dim", type=int, default=MRI_EMBED_DIM, help="Backbone embedding dimension.")
    parser.add_argument("--ckpt-b-report", type=Path, default=None, help="Optional Checkpoint B report for Phase 3.")
    parser.add_argument("--out", type=Path, default=None, help="Optional output path for ranked JSON summary.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Rank live evaluation checkpoints and print the recommended Gram Anchor flag."""
    args = _build_arg_parser().parse_args(list(argv) if argv is not None else None)
    try:
        ranked = rank_gram_anchor_candidates(
            args.run_dir,
            phase                   = args.phase,
            embed_dim               = args.embed_dim,
            reference_ckpt_b_report = args.ckpt_b_report,
        )
    except (FileNotFoundError, TypeError, ValueError, OSError, json.JSONDecodeError) as exc:
        print(f"[select_gram_anchor] ERROR: {exc}", file=sys.stderr, flush=True)
        return _EXIT_FAILURE

    print(f"[select_gram_anchor] ranked {len(ranked)} checkpoints from {args.run_dir}:", flush=True)
    for rank, cand in enumerate(ranked, start=1):
        dice_str = f"{cand.synthseg_macro_dice:.4f}" if cand.synthseg_macro_dice is not None else "n/a"
        cos_str  = f"{cand.twin_patch_cosine:.4f}" if cand.twin_patch_cosine is not None else "n/a"
        cka_str  = f"{cand.cka_clean_vs_corrupt:.4f}" if cand.cka_clean_vs_corrupt is not None else "n/a"
        print(
            f"  #{rank} step={cand.step:07d} status={cand.health_status} score={cand.composite_score:.4f} "
            f"min_rankme={cand.min_seq_rankme:.1f} dice={dice_str} twin_cos={cos_str} cka={cka_str}",
            flush=True,
        )

    best = ranked[0]
    if best.checkpoint_path is not None:
        print(f"recommended: --set gram_teacher_ckpt={best.checkpoint_path}", flush=True)

    if args.out is not None:
        _write_json_atomic(
            {
                "run_dir": str(args.run_dir),
                "phase": args.phase,
                "embed_dim": args.embed_dim,
                "recommended_step": best.step,
                "recommended_checkpoint": best.checkpoint_path,
                "candidates": [_serialize_candidate(cand) for cand in ranked],
            },
            args.out,
        )
    return _EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
