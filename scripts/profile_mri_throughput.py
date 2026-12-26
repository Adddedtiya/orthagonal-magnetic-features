"""Profile MRI DINOv3 throughput, stage timing, and peak CUDA memory."""

from __future__ import annotations

import argparse
import gc
import os
import shutil
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast

import torch
from torch import nn

from dinov3.mri.backbone_utils import build_mri_vit_backbone
from dinov3.mri.constants import MRI_ROPE_NORM_COORDS
from dinov3.mri.meta_arch import MRIGuidedSSLMetaArch
from dinov3.mri.schemas import MetadataVocab
from dinov3.mri.train_mri import (
    _build_meta_arch,
    _move_batch_to_device,
    build_optimizer,
    build_training_dataloader,
    init_distributed,
    load_mri_train_config,
    resize_fino_guides_from_vocab,
    seed_all_ranks,
)
from dinov3.mri.wds_loader import build_metadata_vocab_from_json

_EXIT_OK                 : Final[int]   = 0
_EXIT_FAILURE            : Final[int]   = 1
_BYTES_PER_GIB           : Final[float] = 1024.0**3
_SECONDS_PER_DAY         : Final[float] = 86_400.0
_DEFAULT_NUM_WORKERS     : Final[int]   = 8
_DEFAULT_WARMUP_STEPS    : Final[int]   = 2
_DEFAULT_MEASURE_STEPS   : Final[int]   = 5
_DEFAULT_TEACHER_TEMP    : Final[float] = 0.04
_DEFAULT_EMA_MOMENTUM    : Final[float] = 0.996
_DEFAULT_FINO_LAMBDA     : Final[float] = 0.05
_PHASE1_TARGET_STEPS     : Final[int]   = 200_000
_PHASE3_TARGET_STEPS     : Final[int]   = 20_000
_PHASE1_BATCH_SMALL      : Final[int]   = 64
_PHASE1_ACCUM_SMALL      : Final[int]   = 4
_PHASE1_BATCH_LARGE      : Final[int]   = 128
_PHASE1_ACCUM_LARGE      : Final[int]   = 2
_PHASE3_BATCH_SMALL      : Final[int]   = 16
_PHASE3_ACCUM_SMALL      : Final[int]   = 8
_SHARDS_DIRNAME          : Final[str]   = "shards"
_VAL_PACK_DIRNAME        : Final[str]   = "val_pack"
_METADATA_VOCAB_FILENAME : Final[str]   = "metadata_vocab.json"
_REPO_ROOT               : Final[Path]  = Path(__file__).resolve().parents[1]
_PHASE0_256_CONFIG       : Final[str]   = "dinov3/mri/configs/phase0_preflight.yaml"
_PHASE0_512_FINO_CONFIG  : Final[str]   = "dinov3/mri/configs/phase0_preflight_512_fino.yaml"


@dataclass(frozen=True, slots=True)
class ProfileCase:
    """Define one throughput and VRAM benchmark case."""

    label              : str
    config_relpath     : str
    batch_size_per_gpu : int
    grad_accum_steps   : int
    enable_compile     : bool
    target_phase_steps : int
    use_fino_and_gram  : bool


_PROFILE_CASES: Final[tuple[ProfileCase, ...]] = (
    ProfileCase(
        label              = "p1_256_eager_tf32",
        config_relpath     = _PHASE0_256_CONFIG,
        batch_size_per_gpu = _PHASE1_BATCH_SMALL,
        grad_accum_steps   = _PHASE1_ACCUM_SMALL,
        enable_compile     = False,
        target_phase_steps = _PHASE1_TARGET_STEPS,
        use_fino_and_gram  = False,
    ),
    ProfileCase(
        label              = "p1_256_compile_64",
        config_relpath     = _PHASE0_256_CONFIG,
        batch_size_per_gpu = _PHASE1_BATCH_SMALL,
        grad_accum_steps   = _PHASE1_ACCUM_SMALL,
        enable_compile     = True,
        target_phase_steps = _PHASE1_TARGET_STEPS,
        use_fino_and_gram  = False,
    ),
    ProfileCase(
        label              = "p1_256_compile_128",
        config_relpath     = _PHASE0_256_CONFIG,
        batch_size_per_gpu = _PHASE1_BATCH_LARGE,
        grad_accum_steps   = _PHASE1_ACCUM_LARGE,
        enable_compile     = True,
        target_phase_steps = _PHASE1_TARGET_STEPS,
        use_fino_and_gram  = False,
    ),
    ProfileCase(
        label              = "p3_512_eager_tf32",
        config_relpath     = _PHASE0_512_FINO_CONFIG,
        batch_size_per_gpu = _PHASE3_BATCH_SMALL,
        grad_accum_steps   = _PHASE3_ACCUM_SMALL,
        enable_compile     = False,
        target_phase_steps = _PHASE3_TARGET_STEPS,
        use_fino_and_gram  = True,
    ),
    ProfileCase(
        label              = "p3_512_compile_16",
        config_relpath     = _PHASE0_512_FINO_CONFIG,
        batch_size_per_gpu = _PHASE3_BATCH_SMALL,
        grad_accum_steps   = _PHASE3_ACCUM_SMALL,
        enable_compile     = True,
        target_phase_steps = _PHASE3_TARGET_STEPS,
        use_fino_and_gram  = True,
    ),
)


def _build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for GPU throughput and VRAM profiling."""
    parser = argparse.ArgumentParser(
        description="Benchmark Phase 1 (256px) and Phase 3 (512px Gram+FINO) TF32 eager vs torch.compile speed."
    )
    parser.add_argument(
        "--bundle",
        type     = Path,
        required = True,
        help     = "DGX bundle directory containing shards/ (with metadata_vocab.json) and val_pack/.",
    )
    parser.add_argument(
        "--num-workers",
        type    = int,
        default = _DEFAULT_NUM_WORKERS,
        help    = "DataLoader worker count per GPU.",
    )
    parser.add_argument(
        "--warmup-steps",
        type    = int,
        default = _DEFAULT_WARMUP_STEPS,
        help    = "Unmeasured warmup steps executed before steady-state timing.",
    )
    parser.add_argument(
        "--measure-steps",
        type    = int,
        default = _DEFAULT_MEASURE_STEPS,
        help    = "Measured steady-state optimizer steps per benchmark case.",
    )
    parser.add_argument(
        "--skip-compile",
        action = "store_true",
        help   = "Skip torch.compile benchmark cases.",
    )
    return parser


def _print_environment_header() -> None:
    """Print CUDA device properties, compiler paths, and active SDPA backend flags."""
    props      = torch.cuda.get_device_properties(0)
    total_gib  = float(props.total_memory) / _BYTES_PER_GIB
    gcc_path   = shutil.which("gcc")
    clang_path = shutil.which("clang")
    cc_env     = os.environ.get("CC")
    cuda_bk    = cast(Any, torch.backends.cuda)
    print(
        f"[profile-env] gpu={props.name} vram={total_gib:.2f}GiB "
        f"torch={torch.__version__} cuda={torch.version.cuda} "
        f"gcc={gcc_path} clang={clang_path} CC={cc_env} "
        f"sdpa(flash={cuda_bk.flash_sdp_enabled()}, "
        f"mem_eff={cuda_bk.mem_efficient_sdp_enabled()}, "
        f"math={cuda_bk.math_sdp_enabled()})",
        flush=True,
    )


def _enable_tf32() -> None:
    """Enable TF32 matrix multiplication and cuDNN math for Ampere and newer GPUs."""
    cuda_bk                   = cast(Any, torch.backends.cuda)
    cudnn_bk                  = cast(Any, torch.backends.cudnn)
    cuda_bk.matmul.allow_tf32 = True
    cudnn_bk.allow_tf32       = True
    torch.set_float32_matmul_precision("high")


def _write_temp_teacher_checkpoint(config_path: Path, overrides: list[str], ckpt_path: Path) -> Path:
    """Create a temporary teacher checkpoint matching the target config architecture."""
    cfg = load_mri_train_config(config_path, overrides=overrides)
    backbone = build_mri_vit_backbone(
        img_size                        = cfg.global_crops_size,
        patch_size                      = cfg.patch_size,
        in_chans                        = cfg.in_chans,
        n_storage_tokens                = cfg.n_storage_tokens,
        drop_path_rate                  = cfg.drop_path_rate,
        arch                            = cfg.arch,
        ffn_layer                       = cfg.ffn_layer,
        layerscale_init                 = cfg.layerscale_init,
        pos_embed_rope_base             = cfg.pos_embed_rope_base,
        pos_embed_rope_normalize_coords = MRI_ROPE_NORM_COORDS,
        pos_embed_rope_dtype            = cfg.pos_embed_rope_dtype,
        init_model_weights              = True,
    )
    seed_meta = MRIGuidedSSLMetaArch(
        student_backbone    = backbone,
        global_crops_number = cfg.global_crops_number,
        dino_loss_weight    = cfg.dino_loss_weight,
        ibot_loss_weight    = cfg.ibot_loss_weight,
        koleo_loss_weight   = cfg.koleo_loss_weight,
        gram_enabled        = False,
        fino_enabled        = False,
    )
    torch.save(seed_meta.export_teacher_state_dict(), ckpt_path)
    del seed_meta, backbone
    return ckpt_path


def _compile_backbones(meta_arch: MRIGuidedSSLMetaArch) -> None:
    """Wrap student, teacher, and optional Gram backbones with torch.compile."""
    # torch.compile returns an OptimizedModule wrapper at runtime.
    meta_arch.student["backbone"] = cast(nn.Module, torch.compile(meta_arch.student["backbone"]))
    meta_arch.teacher["backbone"] = cast(nn.Module, torch.compile(meta_arch.teacher["backbone"]))
    if meta_arch.gram_teacher is not None:
        meta_arch.gram_teacher = cast(Any, torch.compile(meta_arch.gram_teacher))


def _run_single_case(
    case: ProfileCase,
    *,
    bundle_dir    : Path,
    num_workers   : int,
    warmup_steps  : int,
    measure_steps : int,
    temp_root     : Path,
) -> bool:
    """Execute one benchmark case, print stage timing and peak VRAM, and release CUDA memory."""
    shards_dir = bundle_dir / _SHARDS_DIRNAME
    val_dir    = bundle_dir / _VAL_PACK_DIRNAME
    out_dir    = temp_root / case.label
    cfg_path   = _REPO_ROOT / case.config_relpath
    overrides = [
        f"shard_root={shards_dir.as_posix()}",
        f"val_pack_dir={val_dir.as_posix()}",
        f"output_dir={out_dir.as_posix()}",
        f"batch_size_per_gpu={case.batch_size_per_gpu}",
        f"grad_accum_steps={case.grad_accum_steps}",
        f"num_workers={num_workers}",
    ]

    meta_arch : MRIGuidedSSLMetaArch | None = None
    optimizer : torch.optim.AdamW | None    = None
    loader    : Any                         = None
    iterator  : Any                         = None

    mode_label = "tf32=high compile=on" if case.enable_compile else "tf32=high compile=off"
    print(
        f"\n[profile] starting {case.label} ({mode_label}, bs={case.batch_size_per_gpu}x{case.grad_accum_steps})",
        flush=True,
    )

    try:
        _enable_tf32()
        ctx = init_distributed(False)
        seed_all_ranks(42, ctx.rank)

        cfg = load_mri_train_config(cfg_path, overrides=overrides)
        vocab             : MetadataVocab | None = None
        init_teacher_ckpt : Path | None          = None
        if case.use_fino_and_gram:
            vocab = build_metadata_vocab_from_json(shards_dir / _METADATA_VOCAB_FILENAME)
            cfg   = resize_fino_guides_from_vocab(cfg, vocab)
            init_teacher_ckpt = _write_temp_teacher_checkpoint(
                cfg_path,
                overrides,
                temp_root / f"{case.label}_teacher.pt",
            )

        meta_arch = _build_meta_arch(cfg, init_teacher_ckpt=init_teacher_ckpt)
        meta_arch.to(ctx.device)
        meta_arch.train()
        meta_arch.teacher.eval()
        if meta_arch.gram_teacher is not None:
            meta_arch.gram_teacher.eval()

        optimizer = build_optimizer(meta_arch, cfg)
        if case.enable_compile:
            _compile_backbones(meta_arch)

        loader      = build_training_dataloader(cfg, ctx, vocab=vocab, allow_partial_shards=False)
        iterator    = iter(loader)
        fino_lambda = _DEFAULT_FINO_LAMBDA if cfg.fino_enabled else 0.0

        warmup_t0 = time.perf_counter()
        for step_idx in range(warmup_steps):
            optimizer.zero_grad(set_to_none=True)
            for _ in range(cfg.grad_accum_steps):
                batch = _move_batch_to_device(next(iterator), ctx.device)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    loss, _metrics = meta_arch.forward_loss(
                        batch,
                        step                  = step_idx,
                        teacher_temp          = _DEFAULT_TEACHER_TEMP,
                        fino_lambda           = fino_lambda,
                        strict_finite_metrics = False,
                    )
                    scaled_loss = loss / float(cfg.grad_accum_steps)
                scaled_loss.backward()  # type: ignore[no-untyped-call]
            optimizer.step()
            meta_arch.update_ema(_DEFAULT_EMA_MOMENTUM)
        torch.cuda.synchronize()
        warmup_s = time.perf_counter() - warmup_t0

        torch.cuda.reset_peak_memory_stats(ctx.device)
        data_s = 0.0
        fwd_s  = 0.0
        bwd_s  = 0.0
        opt_s  = 0.0
        for step_idx in range(measure_steps):
            optimizer.zero_grad(set_to_none=True)
            for _ in range(cfg.grad_accum_steps):
                t0    = time.perf_counter()
                batch = _move_batch_to_device(next(iterator), ctx.device)
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    loss, _metrics = meta_arch.forward_loss(
                        batch,
                        step                  = warmup_steps + step_idx,
                        teacher_temp          = _DEFAULT_TEACHER_TEMP,
                        fino_lambda           = fino_lambda,
                        strict_finite_metrics = False,
                    )
                    scaled_loss = loss / float(cfg.grad_accum_steps)
                torch.cuda.synchronize()
                t2 = time.perf_counter()
                scaled_loss.backward()  # type: ignore[no-untyped-call]
                torch.cuda.synchronize()
                t3 = time.perf_counter()
                data_s += t1 - t0
                fwd_s += t2 - t1
                bwd_s += t3 - t2
            t_opt = time.perf_counter()
            optimizer.step()
            meta_arch.update_ema(_DEFAULT_EMA_MOMENTUM)
            torch.cuda.synchronize()
            opt_s += time.perf_counter() - t_opt

        steps_f           = float(measure_steps)
        avg_data_s        = data_s / steps_f
        avg_fwd_s         = fwd_s / steps_f
        avg_bwd_s         = bwd_s / steps_f
        avg_opt_s         = opt_s / steps_f
        step_s            = avg_data_s + avg_fwd_s + avg_bwd_s + avg_opt_s
        peak_alloc_gib    = float(torch.cuda.max_memory_allocated(ctx.device)) / _BYTES_PER_GIB
        peak_reserved_gib = float(torch.cuda.max_memory_reserved(ctx.device)) / _BYTES_PER_GIB
        est_days          = (step_s * float(case.target_phase_steps)) / _SECONDS_PER_DAY
        print(
            f"{case.label:<20s} | step={step_s:.3f}s "
            f"(data={avg_data_s:.3f} fwd={avg_fwd_s:.3f} bwd={avg_bwd_s:.3f} opt={avg_opt_s:.3f}) | "
            f"warmup={warmup_s:.1f}s | peak_alloc={peak_alloc_gib:.2f} GiB | "
            f"peak_res={peak_reserved_gib:.2f} GiB | est_{case.target_phase_steps // 1000}k={est_days:.2f}d",
            flush=True,
        )
        return True
    except (torch.OutOfMemoryError, RuntimeError, ValueError) as exc:
        print(f"{case.label:<20s} | FAILED ({type(exc).__name__}: {exc})", flush=True)
        return False
    finally:
        del iterator, loader, optimizer, meta_arch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments and run all configured CUDA throughput benchmark cases."""
    args = _build_arg_parser().parse_args(list(argv) if argv is not None else None)
    if args.num_workers < 0:
        raise ValueError(f"--num-workers must be >= 0, received {args.num_workers}")
    if args.warmup_steps < 1:
        raise ValueError(f"--warmup-steps must be >= 1, received {args.warmup_steps}")
    if args.measure_steps < 1:
        raise ValueError(f"--measure-steps must be >= 1, received {args.measure_steps}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to run profile_mri_throughput.py")

    _print_environment_header()
    cases  = tuple(case for case in _PROFILE_CASES if not (args.skip_compile and case.enable_compile))
    all_ok = True
    with tempfile.TemporaryDirectory(prefix="mri_profile_") as tmp_dir:
        temp_root = Path(tmp_dir)
        for case in cases:
            ok = _run_single_case(
                case,
                bundle_dir    = args.bundle,
                num_workers   = args.num_workers,
                warmup_steps  = args.warmup_steps,
                measure_steps = args.measure_steps,
                temp_root     = temp_root,
            )
            if not ok:
                all_ok = False
    return _EXIT_OK if all_ok else _EXIT_FAILURE


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
