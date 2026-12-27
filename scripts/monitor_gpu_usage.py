#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "matplotlib>=3.9",
# ]
# ///
"""Stream multi-GPU nvidia-smi telemetry into CSV logs and a 4-panel PNG plot."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import math
import os
import signal
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast

_EXIT_OK                : Final[int]             = 0
_MIB_PER_GIB            : Final[float]           = 1024.0
_SECONDS_PER_HOUR       : Final[float]           = 3600.0
_SECONDS_PER_MINUTE     : Final[float]           = 60.0
_MS_PER_SECOND          : Final[float]           = 1000.0
_MIN_INTERVAL_MS        : Final[int]             = 100
_PROC_TERMINATE_TIMEOUT : Final[float]           = 5.0
_DEFAULT_INTERVAL_SEC   : Final[float]           = 5.0
_DEFAULT_PLOT_EVERY_SEC : Final[float]           = 60.0
_EXPECTED_QUERY_FIELDS  : Final[int]             = 9
_PLOT_FIGSIZE           : Final[tuple[int, int]] = (14, 10)
_PLOT_DPI               : Final[int]             = 140
_UTIL_YLIM_MAX          : Final[float]           = 105.0
_UNAVAILABLE_TOKENS     : Final[frozenset[str]]  = frozenset({"n/a", "[n/a]", "[not supported]", "not supported", ""})
_NVIDIA_SMI_QUERY_FIELDS: Final[str] = (
    "count,index,name,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw"
)
_CSV_COLUMNS: Final[tuple[str, ...]] = (
    "timestamp_utc",
    "elapsed_sec",
    "gpu_index",
    "gpu_name",
    "util_gpu_pct",
    "util_mem_pct",
    "mem_used_mib",
    "mem_total_mib",
    "temp_c",
    "power_w",
)


@dataclass(frozen=True, slots=True)
class GpuSample:
    """Hold one streamed nvidia-smi telemetry record for a single GPU."""

    timestamp_utc : str
    elapsed_sec   : float
    gpu_index     : int
    gpu_name      : str
    util_gpu_pct  : float
    util_mem_pct  : float
    mem_used_mib  : float
    mem_total_mib : float
    temp_c        : float
    power_w       : float


def _build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for GPU utilization streaming and plotting."""
    parser = argparse.ArgumentParser(
        description="Stream nvidia-smi -lms telemetry, append CSV rows, and plot a 4-panel PNG."
    )
    parser.add_argument(
        "--csv",
        type    = Path,
        default = Path("gpu_usage.csv"),
        help    = "Destination CSV log path (default: gpu_usage.csv).",
    )
    parser.add_argument(
        "--plot",
        type    = Path,
        default = None,
        help    = "Output PNG plot path (default: <csv_stem>.png).",
    )
    parser.add_argument(
        "--interval",
        type    = float,
        default = _DEFAULT_INTERVAL_SEC,
        help    = "Streaming interval in seconds (default: 5.0).",
    )
    parser.add_argument(
        "--plot-every",
        type    = float,
        default = _DEFAULT_PLOT_EVERY_SEC,
        help    = "Plot refresh interval in seconds; 0 writes only on exit (default: 60.0).",
    )
    parser.add_argument(
        "--duration-minutes",
        type    = float,
        default = None,
        help    = "Optional stop limit in minutes; omit to run until Ctrl+C or SIGTERM.",
    )
    parser.add_argument(
        "--plot-only",
        action = "store_true",
        help   = "Read --csv and write --plot without starting nvidia-smi.",
    )
    parser.add_argument(
        "--quiet",
        action = "store_true",
        help   = "Suppress per-tick stdout status lines.",
    )
    return parser


def _parse_optional_float(raw: str) -> float:
    """Parse one telemetry scalar string, returning NaN for unavailable tokens."""
    cleaned = raw.strip()
    if cleaned.lower() in _UNAVAILABLE_TOKENS:
        return float("nan")
    value = float(cleaned)
    return value if math.isfinite(value) else float("nan")


def _parse_nvidia_smi_line(raw_line: str, elapsed_sec: float, timestamp_utc: str) -> tuple[int, GpuSample] | None:
    """Parse one streamed nvidia-smi CSV line into (gpu_count, GpuSample)."""
    line = raw_line.strip()
    if not line:
        return None
    parts = [item.strip() for item in line.split(",")]
    if len(parts) != _EXPECTED_QUERY_FIELDS:
        raise ValueError(f"Expected {_EXPECTED_QUERY_FIELDS} nvidia-smi CSV fields, found {len(parts)}: {line!r}")
    gpu_count = int(parts[0])
    if gpu_count < 1:
        raise ValueError(f"nvidia-smi reported invalid GPU count: {gpu_count}")
    sample = GpuSample(
        timestamp_utc = timestamp_utc,
        elapsed_sec   = elapsed_sec,
        gpu_index     = int(parts[1]),
        gpu_name      = parts[2],
        util_gpu_pct  = _parse_optional_float(parts[3]),
        util_mem_pct  = _parse_optional_float(parts[4]),
        mem_used_mib  = _parse_optional_float(parts[5]),
        mem_total_mib = _parse_optional_float(parts[6]),
        temp_c        = _parse_optional_float(parts[7]),
        power_w       = _parse_optional_float(parts[8]),
    )
    return gpu_count, sample


def _stop_process(proc: subprocess.Popen[str]) -> None:
    """Terminate a streaming subprocess cleanly, falling back to kill on timeout."""
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=_PROC_TERMINATE_TIMEOUT)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=_PROC_TERMINATE_TIMEOUT)


def stream_nvidia_smi(
    interval_sec: float,
    *,
    start_mono     : float,
    elapsed_offset : float,
    stop_flag      : list[bool],
    active_proc    : list[subprocess.Popen[str] | None],
) -> Iterator[tuple[GpuSample, ...]]:
    """Yield one grouped tuple of GpuSample rows per tick from a single nvidia-smi -lms stream."""
    interval_ms = max(_MIN_INTERVAL_MS, round(interval_sec * _MS_PER_SECOND))
    cmd = [
        "nvidia-smi",
        f"--query-gpu={_NVIDIA_SMI_QUERY_FIELDS}",
        "--format=csv,noheader,nounits",
        "-lms",
        str(interval_ms),
    ]
    proc = subprocess.Popen(
        cmd,
        stdout  = subprocess.PIPE,
        stderr  = subprocess.PIPE,
        text    = True,
        bufsize = 1,
    )
    active_proc[0] = proc
    batch         : list[GpuSample] = []
    batch_indices : set[int]        = set()
    tick_elapsed   = elapsed_offset
    tick_timestamp = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")

    try:
        stdout = proc.stdout
        if stdout is None:
            raise RuntimeError("nvidia-smi stdout pipe failed to open")

        for raw_line in stdout:
            if stop_flag[0]:
                break
            if not batch:
                tick_elapsed   = elapsed_offset + (time.monotonic() - start_mono)
                tick_timestamp = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")

            parsed = _parse_nvidia_smi_line(raw_line, tick_elapsed, tick_timestamp)
            if parsed is None:
                continue
            gpu_count, sample = parsed

            if sample.gpu_index in batch_indices and batch:
                yield tuple(batch)
                tick_elapsed   = elapsed_offset + (time.monotonic() - start_mono)
                tick_timestamp = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
                sample = GpuSample(
                    timestamp_utc = tick_timestamp,
                    elapsed_sec   = tick_elapsed,
                    gpu_index     = sample.gpu_index,
                    gpu_name      = sample.gpu_name,
                    util_gpu_pct  = sample.util_gpu_pct,
                    util_mem_pct  = sample.util_mem_pct,
                    mem_used_mib  = sample.mem_used_mib,
                    mem_total_mib = sample.mem_total_mib,
                    temp_c        = sample.temp_c,
                    power_w       = sample.power_w,
                )
                batch         = []
                batch_indices = set()

            batch.append(sample)
            batch_indices.add(sample.gpu_index)
            if len(batch) >= gpu_count:
                yield tuple(batch)
                batch         = []
                batch_indices = set()

        if batch and not stop_flag[0]:
            yield tuple(batch)

        stderr_text = ""
        if proc.stderr is not None and not stop_flag[0]:
            stderr_text = proc.stderr.read().strip()
        return_code = proc.poll()
        if (not stop_flag[0]) and return_code is not None and return_code != 0:
            raise RuntimeError(f"nvidia-smi stream exited with code {return_code}: {stderr_text}")
    finally:
        _stop_process(proc)
        if proc.stdout is not None:
            proc.stdout.close()
        if proc.stderr is not None:
            proc.stderr.close()
        active_proc[0] = None


def _format_csv_float(value: float) -> str:
    """Format one numeric telemetry value for CSV storage."""
    return f"{value:.3f}" if math.isfinite(value) else ""


def _append_csv_rows(csv_path: Path, samples: Sequence[GpuSample]) -> None:
    """Append telemetry rows to csv_path, emitting the header once for new files."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    need_header = (not csv_path.exists()) or csv_path.stat().st_size == 0
    with csv_path.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        if need_header:
            writer.writerow(_CSV_COLUMNS)
        for sample in samples:
            writer.writerow(
                (
                    sample.timestamp_utc,
                    f"{sample.elapsed_sec:.2f}",
                    sample.gpu_index,
                    sample.gpu_name,
                    _format_csv_float(sample.util_gpu_pct),
                    _format_csv_float(sample.util_mem_pct),
                    _format_csv_float(sample.mem_used_mib),
                    _format_csv_float(sample.mem_total_mib),
                    _format_csv_float(sample.temp_c),
                    _format_csv_float(sample.power_w),
                )
            )
        fh.flush()


def _load_csv_samples(csv_path: Path) -> list[GpuSample]:
    """Read all logged GpuSample rows from an existing telemetry CSV file."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Telemetry CSV not found: {csv_path}")
    samples: list[GpuSample] = []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            samples.append(
                GpuSample(
                    timestamp_utc = row["timestamp_utc"],
                    elapsed_sec   = float(row["elapsed_sec"]),
                    gpu_index     = int(row["gpu_index"]),
                    gpu_name      = row["gpu_name"],
                    util_gpu_pct  = _parse_optional_float(row["util_gpu_pct"]),
                    util_mem_pct  = _parse_optional_float(row["util_mem_pct"]),
                    mem_used_mib  = _parse_optional_float(row["mem_used_mib"]),
                    mem_total_mib = _parse_optional_float(row["mem_total_mib"]),
                    temp_c        = _parse_optional_float(row["temp_c"]),
                    power_w       = _parse_optional_float(row["power_w"]),
                )
            )
    return samples


def _format_live_line(samples: Sequence[GpuSample]) -> str:
    """Format one compact stdout status line summarizing all streamed GPUs."""
    total_sec = int(samples[0].elapsed_sec)
    hours, rem = divmod(total_sec, 3600)
    minutes, seconds = divmod(rem, 60)

    finite_utils = [s.util_gpu_pct for s in samples if math.isfinite(s.util_gpu_pct)]
    mean_util    = (sum(finite_utils) / float(len(finite_utils))) if finite_utils else float("nan")
    mean_text    = f"{mean_util:5.1f}%" if math.isfinite(mean_util) else "  N/A"

    parts: list[str] = [f"[{hours:02d}:{minutes:02d}:{seconds:02d}] mean_util={mean_text}"]
    for s in samples:
        u_txt    = f"{s.util_gpu_pct:3.0f}%" if math.isfinite(s.util_gpu_pct) else "N/A"
        used_gib = (s.mem_used_mib / _MIB_PER_GIB) if math.isfinite(s.mem_used_mib) else float("nan")
        tot_gib  = (s.mem_total_mib / _MIB_PER_GIB) if math.isfinite(s.mem_total_mib) else float("nan")
        m_txt    = f"{used_gib:4.1f}/{tot_gib:.1f}GiB" if (math.isfinite(used_gib) and math.isfinite(tot_gib)) else "N/A"
        t_txt    = f"{s.temp_c:2.0f}C" if math.isfinite(s.temp_c) else "N/A"
        p_txt    = f"{s.power_w:3.0f}W" if math.isfinite(s.power_w) else "N/A"
        parts.append(f"gpu{s.gpu_index}={u_txt} {m_txt} {t_txt} {p_txt}")
    return " | ".join(parts)


def _write_usage_plot(samples: Sequence[GpuSample], plot_path: Path) -> None:
    """Write a 4-panel GPU telemetry PNG atomically via temp file replacement."""
    if not samples:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by_gpu    : dict[int, list[GpuSample]] = defaultdict(list)
    by_time   : dict[float, list[float]]   = defaultdict(list)
    gpu_names : dict[int, str]             = {}
    max_mem_gib = 0.0

    for sample in samples:
        by_gpu[sample.gpu_index].append(sample)
        gpu_names[sample.gpu_index] = sample.gpu_name
        if math.isfinite(sample.util_gpu_pct):
            by_time[sample.elapsed_sec].append(sample.util_gpu_pct)
        if math.isfinite(sample.mem_total_mib):
            max_mem_gib = max(max_mem_gib, sample.mem_total_mib / _MIB_PER_GIB)

    gpu_ids = sorted(by_gpu.keys())
    fig, axes = cast(Any, plt.subplots(2, 2, figsize=_PLOT_FIGSIZE, sharex=True))
    ax_util, ax_mem = axes[0][0], axes[0][1]
    ax_pwr, ax_tmp = axes[1][0], axes[1][1]

    for gid in gpu_ids:
        rows  = sorted(by_gpu[gid], key=lambda item: item.elapsed_sec)
        xs    = [r.elapsed_sec / _SECONDS_PER_HOUR for r in rows]
        label = f"GPU {gid}"
        ax_util.plot(xs, [r.util_gpu_pct for r in rows], label=label, linewidth=1.2, alpha=0.85)
        ax_mem.plot(xs, [r.mem_used_mib / _MIB_PER_GIB for r in rows], label=label, linewidth=1.2, alpha=0.85)
        ax_pwr.plot(xs, [r.power_w for r in rows], label=label, linewidth=1.2, alpha=0.85)
        ax_tmp.plot(xs, [r.temp_c for r in rows], label=label, linewidth=1.2, alpha=0.85)

    if by_time:
        t_sorted = sorted(by_time.keys())
        mean_xs  = [t / _SECONDS_PER_HOUR for t in t_sorted]
        mean_ys  = [sum(by_time[t]) / float(len(by_time[t])) for t in t_sorted]
        ax_util.plot(mean_xs, mean_ys, label="Fleet mean", color="black", linestyle="--", linewidth=1.6)

    if max_mem_gib > 0.0:
        ax_mem.axhline(max_mem_gib, color="black", linestyle="--", linewidth=1.1, label=f"Cap ({max_mem_gib:.1f} GiB)")
        ax_mem.set_ylim(0.0, max_mem_gib * 1.08)

    ax_util.set_title("GPU Compute Utilization (%)")
    ax_util.set_ylabel("Percent")
    ax_util.set_ylim(0.0, _UTIL_YLIM_MAX)
    ax_util.grid(True, alpha=0.3)
    ax_util.legend(loc="lower left", fontsize=8, ncol=2)

    ax_mem.set_title("VRAM Used (GiB)")
    ax_mem.set_ylabel("GiB")
    ax_mem.grid(True, alpha=0.3)
    ax_mem.legend(loc="lower left", fontsize=8, ncol=2)

    ax_pwr.set_title("Power Draw (W)")
    ax_pwr.set_xlabel("Elapsed Hours")
    ax_pwr.set_ylabel("Watts")
    ax_pwr.grid(True, alpha=0.3)

    ax_tmp.set_title("Temperature (C)")
    ax_tmp.set_xlabel("Elapsed Hours")
    ax_tmp.set_ylabel("Celsius")
    ax_tmp.grid(True, alpha=0.3)

    first_name = gpu_names[gpu_ids[0]] if gpu_ids else "GPU"
    fig.suptitle(f"{len(gpu_ids)}x {first_name} Telemetry ({samples[-1].timestamp_utc})", fontsize=12)
    fig.tight_layout()

    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f"{plot_path.name}.", suffix=".png.tmp", dir=str(plot_path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        fig.savefig(tmp_path, format="png", dpi=_PLOT_DPI)
        os.replace(tmp_path, plot_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    finally:
        plt.close(fig)


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments and stream nvidia-smi telemetry or generate the plot."""
    args = _build_arg_parser().parse_args(list(argv) if argv is not None else None)
    if not math.isfinite(args.interval) or args.interval <= 0.0:
        raise ValueError(f"--interval must be finite and > 0, received {args.interval}")
    if not math.isfinite(args.plot_every) or args.plot_every < 0.0:
        raise ValueError(f"--plot-every must be finite and >= 0, received {args.plot_every}")
    if args.duration_minutes is not None and (not math.isfinite(args.duration_minutes) or args.duration_minutes <= 0.0):
        raise ValueError(f"--duration-minutes must be finite and > 0, received {args.duration_minutes}")

    csv_path  : Path = args.csv
    plot_path : Path = csv_path.with_suffix(".png") if args.plot is None else args.plot

    if args.plot_only:
        loaded = _load_csv_samples(csv_path)
        _write_usage_plot(loaded, plot_path)
        print(f"Wrote plot from {len(loaded)} samples -> {plot_path}", flush=True)
        return _EXIT_OK

    stop_flag   : list[bool]                         = [False]
    active_proc : list[subprocess.Popen[str] | None] = [None]

    def _handle_stop(_signum: int, _frame: object) -> None:
        stop_flag[0] = True
        proc = active_proc[0]
        if proc is not None and proc.poll() is None:
            proc.terminate()

    signal.signal(signal.SIGINT, _handle_stop)
    signal.signal(signal.SIGTERM, _handle_stop)

    existing_samples: list[GpuSample] = []
    elapsed_offset = 0.0
    if csv_path.is_file() and csv_path.stat().st_size > 0:
        existing_samples = _load_csv_samples(csv_path)
        if existing_samples:
            elapsed_offset = existing_samples[-1].elapsed_sec + args.interval

    all_samples = list(existing_samples)
    start_mono  = time.monotonic()
    last_plot   = start_mono
    stop_after  = (args.duration_minutes * _SECONDS_PER_MINUTE) if args.duration_minutes is not None else None

    print(
        f"Streaming GPU telemetry (nvidia-smi -lms) -> csv={csv_path} plot={plot_path} interval={args.interval:.1f}s",
        flush=True,
    )
    for tick_samples in stream_nvidia_smi(
        args.interval,
        start_mono     = start_mono,
        elapsed_offset = elapsed_offset,
        stop_flag      = stop_flag,
        active_proc    = active_proc,
    ):
        _append_csv_rows(csv_path, tick_samples)
        all_samples.extend(tick_samples)
        if not args.quiet:
            print(_format_live_line(tick_samples), flush=True)

        now = time.monotonic()
        if args.plot_every > 0.0 and (now - last_plot) >= args.plot_every:
            _write_usage_plot(all_samples, plot_path)
            last_plot = now

        if stop_flag[0] or (stop_after is not None and (now - start_mono) >= stop_after):
            break

    if all_samples:
        _write_usage_plot(all_samples, plot_path)
        print(f"Saved final plot ({len(all_samples)} rows) -> {plot_path}", flush=True)
    return _EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
