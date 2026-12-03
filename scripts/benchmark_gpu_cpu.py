"""Reproducible end-to-end GPU vs CPU benchmark and parity suite for RingSentry.

Measures real host-to-device (H2D), compute, device-to-host (D2H), and file I/O
timings plus VRAM / host RSS usage on synthetic diffraction frames and temporary
TIFF/EDF files, asserting strict numerical parity against the CPU baseline.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
from pathlib import Path
import platform
import statistics
import sys
import tempfile
import threading
import time
import tracemalloc
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import tifffile

if __package__ in (None, ""):
    _REPO_ROOT = Path(__file__).resolve().parents[1]
    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))

from core.edf_io import write_edf
from core.gpu_backend import (
    active_backend_name,
    get_cupy,
    get_opencl_runtime,
    gpu_hot_pixel_replace,
    select_discrete_opencl_device,
)
from core.overexposure_repair import near_bright_mask
from core.processing import apply_processing, apply_processing_batch
from core.quality import analyze_image_quality, detect_ring_outliers
from core.worker import process_files_batch


def _host_ram_gib() -> Optional[float]:
    try:
        import psutil  # type: ignore[import-not-found]

        return round(float(psutil.virtual_memory().total) / (1024 ** 3), 2)
    except Exception:
        pass
    if os.name == "nt":
        try:
            class _MemStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemStatus()
            stat.dwLength = ctypes.sizeof(_MemStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return round(float(stat.ullTotalPhys) / (1024 ** 3), 2)
        except Exception:
            return None
    return None


def _process_rss_mib() -> Optional[float]:
    try:
        import psutil  # type: ignore[import-not-found]

        return float(psutil.Process(os.getpid()).memory_info().rss) / (1024 ** 2)
    except Exception:
        pass
    if os.name == "nt":
        try:
            class _ProcMemCounters(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = _ProcMemCounters()
            counters.cb = ctypes.sizeof(_ProcMemCounters)
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(
                handle, ctypes.byref(counters), counters.cb
            ):
                return float(counters.WorkingSetSize) / (1024 ** 2)
        except Exception:
            return None
    return None


def _collect_hardware_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_processor": platform.processor(),
        "cpu_logical_cores": os.cpu_count(),
        "host_ram_gib": _host_ram_gib(),
        "active_backend_auto": active_backend_name("auto"),
        "cupy": None,
        "opencl": None,
    }
    cp = get_cupy("auto")
    if cp is not None:
        dev_id = int(cp.cuda.runtime.getDevice())
        props = cp.cuda.runtime.getDeviceProperties(dev_id)
        name_raw = props.get("name", b"")
        name = name_raw.decode("utf-8", errors="replace") if isinstance(name_raw, bytes) else str(name_raw)
        free_b, total_b = cp.cuda.runtime.memGetInfo()
        info["cupy"] = {
            "version": str(getattr(cp, "__version__", "")),
            "cuda_runtime": int(cp.cuda.runtime.runtimeGetVersion()),
            "device_name": name,
            "vram_free_mib": round(free_b / (1024 ** 2), 1),
            "vram_total_mib": round(total_b / (1024 ** 2), 1),
        }

    ocl_sel = select_discrete_opencl_device("auto")
    ocl_rt = get_opencl_runtime("auto")
    if ocl_sel is not None and ocl_rt is not None:
        p_idx, d_idx, dev = ocl_sel
        cl, _ctx, _queue = ocl_rt
        dev_name = str(getattr(dev, "name", ""))
        if "gfx1036" in dev_name.lower():
            raise RuntimeError(f"Integrated AMD iGPU must NOT be selected: {dev_name!r}")
        exts = str(getattr(dev, "extensions", ""))
        info["opencl"] = {
            "pyopencl_version": str(getattr(cl, "__version__", "")),
            "platform_index": p_idx,
            "device_index": d_idx,
            "device_name": dev_name,
            "compute_units": int(getattr(dev, "max_compute_units", 0) or 0),
            "fp64": "cl_khr_fp64" in exts,
            "global_mem_gib": round(float(getattr(dev, "global_mem_size", 0) or 0) / (1024 ** 3), 2),
        }
    return info


def _make_synthetic_frame(size: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.indices((size, size), dtype=np.float32)
    c = (size - 1) * 0.5
    r = np.hypot(xx - c, yy - c)
    frame = (
        60.0
        + 900.0 * np.exp(-0.5 * ((r - size * 0.18) / max(2.0, size * 0.015)) ** 2)
        + 420.0 * np.exp(-0.5 * ((r - size * 0.36) / max(2.5, size * 0.02)) ** 2)
        + rng.normal(0.0, 2.5, size=(size, size)).astype(np.float32)
    )
    for ry, rx in (
        (size // 9, size // 8),
        (size // 4, (size * 7) // 10),
        ((size * 3) // 4, size // 3),
        ((size * 5) // 6, (size * 4) // 5),
    ):
        frame[ry, rx] = 28000.0
    frame[3, 3] = np.nan
    return np.ascontiguousarray(frame, dtype=np.float32)


def _sync_cupy(cp: Any) -> None:
    if cp is not None:
        cp.cuda.Stream.null.synchronize()


def _measure_transfer_ms(cp: Any, arr: np.ndarray, out_shape: Tuple[int, int]) -> float:
    if cp is None:
        return 0.0
    contig = np.ascontiguousarray(arr, dtype=np.float32)
    d_dummy = cp.empty(out_shape, dtype=cp.float32)
    _sync_cupy(cp)
    t0 = time.perf_counter()
    d_in = cp.asarray(contig)
    _sync_cupy(cp)
    _host_out = cp.asnumpy(d_dummy)
    _sync_cupy(cp)
    del d_in, d_dummy, _host_out
    return (time.perf_counter() - t0) * 1000.0


def _time_fn(fn, repeats: int, *, cp_sync: Any = None) -> Tuple[Any, float, float, float]:
    out = fn()
    _sync_cupy(cp_sync)
    tracemalloc.start()
    rss_before = _process_rss_mib() or 0.0
    peak_vram_mib = 0.0
    if cp_sync is not None:
        pool = cp_sync.get_default_memory_pool()
        vram_base = pool.used_bytes()
    else:
        pool = None
        vram_base = 0
    times_ms: List[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        _sync_cupy(cp_sync)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        if pool is not None:
            peak_vram_mib = max(peak_vram_mib, max(0, pool.total_bytes() - vram_base) / (1024 ** 2))
    _cur, peak_py = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_after = _process_rss_mib() or rss_before
    host_mem_mib = max(peak_py / (1024 ** 2), max(0.0, rss_after - rss_before))
    return out, statistics.median(times_ms), peak_vram_mib, host_mem_mib


def _bench_apply_processing(sizes: Sequence[int], repeats: int) -> List[Dict[str, Any]]:
    cp = get_cupy("auto")
    ocl_ok = get_opencl_runtime("auto") is not None
    records: List[Dict[str, Any]] = []

    for sz in sizes:
        raw = _make_synthetic_frame(sz)
        dark = np.full_like(raw, 4.0)
        flat = np.full_like(raw, 1.05)
        flat[0, 0] = 0.0
        mask = np.zeros(raw.shape, dtype=np.uint8)
        mask[sz // 8:sz // 8 + 4, sz // 8:sz // 8 + 4] = 1
        kwargs = dict(
            dark_frame=dark,
            flat_frame=flat,
            flat_is_dark_subtracted=True,
            mask_frame=mask,
            bg_offset=2.0,
            pclip_low=0.5,
            pclip_high=99.9,
            clip_negative=True,
            hot_pixel_enable=True,
            hot_pixel_window=3,
            hot_pixel_sigma=8.0,
            bin_factor=2,
            intensity_transform="log1p",
            gamma=1.1,
            norm_mode="minmax",
        )

        # Measure data prep cost explicitly
        t_prep0 = time.perf_counter()
        _ = np.ascontiguousarray(raw, dtype=np.float32)
        prep_ms = (time.perf_counter() - t_prep0) * 1000.0

        out_cpu, cpu_ms, _, cpu_host_mib = _time_fn(
            lambda r=raw, kw=kwargs: apply_processing(r, device="cpu", **kw), repeats=repeats
        )

        row: Dict[str, Any] = {
            "size": f"{sz}x{sz}",
            "prep_ms": round(prep_ms, 3),
            "cpu_ms": round(cpu_ms, 3),
            "cpu_host_mib": round(cpu_host_mib, 2),
        }

        if cp is not None:
            xfer_ms = _measure_transfer_ms(cp, raw, out_cpu.shape)
            out_cupy, cupy_ms, cupy_vram_mib, cupy_host_mib = _time_fn(
                lambda r=raw, kw=kwargs: apply_processing(r, device="cupy", **kw),
                repeats=repeats,
                cp_sync=cp,
            )
            nan_eq = bool(np.array_equal(np.isnan(out_cupy), np.isnan(out_cpu)))
            max_diff = float(np.nanmax(np.abs(out_cupy - out_cpu)))
            if not nan_eq or not np.isfinite(max_diff) or max_diff > 1e-4:
                raise AssertionError(
                    f"apply_processing CuPy parity failed at {sz}x{sz}: "
                    f"nan_eq={nan_eq}, max_diff={max_diff}"
                )
            row["cupy"] = {
                "total_ms": round(cupy_ms, 3),
                "transfer_ms": round(xfer_ms, 3),
                "compute_est_ms": round(max(0.0, cupy_ms - xfer_ms), 3),
                "speedup_vs_cpu": round(cpu_ms / max(cupy_ms, 1e-6), 2),
                "peak_vram_mib": round(cupy_vram_mib, 2),
                "host_mem_mib": round(cupy_host_mib, 2),
                "nan_eq": nan_eq,
                "max_abs_diff": float(f"{max_diff:.3e}"),
            }

        if ocl_ok:
            out_ocl, ocl_ms, _, ocl_host_mib = _time_fn(
                lambda r=raw, kw=kwargs: apply_processing(r, device="opencl", **kw), repeats=repeats
            )
            nan_eq_ocl = bool(np.array_equal(np.isnan(out_ocl), np.isnan(out_cpu)))
            max_diff_ocl = float(np.nanmax(np.abs(out_ocl - out_cpu)))
            if not nan_eq_ocl or not np.isfinite(max_diff_ocl) or max_diff_ocl > 1e-4:
                raise AssertionError(
                    f"apply_processing OpenCL parity failed at {sz}x{sz}: "
                    f"nan_eq={nan_eq_ocl}, max_diff={max_diff_ocl}"
                )
            row["opencl"] = {
                "total_ms": round(ocl_ms, 3),
                "speedup_vs_cpu": round(cpu_ms / max(ocl_ms, 1e-6), 2),
                "host_mem_mib": round(ocl_host_mib, 2),
                "nan_eq": nan_eq_ocl,
                "max_abs_diff": float(f"{max_diff_ocl:.3e}"),
            }

        # Standalone hot_pixel_3x3 benchmark
        hp_cpu, hp_cpu_ms, _, _ = _time_fn(
            lambda r=raw: apply_processing(r, hot_pixel_enable=True, hot_pixel_window=3, device="cpu"),
            repeats=repeats,
        )
        row["hot_pixel_3x3"] = {"cpu_ms": round(hp_cpu_ms, 3)}
        if cp is not None:
            hp_res, hp_cupy_ms, _, _ = _time_fn(
                lambda r=raw: gpu_hot_pixel_replace(r, window=3, sigma=8.0, device="cupy"),
                repeats=repeats,
                cp_sync=cp,
            )
            assert hp_res is not None
            hp_diff = float(np.nanmax(np.abs(hp_res[0] - hp_cpu)))
            if hp_diff > 1e-5:
                raise AssertionError(f"hot_pixel_3x3 CuPy parity failed at {sz}x{sz}: {hp_diff}")
            row["hot_pixel_3x3"]["cupy_ms"] = round(hp_cupy_ms, 3)
            row["hot_pixel_3x3"]["cupy_speedup"] = round(hp_cpu_ms / max(hp_cupy_ms, 1e-6), 2)

        records.append(row)
    return records


def _bench_qc_and_masks(sizes: Sequence[int], repeats: int) -> List[Dict[str, Any]]:
    cp = get_cupy("auto")
    ocl_ok = get_opencl_runtime("auto") is not None
    records: List[Dict[str, Any]] = []

    for sz in sizes:
        raw = _make_synthetic_frame(sz)
        entry: Dict[str, Any] = {"size": f"{sz}x{sz}"}

        # 1. analyze_image_quality
        qc_cpu, qc_cpu_ms, _, _ = _time_fn(
            lambda r=raw: analyze_image_quality(r, source_name="bench.tif", device="cpu"),
            repeats=repeats,
        )
        qc_entry: Dict[str, Any] = {"cpu_ms": round(qc_cpu_ms, 3)}
        if cp is not None:
            qc_gpu, qc_gpu_ms, _, _ = _time_fn(
                lambda r=raw: analyze_image_quality(r, source_name="bench.tif", device="cupy"),
                repeats=repeats,
                cp_sync=cp,
            )
            for k in ("finite_count", "nan_count", "inf_count", "suspected_extreme_count", "isolated_extreme_count"):
                if qc_gpu.stats[k] != qc_cpu.stats[k]:
                    raise AssertionError(f"QC integer mismatch on {k} at {sz}x{sz}")
            max_stat_diff = max(
                abs(float(qc_gpu.stats[k]) - float(qc_cpu.stats[k]))
                for k in ("min", "max", "mean", "std", "median", "p1", "p99")
            )
            if max_stat_diff > 1e-10:
                raise AssertionError(f"QC float mismatch at {sz}x{sz}: {max_stat_diff}")
            qc_entry["cupy_ms"] = round(qc_gpu_ms, 3)
            qc_entry["speedup"] = round(qc_cpu_ms / max(qc_gpu_ms, 1e-6), 2)
            qc_entry["max_stat_diff"] = float(f"{max_stat_diff:.3e}")
        entry["analyze_image_quality"] = qc_entry

        # 2. detect_ring_outliers
        cx = (sz - 1) * 0.5
        ring_cpu, ring_cpu_ms, _, _ = _time_fn(
            lambda r=raw, c=cx: detect_ring_outliers(r, c, c, radial_bins=256, sigma=6.0, device="cpu"),
            repeats=repeats,
        )
        ring_entry: Dict[str, Any] = {"cpu_ms": round(ring_cpu_ms, 3)}
        if cp is not None:
            ring_gpu, ring_gpu_ms, _, _ = _time_fn(
                lambda r=raw, c=cx: detect_ring_outliers(r, c, c, radial_bins=256, sigma=6.0, device="cupy"),
                repeats=repeats,
                cp_sync=cp,
            )
            if not np.array_equal(ring_gpu, ring_cpu):
                raise AssertionError(f"detect_ring_outliers parity failed at {sz}x{sz}")
            ring_entry["cupy_ms"] = round(ring_gpu_ms, 3)
            ring_entry["speedup"] = round(ring_cpu_ms / max(ring_gpu_ms, 1e-6), 2)
            ring_entry["exact_match"] = True
        entry["detect_ring_outliers"] = ring_entry

        # 3. near_bright_mask
        cbf = np.full((sz, sz), 100, dtype=np.int32)
        cbf[sz // 2 - 4:sz // 2 + 4, sz // 2 - 4:sz // 2 + 4] = 25000
        cbf[sz // 2, sz // 2 + 6] = 0
        cbf[2, 2] = 0
        zmask = cbf == 0
        nb_cpu, nb_cpu_ms, _, _ = _time_fn(
            lambda d=cbf, z=zmask: near_bright_mask(d, z, 20000, 3, device="cpu"),
            repeats=repeats,
        )
        nb_entry: Dict[str, Any] = {"cpu_ms": round(nb_cpu_ms, 3)}
        if cp is not None:
            nb_cupy, nb_cupy_ms, _, _ = _time_fn(
                lambda d=cbf, z=zmask: near_bright_mask(d, z, 20000, 3, device="cupy"),
                repeats=repeats,
                cp_sync=cp,
            )
            if not np.array_equal(nb_cupy, nb_cpu):
                raise AssertionError(f"near_bright_mask CuPy parity failed at {sz}x{sz}")
            nb_entry["cupy_ms"] = round(nb_cupy_ms, 3)
            nb_entry["cupy_speedup"] = round(nb_cpu_ms / max(nb_cupy_ms, 1e-6), 2)
        if ocl_ok:
            nb_ocl, nb_ocl_ms, _, _ = _time_fn(
                lambda d=cbf, z=zmask: near_bright_mask(d, z, 20000, 3, device="opencl"),
                repeats=repeats,
            )
            if not np.array_equal(nb_ocl, nb_cpu):
                raise AssertionError(f"near_bright_mask OpenCL parity failed at {sz}x{sz}")
            nb_entry["opencl_ms"] = round(nb_ocl_ms, 3)
            nb_entry["opencl_speedup"] = round(nb_cpu_ms / max(nb_ocl_ms, 1e-6), 2)
        entry["near_bright_mask"] = nb_entry

        records.append(entry)
    return records


def _bench_batch_e2e(
    batch_frames: int,
    worker_counts: Sequence[int],
    frame_size: int = 2048,
) -> Dict[str, Any]:
    cp = get_cupy("auto")
    base = _make_synthetic_frame(frame_size)
    frames = [base + float(i) for i in range(batch_frames)]
    dark = np.full_like(base, 4.0)
    flat = np.full_like(base, 1.05)
    mask = np.zeros(base.shape, dtype=np.uint8)
    mask[10:20, 10:20] = 1
    proc_opts = dict(
        dark_frame=dark,
        flat_frame=flat,
        mask_frame=mask,
        pclip_low=0.5,
        pclip_high=99.5,
        hot_pixel_enable=True,
        hot_pixel_window=3,
        hot_pixel_sigma=8.0,
        bin_factor=2,
        intensity_transform="log1p",
        norm_mode="minmax",
    )

    t0 = time.perf_counter()
    mem_cpu = apply_processing_batch(frames, device="cpu", max_batch=batch_frames, **proc_opts)
    mem_cpu_s = time.perf_counter() - t0

    mem_auto_s = mem_cpu_s
    if cp is not None:
        _ = apply_processing_batch(frames[:1], device="auto", max_batch=1, **proc_opts)
        _sync_cupy(cp)
        t0 = time.perf_counter()
        mem_auto = apply_processing_batch(frames, device="auto", max_batch=batch_frames, **proc_opts)
        _sync_cupy(cp)
        mem_auto_s = time.perf_counter() - t0
        for g, c in zip(mem_auto, mem_cpu):
            if not np.allclose(g, c, rtol=1e-5, atol=1e-4, equal_nan=True):
                raise AssertionError("apply_processing_batch parity failed")

    file_runs: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="ringsentry_bench_") as tmp_str:
        tmp = Path(tmp_str)
        in_dir = tmp / "in"
        in_dir.mkdir()
        input_paths: List[Path] = []
        for idx in range(batch_frames):
            if idx % 2 == 0:
                p = in_dir / f"frame_{idx:03d}.tif"
                tifffile.imwrite(str(p), frames[idx])
            else:
                p = in_dir / f"frame_{idx:03d}.edf"
                write_edf(frames[idx], p)
            input_paths.append(p)

        cancel_evt = threading.Event()
        xy_opts = {
            "header": True,
            "one_based": False,
            "skip_zeros": False,
            "zero_tol": 0.0,
            "y_axis_origin": "top-left",
        }
        total_mpix = (batch_frames * frame_size * frame_size) / 1e6

        for dev in ("cpu", "auto"):
            if dev == "auto" and cp is None:
                continue
            for workers in worker_counts:
                out_dir = tmp / f"out_{dev}_w{workers}"
                out_dir.mkdir()
                args_list = [
                    (
                        p,
                        Path(p.name),
                        in_dir,
                        out_dir,
                        ["npy", "edf"],
                        xy_opts,
                        {},
                        "/entry/data/data",
                        proc_opts,
                        cancel_evt,
                        True,
                    )
                    for p in input_paths
                ]
                t_start = time.perf_counter()
                logs = process_files_batch(args_list, max_workers=workers, device=dev)
                _sync_cupy(cp if dev == "auto" else None)
                elapsed_s = time.perf_counter() - t_start
                if len(logs) != batch_frames or not all(
                    any(line.startswith("SUCCESS:") for line in entry) for entry in logs
                ):
                    raise AssertionError(f"process_files_batch failed for dev={dev}, workers={workers}")
                file_runs.append({
                    "device": dev,
                    "workers": int(workers),
                    "wall_s": round(elapsed_s, 3),
                    "frames_per_s": round(batch_frames / max(elapsed_s, 1e-6), 2),
                    "mpix_per_s": round(total_mpix / max(elapsed_s, 1e-6), 2),
                })

    return {
        "frame_shape": f"{frame_size}x{frame_size}",
        "batch_frames": batch_frames,
        "in_memory_batch": {
            "cpu_s": round(mem_cpu_s, 3),
            "auto_s": round(mem_auto_s, 3),
            "speedup": round(mem_cpu_s / max(mem_auto_s, 1e-6), 2),
        },
        "file_e2e_runs": file_runs,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="RingSentry GPU/CPU E2E benchmark and parity suite")
    parser.add_argument("--sizes", default="256,1024,2048,4096", help="Comma-separated square image sizes")
    parser.add_argument("--batch-frames", type=int, default=8, help="Frame count for batch E2E benchmark")
    parser.add_argument("--workers", default="1,4,8,16", help="Comma-separated worker counts for file batch")
    parser.add_argument("--repeats", type=int, default=3, help="Timed repeats per measurement")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON report path")
    args = parser.parse_args(argv)

    sizes = [int(s.strip()) for s in args.sizes.split(",") if s.strip()]
    worker_counts = [int(w.strip()) for w in args.workers.split(",") if w.strip()]

    hw = _collect_hardware_info()
    print("=== Hardware & Backends ===")
    print(json.dumps(hw, indent=2))

    proc_records = _bench_apply_processing(sizes, repeats=max(1, args.repeats))
    print("\n=== apply_processing & hot_pixel_3x3 ===")
    print(json.dumps(proc_records, indent=2))

    qc_records = _bench_qc_and_masks(sizes, repeats=max(1, args.repeats))
    print("\n=== QC & Masks ===")
    print(json.dumps(qc_records, indent=2))

    batch_summary = _bench_batch_e2e(
        batch_frames=max(2, args.batch_frames),
        worker_counts=worker_counts,
        frame_size=2048 if 2048 in sizes else sizes[-1],
    )
    print("\n=== Batch E2E ===")
    print(json.dumps(batch_summary, indent=2))

    report = {
        "hardware": hw,
        "apply_processing": proc_records,
        "qc_and_masks": qc_records,
        "batch_e2e": batch_summary,
        "parity_passed": True,
    }
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
