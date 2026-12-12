"""Unit tests for default-on discrete GPU acceleration and CPU fallback in RingSentry."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
import warnings

import numpy as np
import pytest

from core import gpu_backend
from core.gpu_backend import (
    active_backend_name,
    device_context,
    gpu_disabled,
    gpu_hot_pixel_replace,
    gpu_nanpercentiles,
    recommended_io_workers,
    run_vram_batched,
    score_opencl_gpu_device,
    select_discrete_opencl_device,
    vram_batch_size,
)
from core.overexposure_repair import ProcessConfig, array_stats, near_bright_mask
from core.processing import apply_processing, apply_processing_batch
from core.quality import analyze_image_quality, detect_ring_outliers
from core.utils import rebin_mean_2d, summarize_array_stats
from core.worker import process_files_batch


def _make_diffraction_frame(shape: tuple[int, int] = (256, 256)) -> np.ndarray:
    rng = np.random.default_rng(123)
    yy, xx = np.indices(shape, dtype=np.float32)
    r = np.hypot(xx - 128.0, yy - 128.0)
    frame = (
        50.0
        + 800.0 * np.exp(-0.5 * ((r - 48.0) / 2.5) ** 2)
        + 350.0 * np.exp(-0.5 * ((r - 92.0) / 3.0) ** 2)
        + rng.normal(0.0, 2.0, size=shape).astype(np.float32)
    )
    # Isolated zingers scaled to shape
    h, w = shape
    for ry, rx in ((h // 10, w // 10), (h // 5, (w * 7) // 10), ((h * 3) // 4, w // 4), ((h * 4) // 5, (w * 4) // 5)):
        frame[ry, rx] = 25000.0
    frame[5, 5] = np.nan
    return frame.astype(np.float32)


def test_opencl_ranking_selects_discrete_nvidia_over_gfx1036(monkeypatch):
    cl = SimpleNamespace(device_type=SimpleNamespace(GPU=4))
    monkeypatch.setitem(sys.modules, "pyopencl", cl)

    nvidia = score_opencl_gpu_device(
        platform_name="NVIDIA CUDA",
        device_name="NVIDIA GeForce RTX 5060 Ti",
        vendor_name="NVIDIA Corporation",
        vendor_id=0x10DE,
        host_unified_memory=False,
        max_compute_units=36,
    )
    igpu = score_opencl_gpu_device(
        platform_name="AMD Accelerated Parallel Processing",
        device_name="gfx1036",
        vendor_name="Advanced Micro Devices, Inc.",
        vendor_id=0x1002,
        host_unified_memory=True,
        max_compute_units=1,
    )
    assert nvidia > igpu

    fake_igpu = SimpleNamespace(
        type=cl.device_type.GPU,
        name="gfx1036",
        vendor="Advanced Micro Devices, Inc.",
        vendor_id=0x1002,
        host_unified_memory=True,
        max_compute_units=1,
        global_mem_size=int(36.03 * 1024**3),
    )
    fake_rtx = SimpleNamespace(
        type=cl.device_type.GPU,
        name="NVIDIA GeForce RTX 5060 Ti",
        vendor="NVIDIA Corporation",
        vendor_id=0x10DE,
        host_unified_memory=False,
        max_compute_units=36,
        global_mem_size=int(15.90 * 1024**3),
    )
    fake_platforms = [
        SimpleNamespace(name="AMD Accelerated Parallel Processing", get_devices=lambda: [fake_igpu]),
        SimpleNamespace(name="NVIDIA CUDA", get_devices=lambda: [fake_rtx]),
    ]
    cl.get_platforms = lambda: fake_platforms
    gpu_backend._CACHE.pop("ocl_dev", None)
    try:
        sel = select_discrete_opencl_device("auto")
        assert sel is not None
        assert sel[:2] == (1, 0)
        assert sel[2] is fake_rtx
    finally:
        gpu_backend._CACHE.pop("ocl_dev", None)


def test_default_on_gpu_opencl_tier_and_cpu_fallback(monkeypatch):
    monkeypatch.delenv("RINGSENTRY_GPU", raising=False)
    monkeypatch.delenv("SYNRAD_GPU", raising=False)
    assert not gpu_disabled("auto")
    monkeypatch.delenv("RINGSENTRY_DEVICE", raising=False)
    runtime = {"cupy": object(), "ocl_dev": (0, 0, object()), "ocl_rt": (object(), object(), object())}
    monkeypatch.setattr(gpu_backend, "_CACHE", runtime)
    assert active_backend_name("auto") == "cupy"
    runtime["cupy"] = None
    assert active_backend_name("auto") == "opencl"
    assert active_backend_name("opencl") == "opencl"
    assert active_backend_name("cpu") == "cpu"
    runtime["ocl_dev"] = None
    assert active_backend_name("auto") == "cpu"
    assert active_backend_name("opencl") == "cpu"

    with device_context("cpu"):
        assert gpu_disabled()
        assert active_backend_name() == "cpu"

    monkeypatch.setenv("RINGSENTRY_GPU", "0")
    assert gpu_disabled("auto")
    monkeypatch.delenv("RINGSENTRY_GPU")
    monkeypatch.setenv("SYNRAD_GPU", "0")
    assert gpu_disabled("auto")
    monkeypatch.delenv("SYNRAD_GPU")

    assert 1 <= vram_batch_size((2048, 2048), max_batch=64) <= 64
    assert recommended_io_workers() >= 2


@pytest.mark.parametrize("dev", ["auto", "opencl"])
def test_processing_quality_ring_outliers_and_near_bright_match_cpu(dev: str):
    raw = _make_diffraction_frame((256, 256))
    dark = np.full_like(raw, 5.0)
    flat = np.ones_like(raw) * 1.05
    flat[0, 0] = 0.0
    mask = np.zeros(raw.shape, dtype=np.uint8)
    mask[10:14, 10:14] = 1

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
    out_gpu = apply_processing(raw, device=dev, **kwargs)
    out_cpu = apply_processing(raw, device="cpu", **kwargs)
    assert out_gpu.dtype == np.float32
    assert np.array_equal(np.isnan(out_gpu), np.isnan(out_cpu))
    np.testing.assert_allclose(out_gpu, out_cpu, rtol=1e-5, atol=1e-5, equal_nan=True)

    qc_gpu = analyze_image_quality(raw, source_name="ring.tif", device=dev)
    qc_cpu = analyze_image_quality(raw, source_name="ring.tif", device="cpu")
    for k in ("finite_count", "nan_count", "inf_count", "suspected_extreme_count", "isolated_extreme_count"):
        assert qc_gpu.stats[k] == qc_cpu.stats[k]
    for k in ("min", "max", "mean", "std", "median", "p1", "p99"):
        assert qc_gpu.stats[k] == pytest.approx(qc_cpu.stats[k], rel=1e-5, abs=1e-4)

    ring_gpu = detect_ring_outliers(raw, 128.0, 128.0, radial_bins=128, sigma=6.0, device=dev)
    ring_cpu = detect_ring_outliers(raw, 128.0, 128.0, radial_bins=128, sigma=6.0, device="cpu")
    assert np.array_equal(ring_gpu, ring_cpu)
    assert ring_gpu[51, 179] and ring_gpu[192, 64]

    cbf_img = np.full((256, 256), 100, dtype=np.int32)
    cbf_img[120:125, 120:125] = 25000
    cbf_img[122, 126] = 0
    cbf_img[10, 10] = 0
    zmask = cbf_img == 0
    nb_gpu = near_bright_mask(cbf_img, zmask, bright_threshold=20000, radius=3, device=dev)
    nb_cpu = near_bright_mask(cbf_img, zmask, bright_threshold=20000, radius=3, device="cpu")
    assert np.array_equal(nb_gpu, nb_cpu)
    assert bool(nb_gpu[122, 126]) and not bool(nb_gpu[10, 10])


def test_vram_batching_oom_halving_and_multithreaded_worker(tmp_path: Path, monkeypatch):
    frames = [_make_diffraction_frame((128, 128)) for _ in range(5)]
    batch_gpu = apply_processing_batch(frames, hot_pixel_enable=True, device="auto", max_batch=4)
    batch_cpu = apply_processing_batch(frames, hot_pixel_enable=True, device="cpu", max_batch=4)
    for g, c in zip(batch_gpu, batch_cpu):
        np.testing.assert_allclose(g, c, rtol=1e-5, atol=1e-5, equal_nan=True)

    # Simulate OOM on chunks > 1 so run_vram_batched halves chunk size automatically
    attempts: list[int] = []

    def flaky_batch(sub, _dev):
        attempts.append(len(sub))
        if len(sub) > 1:
            raise MemoryError("Simulated VRAM OutOfMemoryError")
        return [np.asarray(f) + 1.0 for f in sub]

    with monkeypatch.context() as m:
        m.setattr(gpu_backend, "active_backend_name", lambda _: "opencl")
        m.setattr(gpu_backend, "vram_batch_size", lambda *args, **kwargs: 4)
        m.setattr(gpu_backend, "get_cupy", lambda _: None)
        recovered = run_vram_batched(frames[:4], flaky_batch, lambda f: f + 1.0, device="auto", max_batch=4)
    assert attempts == [4, 2, 1, 1, 1, 1]
    np.testing.assert_array_equal(recovered, np.asarray(frames[:4]) + 1.0)

    cfg_auto = ProcessConfig(input_dir=tmp_path, output_dir=tmp_path / "out", workers=0).normalized()
    assert cfg_auto.workers >= 2

    in_dir = tmp_path / "in_files"
    out_dir = tmp_path / "out_files"
    in_dir.mkdir()
    out_dir.mkdir()
    import tifffile

    paths = []
    for idx in range(3):
        p = in_dir / f"frame_{idx:03d}.tif"
        tifffile.imwrite(str(p), frames[idx])
        paths.append(p)

    cancel_evt = threading.Event()
    xy_opts = {"header": True, "one_based": False, "skip_zeros": False, "zero_tol": 0.0, "y_axis_origin": "top"}
    proc_opts = {"hot_pixel_enable": True, "hot_pixel_window": 3, "hot_pixel_sigma": 8.0, "lossless_matrix": False}
    args_list = [
        (p, Path(p.name), in_dir, out_dir, ["npy"], xy_opts, {}, "/entry/data/data", proc_opts, cancel_evt, True)
        for p in paths
    ]
    logs_batch = process_files_batch(args_list, max_workers=3, device="auto")
    assert len(logs_batch) == 3
    assert all(any(line.startswith("SUCCESS:") for line in logs) for logs in logs_batch)


@pytest.mark.parametrize("dev", ["auto", "opencl", "cpu"])
def test_adversarial_edge_cases_empty_1px_thin_nan_non_contiguous_and_validation(dev: str, monkeypatch):
    # Empty 2D arrays
    empty = np.empty((0, 8), dtype=np.float32)
    assert apply_processing(empty, hot_pixel_enable=True, device=dev).shape == (0, 8)
    qc_empty = analyze_image_quality(empty, device=dev)
    assert qc_empty.stats["total_pixels"] == 0 and qc_empty.stats["finite_count"] == 0
    assert detect_ring_outliers(empty, device=dev).shape == (0, 8)
    assert near_bright_mask(empty, np.zeros((0, 8), dtype=bool), 100, 2, device=dev).shape == (0, 8)
    assert np.isnan(array_stats(empty)[0])
    assert "finite=0/0" in summarize_array_stats(empty)

    # 1-element and thin (1, 4096) / (4096, 1) arrays (exercises OpenCL 3x3 reflect guard)
    one = np.array([[42.0]], dtype=np.float32)
    assert apply_processing(one, hot_pixel_enable=True, device=dev)[0, 0] == pytest.approx(42.0)
    thin_row = np.full((1, 4096), 10.0, dtype=np.float32)
    thin_row[0, 2048] = 99999.0
    thin_gpu = apply_processing(thin_row, hot_pixel_enable=True, hot_pixel_window=3, device=dev)
    thin_cpu = apply_processing(thin_row, hot_pixel_enable=True, hot_pixel_window=3, device="cpu")
    np.testing.assert_allclose(thin_gpu, thin_cpu, rtol=1e-5, atol=1e-5)

    # All-NaN large frame
    all_nan = np.full((128, 128), np.nan, dtype=np.float32)
    proc_nan = apply_processing(all_nan, hot_pixel_enable=True, pclip_low=1.0, pclip_high=99.0, device=dev)
    assert np.all(np.isnan(proc_nan))
    qc_nan = analyze_image_quality(all_nan, device=dev)
    assert qc_nan.stats["finite_count"] == 0 and qc_nan.stats["nan_count"] == 16384
    assert not np.any(detect_ring_outliers(all_nan, device=dev))

    # Rebin preserves inf semantics identically to np.nanmean
    inf_img = np.ones((128, 128), dtype=np.float32)
    inf_img[0, 0] = np.inf
    inf_img[0, 1] = np.nan
    with device_context(dev):
        reb = rebin_mean_2d(inf_img, 2)
    with device_context("cpu"):
        reb_cpu = rebin_mean_2d(inf_img, 2)
    np.testing.assert_allclose(reb, reb_cpu, rtol=1e-6, atol=1e-6, equal_nan=True)
    assert np.isposinf(reb[0, 0])

    # Non-contiguous, negative-stride, read-only uint16 views
    base = np.arange(128 * 128, dtype=np.uint16).reshape(128, 128)
    view = base[::-1, ::-1]
    view.setflags(write=False)
    out_gpu = apply_processing(view, hot_pixel_enable=True, bin_factor=2, device=dev)
    out_cpu = apply_processing(view, hot_pixel_enable=True, bin_factor=2, device="cpu")
    np.testing.assert_allclose(out_gpu, out_cpu, rtol=1e-5, atol=1e-5, equal_nan=True)
    qc_v_gpu = analyze_image_quality(view, device=dev)
    qc_v_cpu = analyze_image_quality(view, device="cpu")
    assert qc_v_gpu.stats["saturated_high_count"] == qc_v_cpu.stats["saturated_high_count"]
    assert qc_v_gpu.stats["mean"] == pytest.approx(qc_v_cpu.stats["mean"], rel=1e-6)

    # Validation errors MUST raise ValueError (never silently swallowed by GPU fallback)
    valid_img = np.ones((64, 64), dtype=np.float32)
    with pytest.raises(ValueError):
        near_bright_mask(valid_img, np.zeros((32, 32), dtype=bool), 100, 2, device=dev)
    with pytest.raises(ValueError):
        gpu_hot_pixel_replace(np.ones((64,), dtype=np.float32), device=dev)
    with pytest.raises(ValueError):
        gpu_nanpercentiles(valid_img, [-1.0, 50.0], device=dev)
    with pytest.raises(ValueError):
        detect_ring_outliers(valid_img, sigma=float("nan"), device=dev)
    with pytest.raises(ValueError):
        detect_ring_outliers(valid_img, mask=np.ones((8, 8), dtype=bool), device=dev)
    with pytest.raises(ValueError):
        vram_batch_size((-1, 64))
    with pytest.raises(ValueError):
        vram_batch_size((64, 64), safety_fraction=0.0)
    cpu_called = False

    def _fail_val(*_args, **_kwargs):
        raise ValueError("bad-param")

    def _mark_cpu(f):
        nonlocal cpu_called
        cpu_called = True
        return f

    if dev != "cpu":
        monkeypatch.setattr(gpu_backend, "active_backend_name", lambda _: "opencl")
        with pytest.raises(ValueError, match="bad-param"):
            run_vram_batched([valid_img], _fail_val, _mark_cpu, device=dev)
        assert not cpu_called
    else:
        with pytest.raises(ValueError, match="bad-param"):
            run_vram_batched([valid_img], _fail_val, _fail_val, device=dev)


@pytest.mark.parametrize("count", [1, 3])
def test_batch_cannot_silently_shift_frame_indices(monkeypatch, count):
    monkeypatch.setattr(gpu_backend, "active_backend_name", lambda _: "opencl")
    monkeypatch.setattr(gpu_backend, "vram_batch_size", lambda *args, **kwargs: 2)
    frames = [np.full((2, 2), i) for i in range(3)]
    with pytest.raises(ValueError, match="2 frames"):
        run_vram_batched(frames, lambda sub, _: [sub[0]] * count, lambda f: f, device="opencl")


def test_cpu_only_batches_preserve_order_without_gpu_callbacks(monkeypatch):
    monkeypatch.setattr(gpu_backend, "_CACHE", {"cupy": None, "ocl_dev": None})
    frames = [np.full((2, 2), i) for i in range(5)]
    result = run_vram_batched(frames, lambda *_: pytest.fail("unexpected GPU"), lambda f: f + 2)
    np.testing.assert_array_equal(result, np.asarray(frames) + 2)


def test_device_context_opencl_honored_for_auto_default(monkeypatch):
    runtime = {"cupy": object(), "ocl_dev": (0, 0, object()), "ocl_rt": (object(), object(), object())}
    monkeypatch.setattr(gpu_backend, "_CACHE", runtime)
    assert active_backend_name("auto") == "cupy"
    with device_context("opencl"):
        assert active_backend_name("auto") == "opencl"
        assert gpu_backend.get_cupy("auto") is None


@pytest.mark.parametrize("dev", ["auto", "opencl"])
def test_multithreaded_gpu_and_opencl_execution_is_thread_safe(dev: str):
    frames = [_make_diffraction_frame((128, 128)) + float(i) for i in range(12)]
    expected_cpu = [
        apply_processing(f, hot_pixel_enable=True, hot_pixel_window=3, device="cpu")
        for f in frames
    ]
    cbf_base = np.full((128, 128), 100, dtype=np.int32)
    cbf_base[60:64, 60:64] = 25000
    cbf_base[62, 65] = 0
    zmask = cbf_base == 0
    expected_nb = near_bright_mask(cbf_base, zmask, bright_threshold=20000, radius=3, device="cpu")

    def worker(idx: int) -> tuple[np.ndarray, np.ndarray, int]:
        proc = apply_processing(frames[idx], hot_pixel_enable=True, hot_pixel_window=3, device=dev)
        nb = near_bright_mask(cbf_base, zmask, bright_threshold=20000, radius=3, device=dev)
        qc = analyze_image_quality(frames[idx], device=dev)
        return proc, nb, int(qc.stats["finite_count"])

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(worker, range(len(frames))))

    for idx, (proc, nb, finite_n) in enumerate(results):
        np.testing.assert_allclose(proc, expected_cpu[idx], rtol=1e-5, atol=1e-5, equal_nan=True)
        assert np.array_equal(nb, expected_nb)
        assert finite_n == 128 * 128 - 1


def test_fused_cuda_hot_pixel_3x3_and_tiled_window5_match_cpu():
    if gpu_backend.get_cupy("cupy") is None:
        pytest.skip("Fused CUDA kernels require a working CUDA device")
    frame_small = _make_diffraction_frame((256, 256))
    for w in (3, 5):
        res_gpu = gpu_hot_pixel_replace(frame_small, window=w, sigma=8.0, device="cupy")
        assert res_gpu is not None
        out_gpu, cnt_gpu = res_gpu
        out_cpu = apply_processing(
            frame_small, hot_pixel_enable=True, hot_pixel_window=w, hot_pixel_sigma=8.0, device="cpu"
        )
        np.testing.assert_allclose(out_gpu, out_cpu, rtol=1e-5, atol=1e-5, equal_nan=True)
        assert cnt_gpu >= 4


def test_auto_hot_pixels_match_cpu_with_or_without_acceleration():
    frame_large = _make_diffraction_frame((512, 512))
    out_auto = apply_processing(
        frame_large, hot_pixel_enable=True, hot_pixel_window=3, hot_pixel_sigma=8.0, device="auto"
    )
    out_cpu_lg = apply_processing(
        frame_large, hot_pixel_enable=True, hot_pixel_window=3, hot_pixel_sigma=8.0, device="cpu"
    )
    np.testing.assert_allclose(out_auto, out_cpu_lg, rtol=1e-5, atol=1e-5, equal_nan=True)


def test_gpu_resident_apply_processing_and_batch_cache_match_cpu():
    raw = _make_diffraction_frame((256, 256))
    dark = np.full_like(raw, 4.0)
    flat = np.full_like(raw, 5.2)
    flat[0, 0] = 4.0
    mask = np.zeros(raw.shape, dtype=np.uint8)
    mask[20:24, 20:24] = 1
    kwargs = dict(
        dark_frame=dark,
        flat_frame=flat,
        flat_is_dark_subtracted=False,
        roi=(8, 8, 224, 224),
        mask_frame=mask,
        bg_offset=1.5,
        min_intensity=-10.0,
        max_intensity=30000.0,
        pclip_low=0.5,
        pclip_high=99.5,
        clip_negative=True,
        hot_pixel_enable=True,
        hot_pixel_window=3,
        hot_pixel_sigma=8.0,
        rotate_deg="90",
        flip_x=True,
        bin_factor=2,
        intensity_transform="log1p",
        gamma=1.15,
        norm_mode="minmax",
    )
    out_cupy = apply_processing(raw, device="cupy", **kwargs)
    out_cpu = apply_processing(raw, device="cpu", **kwargs)
    assert np.array_equal(np.isnan(out_cupy), np.isnan(out_cpu))
    np.testing.assert_allclose(out_cupy, out_cpu, rtol=1e-5, atol=1e-5, equal_nan=True)

    frames = [raw + float(i) for i in range(4)]
    batch_cupy = apply_processing_batch(frames, device="cupy", max_batch=2, **kwargs)
    batch_cpu = apply_processing_batch(frames, device="cpu", max_batch=2, **kwargs)
    for g, c in zip(batch_cupy, batch_cpu):
        np.testing.assert_allclose(g, c, rtol=1e-5, atol=1e-5, equal_nan=True)


def test_full_gpu_detect_ring_outliers_handles_neg_zero_nan_mask():
    img = _make_diffraction_frame((256, 256))
    img[3, 3] = -0.0
    img[3, 4] = 0.0
    img[4, 4] = np.inf
    mask = np.zeros(img.shape, dtype=bool)
    mask[0:8, 0:8] = True
    out_gpu = detect_ring_outliers(img, 128.0, 128.0, radial_bins=128, sigma=6.0, mask=mask, device="cupy")
    out_cpu = detect_ring_outliers(img, 128.0, 128.0, radial_bins=128, sigma=6.0, mask=mask, device="cpu")
    assert np.array_equal(out_gpu, out_cpu)
    assert not np.any(out_gpu[mask])


def test_auto_threshold_vs_explicit_device_bypass_and_fallback_logging(caplog, monkeypatch):
    small = np.ones((64, 64), dtype=np.float32)
    small[10, 10] = 9999.0
    # Under auto, tiny arrays stay on CPU (below calibrated thresholds)
    assert gpu_hot_pixel_replace(small, device="auto") is None
    assert gpu_nanpercentiles(small, [1.0, 99.0], device="auto") is None
    assert gpu_backend.gpu_analyze_quality_stats(small, device="auto") is None
    assert gpu_backend.gpu_near_bright_mask(small, small == 0, 100.0, 2, device="auto") is None

    # Explicit GPU requests bypass thresholds even if discovery later fails.
    assert gpu_backend._should_use_gpu(small.size, "cupy", min_auto_pixels=16_384)
    available = gpu_backend.get_cupy("cupy") is not None
    assert (gpu_hot_pixel_replace(small, device="cupy") is not None) == available
    assert (gpu_nanpercentiles(small, [1.0, 99.0], device="cupy") is not None) == available
    assert (gpu_backend.gpu_analyze_quality_stats(small, device="cupy") is not None) == available

    # Explicit cupy does not silently fall back to opencl
    assert gpu_backend.select_discrete_opencl_device("cupy") is None

    # Non-OOM GPU runtime failure logs warning and falls back to CPU
    def boom(*_args, **_kwargs):
        raise RuntimeError("synthetic gpu failure")

    monkeypatch.setattr(gpu_backend, "get_cupy", lambda _: np)
    monkeypatch.setattr(gpu_backend, "gpu_hot_pixel_replace_device", boom)
    with caplog.at_level("WARNING", logger="core.gpu_backend"):
        res = gpu_hot_pixel_replace(small, device="cupy")
    assert res is None
    assert any("synthetic gpu failure" in rec.message for rec in caplog.records)


def test_scan_cbf_dir_parallel_workers_preserves_sorted_order(tmp_path: Path):
    from fabio.cbfimage import cbfimage
    from core.overexposure_repair import scan_cbf_dir_for_overexposure

    in_dir = tmp_path / "cbf_in"
    in_dir.mkdir()
    names = ["scan_003.cbf", "scan_001.cbf", "scan_002.cbf", "scan_004.cbf"]
    for name in names:
        arr = np.full((16, 16), 10, dtype=np.int32)
        arr[4, 4] = 0
        cbfimage(data=arr).write(str(in_dir / name))

    cfg = ProcessConfig(input_dir=in_dir, output_dir=tmp_path / "cbf_out", workers=4).normalized()
    results = scan_cbf_dir_for_overexposure(in_dir, cfg)
    assert [Path(r.input_file).name for r in results] == sorted(names)


@pytest.mark.parametrize("dev", ["auto", "opencl", "cupy"])
def test_mixed_nan_and_inf_cpu_gpu_parity_zero_runtime_warnings(dev: str):
    # Small mixed NaN / +inf / -inf / finite array (including inf-padded finite interior)
    small = np.pad(np.full((4, 4), 10.0, dtype=np.float32), ((1, 1), (1, 1)), constant_values=np.inf)
    small[0, 0] = np.nan
    small[0, 1] = -np.inf
    small[2, 2] = 500.0  # hot pixel surrounded by finite neighbors

    # Larger array exceeding AUTO thresholds for hot_pixel & percentile clipping
    large = np.arange(131_072, dtype=np.float32).reshape(256, 512)
    large[0, 0] = np.inf
    large[0, 1] = -np.inf
    large[0, 2] = np.nan
    large[128, 256] = 1_000_000.0

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for window in (3, 5):
            cpu_hp_s = apply_processing(small, hot_pixel_enable=True, hot_pixel_window=window, device="cpu")
            gpu_hp_s = apply_processing(small, hot_pixel_enable=True, hot_pixel_window=window, device=dev)
            np.testing.assert_allclose(gpu_hp_s, cpu_hp_s, rtol=1e-5, atol=1e-5, equal_nan=True)

            cpu_hp_l = apply_processing(large, hot_pixel_enable=True, hot_pixel_window=window, device="cpu")
            gpu_hp_l = apply_processing(large, hot_pixel_enable=True, hot_pixel_window=window, device=dev)
            np.testing.assert_allclose(gpu_hp_l, cpu_hp_l, rtol=1e-5, atol=1e-5, equal_nan=True)

        # Percentile clipping with +/-inf must clip finite pixels without RuntimeWarning
        pclip_small = np.arange(64, dtype=np.float32).reshape(8, 8)
        pclip_small[0, 0] = np.inf
        pclip_small[0, 1] = -np.inf
        pclip_small[0, 2] = np.nan
        cpu_pc_s = apply_processing(pclip_small, pclip_low=1.0, pclip_high=99.0, device="cpu")
        gpu_pc_s = apply_processing(pclip_small, pclip_low=1.0, pclip_high=99.0, device=dev)
        np.testing.assert_allclose(gpu_pc_s, cpu_pc_s, rtol=1e-5, atol=1e-5, equal_nan=True)
        assert float(np.nanmax(cpu_pc_s)) < 63.0

        cpu_pc_l = apply_processing(large, pclip_low=1.0, pclip_high=99.0, device="cpu")
        gpu_pc_l = apply_processing(large, pclip_low=1.0, pclip_high=99.0, device=dev)
        np.testing.assert_allclose(gpu_pc_l, cpu_pc_l, rtol=1e-5, atol=1e-5, equal_nan=True)

        # Rebin with both +inf and -inf in the same block yields NaN without RuntimeWarning
        rebin_mixed = np.ones((256, 512), dtype=np.float32)
        rebin_mixed[0, 0] = np.inf
        rebin_mixed[0, 1] = -np.inf
        rebin_mixed[2, 2] = np.inf  # +inf-only block stays +inf
        with device_context("cpu"):
            reb_cpu = rebin_mean_2d(rebin_mixed, 2)
        with device_context(dev):
            reb_gpu = rebin_mean_2d(rebin_mixed, 2)
        np.testing.assert_allclose(reb_gpu, reb_cpu, rtol=1e-6, atol=1e-6, equal_nan=True)
        assert np.isnan(reb_cpu[0, 0])
        assert np.isposinf(reb_cpu[1, 1])


def test_opencl_hot_pixel_fallback_on_cupyless_host(monkeypatch):
    from core import processing as proc_mod

    monkeypatch.setattr(proc_mod, "get_cupy", lambda *_a, **_k: None)
    monkeypatch.setattr(gpu_backend, "get_cupy", lambda *_a, **_k: None)

    calls: list[str | None] = []
    orig_hot = proc_mod._hot_pixel_replace

    def spy_hot(arr, window=3, sigma=8.0, device="auto"):
        calls.append(device)
        return orig_hot(arr, window=window, sigma=sigma, device=device)

    monkeypatch.setattr(proc_mod, "_hot_pixel_replace", spy_hot)

    large = _make_diffraction_frame((256, 256))
    out_auto = apply_processing(large, hot_pixel_enable=True, device="auto")
    out_gpu = apply_processing(large, hot_pixel_enable=True, device="gpu")
    out_cpu = apply_processing(large, hot_pixel_enable=True, device="cpu")
    assert calls == ["auto", "gpu", "cpu"]
    np.testing.assert_allclose(out_auto, out_cpu, rtol=1e-5, atol=1e-5, equal_nan=True)
    np.testing.assert_allclose(out_gpu, out_cpu, rtol=1e-5, atol=1e-5, equal_nan=True)

    # Confirm OpenCL runtime actually handled the large auto/gpu hot-pixel call (not CPU)
    ocl_calls: list[str | None] = []
    orig_ocl = gpu_backend.get_opencl_runtime

    def spy_ocl(device=None):
        ocl_calls.append(device)
        return orig_ocl(device)

    monkeypatch.setattr(gpu_backend, "get_opencl_runtime", spy_ocl)
    apply_processing(large, hot_pixel_enable=True, device="auto")
    apply_processing(large, hot_pixel_enable=True, device="gpu")
    assert ocl_calls == ["auto", "gpu"]

    # Tiny array under auto still respects HOT_PIXEL_AUTO_MIN_PIXELS threshold
    small = _make_diffraction_frame((64, 64))
    ocl_calls.clear()
    apply_processing(small, hot_pixel_enable=True, device="auto")
    assert ocl_calls == []


@pytest.mark.parametrize("shape,radius", [((2, 8), 3), ((6, 3), 5), ((1, 1), 7),
                                         ((9, 11), 1), ((17, 29), 4), ((35, 51), 18)])
@pytest.mark.parametrize("device", ["cpu", "cuda", "opencl"])
def test_near_bright_clips_square_to_detector(shape, radius, device):
    if device == "cuda" and gpu_backend.get_cupy(device) is None:
        pytest.skip("CUDA unavailable")
    if device == "opencl" and gpu_backend.get_opencl_runtime(device) is None:
        pytest.skip("OpenCL unavailable")
    raw = np.zeros(shape, dtype=np.int32)
    raw[0, -1] = 20000
    raw[-1, 0] = 19999
    data = raw[:, ::-1]
    data.flags.writeable = False
    zero = data == 0
    before = data.copy()
    expected = np.zeros_like(zero)
    for y, x in zip(*np.nonzero(zero)):
        roi = data[max(0, y - radius):y + radius + 1, max(0, x - radius):x + radius + 1]
        expected[y, x] = np.any(roi >= 20000)
    result = near_bright_mask(data, zero, 20000, radius, device=device)
    assert result.dtype == np.bool_
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(data, before)
    np.testing.assert_array_equal(zero, before == 0)


def test_small_mask_auto_stays_on_cpu_without_initialising_cuda(monkeypatch):
    def unexpected_probe(*args, **kwargs):
        raise AssertionError("sub-megapixel auto mask should not open a GPU context")

    monkeypatch.setattr(gpu_backend, "get_cupy", unexpected_probe)
    data = np.zeros((768, 768), dtype=np.int32)
    data[0, 0] = 20000
    result = near_bright_mask(data, data == 0, 20000, 4, device="auto")
    assert result.sum() == 24
    assert not result[0, 0]
