"""Unit tests for default-on discrete GPU acceleration and CPU fallback in RingSentry."""

from __future__ import annotations

from pathlib import Path
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from core import gpu_backend
from core.gpu_backend import (
    active_backend_name,
    device_context,
    gpu_disabled,
    recommended_io_workers,
    run_vram_batched,
    score_opencl_gpu_device,
    select_discrete_opencl_device,
    vram_batch_size,
)
from core.overexposure_repair import ProcessConfig, near_bright_mask
from core.processing import apply_processing, apply_processing_batch
from core.quality import analyze_image_quality, detect_ring_outliers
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
    import pyopencl as cl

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
    monkeypatch.setattr(cl, "get_platforms", lambda: fake_platforms)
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
    assert active_backend_name("auto") in {"cupy", "opencl"}
    assert active_backend_name("opencl") == "opencl"
    assert active_backend_name("cpu") == "cpu"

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


def test_vram_batching_oom_halving_and_multithreaded_worker(tmp_path: Path):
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

    recovered = run_vram_batched(frames[:4], flaky_batch, lambda f: f + 1.0, device="auto", max_batch=4)
    assert len(recovered) == 4
    assert attempts[0] > 1 and 1 in attempts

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
