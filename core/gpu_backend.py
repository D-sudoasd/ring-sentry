"""Hardware-aware GPU acceleration (CuPy CUDA + PyOpenCL + CPU fallback) for RingSentry.

Selects discrete NVIDIA RTX GPUs automatically by default (`device="auto"`), explicitly
avoiding integrated APUs with large shared host memory (e.g. AMD Radeon `gfx1036` reporting
36 GiB unified RAM vs RTX 5060 Ti 16 GiB GDDR7). Provides 16 GB VRAM dynamic batch sizing
with automatic OOM chunk halving and 100% graceful fallback to multi-core CPU.
"""

from __future__ import annotations

from contextlib import contextmanager
import contextvars
import logging
import os
import threading
from typing import Any, Callable, Dict, Optional, Sequence, Tuple, TypeVar

import numpy as np

from core.mask_ops import square_dilation

logger = logging.getLogger(__name__)

_DISABLE_TOKENS = frozenset({"0", "false", "no", "off", "cpu", "none", "disable", "disabled"})
_DEVICE_OVERRIDE: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "ringsentry_device_override", default=None
)
_LOCK = threading.RLock()
_OCL_EXEC_LOCK = threading.RLock()
_CACHE: Dict[str, Any] = {}
_VALIDATION_ERRORS = (ValueError, TypeError, KeyError, IndexError, FileNotFoundError)
T = TypeVar("T")

AUTO_GPU_MIN_PIXELS = 4096
HOT_PIXEL_AUTO_MIN_PIXELS = 16_384
DETECT_RING_AUTO_MIN_PIXELS = 32_768
QUALITY_AUTO_MIN_PIXELS = 131_072
# Separable CPU dilation wins below a megapixel on the 5060 Ti test system.
NEAR_BRIGHT_AUTO_MIN_PIXELS = 1_048_576
PERCENTILE_AUTO_MIN_PIXELS = 131_072
REBIN_AUTO_MIN_PIXELS = 131_072
ARRAY_STATS_AUTO_MIN_PIXELS = 2_097_152


def _should_use_gpu(
    n_pixels: int,
    device: Optional[str] = None,
    *,
    min_auto_pixels: int = AUTO_GPU_MIN_PIXELS,
) -> bool:
    """Return True when the array size and device preference qualify for GPU execution."""
    if int(n_pixels) <= 0 or gpu_disabled(device):
        return False
    eff = _effective_device(device)
    if eff in {"gpu", "cuda", "cupy", "opencl"}:
        return True
    return int(n_pixels) >= int(min_auto_pixels)


def reset_gpu_cache() -> None:
    """Clear cached GPU runtime handles (primarily for deterministic testing)."""
    with _LOCK:
        _CACHE.clear()


def _free_cupy_pool(cp: Any) -> None:
    try:
        cp.get_default_memory_pool().free_all_blocks()
    except Exception:
        pass


def _effective_device(device: Optional[str] = None) -> str:
    """Resolve explicit argument, thread-local override, or env device preference."""
    for candidate in (device, _DEVICE_OVERRIDE.get(), os.environ.get("RINGSENTRY_DEVICE")):
        if candidate is not None:
            norm = str(candidate).strip().casefold()
            if norm and norm != "auto":
                return norm
    return "auto"


@contextmanager
def device_context(device: Optional[str]):
    """Temporarily override device selection ('auto', 'gpu', 'opencl', 'cpu') in current thread."""
    norm = None if device is None else str(device).strip().casefold()
    if norm in (None, "", "auto"):
        yield
        return
    token = _DEVICE_OVERRIDE.set(norm)
    try:
        yield
    finally:
        _DEVICE_OVERRIDE.reset(token)


def gpu_disabled(device: Optional[str] = None) -> bool:
    """Return True when CPU-only execution is requested via argument, context, or environment."""
    eff = _effective_device(device)
    if eff in _DISABLE_TOKENS:
        return True
    if eff in {"gpu", "cuda", "cupy", "opencl"}:
        return False
    for env_key in ("RINGSENTRY_GPU", "SYNRAD_GPU"):
        if os.environ.get(env_key, "").strip().casefold() in _DISABLE_TOKENS:
            return True
    return False


def recommended_io_workers(max_cap: int = 16) -> int:
    """Auto-tune multi-threaded CPU file I/O worker count (e.g. 16 on Ryzen 9 9950X3D)."""
    cpu_total = os.cpu_count() or 4
    return max(2, min(int(max_cap), cpu_total // 2 if cpu_total >= 4 else cpu_total))


def score_opencl_gpu_device(
    *,
    platform_name: str = "",
    device_name: str = "",
    vendor_name: str = "",
    vendor_id: int = 0,
    host_unified_memory: Optional[bool] = None,
    max_compute_units: int = 0,
) -> Tuple[int, int, int]:
    """Rank discrete NVIDIA GPUs strictly above integrated GPUs (e.g. AMD gfx1036).

    Never rank by `global_mem_size` alone because integrated APUs report shared host RAM.
    """
    plat_u = str(platform_name or "").upper()
    dev_u = str(device_name or "").upper()
    vend_u = str(vendor_name or "").upper()
    combined = f"{plat_u} {vend_u} {dev_u}"
    is_integrated = (
        bool(host_unified_memory)
        or "GFX1036" in dev_u
        or "RADEON(TM) GRAPHICS" in dev_u
        or ("INTEL" in combined and "ARC" not in dev_u)
    )
    is_nvidia = (
        int(vendor_id or 0) == 0x10DE
        or "NVIDIA" in combined
        or any(tok in dev_u for tok in ("RTX", "GEFORCE", "QUADRO", "TESLA", "A100", "H100", "L40"))
    )
    return (
        1 if (is_nvidia and not is_integrated) else 0,
        0 if is_integrated else 1,
        max(0, int(max_compute_units or 0)),
    )


def get_cupy(device: Optional[str] = None) -> Any:
    """Return working `cupy` module if available and enabled, else `None`."""
    if gpu_disabled(device):
        return None
    if _effective_device(device) == "opencl":
        return None
    with _LOCK:
        if "cupy" in _CACHE:
            return _CACHE["cupy"]
        mod = None
        try:
            import cupy as cp  # type: ignore[import-not-found]

            if int(cp.cuda.runtime.getDeviceCount()) > 0:
                _ = cp.zeros(1, dtype=cp.float32)
                mod = cp
        except ImportError:
            mod = None
        except Exception as exc:
            logger.warning("CuPy initialization failed; falling back: %s", exc)
            mod = None
        _CACHE["cupy"] = mod
        return mod


def select_discrete_opencl_device(device: Optional[str] = None) -> Optional[Tuple[int, int, Any]]:
    """Select `(platform_idx, device_idx, cl_device)` for the top-ranked discrete GPU."""
    if gpu_disabled(device):
        return None
    if _effective_device(device) in {"cuda", "cupy"}:
        return None
    with _LOCK:
        if "ocl_dev" in _CACHE:
            return _CACHE["ocl_dev"]
        best: Optional[Tuple[int, int, Any]] = None
        best_score: Optional[Tuple[int, int, int, int, int]] = None
        try:
            import pyopencl as cl  # type: ignore[import-not-found]

            for p_idx, plat in enumerate(cl.get_platforms()):
                for d_idx, dev in enumerate(plat.get_devices()):
                    if not (int(getattr(dev, "type", 0)) & int(cl.device_type.GPU)):
                        continue
                    hw = score_opencl_gpu_device(
                        platform_name=str(getattr(plat, "name", "")),
                        device_name=str(getattr(dev, "name", "")),
                        vendor_name=str(getattr(dev, "vendor", "")),
                        vendor_id=int(getattr(dev, "vendor_id", 0) or 0),
                        host_unified_memory=bool(getattr(dev, "host_unified_memory", False)),
                        max_compute_units=int(getattr(dev, "max_compute_units", 0) or 0),
                    )
                    cand = (*hw, -p_idx, -d_idx)
                    if best_score is None or cand > best_score:
                        best_score = cand
                        best = (p_idx, d_idx, dev)
        except ImportError:
            best = None
        except Exception as exc:
            logger.warning("OpenCL device discovery failed; falling back: %s", exc)
            best = None
        _CACHE["ocl_dev"] = best
        return best


def get_opencl_runtime(device: Optional[str] = None) -> Optional[Tuple[Any, Any, Any]]:
    """Return `(cl, ctx, queue)` on the highest-ranked discrete GPU, or `None`."""
    sel = select_discrete_opencl_device(device)
    if sel is None:
        return None
    with _LOCK:
        if "ocl_rt" in _CACHE:
            return _CACHE["ocl_rt"]
        try:
            import pyopencl as cl  # type: ignore[import-not-found]

            _, _, dev = sel
            ctx = cl.Context([dev])
            queue = cl.CommandQueue(ctx)
            _CACHE["ocl_rt"] = (cl, ctx, queue)
        except ImportError:
            _CACHE["ocl_rt"] = None
        except Exception as exc:
            logger.warning("OpenCL context creation failed; falling back: %s", exc)
            _CACHE["ocl_rt"] = None
        return _CACHE["ocl_rt"]


def active_backend_name(device: Optional[str] = None) -> str:
    """Return `'cupy'`, `'opencl'`, or `'cpu'` for the current configuration."""
    if get_cupy(device) is not None:
        return "cupy"
    if get_opencl_runtime(device) is not None:
        return "opencl"
    return "cpu"


def vram_batch_size(
    frame_shape: Tuple[int, int],
    *,
    dtype: Any = np.float32,
    working_copies: int = 8,
    safety_fraction: float = 0.65,
    min_batch: int = 1,
    max_batch: int = 64,
    device: Optional[str] = None,
) -> int:
    """Query free/total 16 GB VRAM and size frame batches safely."""
    if len(frame_shape) < 2:
        raise ValueError(f"Expected 2D frame_shape, got {frame_shape!r}")
    h, w = int(frame_shape[0]), int(frame_shape[1])
    if h < 0 or w < 0:
        raise ValueError(f"frame_shape dimensions must be non-negative, got {frame_shape!r}")
    sf = float(safety_fraction)
    if not (0.0 < sf <= 1.0):
        raise ValueError(f"safety_fraction must be in (0, 1], got {safety_fraction!r}")
    min_b = int(min_batch)
    max_b = int(max_batch)
    if min_b < 1 or max_b < 1:
        raise ValueError("min_batch and max_batch must be >= 1")
    if min_b > max_b:
        min_b = max_b
    itemsize = int(np.dtype(dtype).itemsize)
    pixels = max(1, h * w)
    per_frame = max(1, pixels * itemsize * max(2, int(working_copies)))
    cp = get_cupy(device)
    if cp is not None:
        try:
            free_b, _total_b = cp.cuda.runtime.memGetInfo()
            if free_b > 0:
                return max(min_b, min(max_b, int((free_b * sf) // per_frame)))
        except Exception:
            pass
    ocl = select_discrete_opencl_device(device)
    if ocl is not None:
        try:
            mem_b = int(getattr(ocl[2], "global_mem_size", 0) or 0)
            if mem_b > 0:
                return max(min_b, min(max_b, int((mem_b * 0.50) // per_frame)))
        except Exception:
            pass
    return max(min_b, min(4, max_b))


def _is_oom_error(exc: BaseException) -> bool:
    name = type(exc).__name__
    msg = str(exc).upper()
    return (
        isinstance(exc, MemoryError)
        or "OUTOFMEMORY" in name.upper()
        or "OUT_OF_RESOURCES" in msg
        or "MEM_OBJECT_ALLOCATION_FAILURE" in msg
        or "OUT OF MEMORY" in msg
    )


def run_vram_batched(
    frames: Sequence[np.ndarray],
    batch_fn: Callable[[Sequence[np.ndarray], str], list[T]],
    cpu_fn: Callable[[np.ndarray], T],
    *,
    device: Optional[str] = None,
    max_batch: int = 64,
) -> list[T]:
    """Process a sequence of 2D frames in VRAM-sized chunks with automatic OOM halving."""
    if int(max_batch) < 1:
        raise ValueError("max_batch must be >= 1")
    if not frames:
        return []
    if gpu_disabled(device) or active_backend_name(device) == "cpu":
        return [cpu_fn(f) for f in frames]
    first = np.asarray(frames[0])
    shape_2d = (int(first.shape[0]), int(first.shape[1])) if first.ndim >= 2 else (1, max(1, int(first.size)))
    chunk = vram_batch_size(shape_2d, dtype=first.dtype, max_batch=max_batch, device=device)
    out: list[T] = []
    idx = 0
    n = len(frames)
    while idx < n:
        cur = min(chunk, n - idx)
        sub = frames[idx:idx + cur]
        try:
            batch_res = list(batch_fn(sub, device or "auto"))
            if len(batch_res) != cur:
                raise ValueError(f"GPU batch returned {len(batch_res)} results for {cur} frames at index {idx}")
            out.extend(batch_res)
            idx += cur
        except _VALIDATION_ERRORS:
            raise
        except Exception as exc:
            if _is_oom_error(exc):
                cp = get_cupy(device)
                if cp is not None:
                    _free_cupy_pool(cp)
                if cur > 1:
                    chunk = max(1, cur // 2)
                    continue
            logger.warning("GPU batched execution failed (chunk=%d); falling back to CPU: %s", cur, exc)
            out.extend(cpu_fn(f) for f in sub)
            idx += cur
    return out


_OCL_KERNELS_SRC = r"""
__kernel void near_bright_2d(
    __global const uchar* bright,
    __global const uchar* zero_mask,
    __global uchar* out_mask,
    const int h,
    const int w,
    const int r
) {
    int x = get_global_id(0);
    int y = get_global_id(1);
    if (x >= w || y >= h) return;
    int idx = y * w + x;
    if (!zero_mask[idx]) {
        out_mask[idx] = 0;
        return;
    }
    int y0 = y - r < 0 ? 0 : y - r;
    int y1 = y + r >= h ? h - 1 : y + r;
    int x0 = x - r < 0 ? 0 : x - r;
    int x1 = x + r >= w ? w - 1 : x + r;
    for (int yy = y0; yy <= y1; ++yy) {
        int row = yy * w;
        for (int xx = x0; xx <= x1; ++xx) {
            if (bright[row + xx]) {
                out_mask[idx] = 1;
                return;
            }
        }
    }
    out_mask[idx] = 0;
}

__kernel void hot_pixel_3x3_f32(
    __global const float* img,
    __global float* out,
    __global int* replaced_flags,
    const int h,
    const int w,
    const float sigma_scaled
) {
    int x = get_global_id(0);
    int y = get_global_id(1);
    if (x >= w || y >= h) return;
    int idx = y * w + x;
    float center = img[idx];
    if (isnan(center) || isinf(center)) {
        out[idx] = center;
        replaced_flags[idx] = 0;
        return;
    }
    float vals[9];
    int cnt = 0;
    for (int dy = -1; dy <= 1; ++dy) {
        int yy = y + dy;
        if (h <= 1) {
            yy = 0;
        } else {
            if (yy < 0) yy = -yy;
            if (yy >= h) yy = 2 * h - 2 - yy;
        }
        for (int dx = -1; dx <= 1; ++dx) {
            int xx = x + dx;
            if (w <= 1) {
                xx = 0;
            } else {
                if (xx < 0) xx = -xx;
                if (xx >= w) xx = 2 * w - 2 - xx;
            }
            float v = img[yy * w + xx];
            if (!isnan(v) && !isinf(v)) {
                vals[cnt++] = v;
            }
        }
    }
    if (cnt == 0) {
        out[idx] = center;
        replaced_flags[idx] = 0;
        return;
    }
    for (int i = 1; i < cnt; ++i) {
        float key = vals[i];
        int j = i - 1;
        while (j >= 0 && vals[j] > key) {
            vals[j + 1] = vals[j];
            --j;
        }
        vals[j + 1] = key;
    }
    float med = (cnt & 1) ? vals[cnt >> 1] : 0.5f * (vals[(cnt >> 1) - 1] + vals[cnt >> 1]);
    float devs[9];
    for (int i = 0; i < cnt; ++i) {
        devs[i] = fabs(vals[i] - med);
    }
    for (int i = 1; i < cnt; ++i) {
        float key = devs[i];
        int j = i - 1;
        while (j >= 0 && devs[j] > key) {
            devs[j + 1] = devs[j];
            --j;
        }
        devs[j + 1] = key;
    }
    float mad = (cnt & 1) ? devs[cnt >> 1] : 0.5f * (devs[(cnt >> 1) - 1] + devs[cnt >> 1]);
    float thresh = med + sigma_scaled * mad;
    if (!isnan(thresh) && !isinf(thresh) && center > thresh) {
        out[idx] = med;
        replaced_flags[idx] = 1;
    } else {
        out[idx] = center;
        replaced_flags[idx] = 0;
    }
}
"""


def _get_ocl_kernels(cl: Any, ctx: Any) -> Optional[Dict[str, Any]]:
    with _LOCK:
        cached = _CACHE.get("ocl_kernels")
        if cached is not None and cached[0] is ctx:
            return cached[1]
        try:
            prg = cl.Program(ctx, _OCL_KERNELS_SRC).build()
            kernels = {
                "near_bright_2d": cl.Kernel(prg, "near_bright_2d"),
                "hot_pixel_3x3_f32": cl.Kernel(prg, "hot_pixel_3x3_f32"),
            }
            _CACHE["ocl_kernels"] = (ctx, kernels)
        except Exception as exc:
            logger.warning("OpenCL kernel build failed; falling back: %s", exc)
            _CACHE["ocl_kernels"] = (ctx, None)
        return _CACHE["ocl_kernels"][1]


_CUPY_HOT_PIXEL_3X3_SRC = r"""
extern "C" __global__
void hot_pixel_3x3_f32(
    const float* __restrict__ img,
    float* __restrict__ out,
    unsigned long long* __restrict__ replaced_count,
    const int h,
    const int w,
    const float sigma_scaled
) {
    int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= w || y >= h) return;
    int idx = y * w + x;
    float center = img[idx];
    if (!isfinite(center)) {
        out[idx] = center;
        return;
    }
    float vals[9];
    int cnt = 0;
    for (int dy = -1; dy <= 1; ++dy) {
        int yy = y + dy;
        if (h <= 1) {
            yy = 0;
        } else {
            if (yy < 0) yy = -yy;
            if (yy >= h) yy = 2 * h - 2 - yy;
        }
        for (int dx = -1; dx <= 1; ++dx) {
            int xx = x + dx;
            if (w <= 1) {
                xx = 0;
            } else {
                if (xx < 0) xx = -xx;
                if (xx >= w) xx = 2 * w - 2 - xx;
            }
            float v = img[yy * w + xx];
            if (isfinite(v)) {
                vals[cnt++] = v;
            }
        }
    }
    if (cnt == 0) {
        out[idx] = center;
        return;
    }
    for (int i = 1; i < cnt; ++i) {
        float key = vals[i];
        int j = i - 1;
        while (j >= 0 && vals[j] > key) {
            vals[j + 1] = vals[j];
            --j;
        }
        vals[j + 1] = key;
    }
    float med = (cnt & 1) ? vals[cnt >> 1] : 0.5f * (vals[(cnt >> 1) - 1] + vals[cnt >> 1]);
    float devs[9];
    for (int i = 0; i < cnt; ++i) {
        devs[i] = fabsf(vals[i] - med);
    }
    for (int i = 1; i < cnt; ++i) {
        float key = devs[i];
        int j = i - 1;
        while (j >= 0 && devs[j] > key) {
            devs[j + 1] = devs[j];
            --j;
        }
        devs[j + 1] = key;
    }
    float mad = (cnt & 1) ? devs[cnt >> 1] : 0.5f * (devs[(cnt >> 1) - 1] + devs[cnt >> 1]);
    float thresh = med + sigma_scaled * mad;
    if (isfinite(thresh) && center > thresh) {
        out[idx] = med;
        atomicAdd(replaced_count, 1ULL);
    } else {
        out[idx] = center;
    }
}
"""


def _get_cupy_hot_pixel_kernel(cp: Any) -> Any:
    with _LOCK:
        cached = _CACHE.get("cupy_hot_pixel_3x3")
        if cached is not None and cached[0] is cp:
            return cached[1]
        kern = cp.RawKernel(_CUPY_HOT_PIXEL_3X3_SRC, "hot_pixel_3x3_f32")
        _CACHE["cupy_hot_pixel_3x3"] = (cp, kern)
        return kern


def _cupy_window_nanmedian(cp: Any, windows: Any, area: int) -> Any:
    """Fast exact NaN-ignoring median along the last window axis using GPU radix/bitonic sort."""
    flat = windows.reshape(-1, area)
    valid_cnt = cp.sum(cp.isfinite(flat), axis=1, dtype=cp.int32)
    safe = cp.where(cp.isfinite(flat), flat, cp.inf)
    ordered = cp.sort(safe, axis=1)
    idx = cp.arange(flat.shape[0], dtype=cp.int64)
    lo = ordered[idx, cp.maximum(valid_cnt - 1, 0) // 2]
    hi = ordered[idx, cp.minimum(valid_cnt // 2, area - 1)]
    med = cp.where((valid_cnt % 2) == 1, lo, 0.5 * (lo + hi))
    med = cp.where(valid_cnt == 0, cp.nan, med)
    return med.reshape(windows.shape[:2])


def gpu_hot_pixel_replace_device(
    cp: Any,
    d_arr: Any,
    window: int = 3,
    sigma: float = 8.0,
) -> Tuple[Any, int]:
    """GPU-resident hot-pixel suppression operating directly on a CuPy 2D array."""
    if d_arr.ndim != 2:
        raise ValueError(f"Hot pixel suppression requires a 2D array, got shape={d_arr.shape}")
    if d_arr.size == 0:
        return cp.ascontiguousarray(d_arr, dtype=cp.float32), 0
    w = int(window)
    if w < 3:
        w = 3
    if w % 2 == 0:
        w += 1
    sigma_f = float(sigma)
    if sigma_f <= 0:
        return cp.ascontiguousarray(d_arr, dtype=cp.float32), 0

    d_full = cp.ascontiguousarray(d_arr, dtype=cp.float32)
    h, width = d_full.shape
    if w == 3:
        d_out = cp.empty_like(d_full)
        d_cnt = cp.zeros(1, dtype=cp.uint64)
        kern = _get_cupy_hot_pixel_kernel(cp)
        block = (16, 16, 1)
        grid = ((width + 15) // 16, (h + 15) // 16, 1)
        kern(
            grid,
            block,
            (d_full, d_out, d_cnt, np.int32(h), np.int32(width), np.float32(sigma_f * 1.4826)),
        )
        return d_out, int(cp.asnumpy(d_cnt)[0])

    pad = w // 2
    area = w * w
    # Tile rows so even 4096x4096 windows=7 stay well within 16 GB VRAM
    free_b, _ = cp.cuda.runtime.memGetInfo()
    bytes_per_px = 4 * (3 * area + 8)
    max_tile_px = max(65536, int((free_b * 0.45) // max(1, bytes_per_px)))
    tile_rows = max(64, min(h, max_tile_px // max(1, width)))

    d_pad = cp.pad(d_full, ((pad, pad), (pad, pad)), mode="reflect")
    d_out = d_full.copy()
    replaced_total = 0

    for y0 in range(0, h, tile_rows):
        y1 = min(h, y0 + tile_rows)
        sub_pad = d_pad[y0:y1 + 2 * pad, :]
        sw = cp.lib.stride_tricks.sliding_window_view(sub_pad, (w, w))
        med = _cupy_window_nanmedian(cp, sw, area)
        abs_dev = cp.abs(sw - med[..., None, None])
        mad = _cupy_window_nanmedian(cp, abs_dev, area)
        thresh = med + np.float32(sigma_f * 1.4826) * mad
        sub_orig = d_full[y0:y1, :]
        hot = cp.isfinite(sub_orig) & cp.isfinite(med) & cp.isfinite(thresh) & (sub_orig > thresh)
        cnt = int(cp.count_nonzero(hot))
        if cnt:
            replaced_total += cnt
            d_out[y0:y1, :] = cp.where(hot, med, sub_orig)
    return d_out, replaced_total


def gpu_hot_pixel_replace(
    arr: np.ndarray,
    window: int = 3,
    sigma: float = 8.0,
    *,
    device: Optional[str] = None,
) -> Optional[Tuple[np.ndarray, int]]:
    """GPU zinger/hot-pixel suppression returning `(repaired_float32, replaced_count)` or `None`."""
    raw = np.asarray(arr)
    if raw.ndim != 2:
        raise ValueError(f"Hot pixel suppression requires a 2D array, got shape={raw.shape}")
    if raw.size == 0:
        return np.ascontiguousarray(raw, dtype=np.float32), 0
    if not _should_use_gpu(raw.size, device, min_auto_pixels=HOT_PIXEL_AUTO_MIN_PIXELS):
        return None
    w = int(window)
    if w < 3:
        w = 3
    if w % 2 == 0:
        w += 1
    sigma_f = float(sigma)
    if sigma_f <= 0:
        return np.ascontiguousarray(raw, dtype=np.float32), 0

    a = np.ascontiguousarray(raw, dtype=np.float32)
    h, width = a.shape
    cp = get_cupy(device)
    if cp is not None:
        try:
            d_full = cp.asarray(a, dtype=cp.float32)
            d_out, replaced_total = gpu_hot_pixel_replace_device(cp, d_full, window=w, sigma=sigma_f)
            return cp.asnumpy(d_out).astype(np.float32, copy=False), replaced_total
        except _VALIDATION_ERRORS:
            raise
        except Exception as exc:
            if _is_oom_error(exc):
                _free_cupy_pool(cp)
            logger.warning("CuPy hot_pixel_replace failed; falling back: %s", exc)

    if w == 3 and h > 0 and width > 0:
        ocl_rt = get_opencl_runtime(device)
        if ocl_rt is not None:
            try:
                cl, ctx, queue = ocl_rt
                kernels = _get_ocl_kernels(cl, ctx)
                kern = None if kernels is None else kernels.get("hot_pixel_3x3_f32")
                if kern is not None:
                    mf = cl.mem_flags
                    flags = np.empty((h, width), dtype=np.int32)
                    out = np.empty_like(a)
                    with _OCL_EXEC_LOCK:
                        buffers: list[Any] = []
                        try:
                            b_in = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=a)
                            buffers.append(b_in)
                            b_out = cl.Buffer(ctx, mf.WRITE_ONLY, a.nbytes)
                            buffers.append(b_out)
                            b_flg = cl.Buffer(ctx, mf.WRITE_ONLY, flags.nbytes)
                            buffers.append(b_flg)
                            kern(
                                queue,
                                (width, h),
                                None,
                                b_in,
                                b_out,
                                b_flg,
                                np.int32(h),
                                np.int32(width),
                                np.float32(sigma_f * 1.4826),
                            )
                            cl.enqueue_copy(queue, out, b_out)
                            cl.enqueue_copy(queue, flags, b_flg)
                            queue.finish()
                        finally:
                            for buf in buffers:
                                try:
                                    buf.release()
                                except Exception:
                                    pass
                    return out, int(np.count_nonzero(flags))
            except _VALIDATION_ERRORS:
                raise
            except Exception as exc:
                logger.warning("OpenCL hot_pixel_replace failed; falling back to CPU: %s", exc)
    return None


def gpu_rebin_mean_2d_device(cp: Any, d_arr: Any, factor: int, *, output_float32: bool = False) -> Optional[Any]:
    """GPU-resident NaN-excluding 2D block average operating directly on a CuPy 2D array."""
    h, w = d_arr.shape
    h2 = (h // factor) * factor
    w2 = (w // factor) * factor
    if h2 <= 0 or w2 <= 0:
        return None
    d_f64 = d_arr[:h2, :w2].astype(cp.float64, copy=False)
    blocks = d_f64.reshape(h2 // factor, factor, w2 // factor, factor)
    valid = ~cp.isnan(blocks)
    cnt = cp.sum(valid, axis=(1, 3), dtype=cp.float64)
    tot = cp.sum(cp.where(valid, blocks, 0.0), axis=(1, 3), dtype=cp.float64)
    mean = cp.where(cnt > 0, tot / cp.where(cnt > 0, cnt, 1.0), cp.nan)
    if output_float32:
        mean = mean.astype(cp.float32)
    return mean


def gpu_rebin_mean_2d(arr: np.ndarray, factor: int, *, device: Optional[str] = None) -> Optional[np.ndarray]:
    """GPU NaN-excluding 2D block average matching `core.utils.rebin_mean_2d`."""
    raw = np.asarray(arr)
    if raw.ndim != 2:
        raise ValueError(f"Rebinning requires a 2D array, got shape={raw.shape}")
    if factor <= 1 or not _should_use_gpu(raw.size, device, min_auto_pixels=REBIN_AUTO_MIN_PIXELS):
        return None
    cp = get_cupy(device)
    if cp is None:
        return None
    try:
        h, w = raw.shape
        h2 = (h // factor) * factor
        w2 = (w // factor) * factor
        if h2 <= 0 or w2 <= 0:
            return None
        # Upload in native dtype when float32/float64 (or smaller integer) to avoid 2x H2D traffic
        cropped = np.ascontiguousarray(raw[:h2, :w2])
        d_a = cp.asarray(cropped)
        mean = gpu_rebin_mean_2d_device(cp, d_a, factor, output_float32=(raw.dtype == np.float32))
        if mean is None:
            return None
        return cp.asnumpy(mean)
    except _VALIDATION_ERRORS:
        raise
    except Exception as exc:
        if _is_oom_error(exc):
            _free_cupy_pool(cp)
        logger.warning("GPU rebin_mean_2d failed; falling back to CPU: %s", exc)
        return None


def gpu_nanpercentiles_device(cp: Any, d_arr: Any, qs: Sequence[float]) -> Optional[list[float]]:
    """Compute NaN-ignoring percentiles directly on a GPU-resident CuPy array."""
    q_list = [float(q) for q in qs]
    if not q_list or any(not (0.0 <= q <= 100.0) for q in q_list):
        raise ValueError(f"Percentiles must be finite values in [0, 100], got {qs!r}")
    d_f64 = d_arr.ravel().astype(cp.float64, copy=False)
    vals = d_f64[cp.isfinite(d_f64)]
    if vals.size == 0:
        return None
    pct = cp.percentile(vals, q_list)
    return [float(v) for v in cp.asnumpy(pct).tolist()]


def gpu_nanpercentiles(
    arr: np.ndarray,
    qs: Sequence[float],
    *,
    device: Optional[str] = None,
) -> Optional[list[float]]:
    """Compute one or more NaN-ignoring percentiles on GPU in a single sort pass."""
    q_list = [float(q) for q in qs]
    if not q_list or any(not (0.0 <= q <= 100.0) for q in q_list):
        raise ValueError(f"Percentiles must be finite values in [0, 100], got {qs!r}")
    raw = np.asarray(arr)
    if not _should_use_gpu(raw.size, device, min_auto_pixels=PERCENTILE_AUTO_MIN_PIXELS):
        return None
    cp = get_cupy(device)
    if cp is None:
        return None
    try:
        native = np.ascontiguousarray(raw) if raw.dtype in (np.float32, np.float64) else np.ascontiguousarray(raw, dtype=np.float64)
        d_a = cp.asarray(native)
        return gpu_nanpercentiles_device(cp, d_a, q_list)
    except _VALIDATION_ERRORS:
        raise
    except Exception as exc:
        if _is_oom_error(exc):
            _free_cupy_pool(cp)
        logger.warning("GPU nanpercentiles failed; falling back to CPU: %s", exc)
        return None


def gpu_analyze_quality_stats(arr: np.ndarray, *, device: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Compute exact `analyze_image_quality` pixel statistics & 8-connected outlier counts on GPU."""
    raw = np.asarray(arr)
    if raw.ndim != 2:
        raise ValueError(f"QC expects a 2D image, got shape={raw.shape}")
    if not _should_use_gpu(raw.size, device, min_auto_pixels=QUALITY_AUTO_MIN_PIXELS):
        return None
    cp = get_cupy(device)
    if cp is None:
        return None
    try:
        d_raw = cp.asarray(np.ascontiguousarray(raw))
        total = int(d_raw.size)
        d_f64 = d_raw.astype(cp.float64, copy=False)
        finite_mask = cp.isfinite(d_f64)
        finite_count = int(cp.count_nonzero(finite_mask))
        nan_count = int(cp.count_nonzero(cp.isnan(d_f64)))
        inf_count = int(cp.count_nonzero(cp.isinf(d_f64)))
        zero_count = int(cp.count_nonzero(d_raw == 0))
        negative_count = int(cp.count_nonzero(finite_mask & (d_f64 < 0)))

        saturated_high_count = 0
        if np.issubdtype(raw.dtype, np.integer):
            info = np.iinfo(raw.dtype)
            saturated_high_count = int(cp.count_nonzero(d_raw == info.max))

        stats: Dict[str, Any] = {
            "total_pixels": total,
            "finite_count": finite_count,
            "nan_count": nan_count,
            "inf_count": inf_count,
            "zero_count": zero_count,
            "negative_count": negative_count,
            "zero_ratio": zero_count / total if total else 0.0,
            "negative_ratio": negative_count / total if total else 0.0,
            "finite_ratio": finite_count / total if total else 0.0,
            "saturated_high_count": saturated_high_count,
        }
        if finite_count == 0:
            stats.update({
                "min": None,
                "max": None,
                "mean": None,
                "std": None,
                "median": None,
                "p1": None,
                "p99": None,
                "dynamic_range": None,
                "suspected_extreme_count": 0,
                "isolated_extreme_count": 0,
            })
            return stats

        values = d_f64[finite_mask]
        vmin = float(cp.min(values))
        vmax = float(cp.max(values))
        vmean = float(cp.mean(values))
        vstd = float(cp.std(values))
        p1, med, p99 = [float(v) for v in cp.asnumpy(cp.percentile(values, [1.0, 50.0, 99.0])).tolist()]

        suspected = 0
        isolated = 0
        if finite_count >= 9:
            mad = float(cp.median(cp.abs(values - med)))
            if mad <= 0.0 or not np.isfinite(mad):
                thresh = med if bool(cp.any(values > med)) else None
            else:
                thresh = med + 8.0 * 1.4826 * mad
            if thresh is not None:
                suspected = int(cp.count_nonzero(values > thresh))
                cand = finite_mask & (d_f64 > thresh)
                if suspected > 0:
                    padded = cp.pad(cand.astype(cp.uint8), 1, mode="constant", constant_values=0)
                    h, w = d_f64.shape
                    neighbors = cp.zeros((h, w), dtype=cp.uint8)
                    for ro in range(3):
                        for co in range(3):
                            if ro == 1 and co == 1:
                                continue
                            neighbors += padded[ro:ro + h, co:co + w]
                    isolated = int(cp.count_nonzero(cand & (neighbors == 0)))

        stats.update({
            "min": vmin,
            "max": vmax,
            "mean": vmean,
            "std": vstd,
            "median": med,
            "p1": p1,
            "p99": p99,
            "dynamic_range": vmax - vmin,
            "suspected_extreme_count": suspected,
            "isolated_extreme_count": isolated,
        })
        return stats
    except _VALIDATION_ERRORS:
        raise
    except Exception as exc:
        if _is_oom_error(exc):
            _free_cupy_pool(cp)
        logger.warning("GPU analyze_quality_stats failed; falling back to CPU: %s", exc)
        return None


def gpu_near_bright_mask(
    data: np.ndarray,
    zero_mask: np.ndarray,
    bright_threshold: int,
    radius: int,
    *,
    device: Optional[str] = None,
) -> Optional[np.ndarray]:
    """GPU `(2*radius+1)x(2*radius+1)` bright-neighborhood dilation intersected with `zero_mask`."""
    data_arr = np.asarray(data)
    zmask_arr = np.asarray(zero_mask, dtype=bool)
    if data_arr.ndim != 2:
        raise ValueError("near_bright mode requires a 2D detector image.")
    if zmask_arr.shape != data_arr.shape:
        raise ValueError(f"zero_mask shape {zmask_arr.shape} does not match image shape {data_arr.shape}")
    if data_arr.size == 0:
        return np.zeros(data_arr.shape, dtype=bool)
    if not _should_use_gpu(data_arr.size, device, min_auto_pixels=NEAR_BRIGHT_AUTO_MIN_PIXELS):
        return None
    r = min(max(data_arr.shape) - 1, max(1, int(radius)))
    cp = get_cupy(device)
    if cp is not None:
        try:
            # Threshold at the input precision and transfer two byte masks.
            # No scalar CUDA reductions or intermediate device-to-host copies.
            d_bright = cp.asarray(np.ascontiguousarray(data_arr >= bright_threshold))
            d_zero = cp.asarray(np.ascontiguousarray(zmask_arr))
            return cp.asnumpy(d_zero & square_dilation(d_bright, r))
        except _VALIDATION_ERRORS:
            raise
        except Exception as exc:
            if _is_oom_error(exc):
                _free_cupy_pool(cp)
            logger.warning("CuPy near_bright_mask failed; falling back: %s", exc)

    ocl_rt = get_opencl_runtime(device)
    if ocl_rt is not None and data_arr.shape[0] > 0 and data_arr.shape[1] > 0:
        try:
            cl, ctx, queue = ocl_rt
            kernels = _get_ocl_kernels(cl, ctx)
            kern = None if kernels is None else kernels.get("near_bright_2d")
            if kern is not None:
                h, w = data_arr.shape
                bright_u8 = np.ascontiguousarray(data_arr >= bright_threshold, dtype=np.uint8)
                zero_u8 = np.ascontiguousarray(zmask_arr, dtype=np.uint8)
                out_u8 = np.empty((h, w), dtype=np.uint8)
                mf = cl.mem_flags
                with _OCL_EXEC_LOCK:
                    buffers: list[Any] = []
                    try:
                        b_br = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=bright_u8)
                        buffers.append(b_br)
                        b_zr = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=zero_u8)
                        buffers.append(b_zr)
                        b_out = cl.Buffer(ctx, mf.WRITE_ONLY, out_u8.nbytes)
                        buffers.append(b_out)
                        kern(
                            queue,
                            (w, h),
                            None,
                            b_br,
                            b_zr,
                            b_out,
                            np.int32(h),
                            np.int32(w),
                            np.int32(r),
                        )
                        cl.enqueue_copy(queue, out_u8, b_out)
                        queue.finish()
                    finally:
                        for buf in buffers:
                            try:
                                buf.release()
                            except Exception:
                                pass
                return out_u8.astype(bool)
        except _VALIDATION_ERRORS:
            raise
        except Exception as exc:
            logger.warning("OpenCL near_bright_mask failed; falling back to CPU: %s", exc)
    return None


def _float32_to_ordered_u32(cp: Any, vals: Any) -> Any:
    """Map finite float32 values monotonically onto uint32 for packed uint64 radix sort."""
    v = cp.where(vals == np.float32(0.0), np.float32(0.0), vals).astype(cp.float32, copy=False)
    u = v.view(cp.uint32)
    neg = (u >> 31) != 0
    flip = cp.where(neg, cp.uint32(0xFFFFFFFF), cp.uint32(0x80000000))
    return u ^ flip


def detect_ring_outlier_mask(
    arr: np.ndarray,
    center_x: Optional[float] = None,
    center_y: Optional[float] = None,
    *,
    radial_bins: int = 256,
    sigma: float = 6.0,
    mask: Optional[np.ndarray] = None,
    device: Optional[str] = None,
) -> np.ndarray:
    """Detect azimuthal outliers (zingers, cosmic rays, shadow streaks) along diffraction rings.

    Groups finite unmasked pixels into concentric radial shells around `(center_x, center_y)`
    and flags pixels where `|I - ring_median| > sigma * 1.4826 * ring_MAD`. Runs on discrete
    GPU by default when available with identical NumPy CPU fallback.
    """
    a = np.ascontiguousarray(arr, dtype=np.float32)
    if a.ndim != 2:
        raise ValueError(f"Expected 2D detector image, got shape={a.shape}")
    h, w = a.shape
    cx = (w - 1) * 0.5 if center_x is None else float(center_x)
    cy = (h - 1) * 0.5 if center_y is None else float(center_y)
    if not (np.isfinite(cx) and np.isfinite(cy)):
        raise ValueError("center_x and center_y must be finite")
    nbins = max(8, int(radial_bins))
    sig = float(sigma)
    if not np.isfinite(sig):
        raise ValueError(f"sigma must be finite, got {sigma!r}")
    if sig <= 0 or a.size == 0:
        return np.zeros((h, w), dtype=bool)

    mask_np: Optional[np.ndarray] = None
    if mask is not None:
        mask_np = np.asarray(mask, dtype=bool)
        if mask_np.shape != (h, w):
            raise ValueError(f"Mask shape {mask_np.shape} does not match image shape {(h, w)}")

    cp = get_cupy(device) if _should_use_gpu(a.size, device, min_auto_pixels=DETECT_RING_AUTO_MIN_PIXELS) else None
    if cp is not None:
        try:
            d_a = cp.asarray(a, dtype=cp.float32)
            d_valid = cp.isfinite(d_a)
            if mask_np is not None:
                d_valid &= ~cp.asarray(np.ascontiguousarray(mask_np), dtype=cp.bool_)
            yy, xx = cp.indices((h, w), dtype=cp.float32)
            rad = cp.hypot(xx - np.float32(cx), yy - np.float32(cy))
            rmax = float(cp.max(rad))
            if rmax <= 0:
                return np.zeros((h, w), dtype=bool)
            bin_idx = cp.clip((rad / np.float32(rmax) * nbins).astype(cp.int32), 0, nbins - 1)
            v_bins = bin_idx[d_valid]
            v_vals = d_a[d_valid]
            if v_vals.size == 0:
                return np.zeros((h, w), dtype=bool)

            # Full-GPU uint64 packed radix sort: (bin_idx << 32) | ordered_float32_bits
            keys = (v_bins.astype(cp.uint64) << 32) | _float32_to_ordered_u32(cp, v_vals).astype(cp.uint64)
            order = cp.argsort(keys)
            sb = v_bins[order]
            sv = v_vals[order]
            uniq, starts, counts = cp.unique(sb, return_index=True, return_counts=True)
            keep = counts >= 5
            uniq = uniq[keep]
            starts = starts[keep]
            counts = counts[keep]
            if uniq.size == 0:
                return np.zeros((h, w), dtype=bool)

            mid_lo = starts + (counts - 1) // 2
            mid_hi = starts + counts // 2
            ring_med = cp.full(nbins, cp.nan, dtype=cp.float32)
            ring_med[uniq] = np.float32(0.5) * (sv[mid_lo] + sv[mid_hi])

            devs = cp.abs(sv - ring_med[sb])
            devs_safe = cp.where(cp.isnan(devs), np.float32(0.0), devs)
            dev_keys = (sb.astype(cp.uint64) << 32) | _float32_to_ordered_u32(cp, devs_safe).astype(cp.uint64)
            dev_order = cp.argsort(dev_keys)
            sd = devs[dev_order]
            ring_mad = cp.zeros(nbins, dtype=cp.float32)
            ring_mad[uniq] = np.float32(0.5) * (sd[mid_lo] + sd[mid_hi])

            d_med = ring_med[bin_idx]
            d_mad = ring_mad[bin_idx]
            tol = np.float32(sig * 1.4826) * d_mad
            outliers = (
                d_valid
                & cp.isfinite(d_med)
                & (d_mad > 0)
                & (cp.abs(d_a - d_med) > tol)
            )
            return cp.asnumpy(outliers)
        except _VALIDATION_ERRORS:
            raise
        except Exception as exc:
            if _is_oom_error(exc):
                _free_cupy_pool(cp)
            logger.warning("GPU detect_ring_outlier_mask failed; falling back to CPU: %s", exc)

    valid_np = np.isfinite(a)
    if mask_np is not None:
        valid_np &= ~mask_np
    yy_np, xx_np = np.indices((h, w), dtype=np.float32)
    rad_np = np.hypot(xx_np - np.float32(cx), yy_np - np.float32(cy))
    rmax_np = float(np.max(rad_np)) if rad_np.size else 0.0
    if rmax_np <= 0:
        return np.zeros((h, w), dtype=bool)
    bin_np = np.clip((rad_np / np.float32(rmax_np) * nbins).astype(np.int32), 0, nbins - 1)
    v_bins = bin_np[valid_np]
    v_vals = a[valid_np]
    ring_med, ring_mad = _per_bin_median_mad(v_bins, v_vals, nbins)
    med_map = ring_med[bin_np]
    mad_map = ring_mad[bin_np]
    tol_np = np.float32(sig * 1.4826) * mad_map
    return valid_np & np.isfinite(med_map) & (mad_map > 0) & (np.abs(a - med_map) > tol_np)


def _per_bin_median_mad(bins_1d: np.ndarray, vals_1d: np.ndarray, nbins: int) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized segmented sort for exact per-radial-bin median and MAD without Python bin loops on empty bins."""
    med = np.full(nbins, np.nan, dtype=np.float32)
    mad = np.zeros(nbins, dtype=np.float32)
    if vals_1d.size == 0:
        return med, mad
    order = np.lexsort((vals_1d, bins_1d))
    sb = bins_1d[order]
    sv = vals_1d[order]
    uniq, starts, counts = np.unique(sb, return_index=True, return_counts=True)
    keep = counts >= 5
    uniq = uniq[keep]
    starts = starts[keep]
    counts = counts[keep]
    if uniq.size == 0:
        return med, mad
    mid_lo = starts + (counts - 1) // 2
    mid_hi = starts + counts // 2
    med_vals = 0.5 * (sv[mid_lo] + sv[mid_hi])
    med[uniq] = med_vals
    devs = np.abs(sv - med[sb])
    dev_order = np.lexsort((devs, sb))
    sd = devs[dev_order]
    mad[uniq] = 0.5 * (sd[mid_lo] + sd[mid_hi])
    return med, mad
