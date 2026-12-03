"""Numerical preprocessing pipeline for 2D diffraction detector images.

This module is part of the scientific data path, not a display-only layer.
Operations that can change data interpretation, such as masking, clipping,
flat-field invalid pixels, and binning edge cropping, are validated strictly
and logged where possible.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Sequence

import numpy as np

from .gpu_backend import (
    HOT_PIXEL_AUTO_MIN_PIXELS,
    QUALITY_AUTO_MIN_PIXELS,
    _VALIDATION_ERRORS,
    _effective_device,
    _free_cupy_pool,
    _is_oom_error,
    _should_use_gpu,
    device_context,
    get_cupy,
    gpu_hot_pixel_replace,
    gpu_hot_pixel_replace_device,
    gpu_disabled,
    gpu_nanpercentiles_device,
    gpu_rebin_mean_2d_device,
    run_vram_batched,
)


logger = logging.getLogger(__name__)


def _as_2d_float32(arr, name: str) -> np.ndarray:
    """Convert input to a 2D float32 image and reject ambiguous shapes."""
    out = np.asarray(arr, dtype=np.float32)
    if out.ndim != 2:
        raise ValueError(
            f"{name} \u5FC5\u987B\u662F 2D \u56FE\u50CF\uFF0C\u5F53\u524D shape={out.shape}"
        )
    return out


def _require_same_shape(reference: np.ndarray, candidate: np.ndarray, message: str):
    """Raise when a calibration/mask image shape does not match the raw image."""
    if candidate.shape != reference.shape:
        raise ValueError(message)


def _finite_float(value, name: str) -> float:
    """Parse a finite float parameter."""
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"{name} \u5FC5\u987B\u662F\u6709\u9650\u6570\u503C")
    return value


def _hot_pixel_replace(
    arr: np.ndarray,
    window: int = 3,
    sigma: float = 8.0,
    *,
    device: Optional[str] = None,
) -> np.ndarray:
    """Suppress isolated hot pixels using local median + MAD threshold.

    A pixel is treated as an isolated hot pixel when:

        value > local_median + sigma * 1.4826 * local_MAD

    The 1.4826 factor converts MAD to a Gaussian-equivalent standard
    deviation.  NaN values are ignored in the local median/MAD calculation.
    """
    w = int(window)
    if w < 3:
        w = 3
    if w % 2 == 0:
        w += 1
    sigma = float(sigma)
    if sigma <= 0:
        return arr
    if arr.size == 0:
        return np.asarray(arr, dtype=np.float32)

    gpu_res = gpu_hot_pixel_replace(arr, window=w, sigma=sigma, device=device)
    if gpu_res is not None:
        out_gpu, replaced_n = gpu_res
        if replaced_n:
            logger.info("Hot pixel suppression: %d pixels replaced", replaced_n)
        return out_gpu

    a = np.asarray(arr, dtype=np.float32)
    active = np.isfinite(a)
    if not np.any(active):
        return a
    pad = w // 2
    a_clean = a if np.all(active) else np.where(active, a, np.float32(np.nan))
    ap = np.pad(a_clean, ((pad, pad), (pad, pad)), mode='reflect')

    try:
        sw = np.lib.stride_tricks.sliding_window_view(ap, (w, w))
        if np.all(active):
            med = np.nanmedian(sw, axis=(-2, -1))
            mad = np.nanmedian(
                np.abs(sw - med[..., None, None]), axis=(-2, -1)
            )
        else:
            sw_active = sw[active].reshape(-1, w * w)
            med_vals = np.nanmedian(sw_active, axis=1)
            mad_vals = np.nanmedian(np.abs(sw_active - med_vals[:, None]), axis=1)
            med = np.full(a.shape, np.nan, dtype=np.float32)
            mad = np.full(a.shape, np.nan, dtype=np.float32)
            med[active] = med_vals
            mad[active] = mad_vals
    except MemoryError:
        logger.error(
            "Hot pixel suppression failed: sliding-window view exceeded available memory"
        )
        raise

    threshold = med + sigma * 1.4826 * mad
    finite = np.isfinite(a) & np.isfinite(med) & np.isfinite(threshold)
    hot = finite & (a > threshold)
    if not np.any(hot):
        return a

    out = a.copy()
    out[hot] = med[hot]
    logger.info("Hot pixel suppression: %d pixels replaced", int(np.count_nonzero(hot)))
    return out


def _validate_processing_inputs(
    arr: np.ndarray,
    *,
    dark_frame=None,
    flat_frame=None,
    flat_is_dark_subtracted: bool = True,
    roi=None,
    mask_frame=None,
    bg_offset: float = 0.0,
    min_intensity: Optional[float] = None,
    max_intensity: Optional[float] = None,
    rotate_deg: str = "0",
    bin_factor: int = 1,
    intensity_transform: str = "none",
    gamma: float = 1.0,
    norm_mode: str = "none",
) -> Dict[str, Any]:
    """Validate and normalize preprocessing parameters and auxiliary frames."""
    original_shape = arr.shape

    dark = None
    if dark_frame is not None:
        dark = _as_2d_float32(dark_frame, "\u6697\u5E27")
        _require_same_shape(
            arr,
            dark,
            "\u6697\u5E27\u5C3A\u5BF8\u5FC5\u987B\u4E0E\u56FE\u50CF\u5C3A\u5BF8\u4E00\u81F4",
        )

    flat = None
    if flat_frame is not None:
        if not flat_is_dark_subtracted and dark is None:
            raise ValueError(
                "flat_is_dark_subtracted=False 时必须同时提供匹配的暗场"
            )
        flat = _as_2d_float32(flat_frame, "\u5E73\u573A")
        _require_same_shape(
            arr,
            flat,
            "\u5E73\u573A\u5E27\u5C3A\u5BF8\u5FC5\u987B\u4E0E\u56FE\u50CF\u5C3A\u5BF8\u4E00\u81F4",
        )

    bg = _finite_float(bg_offset, "BG Offset") if bg_offset is not None else 0.0
    min_i = None if min_intensity is None else _finite_float(min_intensity, "I Min")
    max_i = None if max_intensity is None else _finite_float(max_intensity, "I Max")
    if min_i is not None and max_i is not None and min_i > max_i:
        raise ValueError("I Min \u5FC5\u987B <= I Max")

    mask = None if mask_frame is None else np.asarray(mask_frame)
    roi_tuple = None
    if roi is not None:
        if len(roi) != 4:
            raise ValueError("ROI \u5FC5\u987B\u5305\u542B4\u4E2A\u503C: (x, y, w, h)")
        x, y, w, h = [int(v) for v in roi]
        if x < 0 or y < 0 or w <= 0 or h <= 0:
            raise ValueError("ROI \u503C\u5FC5\u987B\u6EE1\u8DB3 x>=0, y>=0, w>0, h>0")
        if x + w > arr.shape[1] or y + h > arr.shape[0]:
            raise ValueError(
                f"ROI [{x},{y},{w},{h}] \u8D85\u51FA\u56FE\u50CF\u8303\u56F4 {arr.shape}"
            )
        roi_tuple = (x, y, w, h)
        if mask is not None:
            if mask.shape != original_shape:
                raise ValueError(
                    "\u63A9\u819C\u5C3A\u5BF8\u5FC5\u987B\u4E0E\u539F\u59CB\u56FE\u50CF\u5C3A\u5BF8\u4E00\u81F4"
                )
            mask = mask[y:y + h, x:x + w]
        post_roi_shape = (h, w)
    else:
        post_roi_shape = original_shape

    if mask is not None and mask.shape != post_roi_shape:
        raise ValueError(
            "\u63A9\u819C\u5C3A\u5BF8\u5FC5\u987B\u4E0E\u5904\u7406\u540E\u56FE\u50CF\u5C3A\u5BF8\u4E00\u81F4"
        )

    rot_map = {"0": 0, "90": 1, "180": 2, "270": 3}
    if str(rotate_deg) not in rot_map:
        raise ValueError("\u65CB\u8F6C\u89D2\u5EA6\u5FC5\u987B\u662F 0/90/180/270")
    k = rot_map[str(rotate_deg)]

    bin_f = int(bin_factor)
    if bin_f < 1:
        raise ValueError("Binning \u5FC5\u987B >= 1")
    if bin_f > 1:
        eff_h, eff_w = (post_roi_shape[1], post_roi_shape[0]) if (k % 2 == 1) else post_roi_shape
        if (eff_h // bin_f) * bin_f <= 0 or (eff_w // bin_f) * bin_f <= 0:
            raise ValueError(
                f"Binning factor {bin_f} is too large for image size {(eff_h, eff_w)}."
            )

    if intensity_transform not in ("none", "log1p", "log10p", "sqrt"):
        raise ValueError(
            "intensity_transform \u5FC5\u987B\u662F: none, log1p, log10p, sqrt"
        )

    gamma_val = _finite_float(gamma, "Gamma")
    if gamma_val <= 0:
        raise ValueError("gamma \u5FC5\u987B > 0")

    if norm_mode not in ("none", "max1", "minmax"):
        raise ValueError("norm_mode \u5FC5\u987B\u662F: none, max1, minmax")

    return {
        "dark": dark,
        "flat": flat,
        "bg": bg,
        "min_i": min_i,
        "max_i": max_i,
        "mask": mask,
        "roi_tuple": roi_tuple,
        "rot_k": k,
        "bin_factor": bin_f,
        "gamma": gamma_val,
    }


def _should_use_cupy_pipeline(
    n_pixels: int,
    device: Optional[str],
    *,
    has_dark: bool,
    has_flat: bool,
    has_pclip: bool,
    hot_pixel_enable: bool,
    bin_factor: int,
    intensity_transform: str,
    gamma: float,
    norm_mode: str,
) -> bool:
    if n_pixels <= 0:
        return False
    eff = _effective_device(device)
    if eff in {"gpu", "cuda", "cupy"}:
        return True
    if hot_pixel_enable and _should_use_gpu(n_pixels, device, min_auto_pixels=HOT_PIXEL_AUTO_MIN_PIXELS):
        return True
    has_heavy_step = (
        has_dark
        or has_flat
        or has_pclip
        or bin_factor > 1
        or intensity_transform != "none"
        or gamma != 1.0
        or norm_mode != "none"
    )
    if has_heavy_step and n_pixels >= HOT_PIXEL_AUTO_MIN_PIXELS:
        return True
    return _should_use_gpu(n_pixels, device, min_auto_pixels=QUALITY_AUTO_MIN_PIXELS)


def _prepare_cupy_calibration_cache(
    cp: Any,
    *,
    dark: Optional[np.ndarray],
    flat: Optional[np.ndarray],
    flat_is_dark_subtracted: bool,
    mask: Optional[np.ndarray],
    mask_nonzero_is_invalid: bool,
    roi_tuple: Optional[tuple],
) -> Dict[str, Any]:
    cache: Dict[str, Any] = {}
    if dark is not None:
        cache["d_dark"] = cp.asarray(np.ascontiguousarray(dark, dtype=np.float32))
    if flat is not None:
        d_flat = cp.asarray(np.ascontiguousarray(flat, dtype=np.float32))
        d_denom = d_flat if (flat_is_dark_subtracted or dark is None) else (d_flat - cache["d_dark"])
        d_safe = cp.isfinite(d_denom) & (cp.abs(d_denom) > np.float32(1e-10))
        cache["d_denom_safe"] = cp.where(d_safe, d_denom, np.float32(1.0))
        cache["d_flat_safe"] = d_safe
        cache["flat_invalid_n"] = int(d_denom.size - int(cp.count_nonzero(d_safe)))
    if mask is not None:
        mask_bool = (mask != 0) if mask_nonzero_is_invalid else (mask == 0)
        d_mask_bool = cp.asarray(np.ascontiguousarray(mask_bool, dtype=bool), dtype=cp.bool_)
        cache["d_mask_bool"] = d_mask_bool
        cache["masked_n"] = int(cp.count_nonzero(d_mask_bool))
    return cache


def _apply_processing_cupy(
    cp: Any,
    arr: np.ndarray,
    *,
    parsed: Dict[str, Any],
    flat_is_dark_subtracted: bool,
    mask_nonzero_is_invalid: bool,
    clip_negative: bool,
    flip_x: bool,
    flip_y: bool,
    pclip_low: Optional[float],
    pclip_high: Optional[float],
    intensity_transform: str,
    norm_mode: str,
    hot_pixel_enable: bool,
    hot_pixel_window: int,
    hot_pixel_sigma: float,
    gpu_cache: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """Execute the full preprocessing pipeline in GPU-resident CuPy memory (1 H2D + 1 D2H)."""
    dark = parsed["dark"]
    flat = parsed["flat"]
    bg = parsed["bg"]
    min_i = parsed["min_i"]
    max_i = parsed["max_i"]
    mask = parsed["mask"]
    roi_tuple = parsed["roi_tuple"]
    k = parsed["rot_k"]
    bin_factor = parsed["bin_factor"]
    gamma = parsed["gamma"]

    cache = gpu_cache if gpu_cache is not None else _prepare_cupy_calibration_cache(
        cp,
        dark=dark,
        flat=flat,
        flat_is_dark_subtracted=flat_is_dark_subtracted,
        mask=mask,
        mask_nonzero_is_invalid=mask_nonzero_is_invalid,
        roi_tuple=roi_tuple,
    )

    d_arr = cp.asarray(np.ascontiguousarray(arr, dtype=np.float32))

    # 1. Dark frame subtraction
    if dark is not None:
        d_arr = d_arr - cache["d_dark"]

    # 2. Flat field correction
    if flat is not None:
        invalid_n = cache["flat_invalid_n"]
        if invalid_n:
            logger.warning(
                "Flat correction: %d invalid/near-zero denominator pixels set to NaN",
                invalid_n,
            )
        d_arr = cp.where(
            cache["d_flat_safe"],
            d_arr / cache["d_denom_safe"],
            np.float32(np.nan),
        )

    # 3. Constant background subtraction
    if bg != 0.0:
        d_arr = d_arr - np.float32(bg)

    # 5. ROI cropping
    if roi_tuple is not None:
        x, y, w, h = roi_tuple
        d_arr = d_arr[y:y + h, x:x + w]

    # 6. Mask application
    if mask is not None:
        masked_n = cache["masked_n"]
        if masked_n:
            logger.info("Mask applied: %d pixels set to NaN", masked_n)
        d_arr = cp.where(cache["d_mask_bool"], np.float32(np.nan), d_arr)

    # 7. Absolute intensity clipping
    if min_i is not None:
        min_f32 = np.float32(min_i)
        before = int(cp.count_nonzero(cp.isfinite(d_arr)))
        d_arr = cp.where(d_arr >= min_f32, d_arr, np.float32(np.nan))
        clipped = before - int(cp.count_nonzero(cp.isfinite(d_arr)))
        if clipped:
            logger.info("I Min clipping: %d pixels set to NaN", clipped)
    if max_i is not None:
        max_f32 = np.float32(max_i)
        before = int(cp.count_nonzero(cp.isfinite(d_arr)))
        d_arr = cp.where(d_arr <= max_f32, d_arr, np.float32(np.nan))
        clipped = before - int(cp.count_nonzero(cp.isfinite(d_arr)))
        if clipped:
            logger.info("I Max clipping: %d pixels set to NaN", clipped)

    # 8. Percentile clipping
    if pclip_low is not None or pclip_high is not None:
        if not bool(cp.any(cp.isfinite(d_arr))):
            logger.warning("Percentile clipping skipped: no finite pixels")
        else:
            lo_q = 0.0 if pclip_low is None else _finite_float(pclip_low, "PClip Low")
            hi_q = 100.0 if pclip_high is None else _finite_float(pclip_high, "PClip High")
            if not (0.0 <= lo_q <= 100.0 and 0.0 <= hi_q <= 100.0):
                raise ValueError(
                    "\u767E\u5206\u4F4D\u88C1\u526A\u5FC5\u987B\u5728 [0, 100] \u8303\u56F4\u5185"
                )
            if hi_q < lo_q:
                raise ValueError(
                    "\u767E\u5206\u4F4D\u4E0A\u9650\u5FC5\u987B >= \u767E\u5206\u4F4D\u4E0B\u9650"
                )
            gpu_pct = gpu_nanpercentiles_device(cp, d_arr, [lo_q, hi_q])
            if gpu_pct is not None:
                lo_v, hi_v = gpu_pct
                if lo_v <= hi_v:
                    d_arr = cp.clip(d_arr, np.float32(lo_v), np.float32(hi_v))

    # 9. Negative value clipping
    if clip_negative:
        negative_n = int(cp.count_nonzero(cp.isfinite(d_arr) & (d_arr < np.float32(0.0))))
        if negative_n:
            logger.info("Negative clipping: %d pixels set to 0", negative_n)
        d_arr = cp.where(d_arr < np.float32(0.0), np.float32(0.0), d_arr)

    # 10. Hot pixel suppression
    if hot_pixel_enable and float(hot_pixel_sigma) > 0 and d_arr.size > 0:
        d_arr, replaced_n = gpu_hot_pixel_replace_device(
            cp, d_arr, window=hot_pixel_window, sigma=hot_pixel_sigma
        )
        if replaced_n:
            logger.info("Hot pixel suppression: %d pixels replaced", replaced_n)

    # 11. Rotation and flipping
    if k:
        d_arr = cp.rot90(d_arr, k=k)
    if flip_x:
        d_arr = cp.fliplr(d_arr)
    if flip_y:
        d_arr = cp.flipud(d_arr)

    # 12. Binning by block average
    if bin_factor > 1:
        bh, bw = d_arr.shape
        h2 = (bh // bin_factor) * bin_factor
        w2 = (bw // bin_factor) * bin_factor
        if h2 <= 0 or w2 <= 0:
            raise ValueError(
                f"Binning factor {bin_factor} is too large for image size {d_arr.shape}."
            )
        if h2 != bh or w2 != bw:
            logging.getLogger("core.utils").info(
                f"Binning: image cropped from {bh}x{bw} to {h2}x{w2} "
                f"(lost {bh - h2} rows, {bw - w2} cols)"
            )
        d_arr = gpu_rebin_mean_2d_device(cp, d_arr, bin_factor, output_float32=True)

    # 13. Intensity transform
    if intensity_transform != "none":
        finite = cp.isfinite(d_arr)
        if bool(cp.any(finite)):
            neg = finite & (d_arr < np.float32(0.0))
            neg_n = int(cp.count_nonzero(neg))
            if neg_n:
                logger.info(
                    "%s transform: %d negative pixels set to NaN",
                    intensity_transform,
                    neg_n,
                )
                d_arr = cp.where(neg, np.float32(np.nan), d_arr)
                finite = cp.isfinite(d_arr)
            safe_vals = cp.where(finite, d_arr, np.float32(0.0))
            if intensity_transform == "log1p":
                transformed = cp.log1p(safe_vals)
            elif intensity_transform == "log10p":
                transformed = cp.log10(safe_vals + np.float32(1.0))
            else:
                transformed = cp.sqrt(safe_vals)
            d_arr = cp.where(finite, transformed, d_arr)

    # 14. Gamma correction
    if gamma != 1.0:
        finite = cp.isfinite(d_arr)
        if bool(cp.any(finite)):
            neg = finite & (d_arr < np.float32(0.0))
            neg_n = int(cp.count_nonzero(neg))
            if neg_n:
                logger.info("Gamma correction: %d negative pixels set to NaN", neg_n)
                d_arr = cp.where(neg, np.float32(np.nan), d_arr)
                finite = cp.isfinite(d_arr)
            safe_vals = cp.where(finite, d_arr, np.float32(1.0))
            d_arr = cp.where(finite, cp.power(safe_vals, np.float32(gamma)), d_arr)

    # 15. Normalization
    if norm_mode != "none":
        valid = cp.isfinite(d_arr)
        if bool(cp.any(valid)):
            vals = d_arr[valid]
            if norm_mode == "max1":
                vmax = float(cp.max(vals))
                if vmax == 0:
                    logger.warning("max1 normalization skipped: max is 0")
                elif np.isfinite(vmax):
                    d_arr = d_arr / np.float32(vmax)
            elif norm_mode == "minmax":
                vmin = float(cp.min(vals))
                vmax = float(cp.max(vals))
                if vmax > vmin and np.isfinite(vmin) and np.isfinite(vmax):
                    d_arr = (d_arr - np.float32(vmin)) / np.float32(vmax - vmin)
                elif vmax == vmin:
                    logger.warning("minmax normalization skipped: image is constant")

    return cp.asnumpy(d_arr).astype(np.float32, copy=False)


def _apply_processing_impl(
    arr,
    *,
    dark_frame=None,
    flat_frame=None,
    flat_is_dark_subtracted: bool = True,
    roi=None,
    mask_frame=None,
    mask_nonzero_is_invalid: bool = True,
    clip_negative: bool = False,
    bg_offset: float = 0.0,
    min_intensity: Optional[float] = None,
    max_intensity: Optional[float] = None,
    rotate_deg: str = "0",
    flip_x: bool = False,
    flip_y: bool = False,
    bin_factor: int = 1,
    pclip_low: Optional[float] = None,
    pclip_high: Optional[float] = None,
    intensity_transform: str = "none",
    gamma: float = 1.0,
    norm_mode: str = "none",
    hot_pixel_enable: bool = False,
    hot_pixel_window: int = 3,
    hot_pixel_sigma: float = 8.0,
    device: Optional[str] = "auto",
    gpu_cache: Optional[Dict[str, Any]] = None,
    raise_on_gpu_error: bool = False,
    parsed: Optional[Dict[str, Any]] = None,
):
    arr = _as_2d_float32(arr, "\u539F\u59CB\u56FE\u50CF")
    if parsed is None:
        parsed = _validate_processing_inputs(
            arr,
            dark_frame=dark_frame,
            flat_frame=flat_frame,
            flat_is_dark_subtracted=flat_is_dark_subtracted,
            roi=roi,
            mask_frame=mask_frame,
            bg_offset=bg_offset,
            min_intensity=min_intensity,
            max_intensity=max_intensity,
            rotate_deg=rotate_deg,
            bin_factor=bin_factor,
            intensity_transform=intensity_transform,
            gamma=gamma,
            norm_mode=norm_mode,
        )

    cp = (
        get_cupy(device)
        if _should_use_cupy_pipeline(
            arr.size,
            device,
            has_dark=dark_frame is not None,
            has_flat=flat_frame is not None,
            has_pclip=(pclip_low is not None or pclip_high is not None),
            hot_pixel_enable=hot_pixel_enable,
            bin_factor=parsed["bin_factor"],
            intensity_transform=intensity_transform,
            gamma=parsed["gamma"],
            norm_mode=norm_mode,
        )
        else None
    )
    if cp is not None:
        try:
            return _apply_processing_cupy(
                cp,
                arr,
                parsed=parsed,
                flat_is_dark_subtracted=flat_is_dark_subtracted,
                mask_nonzero_is_invalid=mask_nonzero_is_invalid,
                clip_negative=clip_negative,
                flip_x=flip_x,
                flip_y=flip_y,
                pclip_low=pclip_low,
                pclip_high=pclip_high,
                intensity_transform=intensity_transform,
                norm_mode=norm_mode,
                hot_pixel_enable=hot_pixel_enable,
                hot_pixel_window=hot_pixel_window,
                hot_pixel_sigma=hot_pixel_sigma,
                gpu_cache=gpu_cache,
            )
        except _VALIDATION_ERRORS:
            raise
        except Exception as exc:
            if _is_oom_error(exc):
                _free_cupy_pool(cp)
            if raise_on_gpu_error:
                raise
            logger.warning("GPU apply_processing failed; falling back to CPU: %s", exc)

    dark = parsed["dark"]
    flat = parsed["flat"]
    bg = parsed["bg"]
    min_i = parsed["min_i"]
    max_i = parsed["max_i"]
    mask = parsed["mask"]
    roi_tuple = parsed["roi_tuple"]
    k = parsed["rot_k"]
    bin_factor = parsed["bin_factor"]
    gamma = parsed["gamma"]

    # 1. Dark frame subtraction: result = raw - dark.
    if dark is not None:
        arr = arr - dark

    # 2. Flat field correction.  Near-zero denominator is invalid.
    if flat is not None:
        denom = flat if flat_is_dark_subtracted or dark is None else (flat - dark)
        with np.errstate(divide='ignore', invalid='ignore'):
            safe = np.isfinite(denom) & (np.abs(denom) > 1e-10)
            invalid_n = int(denom.size - np.count_nonzero(safe))
            if invalid_n:
                logger.warning(
                    "Flat correction: %d invalid/near-zero denominator pixels set to NaN",
                    invalid_n,
                )
            arr = np.where(safe, arr / denom, np.nan)

    # 3. Constant background subtraction.
    if bg != 0.0:
        arr = arr - bg

    # 5. ROI cropping.  Coordinates are x=column, y=row, origin=top-left.
    # Note: `mask` was already sliced to `roi_tuple` during input validation.
    if roi_tuple is not None:
        x, y, w, h = roi_tuple
        arr = arr[y:y + h, x:x + w]

    # 6. Mask application.
    if mask is not None:
        mask_bool = (mask != 0) if mask_nonzero_is_invalid else (mask == 0)
        masked_n = int(np.count_nonzero(mask_bool))
        if masked_n:
            logger.info("Mask applied: %d pixels set to NaN", masked_n)
        arr = np.where(mask_bool, np.nan, arr)

    # 7. Absolute intensity clipping.
    if min_i is not None:
        before = int(np.count_nonzero(np.isfinite(arr)))
        arr = np.where(arr >= min_i, arr, np.nan)
        clipped = before - int(np.count_nonzero(np.isfinite(arr)))
        if clipped:
            logger.info("I Min clipping: %d pixels set to NaN", clipped)
    if max_i is not None:
        before = int(np.count_nonzero(np.isfinite(arr)))
        arr = np.where(arr <= max_i, arr, np.nan)
        clipped = before - int(np.count_nonzero(np.isfinite(arr)))
        if clipped:
            logger.info("I Max clipping: %d pixels set to NaN", clipped)

    # 8. Percentile clipping.
    valid = np.isfinite(arr)
    if pclip_low is not None or pclip_high is not None:
        if not np.any(valid):
            logger.warning("Percentile clipping skipped: no finite pixels")
        else:
            lo_q = 0.0 if pclip_low is None else _finite_float(pclip_low, "PClip Low")
            hi_q = 100.0 if pclip_high is None else _finite_float(pclip_high, "PClip High")
            if not (0.0 <= lo_q <= 100.0 and 0.0 <= hi_q <= 100.0):
                raise ValueError(
                    "\u767E\u5206\u4F4D\u88C1\u526A\u5FC5\u987B\u5728 [0, 100] \u8303\u56F4\u5185"
                )
            if hi_q < lo_q:
                raise ValueError(
                    "\u767E\u5206\u4F4D\u4E0A\u9650\u5FC5\u987B >= \u767E\u5206\u4F4D\u4E0B\u9650"
                )
            lo_v, hi_v = (float(v) for v in np.percentile(arr[valid], [lo_q, hi_q]))
            if lo_v <= hi_v:
                arr = np.clip(arr, lo_v, hi_v)

    # 9. Negative value clipping.
    if clip_negative:
        negative_n = int(np.count_nonzero(np.isfinite(arr) & (arr < 0)))
        if negative_n:
            logger.info("Negative clipping: %d pixels set to 0", negative_n)
        arr = np.where(arr < 0, 0.0, arr)

    # 10. Hot pixel suppression (keeps OpenCL path on explicit OpenCL or CuPy-less auto/gpu hosts).
    if hot_pixel_enable:
        eff_dev = _effective_device(device)
        if cp is None and not gpu_disabled(device) and eff_dev in ("auto", "gpu", "opencl"):
            hot_dev = "opencl" if eff_dev == "opencl" else device
        else:
            hot_dev = "cpu"
        arr = _hot_pixel_replace(
            arr, window=hot_pixel_window, sigma=hot_pixel_sigma, device=hot_dev
        )

    # 11. Rotation and flipping.
    if k:
        arr = np.rot90(arr, k=k)
    if flip_x:
        arr = np.fliplr(arr)
    if flip_y:
        arr = np.flipud(arr)

    # 12. Binning by block average.  Non-divisible edges are cropped by helper.
    with device_context("cpu"):
        arr = rebin_mean_2d(arr, bin_factor)

    # 13. Intensity transform.
    if intensity_transform != "none":
        finite = np.isfinite(arr)
        if np.any(finite):
            arr = arr.copy()
            neg = finite & (arr < 0)
            if np.any(neg):
                logger.info(
                    "%s transform: %d negative pixels set to NaN",
                    intensity_transform,
                    int(np.count_nonzero(neg)),
                )
                arr[neg] = np.nan
                finite = np.isfinite(arr)
            if intensity_transform == "log1p":
                arr[finite] = np.log1p(arr[finite])
            elif intensity_transform == "log10p":
                arr[finite] = np.log10(arr[finite] + 1.0)
            elif intensity_transform == "sqrt":
                arr[finite] = np.sqrt(arr[finite])

    # 14. Gamma correction.
    if gamma != 1.0:
        finite = np.isfinite(arr)
        if np.any(finite):
            arr = arr.copy()
            neg = finite & (arr < 0)
            if np.any(neg):
                logger.info("Gamma correction: %d negative pixels set to NaN", int(np.count_nonzero(neg)))
                arr[neg] = np.nan
                finite = np.isfinite(arr)
            arr[finite] = np.power(arr[finite], gamma)

    # 15. Normalization.
    valid = np.isfinite(arr)
    if np.any(valid) and norm_mode != "none":
        vals = arr[valid]
        if norm_mode == "max1":
            vmax = float(np.max(vals))
            if vmax == 0:
                logger.warning("max1 normalization skipped: max is 0")
            elif np.isfinite(vmax):
                arr = arr / vmax
        elif norm_mode == "minmax":
            vmin = float(np.min(vals))
            vmax = float(np.max(vals))
            if vmax > vmin and np.isfinite(vmin) and np.isfinite(vmax):
                arr = (arr - vmin) / (vmax - vmin)
            elif vmax == vmin:
                logger.warning("minmax normalization skipped: image is constant")

    return arr.astype(np.float32, copy=False)


def apply_processing(
    arr,
    dark_frame=None,
    flat_frame=None,
    flat_is_dark_subtracted: bool = True,
    roi=None,
    mask_frame=None,
    mask_nonzero_is_invalid: bool = True,
    clip_negative: bool = False,
    bg_offset: float = 0.0,
    min_intensity: Optional[float] = None,
    max_intensity: Optional[float] = None,
    rotate_deg: str = "0",
    flip_x: bool = False,
    flip_y: bool = False,
    bin_factor: int = 1,
    pclip_low: Optional[float] = None,
    pclip_high: Optional[float] = None,
    intensity_transform: str = "none",
    gamma: float = 1.0,
    norm_mode: str = "none",
    hot_pixel_enable: bool = False,
    hot_pixel_window: int = 3,
    hot_pixel_sigma: float = 8.0,
    *,
    device: Optional[str] = "auto",
):
    """Apply the preprocessing pipeline to a 2D detector image.

    ``flat_frame`` is a relative detector-response map. It must either already
    be dark-subtracted (``flat_is_dark_subtracted=True``) or be accompanied by
    the matching ``dark_frame``. The function does not normalize raw flat
    counts automatically, so callers that require scale-preserving correction
    must normalize the response map before calling this function.

    Order of operations:
    dark subtraction, flat correction, background offset, ROI, mask,
    intensity clipping, percentile clipping, negative clipping, hot-pixel
    suppression, rotation/flip, binning, intensity transform, gamma, and
    normalization.
    """
    return _apply_processing_impl(
        arr,
        dark_frame=dark_frame,
        flat_frame=flat_frame,
        flat_is_dark_subtracted=flat_is_dark_subtracted,
        roi=roi,
        mask_frame=mask_frame,
        mask_nonzero_is_invalid=mask_nonzero_is_invalid,
        clip_negative=clip_negative,
        bg_offset=bg_offset,
        min_intensity=min_intensity,
        max_intensity=max_intensity,
        rotate_deg=rotate_deg,
        flip_x=flip_x,
        flip_y=flip_y,
        bin_factor=bin_factor,
        pclip_low=pclip_low,
        pclip_high=pclip_high,
        intensity_transform=intensity_transform,
        gamma=gamma,
        norm_mode=norm_mode,
        hot_pixel_enable=hot_pixel_enable,
        hot_pixel_window=hot_pixel_window,
        hot_pixel_sigma=hot_pixel_sigma,
        device=device,
    )


def rebin_mean_2d(arr: np.ndarray, factor: int) -> np.ndarray:
    """Rebin a 2D array by averaging blocks."""
    from .utils import rebin_mean_2d as _rebin
    return _rebin(arr, factor)


def processing_is_identity(proc_opts: dict) -> bool:
    """Check whether processing options represent a no-op transform."""
    return (
        proc_opts.get("dark_frame") is None
        and proc_opts.get("flat_frame") is None
        and proc_opts.get("roi") is None
        and proc_opts.get("mask_frame") is None
        and not proc_opts.get("clip_negative", False)
        and float(proc_opts.get("bg_offset", 0.0) or 0.0) == 0.0
        and proc_opts.get("min_intensity") is None
        and proc_opts.get("max_intensity") is None
        and str(proc_opts.get("rotate_deg", "0")) == "0"
        and not proc_opts.get("flip_x", False)
        and not proc_opts.get("flip_y", False)
        and int(proc_opts.get("bin_factor", 1) or 1) == 1
        and proc_opts.get("pclip_low") is None
        and proc_opts.get("pclip_high") is None
        and str(proc_opts.get("intensity_transform", "none")) == "none"
        and float(proc_opts.get("gamma", 1.0) or 1.0) == 1.0
        and str(proc_opts.get("norm_mode", "none")) == "none"
        and not proc_opts.get("hot_pixel_enable", False)
    )


def apply_processing_batch(
    frames: Sequence[np.ndarray],
    *,
    device: Optional[str] = "auto",
    max_batch: int = 64,
    **proc_kwargs,
) -> list[np.ndarray]:
    """Process a batch of 2D detector frames in 16 GB VRAM-aware chunks with OOM fallback."""
    if not frames:
        return []
    dark_frame = proc_kwargs.get("dark_frame")
    flat_frame = proc_kwargs.get("flat_frame")
    flat_is_dark_subtracted = proc_kwargs.get("flat_is_dark_subtracted", True)
    mask_frame = proc_kwargs.get("mask_frame")
    mask_nonzero_is_invalid = proc_kwargs.get("mask_nonzero_is_invalid", True)
    roi = proc_kwargs.get("roi")

    def _run_chunk(chunk: Sequence[np.ndarray], dev: str) -> list[np.ndarray]:
        first = _as_2d_float32(chunk[0], "\u539F\u59CB\u56FE\u50CF")
        parsed_first = _validate_processing_inputs(
            first,
            dark_frame=dark_frame,
            flat_frame=flat_frame,
            flat_is_dark_subtracted=flat_is_dark_subtracted,
            roi=roi,
            mask_frame=mask_frame,
            bg_offset=proc_kwargs.get("bg_offset", 0.0),
            min_intensity=proc_kwargs.get("min_intensity"),
            max_intensity=proc_kwargs.get("max_intensity"),
            rotate_deg=proc_kwargs.get("rotate_deg", "0"),
            bin_factor=proc_kwargs.get("bin_factor", 1),
            intensity_transform=proc_kwargs.get("intensity_transform", "none"),
            gamma=proc_kwargs.get("gamma", 1.0),
            norm_mode=proc_kwargs.get("norm_mode", "none"),
        )
        cp = (
            get_cupy(dev)
            if _should_use_cupy_pipeline(
                first.size,
                dev,
                has_dark=dark_frame is not None,
                has_flat=flat_frame is not None,
                has_pclip=(
                    proc_kwargs.get("pclip_low") is not None
                    or proc_kwargs.get("pclip_high") is not None
                ),
                hot_pixel_enable=bool(proc_kwargs.get("hot_pixel_enable", False)),
                bin_factor=parsed_first["bin_factor"],
                intensity_transform=proc_kwargs.get("intensity_transform", "none"),
                gamma=parsed_first["gamma"],
                norm_mode=proc_kwargs.get("norm_mode", "none"),
            )
            else None
        )
        gpu_cache = (
            _prepare_cupy_calibration_cache(
                cp,
                dark=parsed_first["dark"],
                flat=parsed_first["flat"],
                flat_is_dark_subtracted=flat_is_dark_subtracted,
                mask=parsed_first["mask"],
                mask_nonzero_is_invalid=mask_nonzero_is_invalid,
                roi_tuple=parsed_first["roi_tuple"],
            )
            if cp is not None
            else None
        )
        out: list[np.ndarray] = []
        for idx, frame in enumerate(chunk):
            frame_arr = first if idx == 0 else _as_2d_float32(frame, "\u539F\u59CB\u56FE\u50CF")
            use_cache = gpu_cache if frame_arr.shape == first.shape else None
            frame_parsed = parsed_first if frame_arr.shape == first.shape else None
            out.append(
                _apply_processing_impl(
                    frame_arr,
                    device=dev,
                    gpu_cache=use_cache,
                    raise_on_gpu_error=True,
                    parsed=frame_parsed,
                    **proc_kwargs,
                )
            )
        return out

    return run_vram_batched(
        frames,
        batch_fn=_run_chunk,
        cpu_fn=lambda f: apply_processing(f, device="cpu", **proc_kwargs),
        device=device,
        max_batch=max_batch,
    )
