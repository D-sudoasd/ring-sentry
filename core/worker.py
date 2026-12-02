"""Worker function for threaded batch processing."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np

from .gpu_backend import device_context, recommended_io_workers
from .quality import analyze_image_quality, quality_summary_line
from .processing import processing_is_identity
from .loader import load_image_with_info
from .processing import apply_processing
from .writer import save_array
from .utils import summarize_array_stats
from .output_safety import (
    canonical_output_path,
    ensure_output_directory,
    path_aliases_existing_source,
    release_output_reservation,
    worker_output_path,
)


def _batch_source_paths(file_path, output_plan):
    """Current source plus any sources recorded in a batch output plan."""
    paths = [Path(file_path)]
    if output_plan is None:
        return paths
    items = getattr(output_plan, "items", None)
    if not callable(items):
        return paths
    for key, _planned in items():
        if isinstance(key, (tuple, list)) and key:
            paths.append(Path(key[0]))
    return paths


def _processing_risk_logs(file_name: str, arr, proc_opts: dict) -> list:
    """Generate GUI-visible warnings for operations that may change data meaning."""
    logs = []
    h, w = arr.shape
    roi = proc_opts.get("roi")
    if roi is not None:
        _, _, roi_w, roi_h = [int(v) for v in roi]
        h, w = roi_h, roi_w

    if str(proc_opts.get("rotate_deg", "0")) in ("90", "270"):
        h, w = w, h

    bin_factor = int(proc_opts.get("bin_factor", 1) or 1)
    if bin_factor > 1 and ((h % bin_factor) != 0 or (w % bin_factor) != 0):
        h2 = (h // bin_factor) * bin_factor
        w2 = (w // bin_factor) * bin_factor
        logs.append(
            f"WARNING: {file_name} binning={bin_factor} will crop "
            f"{h - h2} rows and {w - w2} cols before averaging"
        )

    mask = proc_opts.get("mask_frame")
    if mask is not None:
        mask_arr = np.asarray(mask)
        if roi is not None and mask_arr.ndim == 2:
            x, y, roi_w, roi_h = [int(v) for v in roi]
            mask_arr = mask_arr[y:y + roi_h, x:x + roi_w]
        invalid = (
            (mask_arr != 0)
            if proc_opts.get("mask_nonzero_is_invalid", True)
            else (mask_arr == 0)
        )
        logs.append(
            f"INFO: {file_name} mask marks "
            f"{int(np.count_nonzero(invalid))} pixels as invalid"
        )

    return logs


def process_one_file(args):
    """Worker function to process a single file.

    Args is a tuple of:
        (file_path, rel_path, root, outroot, formats,
         xy_opts, png_opts, h5_path, proc_opts, cancellation_event, overwrite)
    """
    output_plan = None
    if len(args) == 10:
        (
            file_path, rel_path, root, outroot, formats,
            xy_opts, h5_path, proc_opts, cancellation_event, overwrite
        ) = args
        png_opts = {}
    elif len(args) == 11:
        (
            file_path, rel_path, root, outroot, formats,
            xy_opts, png_opts, h5_path, proc_opts, cancellation_event, overwrite
        ) = args
    elif len(args) == 12:
        (
            file_path, rel_path, root, outroot, formats,
            xy_opts, png_opts, h5_path, proc_opts, cancellation_event, overwrite,
            output_plan,
        ) = args
    else:
        raise ValueError(
            "process_one_file expects 10, 11, or 12 arguments; "
            f"got {len(args)}"
        )
    logs = []

    if cancellation_event.is_set():
        return [f"Cancelled processing for {file_path.name}"]

    try:
        loaded = load_image_with_info(file_path, h5_path)
        arr = loaded["data"]
        source_meta = loaded["metadata"]
        quality_report = analyze_image_quality(
            arr,
            metadata=source_meta,
            source_name=file_path.name,
            device=proc_opts.get("device", "auto"),
        )
        logs.append(quality_summary_line(quality_report))
        for finding in quality_report.findings:
            if finding.level in {"WARNING", "ERROR"}:
                logs.append(
                    f"{finding.level}: {file_path.name} QC {finding.message} "
                    f"({finding.basis})"
                )
        for suggestion in quality_report.suggestions:
            logs.append(
                f"SUGGESTION: {file_path.name} {suggestion.action} "
                f"Basis: {suggestion.reason}"
            )
        if quality_report.review_required:
            logs.append(
                f"REVIEW: {file_path.name} has QC warnings; "
                "please inspect this file in the run report."
            )
        logs.extend(_processing_risk_logs(file_path.name, arr, proc_opts))
        processed_arr = apply_processing(
            arr,
            dark_frame=proc_opts.get("dark_frame"),
            flat_frame=proc_opts.get("flat_frame"),
            flat_is_dark_subtracted=proc_opts.get("flat_is_dark_subtracted", True),
            roi=proc_opts.get("roi"),
            mask_frame=proc_opts.get("mask_frame"),
            mask_nonzero_is_invalid=proc_opts.get("mask_nonzero_is_invalid", True),
            clip_negative=proc_opts.get("clip_negative", False),
            bg_offset=proc_opts.get("bg_offset", 0.0),
            min_intensity=proc_opts.get("min_intensity"),
            max_intensity=proc_opts.get("max_intensity"),
            rotate_deg=proc_opts.get("rotate_deg", "0"),
            flip_x=proc_opts.get("flip_x", False),
            flip_y=proc_opts.get("flip_y", False),
            bin_factor=proc_opts.get("bin_factor", 1),
            pclip_low=proc_opts.get("pclip_low"),
            pclip_high=proc_opts.get("pclip_high"),
            intensity_transform=proc_opts.get("intensity_transform", "none"),
            gamma=proc_opts.get("gamma", 1.0),
            norm_mode=proc_opts.get("norm_mode", "none"),
            hot_pixel_enable=proc_opts.get("hot_pixel_enable", False),
            hot_pixel_window=proc_opts.get("hot_pixel_window", 3),
            hot_pixel_sigma=proc_opts.get("hot_pixel_sigma", 8.0),
            device=proc_opts.get("device", "auto"),
        )
        logs.append(
            f"INFO: {file_path.name} [{source_meta.get('source_kind')}, "
            f"{source_meta.get('dtype')}] -> "
            f"{summarize_array_stats(processed_arr)}"
        )
    except Exception as e:
        import traceback
        return [f"ERROR loading/processing {file_path.name}: {e}",
                f"  Traceback: {traceback.format_exc().splitlines()[-1]}"]

    identity_processing = processing_is_identity(proc_opts)
    preserve_raw_matrix = (
        bool(proc_opts.get("lossless_matrix", True)) and identity_processing
    )

    for fmt in formats:
        if cancellation_event.is_set():
            logs.append(f"Cancelled {file_path.name} [{fmt}]")
            break
        reservation_path = None
        out_path = None
        try:
            ensure_output_directory(outroot, rel_path.parent, fmt)
            canonical_path = canonical_output_path(
                file_path, rel_path, outroot, fmt
            )
            out_path = worker_output_path(
                file_path,
                rel_path,
                outroot,
                fmt,
                output_plan=output_plan,
                avoid_existing=bool(output_plan is None and overwrite),
            )
            if output_plan is None:
                reservation_path = out_path
            if out_path.name != canonical_path.name:
                logs.append(
                    f"INFO: {file_path.name} [{fmt}] output name "
                    f"disambiguated -> {out_path.name}"
                )
            aliased = path_aliases_existing_source(
                out_path,
                _batch_source_paths(file_path, output_plan),
            )
            if aliased is not None:
                logs.append(
                    f"FAILED: {file_path.name} [{fmt}] -> output path "
                    f"equals input path ({aliased}); "
                    "refusing to overwrite a detector source"
                )
                continue
            if out_path.exists() and not overwrite:
                logs.append(
                    f"SKIPPED: {file_path.name} [{fmt}] -> \u8F93\u51FA\u5DF2\u5B58\u5728"
                )
                continue

            array_for_export = (
                arr if (fmt in ('edf', 'tif', 'npy') and preserve_raw_matrix)
                else processed_arr
            )
            preserve_dtype = fmt in ('edf', 'tif', 'npy') and preserve_raw_matrix
            export_meta = {
                "OriginalFile": file_path.name,
                "OriginalKind": source_meta.get("source_kind"),
                "OriginalDType": source_meta.get("dtype"),
                "LosslessMatrixExport": preserve_dtype,
            }

            success, msg, points = save_array(
                array_for_export,
                out_path,
                fmt,
                xy_header=xy_opts["header"],
                xy_one_based=xy_opts["one_based"],
                xy_skip_zeros=xy_opts["skip_zeros"],
                xy_zero_tol=xy_opts["zero_tol"],
                xy_y_axis_origin=xy_opts["y_axis_origin"],
                cancellation_event=cancellation_event,
                preserve_dtype=preserve_dtype,
                metadata=export_meta,
                png_options=png_opts,
            )

            # A successful writer has already atomically published the final
            # path.  Cancellation can race immediately afterwards and must not
            # relabel that committed result.
            if success:
                mode = "RAW" if preserve_dtype else "PROC"
                detail = f"; {msg}" if msg and msg != "OK" else ""
                logs.append(
                    f"SUCCESS: {file_path.name} [{fmt}/{mode}] -> "
                    f"{out_path} ({points} points{detail})"
                )
            elif str(msg).upper().startswith("CANCELLED"):
                logs.append(f"CANCELLED during write: {file_path.name} [{fmt}]")
            else:
                logs.append(f"FAILED: {file_path.name} [{fmt}] -> {msg}")
        except Exception as e:
            logs.append(f"FAILED: {file_path.name} [{fmt}] -> {e}")
        finally:
            if reservation_path is not None:
                release_output_reservation(reservation_path, file_path)
    return logs


def process_files_batch(
    args_list: Sequence[tuple],
    *,
    max_workers: Optional[int] = None,
    device: Optional[str] = "auto",
    on_done: Optional[Callable[[list], None]] = None,
) -> list[list]:
    """Execute batch file loading, GPU QC/preprocessing, and export via ThreadPoolExecutor."""
    if not args_list:
        return []
    workers = recommended_io_workers() if not max_workers or max_workers <= 0 else int(max_workers)

    def _run_one(item: tuple) -> list:
        with device_context(device):
            return process_one_file(item)

    results: list[list] = []
    if workers == 1 or len(args_list) == 1:
        for item in args_list:
            res = _run_one(item)
            results.append(res)
            if on_done is not None:
                on_done(res)
        return results

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(_run_one, item) for item in args_list]
        for fut in as_completed(futures):
            res = fut.result()
            results.append(res)
            if on_done is not None:
                on_done(res)
    return results
