"""Finite-nframe stacked HDF5 (Eiger-like) 2D frame access."""
from __future__ import annotations

from pathlib import Path

import numpy as np

HDF5_SUFFIXES = {".h5", ".hdf5", ".nxs"}
MASTER_VDS_MIN = 1_000_000
DEFAULT_DATASET = "entry/data/data"
DEFAULT_START_TIME = "entry/data/start_time"


def is_hdf5_path(path: str | Path) -> bool:
    return Path(path).suffix.lower() in HDF5_SUFFIXES


def _open_h5(path: Path):
    try:
        import hdf5plugin  # noqa: F401
    except Exception:
        pass
    import h5py

    return h5py.File(path, "r")


def _normalize_dataset_path(dataset: str) -> str:
    norm = str(dataset or "").strip().lstrip("/")
    if not norm:
        raise ValueError(f"HDF5 dataset path must not be empty: {dataset!r}")
    return norm


def _finite_nframes_from_handle(
    handle,
    path: Path,
    *,
    dataset: str = DEFAULT_DATASET,
    start_time: str = DEFAULT_START_TIME,
) -> int:
    norm_ds = _normalize_dataset_path(dataset)
    if norm_ds not in handle:
        raise ValueError(f"HDF5 dataset {norm_ds!r} not in {path}")
    data = handle[norm_ds]
    if not hasattr(data, "ndim") or not hasattr(data, "shape"):
        raise ValueError(f"HDF5 path {norm_ds!r} in {path} is not a dataset")
    if data.ndim == 2:
        return 1
    if norm_ds == DEFAULT_DATASET and start_time in handle and data.ndim >= 3:
        rel = np.asarray(handle[start_time][:], dtype=np.float64)
        counted = int(np.isfinite(rel).sum())
        if counted > 0:
            return counted
    n0 = int(data.shape[0])
    if n0 >= MASTER_VDS_MIN:
        raise ValueError(f"refusing master VDS nframes={n0} for {path}")
    return n0


def finite_nframes(
    path: str | Path,
    *,
    dataset: str = DEFAULT_DATASET,
    start_time: str = DEFAULT_START_TIME,
) -> int:
    """Return real frame count: finite start_time (for default 3D+ stack), else compact shape[0].

    Refuses master-style virtual axes (>= 1e6).
    """
    path = Path(path)
    with _open_h5(path) as handle:
        return _finite_nframes_from_handle(
            handle, path, dataset=dataset, start_time=start_time
        )


def read_frame_with_nframes(
    path: str | Path,
    iframe: int = 0,
    *,
    channel: int = 0,
    dataset: str = DEFAULT_DATASET,
    start_time: str = DEFAULT_START_TIME,
) -> tuple[np.ndarray, int]:
    """Open HDF5 once and return `(2d_frame, nframes)`."""
    path = Path(path)
    norm_ds = _normalize_dataset_path(dataset)
    with _open_h5(path) as handle:
        nframes = _finite_nframes_from_handle(
            handle, path, dataset=norm_ds, start_time=start_time
        )
        if iframe < 0 or iframe >= nframes:
            raise IndexError(f"frame {iframe} outside 0..{nframes - 1} for {path}")
        data = handle[norm_ds]
        if data.ndim == 2:
            array = np.array(data[()])
        elif data.ndim == 3:
            array = np.array(data[iframe])
        elif data.ndim == 4:
            array = np.array(data[iframe, channel])
        else:
            raise ValueError(f"unsupported HDF5 rank {data.ndim} in {path}")
    if array.ndim != 2:
        raise ValueError(f"expected 2D frame, got {array.shape} from {path}")
    return array, nframes


def read_frame(
    path: str | Path,
    iframe: int = 0,
    *,
    channel: int = 0,
    dataset: str = DEFAULT_DATASET,
) -> np.ndarray:
    array, _nframes = read_frame_with_nframes(
        path, iframe=iframe, channel=channel, dataset=dataset
    )
    return array
