import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from core import stacked_hdf5
from core.loader import load_image, load_image_with_info
from core.stacked_hdf5 import finite_nframes, read_frame


def _write_stack(path: Path, *, n_real: int = 3, pad: int = 0, with_channel: bool = True) -> np.ndarray:
    import h5py

    height, width = 5, 7
    n0 = n_real + pad
    if with_channel:
        data = np.arange(n0 * 2 * height * width, dtype=np.float32).reshape(n0, 2, height, width)
    else:
        data = np.arange(n0 * height * width, dtype=np.float32).reshape(n0, height, width)
    start = np.full((n0,), np.nan, dtype=np.float64)
    start[:n_real] = np.arange(n_real, dtype=np.float64)
    with h5py.File(path, "w") as handle:
        handle.create_dataset("entry/data/data", data=data)
        handle.create_dataset("entry/data/start_time", data=start)
    return data


class StackedHdf5LoaderTests(unittest.TestCase):
    def test_finite_nframes_ignores_daq_pad(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "series.h5"
            data = _write_stack(path, n_real=3, pad=5)
            self.assertEqual(finite_nframes(path), 3)
            frame = load_image(path, frame_index=1, channel=0)
            self.assertEqual(frame.shape, (5, 7))
            self.assertTrue(np.array_equal(frame, data[1, 0]))
            again = finite_nframes(path)
            self.assertEqual(again, 3)

    def test_refuses_master_vds_shape(self):
        import h5py

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "master.h5"
            with h5py.File(path, "w") as handle:
                handle.create_dataset("entry/data/data", shape=(1_000_000, 2, 2), dtype="f4")
            with self.assertRaises(ValueError):
                finite_nframes(path)

    def test_public_loader_reports_nframes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "series.h5"
            _write_stack(path, n_real=4, pad=0, with_channel=False)
            info = load_image_with_info(path, frame_index=2)
            self.assertEqual(info["metadata"]["nframes"], 4)
            self.assertEqual(info["data"].shape, (5, 7))
            self.assertEqual(read_frame(path, 2).shape, (5, 7))

    def test_custom_dataset_ignores_default_start_time_and_opens_once(self):
        import h5py

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "multi_ds.h5"
            flat2d = np.arange(12, dtype=np.float32).reshape(3, 4)
            alt3d = np.arange(30, dtype=np.float32).reshape(5, 2, 3)
            with h5py.File(path, "w") as handle:
                handle.create_dataset("entry/data/data", data=np.zeros((2, 3, 4), dtype=np.float32))
                handle.create_dataset("entry/data/start_time", data=np.array([0.0, np.nan]))
                handle.create_dataset("entry/instrument/detector/flatfield", data=flat2d)
                handle.create_dataset("entry/other/scan", data=alt3d)

            self.assertEqual(finite_nframes(path), 1)
            self.assertEqual(finite_nframes(path, dataset="/entry/instrument/detector/flatfield"), 1)
            self.assertEqual(finite_nframes(path, dataset="/entry/other/scan"), 5)

            with mock.patch.object(stacked_hdf5, "_open_h5", wraps=stacked_hdf5._open_h5) as open_spy:
                info = load_image_with_info(path, h5_path="/entry/other/scan", frame_index=3)
            self.assertEqual(open_spy.call_count, 1)
            self.assertEqual(info["metadata"]["nframes"], 5)
            self.assertTrue(np.array_equal(info["data"], alt3d[3]))

            info2d = load_image_with_info(path, h5_path="/entry/instrument/detector/flatfield")
            self.assertEqual(info2d["metadata"]["nframes"], 1)
            self.assertTrue(np.array_equal(info2d["data"], flat2d))

    def test_invalid_root_or_missing_h5_dataset_raises_value_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "series.h5"
            _write_stack(path, n_real=2, pad=0, with_channel=False)
            for bad in ("/", "   ", "/entry/does/not/exist", "/entry/data"):
                with self.subTest(h5_path=bad), self.assertRaises(ValueError):
                    load_image_with_info(path, h5_path=bad)
