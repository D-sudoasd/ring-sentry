"""Core library — image loading, processing pipeline, GPU acceleration, and file I/O.

Modules
-------
constants
    Application-wide constants (file formats, app metadata).
diffraction_model
    Physics model for Q / 2θ / pixel-radius conversions.
edf_io
    EDF (European Data Format) binary read/write.
gpu_backend
    Hardware-aware GPU acceleration (CuPy CUDA + PyOpenCL + CPU fallback).
loader
    Multi-format 2D image loading (TIFF, HDF5, EDF, CBF, etc.).
output_safety
    Path containment, reparse-point checks, and safe output path planning.
overexposure_repair
    CBF exceptional-value replacement with dry-run and read-back validation.
plot_style
    Publication-quality Matplotlib styling and export presets.
png_export
    Validated display PNG rendering from processed arrays.
processing
    Main preprocessing pipeline (dark/flat/ROI/mask/transforms).
quality
    Automatic image quality control and ring outlier detection.
stacked_hdf5
    Finite-nframe stacked HDF5 (Eiger-like) 2D frame access.
utils
    Shared utility functions (ROI parsing, rebinning, stats).
worker
    Threaded batch-processing worker function.
writer
    Multi-format output writers (TIFF, EDF, NPY, CSV, XY, DAT).
"""
