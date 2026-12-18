"""Baseline estimation and subtraction for oscilloscope waveforms."""

from __future__ import annotations

from typing import Literal

import numpy as np

from pulselab.models.dataset import WaveformDataset


def _time_window_mask(
    time_axis_s: np.ndarray,
    window_start_s: float | None,
    window_end_s: float | None,
) -> np.ndarray:
    mask = np.ones(len(time_axis_s), dtype=bool)
    if window_start_s is not None:
        mask &= time_axis_s >= window_start_s
    if window_end_s is not None:
        mask &= time_axis_s <= window_end_s
    if not np.any(mask):
        raise ValueError(
            f"Time window [{window_start_s}, {window_end_s}] s contains no samples "
            f"(axis spans [{time_axis_s[0]:.4g}, {time_axis_s[-1]:.4g}] s)."
        )
    return mask


def estimate_baseline(
    dataset: WaveformDataset,
    window_start_s: float | None = None,
    window_end_s: float | None = None,
    method: Literal["mean", "median"] = "mean",
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate per-acquisition baseline level and RMS noise within a time window.

    Returns:
        Tuple of (baseline_values_v, baseline_std_v), each with shape (num_acquisitions,).
    """
    window_mask = _time_window_mask(dataset.time_axis_s, window_start_s, window_end_s)
    region = dataset.voltages[:, window_mask]

    if method == "mean":
        baseline = np.mean(region, axis=1, dtype=np.float64)
    elif method == "median":
        baseline = np.median(region, axis=1).astype(np.float64)
    else:
        raise ValueError(f"Unknown baseline method '{method}'. Expected 'mean' or 'median'.")

    noise_std = np.std(region, axis=1, ddof=1 if region.shape[1] > 1 else 0, dtype=np.float64)
    return baseline, noise_std


def subtract_baseline(
    dataset: WaveformDataset,
    window_start_s: float | None = None,
    window_end_s: float | None = None,
    method: Literal["mean", "median"] = "mean",
) -> WaveformDataset:
    """Subtract per-acquisition baseline estimated inside [window_start_s, window_end_s]."""
    baseline, _ = estimate_baseline(
        dataset,
        window_start_s=window_start_s,
        window_end_s=window_end_s,
        method=method,
    )
    corrected = dataset.voltages - baseline[:, np.newaxis].astype(dataset.voltages.dtype)
    reason = f"subtract_baseline({method}, [{window_start_s}, {window_end_s}])"
    return dataset.with_voltages(corrected, reason=reason)
