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


def _time_window_slice(
    time_axis_s: np.ndarray,
    window_start_s: float | None,
    window_end_s: float | None,
) -> slice | np.ndarray:
    """Return a zero-copy contiguous ``slice`` for monotonic time axes (or boolean mask fallback)."""
    n = len(time_axis_s)
    if n == 0:
        raise ValueError("Time axis is empty.")
    if window_start_s is None and window_end_s is None:
        return slice(0, n)
    # Fast O(log N) binary search for standard ascending oscilloscope time axes -> zero-copy view!
    if n == 1 or (time_axis_s[0] <= time_axis_s[-1] and bool(np.all(time_axis_s[1:] >= time_axis_s[:-1]))):
        i0 = int(np.searchsorted(time_axis_s, window_start_s, side="left")) if window_start_s is not None else 0
        i1 = int(np.searchsorted(time_axis_s, window_end_s, side="right")) if window_end_s is not None else n
        if i0 >= i1:
            raise ValueError(
                f"Time window [{window_start_s}, {window_end_s}] s contains no samples "
                f"(axis spans [{time_axis_s[0]:.4g}, {time_axis_s[-1]:.4g}] s)."
            )
        return slice(i0, i1)
    return _time_window_mask(time_axis_s, window_start_s, window_end_s)


def _compute_baseline_levels(
    region: np.ndarray,
    method: Literal["mean", "median"],
) -> np.ndarray:
    if method == "mean":
        return np.mean(region, axis=1, dtype=np.float64)
    if method == "median":
        return np.median(region, axis=1).astype(np.float64, copy=False)
    raise ValueError(f"Unknown baseline method '{method}'. Expected 'mean' or 'median'.")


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
    window_sel = _time_window_slice(dataset.time_axis_s, window_start_s, window_end_s)
    region = dataset.voltages[:, window_sel]
    baseline = _compute_baseline_levels(region, method)
    noise_std = np.std(region, axis=1, ddof=1 if region.shape[1] > 1 else 0, dtype=np.float64)
    return baseline, noise_std


def subtract_baseline(
    dataset: WaveformDataset,
    window_start_s: float | None = None,
    window_end_s: float | None = None,
    method: Literal["mean", "median"] = "mean",
) -> WaveformDataset:
    """Subtract per-acquisition baseline estimated inside [window_start_s, window_end_s]."""
    window_sel = _time_window_slice(dataset.time_axis_s, window_start_s, window_end_s)
    region = dataset.voltages[:, window_sel]
    baseline = _compute_baseline_levels(region, method)
    corrected = dataset.voltages - baseline[:, np.newaxis].astype(dataset.voltages.dtype)
    reason = f"subtract_baseline({method}, [{window_start_s}, {window_end_s}])"
    return dataset.with_voltages(corrected, reason=reason)
