"""Atomic pulse timing feature extractors (rise time, FWHM, time-over-threshold)."""

from __future__ import annotations

from typing import Literal

import numpy as np

from pulselab.models.dataset import WaveformDataset


def _interpolate_crossing_time(
    time_axis: np.ndarray,
    signal: np.ndarray,
    idx_before: int,
    idx_after: int,
    level: float,
) -> float:
    y0, y1 = float(signal[idx_before]), float(signal[idx_after])
    t0, t1 = float(time_axis[idx_before]), float(time_axis[idx_after])
    if y1 == y0:
        return t0
    frac = (level - y0) / (y1 - y0)
    return t0 + frac * (t1 - t0)


def compute_rise_time(
    dataset: WaveformDataset,
    low_fraction: float = 0.1,
    high_fraction: float = 0.9,
    polarity: Literal["positive", "negative"] = "positive",
) -> np.ndarray:
    """Compute leading-edge rise time (e.g. 10%-90%) in seconds for each acquisition."""
    if not (0.0 < low_fraction < high_fraction < 1.0):
        raise ValueError("Require 0 < low_fraction < high_fraction < 1.")

    time_axis = dataset.time_axis_s
    signals = dataset.voltages if polarity == "positive" else -dataset.voltages
    num_acq = signals.shape[0]
    rise_times = np.full(num_acq, np.nan, dtype=np.float64)

    peak_indices = np.argmax(signals, axis=1)
    peak_values = signals[np.arange(num_acq), peak_indices]

    for idx in range(num_acq):
        p_idx = int(peak_indices[idx])
        p_val = float(peak_values[idx])
        if p_idx <= 1 or p_val <= 0:
            continue
        leading = signals[idx, : p_idx + 1]
        low_level = low_fraction * p_val
        high_level = high_fraction * p_val

        below_high = np.flatnonzero(leading <= high_level)
        if len(below_high) == 0:
            continue
        hi_before = int(below_high[-1])
        if hi_before >= p_idx:
            continue
        t_high = _interpolate_crossing_time(time_axis, leading, hi_before, hi_before + 1, high_level)

        below_low = np.flatnonzero(leading[: hi_before + 1] <= low_level)
        if len(below_low) == 0:
            continue
        lo_before = int(below_low[-1])
        t_low = _interpolate_crossing_time(time_axis, leading, lo_before, lo_before + 1, low_level)
        rise_times[idx] = t_high - t_low

    return rise_times


def compute_fwhm(
    dataset: WaveformDataset,
    polarity: Literal["positive", "negative"] = "positive",
) -> np.ndarray:
    """Compute Full Width at Half Maximum (FWHM) in seconds for each acquisition."""
    time_axis = dataset.time_axis_s
    signals = dataset.voltages if polarity == "positive" else -dataset.voltages
    num_acq, record_len = signals.shape
    fwhm_values = np.full(num_acq, np.nan, dtype=np.float64)

    peak_indices = np.argmax(signals, axis=1)
    peak_values = signals[np.arange(num_acq), peak_indices]

    for idx in range(num_acq):
        p_idx = int(peak_indices[idx])
        p_val = float(peak_values[idx])
        if p_idx <= 0 or p_idx >= record_len - 1 or p_val <= 0:
            continue
        half_level = 0.5 * p_val
        trace = signals[idx]

        left_below = np.flatnonzero(trace[: p_idx + 1] <= half_level)
        right_below = np.flatnonzero(trace[p_idx:] <= half_level)
        if len(left_below) == 0 or len(right_below) == 0:
            continue

        left_idx = int(left_below[-1])
        right_idx = p_idx + int(right_below[0])
        if left_idx >= p_idx or right_idx <= p_idx:
            continue

        t_left = _interpolate_crossing_time(time_axis, trace, left_idx, left_idx + 1, half_level)
        t_right = _interpolate_crossing_time(time_axis, trace, right_idx - 1, right_idx, half_level)
        fwhm_values[idx] = t_right - t_left

    return fwhm_values


def compute_time_over_threshold(
    dataset: WaveformDataset,
    threshold_v: float,
    polarity: Literal["positive", "negative"] = "positive",
) -> np.ndarray:
    """Compute total Time-Over-Threshold (ToT) in seconds for each acquisition."""
    signals = dataset.voltages if polarity == "positive" else -dataset.voltages
    samples_above = np.sum(signals >= threshold_v, axis=1)
    return (samples_above * dataset.metadata.sample_interval_s).astype(np.float64)
