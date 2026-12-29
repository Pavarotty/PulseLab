"""Baseline estimation and subtraction for oscilloscope waveforms."""

from __future__ import annotations

from typing import Literal

import numpy as np

from pulselab.models.dataset import WaveformDataset


def _time_window_mask(
    time_axis_s: np.ndarray,
    window_start_s: float | None,
    window_end_s: float | None,
    *,
    clamp_to_axis: bool = False,
) -> np.ndarray:
    lo = window_start_s
    hi = window_end_s
    if clamp_to_axis and len(time_axis_s) > 0:
        t_min = float(np.min(time_axis_s))
        t_max = float(np.max(time_axis_s))
        if lo is not None and lo < t_min:
            lo = t_min
        if hi is not None and hi > t_max:
            hi = t_max
    mask = np.ones(len(time_axis_s), dtype=bool)
    if lo is not None:
        mask &= time_axis_s >= lo
    if hi is not None:
        mask &= time_axis_s <= hi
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
    *,
    clamp_to_axis: bool = False,
) -> slice | np.ndarray:
    """Return a zero-copy contiguous ``slice`` for monotonic time axes (or boolean mask fallback)."""
    n = len(time_axis_s)
    if n == 0:
        raise ValueError("Time axis is empty.")
    if window_start_s is None and window_end_s is None:
        return slice(0, n)
    lo = window_start_s
    hi = window_end_s
    if clamp_to_axis:
        t_min = float(time_axis_s[0])
        t_max = float(time_axis_s[-1])
        if lo is not None and lo < t_min:
            lo = t_min
        if hi is not None and hi > t_max:
            hi = t_max
    # Fast O(log N) binary search for standard ascending oscilloscope time axes -> zero-copy view!
    if n == 1 or (time_axis_s[0] <= time_axis_s[-1] and bool(np.all(time_axis_s[1:] >= time_axis_s[:-1]))):
        i0 = int(np.searchsorted(time_axis_s, lo, side="left")) if lo is not None else 0
        i1 = int(np.searchsorted(time_axis_s, hi, side="right")) if hi is not None else n
        if i0 >= i1:
            raise ValueError(
                f"Time window [{window_start_s}, {window_end_s}] s contains no samples "
                f"(axis spans [{time_axis_s[0]:.4g}, {time_axis_s[-1]:.4g}] s)."
            )
        return slice(i0, i1)
    return _time_window_mask(time_axis_s, lo, hi, clamp_to_axis=clamp_to_axis)


def _baseline_region_slice(
    time_axis_s: np.ndarray,
    window_start_s: float | None,
    window_end_s: float | None,
    window_mode: Literal["time", "fraction"],
    fraction: float,
    clamp_to_axis: bool,
) -> slice | np.ndarray:
    if window_mode == "fraction":
        if not (0.0 < float(fraction) <= 1.0):
            raise ValueError(f"Baseline fraction must be in (0, 1], got {fraction}.")
        n_base = max(1, int(round(float(fraction) * len(time_axis_s))))
        return slice(0, min(n_base, len(time_axis_s)))
    if window_mode == "time":
        return _time_window_slice(time_axis_s, window_start_s, window_end_s, clamp_to_axis=clamp_to_axis)
    raise ValueError(f"Unknown baseline window_mode '{window_mode}'. Expected 'time' or 'fraction'.")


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
    *,
    window_mode: Literal["time", "fraction"] = "time",
    fraction: float = 0.05,
    clamp_to_axis: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate per-acquisition baseline level and RMS noise within a time or leading-fraction window.

    Returns:
        Tuple of (baseline_values_v, baseline_std_v), each with shape (num_acquisitions,).
    """
    window_sel = _baseline_region_slice(
        dataset.time_axis_s, window_start_s, window_end_s, window_mode, fraction, clamp_to_axis
    )
    region = dataset.voltages[:, window_sel]
    baseline = _compute_baseline_levels(region, method)
    noise_std = np.std(region, axis=1, ddof=1 if region.shape[1] > 1 else 0, dtype=np.float64)
    return baseline, noise_std


def detect_anomalous_baselines(
    baseline_values_v: np.ndarray,
    *,
    threshold_v: float = 5e-3,
    reference_percentile: float = 5.0,
    polarity: Literal["positive", "negative", "both"] = "positive",
) -> tuple[np.ndarray, np.ndarray]:
    """Identify waveforms whose pre-trigger baseline deviates from the clean reference level.

    Useful for spotting pile-up triggers riding on the tail of a previous pulse (e.g. for positive
    pulses, clean baselines cluster near the 5th percentile while contaminated baselines sit above).

    Returns:
        Tuple of ``(is_anomalous_mask, deviation_v)``.
    """
    vals = np.asarray(baseline_values_v, dtype=np.float64)
    if vals.size == 0:
        return np.zeros(0, dtype=bool), np.zeros(0, dtype=np.float64)
    finite = vals[np.isfinite(vals)]
    if finite.size == 0:
        return np.zeros(vals.shape, dtype=bool), np.full(vals.shape, np.nan, dtype=np.float64)

    pct = float(reference_percentile)
    if polarity == "positive":
        ref = float(np.percentile(finite, pct))
        dev = vals - ref
        anomalous = np.isfinite(dev) & (dev > float(threshold_v))
    elif polarity == "negative":
        ref = float(np.percentile(finite, 100.0 - pct))
        dev = ref - vals
        anomalous = np.isfinite(dev) & (dev > float(threshold_v))
    elif polarity == "both":
        ref = float(np.median(finite))
        dev = np.abs(vals - ref)
        anomalous = np.isfinite(dev) & (dev > float(threshold_v))
    else:
        raise ValueError(f"Unknown polarity '{polarity}'. Expected 'positive', 'negative', or 'both'.")
    return anomalous, dev


def subtract_baseline(
    dataset: WaveformDataset,
    window_start_s: float | None = None,
    window_end_s: float | None = None,
    method: Literal["mean", "median"] = "mean",
    *,
    window_mode: Literal["time", "fraction"] = "time",
    fraction: float = 0.05,
    clamp_to_axis: bool = False,
) -> WaveformDataset:
    """Subtract per-acquisition baseline estimated over a time interval or leading record fraction."""
    window_sel = _baseline_region_slice(
        dataset.time_axis_s, window_start_s, window_end_s, window_mode, fraction, clamp_to_axis
    )
    region = dataset.voltages[:, window_sel]
    baseline = _compute_baseline_levels(region, method)
    corrected = dataset.voltages - baseline[:, np.newaxis].astype(dataset.voltages.dtype)
    if window_mode == "fraction":
        reason = f"subtract_baseline({method}, fraction={fraction:g})"
    else:
        reason = f"subtract_baseline({method}, [{window_start_s}, {window_end_s}])"
    return dataset.with_voltages(corrected, reason=reason)
