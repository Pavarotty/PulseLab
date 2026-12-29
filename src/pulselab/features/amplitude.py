"""Atomic amplitude and peak-time extraction functions."""

from __future__ import annotations

from typing import Literal

import numpy as np

from pulselab.models.dataset import WaveformDataset
from pulselab.processing.baseline import _time_window_slice


def _select_polarity_signal(
    voltages: np.ndarray,
    polarity: Literal["positive", "negative", "absolute"],
) -> np.ndarray:
    if polarity == "positive":
        return voltages
    if polarity == "negative":
        return -voltages
    if polarity == "absolute":
        return np.abs(voltages)
    raise ValueError(f"Unknown polarity '{polarity}'. Expected 'positive', 'negative', or 'absolute'.")


def _compute_peak_amplitude_and_time(
    dataset: WaveformDataset,
    search_start_s: float | None = None,
    search_end_s: float | None = None,
    polarity: Literal["positive", "negative", "absolute"] = "positive",
    *,
    clamp_to_axis: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Single-pass extraction of both peak amplitude and peak time (zero-copy window view)."""
    window_sel = _time_window_slice(
        dataset.time_axis_s, search_start_s, search_end_s, clamp_to_axis=clamp_to_axis
    )
    time_slice = dataset.time_axis_s[window_sel]
    region = dataset.voltages[:, window_sel]
    if polarity == "positive":
        peak_idx = np.argmax(region, axis=1)
        amps = region[np.arange(region.shape[0]), peak_idx].astype(np.float64, copy=False)
    elif polarity == "negative":
        peak_idx = np.argmin(region, axis=1)
        amps = (-region[np.arange(region.shape[0]), peak_idx]).astype(np.float64, copy=False)
    elif polarity == "absolute":
        abs_sig = np.abs(region)
        peak_idx = np.argmax(abs_sig, axis=1)
        amps = abs_sig[np.arange(region.shape[0]), peak_idx].astype(np.float64, copy=False)
    else:
        raise ValueError(f"Unknown polarity '{polarity}'. Expected 'positive', 'negative', or 'absolute'.")
    return amps, time_slice[peak_idx].astype(np.float64, copy=False)


def compute_peak_amplitude(
    dataset: WaveformDataset,
    search_start_s: float | None = None,
    search_end_s: float | None = None,
    polarity: Literal["positive", "negative", "absolute"] = "positive",
    *,
    clamp_to_axis: bool = False,
) -> np.ndarray:
    """Compute peak amplitude (in V) for every acquisition inside an optional time window."""
    window_sel = _time_window_slice(
        dataset.time_axis_s, search_start_s, search_end_s, clamp_to_axis=clamp_to_axis
    )
    region = dataset.voltages[:, window_sel]
    if polarity == "positive":
        return np.max(region, axis=1).astype(np.float64, copy=False)
    if polarity == "negative":
        return (-np.min(region, axis=1)).astype(np.float64, copy=False)
    signal = _select_polarity_signal(region, polarity)
    return np.max(signal, axis=1).astype(np.float64, copy=False)


def compute_peak_time(
    dataset: WaveformDataset,
    search_start_s: float | None = None,
    search_end_s: float | None = None,
    polarity: Literal["positive", "negative", "absolute"] = "positive",
    *,
    clamp_to_axis: bool = False,
) -> np.ndarray:
    """Compute timestamp (in seconds) of the peak for every acquisition."""
    window_sel = _time_window_slice(
        dataset.time_axis_s, search_start_s, search_end_s, clamp_to_axis=clamp_to_axis
    )
    time_slice = dataset.time_axis_s[window_sel]
    region = dataset.voltages[:, window_sel]
    if polarity == "positive":
        peak_indices = np.argmax(region, axis=1)
    elif polarity == "negative":
        peak_indices = np.argmin(region, axis=1)
    else:
        signal = _select_polarity_signal(region, polarity)
        peak_indices = np.argmax(signal, axis=1)
    return time_slice[peak_indices].astype(np.float64, copy=False)
