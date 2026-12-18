"""Atomic amplitude and peak-time extraction functions."""

from __future__ import annotations

from typing import Literal

import numpy as np

from pulselab.models.dataset import WaveformDataset
from pulselab.processing.baseline import _time_window_mask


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


def compute_peak_amplitude(
    dataset: WaveformDataset,
    search_start_s: float | None = None,
    search_end_s: float | None = None,
    polarity: Literal["positive", "negative", "absolute"] = "positive",
) -> np.ndarray:
    """Compute peak amplitude (in V) for every acquisition inside an optional time window."""
    window_mask = _time_window_mask(dataset.time_axis_s, search_start_s, search_end_s)
    signal = _select_polarity_signal(dataset.voltages[:, window_mask], polarity)
    return np.max(signal, axis=1).astype(np.float64)


def compute_peak_time(
    dataset: WaveformDataset,
    search_start_s: float | None = None,
    search_end_s: float | None = None,
    polarity: Literal["positive", "negative", "absolute"] = "positive",
) -> np.ndarray:
    """Compute timestamp (in seconds) of the peak for every acquisition."""
    window_mask = _time_window_mask(dataset.time_axis_s, search_start_s, search_end_s)
    time_slice = dataset.time_axis_s[window_mask]
    signal = _select_polarity_signal(dataset.voltages[:, window_mask], polarity)
    peak_indices = np.argmax(signal, axis=1)
    return time_slice[peak_indices].astype(np.float64)
