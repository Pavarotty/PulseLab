"""Time window cropping and waveform alignment operations."""

from __future__ import annotations

from typing import Literal

import numpy as np

from pulselab.models.dataset import WaveformDataset


def crop_time_window(
    dataset: WaveformDataset,
    start_s: float | None = None,
    end_s: float | None = None,
) -> WaveformDataset:
    """Crop all waveforms to the inclusive time window [start_s, end_s]."""
    mask = np.ones(dataset.record_length, dtype=bool)
    if start_s is not None:
        mask &= dataset.time_axis_s >= start_s
    if end_s is not None:
        mask &= dataset.time_axis_s <= end_s
    if not np.any(mask):
        raise ValueError(f"Requested crop window [{start_s}, {end_s}] s contains no samples.")

    cropped_time = dataset.time_axis_s[mask]
    cropped_voltages = dataset.voltages[:, mask]
    return dataset.with_voltages(
        cropped_voltages,
        time_axis_s=cropped_time,
        reason=f"crop_time_window([{start_s}, {end_s}])",
    )


def align_waveforms(
    dataset: WaveformDataset,
    method: Literal["peak", "leading_edge"] = "peak",
    threshold_fraction: float = 0.5,
    polarity: Literal["positive", "negative"] = "positive",
) -> WaveformDataset:
    """Align waveforms in time by shifting each acquisition to a common reference sample."""
    voltages = dataset.voltages
    working = voltages if polarity == "positive" else -voltages
    num_acq, record_len = working.shape

    if method == "peak":
        ref_indices = np.argmax(working, axis=1)
    elif method == "leading_edge":
        peaks = np.max(working, axis=1, keepdims=True)
        thresholds = peaks * threshold_fraction
        above = working >= thresholds
        has_crossing = np.any(above, axis=1)
        ref_indices = np.where(has_crossing, np.argmax(above, axis=1), record_len // 2)
    else:
        raise ValueError(f"Unknown alignment method '{method}'. Expected 'peak' or 'leading_edge'.")

    target_index = int(np.median(ref_indices))
    shifts = target_index - ref_indices
    aligned = np.zeros_like(voltages)

    for idx in range(num_acq):
        shift = int(shifts[idx])
        if shift == 0:
            aligned[idx] = voltages[idx]
        elif shift > 0:
            if shift < record_len:
                aligned[idx, shift:] = voltages[idx, : record_len - shift]
                aligned[idx, :shift] = voltages[idx, 0]
        else:
            abs_shift = -shift
            if abs_shift < record_len:
                aligned[idx, : record_len - abs_shift] = voltages[idx, abs_shift:]
                aligned[idx, record_len - abs_shift :] = voltages[idx, -1]

    return dataset.with_voltages(
        aligned,
        reason=f"align_waveforms(method={method}, polarity={polarity})",
    )
