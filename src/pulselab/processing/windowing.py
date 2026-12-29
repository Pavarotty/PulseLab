"""Time window cropping and waveform alignment operations."""

from __future__ import annotations

from typing import Literal

import numpy as np

from pulselab.models.dataset import WaveformDataset


def crop_time_window(
    dataset: WaveformDataset,
    start_s: float | None = None,
    end_s: float | None = None,
    *,
    clamp_to_axis: bool = False,
) -> WaveformDataset:
    """Crop all waveforms to the inclusive time window [start_s, end_s]."""
    lo = start_s
    hi = end_s
    if clamp_to_axis and dataset.record_length > 0:
        t_min = float(dataset.time_axis_s[0])
        t_max = float(dataset.time_axis_s[-1])
        if lo is not None and lo < t_min:
            lo = t_min
        if hi is not None and hi > t_max:
            hi = t_max
    mask = np.ones(dataset.record_length, dtype=bool)
    if lo is not None:
        mask &= dataset.time_axis_s >= lo
    if hi is not None:
        mask &= dataset.time_axis_s <= hi
    if not np.any(mask):
        raise ValueError(f"Requested crop window [{start_s}, {end_s}] s contains no samples.")

    cropped_time = dataset.time_axis_s[mask]
    cropped_voltages = dataset.voltages[:, mask]
    return dataset.with_voltages(
        cropped_voltages,
        time_axis_s=cropped_time,
        reason=f"crop_time_window([{lo}, {hi}])",
    )


def align_waveforms(
    dataset: WaveformDataset,
    method: Literal["peak", "leading_edge"] = "peak",
    threshold_fraction: float = 0.5,
    polarity: Literal["positive", "negative"] = "positive",
    *,
    set_zero_at_crossing: bool = False,
    subsample_interpolation: bool = False,
    pre_trigger_fraction: float = 0.1,
) -> WaveformDataset:
    """Align waveforms in time by shifting each acquisition to a common reference point.

    When ``set_zero_at_crossing=True`` (or ``subsample_interpolation=True``), computes a
    sub-sample linearly interpolated crossing/peak position for every acquisition and
    resamples onto a uniform time axis with ``t = 0`` placed at the aligned reference point
    (with ``pre_trigger_fraction`` of the record before ``t = 0``).
    """
    voltages = dataset.voltages
    working = voltages if polarity == "positive" else -voltages
    num_acq, record_len = working.shape
    dt = float(dataset.metadata.sample_interval_s)

    if method == "peak":
        ref_indices = np.argmax(working, axis=1)
        ref_pos = ref_indices.astype(np.float64)
    elif method == "leading_edge":
        peaks = np.max(working, axis=1, keepdims=True)
        thresholds = peaks * float(threshold_fraction)
        above = working >= thresholds
        has_crossing = np.any(above, axis=1)
        ref_indices = np.where(has_crossing, np.argmax(above, axis=1), record_len // 2)
        ref_pos = ref_indices.astype(np.float64)
        if subsample_interpolation or set_zero_at_crossing:
            # Linear sub-sample interpolation between sample k-1 and k where signal crosses threshold
            rows = np.arange(num_acq)
            can_interp = has_crossing & (ref_indices > 0)
            r_i = rows[can_interp]
            k_i = ref_indices[can_interp]
            y0 = working[r_i, k_i - 1].astype(np.float64)
            y1 = working[r_i, k_i].astype(np.float64)
            thr = thresholds[r_i, 0].astype(np.float64)
            denom = y1 - y0
            frac = np.where(np.abs(denom) > 1e-18, (thr - y0) / denom, 0.0)
            frac = np.clip(frac, 0.0, 1.0)
            ref_pos[can_interp] = (k_i - 1).astype(np.float64) + frac
    else:
        raise ValueError(f"Unknown alignment method '{method}'. Expected 'peak' or 'leading_edge'.")

    if set_zero_at_crossing or subsample_interpolation:
        if set_zero_at_crossing:
            pre_frac = max(0.01, min(0.85, float(pre_trigger_fraction)))
            target_pos = float(int(round(pre_frac * record_len)))
            new_time_axis = (np.arange(record_len, dtype=np.float64) - target_pos) * dt
        else:
            target_pos = float(np.median(ref_pos))
            new_time_axis = dataset.time_axis_s.copy()

        # Vectorized linear shift for every waveform: dst[j] = src(j - target_pos + ref_pos)
        base_grid = np.arange(record_len, dtype=np.float64) - target_pos
        aligned = np.empty_like(voltages)
        out_dtype = voltages.dtype if np.issubdtype(voltages.dtype, np.floating) else np.float32
        chunk = 2048
        for start in range(0, num_acq, chunk):
            end = min(start + chunk, num_acq)
            src_coords = base_grid[np.newaxis, :] + ref_pos[start:end, np.newaxis]
            clipped = np.clip(src_coords, 0.0, float(record_len - 1))
            i0 = np.floor(clipped).astype(np.int64)
            i1 = np.minimum(i0 + 1, record_len - 1)
            alpha = clipped - i0
            row_idx = np.arange(end - start)[:, np.newaxis]
            blk_v = voltages[start:end]
            interp = blk_v[row_idx, i0] * (1.0 - alpha) + blk_v[row_idx, i1] * alpha
            aligned[start:end] = interp.astype(out_dtype, copy=False)

        return dataset.with_voltages(
            aligned,
            time_axis_s=new_time_axis if set_zero_at_crossing else None,
            sample_interval_s=dt,
            reason=(
                f"align_waveforms(method={method}, polarity={polarity}, "
                f"t0={set_zero_at_crossing}, subsample={subsample_interpolation or set_zero_at_crossing})"
            ),
        )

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
