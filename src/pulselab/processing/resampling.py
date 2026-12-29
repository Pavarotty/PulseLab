"""Explicit time-grid resampling and vertical scale standardization for multi-window runs."""

from __future__ import annotations

from dataclasses import replace
from typing import Literal

import numpy as np

from pulselab.models.dataset import RunCollection, WaveformDataset

_VERTICAL_UNIT_TO_VOLTS: dict[str, float] = {
    "v": 1.0,
    "volt": 1.0,
    "volts": 1.0,
    "mv": 1e-3,
    "millivolt": 1e-3,
    "millivolts": 1e-3,
    "uv": 1e-6,
    "µv": 1e-6,
    "μv": 1e-6,
    "microvolt": 1e-6,
    "microvolts": 1e-6,
    "nv": 1e-9,
    "kv": 1e3,
}


def vertical_unit_scale_to_volts(unit: str | None) -> float:
    """Return multiplicative factor converting ``unit`` into Volts (1.0 if unknown or already V)."""
    if not unit:
        return 1.0
    key = str(unit).strip().lower()
    return _VERTICAL_UNIT_TO_VOLTS.get(key, 1.0)


def normalize_vertical_scale(
    dataset: WaveformDataset,
    *,
    scale_factor: float = 1.0,
    normalize_unit_to_volts: bool = True,
) -> WaveformDataset:
    """Standardize vertical voltage units to Volts and/or apply an explicit gain/attenuation factor.

    Every multiplicative change is explicit and logged into ``dataset.processing_history``.
    """
    if not np.isfinite(scale_factor) or scale_factor == 0.0:
        raise ValueError(f"scale_factor must be a finite non-zero float, got {scale_factor}.")

    unit_factor = vertical_unit_scale_to_volts(dataset.metadata.vertical_unit) if normalize_unit_to_volts else 1.0
    total_scale = float(unit_factor * scale_factor)
    new_unit = "V" if (normalize_unit_to_volts and unit_factor != 1.0) else dataset.metadata.vertical_unit

    if np.isclose(total_scale, 1.0, rtol=1e-12, atol=0.0) and new_unit == dataset.metadata.vertical_unit:
        return dataset

    scaled = (dataset.voltages.astype(np.float64, copy=False) * total_scale).astype(
        dataset.voltages.dtype if np.issubdtype(dataset.voltages.dtype, np.floating) else np.float32
    )
    reason = f"normalize_vertical_scale(unit_factor={unit_factor:g}, scale_factor={scale_factor:g}, unit->{new_unit})"
    out = dataset.with_voltages(scaled, reason=reason, vertical_unit=new_unit)
    return out


def resample_dataset(
    dataset: WaveformDataset,
    target_time_axis_s: np.ndarray,
    *,
    fill_value: float = 0.0,
) -> WaveformDataset:
    """Linearly resample every waveform in ``dataset`` onto ``target_time_axis_s``.

    Samples outside the source dataset's original ``[t_start, t_end]`` range are filled with
    ``fill_value`` (default ``0.0`` V; pass ``np.nan`` if you want missing tails masked).
    """
    t_dst = np.asarray(target_time_axis_s, dtype=np.float64)
    if t_dst.ndim != 1 or len(t_dst) < 2:
        raise ValueError("target_time_axis_s must be a 1D array with at least 2 samples.")

    t_src = dataset.time_axis_s
    if len(t_src) == len(t_dst) and np.allclose(t_src, t_dst, rtol=1e-6, atol=1e-13):
        return dataset

    src_v = dataset.voltages
    n_acq, n_src = src_v.shape
    n_dst = len(t_dst)
    out_dtype = src_v.dtype if np.issubdtype(src_v.dtype, np.floating) else np.float32

    # Vectorized linear interpolation across all acquisitions at once (orders of magnitude faster than row loop)
    idx_hi = np.searchsorted(t_src, t_dst, side="right")
    outside = (t_dst < t_src[0]) | (t_dst > t_src[-1])
    idx_hi_clipped = np.clip(idx_hi, 1, n_src - 1)
    idx_lo = idx_hi_clipped - 1

    t_lo = t_src[idx_lo]
    t_hi = t_src[idx_hi_clipped]
    denom = np.where(t_hi > t_lo, t_hi - t_lo, 1.0)
    alpha = np.clip((t_dst - t_lo) / denom, 0.0, 1.0)

    out_v = np.empty((n_acq, n_dst), dtype=out_dtype)
    chunk = 2048
    alpha_f = alpha.astype(np.float64)
    one_minus = 1.0 - alpha_f
    for start in range(0, n_acq, chunk):
        block = src_v[start : start + chunk]
        interp = block[:, idx_lo] * one_minus + block[:, idx_hi_clipped] * alpha_f
        if np.any(outside):
            interp[:, outside] = fill_value
        out_v[start : start + chunk] = interp.astype(out_dtype, copy=False)

    diffs = np.diff(t_dst)
    new_dt = float(np.median(diffs)) if len(diffs) else dataset.metadata.sample_interval_s
    reason = (
        f"resample_dataset(dt={new_dt:.4g}s, range=[{t_dst[0]:.4g},{t_dst[-1]:.4g}]s, "
        f"n_pts={n_dst}, fill={fill_value})"
    )
    return dataset.with_voltages(
        out_v,
        reason=reason,
        time_axis_s=t_dst.copy(),
        sample_interval_s=new_dt,
    )


def build_common_time_axis(
    datasets: list[WaveformDataset],
    *,
    dt_mode: Literal["coarsest", "finest", "explicit"] = "coarsest",
    target_dt_s: float | None = None,
    range_mode: Literal["intersection", "union", "explicit"] = "intersection",
    time_range_s: tuple[float | None, float | None] | None = None,
) -> tuple[np.ndarray, float]:
    """Compute a uniform common time axis spanning multiple datasets."""
    if not datasets:
        raise ValueError("Cannot build common time axis from an empty dataset list.")

    dts = [float(ds.metadata.sample_interval_s) for ds in datasets]
    if dt_mode == "explicit":
        if target_dt_s is None or target_dt_s <= 0:
            raise ValueError("target_dt_s must be a positive float when dt_mode='explicit'.")
        dt = float(target_dt_s)
    elif dt_mode == "finest":
        dt = float(min(dts))
    elif dt_mode == "coarsest":
        dt = float(max(dts))
    else:
        raise ValueError(f"Unknown dt_mode '{dt_mode}'. Expected 'coarsest', 'finest', or 'explicit'.")

    starts = [float(ds.time_axis_s[0]) for ds in datasets]
    stops = [float(ds.time_axis_s[-1]) for ds in datasets]

    if range_mode == "explicit":
        if time_range_s is None:
            raise ValueError("time_range_s must be provided when range_mode='explicit'.")
        t0 = float(time_range_s[0]) if time_range_s[0] is not None else min(starts)
        t1 = float(time_range_s[1]) if time_range_s[1] is not None else max(stops)
    elif range_mode == "union":
        t0 = min(starts)
        t1 = max(stops)
    elif range_mode == "intersection":
        t0 = max(starts)
        t1 = min(stops)
        if t1 <= t0:
            raise ValueError(
                f"Datasets have no overlapping time interval (max start={t0:.4g} s >= min stop={t1:.4g} s). "
                "Use range_mode='union' or 'explicit', or align waveforms first."
            )
    else:
        raise ValueError(f"Unknown range_mode '{range_mode}'. Expected 'intersection', 'union', or 'explicit'.")

    if t1 <= t0:
        raise ValueError(f"Invalid target time range [{t0:.4g}, {t1:.4g}] s: stop must exceed start.")

    n_pts = int(np.floor((t1 - t0) / dt + 1e-9)) + 1
    if n_pts < 2:
        raise ValueError(
            f"Target grid [{t0:.4g}, {t1:.4g}] s with dt={dt:.4g} s yields fewer than 2 samples."
        )
    if n_pts > 2_000_000:
        raise ValueError(
            f"Target grid would create {n_pts:,} samples per waveform (exceeds safety cap of 2,000,000)."
        )
    t_axis = t0 + np.arange(n_pts, dtype=np.float64) * dt
    return t_axis, dt


def standardize_run_grid(
    runs: RunCollection,
    *,
    dt_mode: Literal["coarsest", "finest", "explicit"] = "coarsest",
    target_dt_s: float | None = None,
    range_mode: Literal["intersection", "union", "explicit"] = "intersection",
    time_range_s: tuple[float | None, float | None] | None = None,
    fill_value: float = 0.0,
    normalize_units: bool = True,
    scale_factor: float = 1.0,
) -> RunCollection:
    """Standardize all runs in a ``RunCollection`` onto an explicit common time grid and vertical scale.

    Returns a new ``RunCollection`` whose datasets share identical ``time_axis_s``, ``record_length``,
    ``sample_interval_s``, and vertical units (Volts when ``normalize_units=True``).
    """
    if len(runs) == 0:
        return RunCollection()

    scaled_items: list[tuple[str, WaveformDataset]] = [
        (
            rn,
            normalize_vertical_scale(
                ds,
                scale_factor=scale_factor,
                normalize_unit_to_volts=normalize_units,
            ),
        )
        for rn, ds in runs.items()
    ]
    t_axis, _ = build_common_time_axis(
        [ds for _, ds in scaled_items],
        dt_mode=dt_mode,
        target_dt_s=target_dt_s,
        range_mode=range_mode,
        time_range_s=time_range_s,
    )

    out = RunCollection()
    for rn, ds in scaled_items:
        resampled = resample_dataset(ds, t_axis, fill_value=fill_value)
        if not resampled.tags.get("standardized_grid"):
            new_tags = dict(resampled.tags)
            new_tags["standardized_grid"] = {
                "dt_mode": dt_mode,
                "range_mode": range_mode,
                "fill_value": fill_value,
            }
            resampled = replace(resampled, tags=new_tags)
        out.add(resampled, name=rn)
    return out
