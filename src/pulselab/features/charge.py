"""Atomic pulse area, charge, and pulse-shape (tail/total) extraction functions."""

from __future__ import annotations

from typing import Literal

import numpy as np

from pulselab.models.dataset import WaveformDataset
from pulselab.processing.baseline import _time_window_slice


def compute_integral_area(
    dataset: WaveformDataset,
    gate_start_s: float | None = None,
    gate_end_s: float | None = None,
    method: Literal["trapezoid", "sum"] = "trapezoid",
    polarity: Literal["positive", "negative", "signed"] = "positive",
    *,
    clamp_to_axis: bool = False,
) -> np.ndarray:
    """Integrate waveform voltage over [gate_start_s, gate_end_s], returning area in V·s.

    Args:
        dataset: Input WaveformDataset (typically baseline-subtracted).
        gate_start_s: Start of integration gate in seconds (None = start of record).
        gate_end_s: End of integration gate in seconds (None = end of record).
        method: 'trapezoid' (exact trapezoidal rule) or 'sum' (Riemann sum * dt).
        polarity:
            - 'positive': integrates V(t) as-is (positive pulses yield positive area).
            - 'negative': integrates -V(t) (negative pulses yield positive area).
            - 'signed': same as 'positive', preserving sign explicitly.
    """
    if polarity == "negative":
        sign = -1.0
    elif polarity in ("positive", "signed"):
        sign = 1.0
    else:
        raise ValueError(f"Unknown polarity '{polarity}'. Expected 'positive', 'negative', or 'signed'.")

    gate_sel = _time_window_slice(
        dataset.time_axis_s, gate_start_s, gate_end_s, clamp_to_axis=clamp_to_axis
    )
    time_slice = dataset.time_axis_s[gate_sel]
    voltage_view = dataset.voltages[:, gate_sel]

    if method == "sum":
        dt = float(dataset.metadata.sample_interval_s)
        return (sign * dt * np.sum(voltage_view, axis=1, dtype=np.float64)).astype(np.float64, copy=False)

    if method == "trapezoid":
        n_pts = len(time_slice)
        if n_pts <= 1:
            return np.zeros(voltage_view.shape[0], dtype=np.float64)
        # Fast exact uniform-grid trapezoid avoiding 2D float64 copy when spacing is constant
        dt = float(time_slice[1] - time_slice[0])
        if dt > 0.0 and bool(np.allclose(np.diff(time_slice), dt, rtol=1e-6, atol=0.0)):
            total = np.sum(voltage_view, axis=1, dtype=np.float64)
            edges = 0.5 * (
                voltage_view[:, 0].astype(np.float64, copy=False)
                + voltage_view[:, -1].astype(np.float64, copy=False)
            )
            return ((total - edges) * (sign * dt)).astype(np.float64, copy=False)
        trapezoid_fn = getattr(np, "trapezoid", None) or np.trapz
        v64 = voltage_view.astype(np.float64, copy=False)
        return (sign * trapezoid_fn(v64, x=time_slice, axis=1)).astype(np.float64, copy=False)

    raise ValueError(f"Unknown integration method '{method}'. Expected 'trapezoid' or 'sum'.")


def compute_charge(
    area_vs: np.ndarray | float,
    impedance_ohm: float = 50.0,
) -> np.ndarray | float:
    """Convert integrated voltage area (V·s) into electrical charge (Coulomb) via Q = Area / R."""
    if impedance_ohm <= 0:
        raise ValueError(f"impedance_ohm must be positive, got {impedance_ohm}")
    if np.isscalar(area_vs):
        return float(area_vs) / impedance_ohm
    return np.asarray(area_vs, dtype=np.float64) / impedance_ohm


def compute_tail_to_total_ratio(
    dataset: WaveformDataset,
    total_gate_s: tuple[float | None, float | None],
    tail_gate_s: tuple[float | None, float | None],
    method: Literal["trapezoid", "sum"] = "trapezoid",
    polarity: Literal["positive", "negative", "signed"] = "positive",
) -> np.ndarray:
    """Compute Pulse Shape Discrimination (PSD) tail-to-total area ratio."""
    total_area = compute_integral_area(
        dataset, gate_start_s=total_gate_s[0], gate_end_s=total_gate_s[1], method=method, polarity=polarity
    )
    tail_area = compute_integral_area(
        dataset, gate_start_s=tail_gate_s[0], gate_end_s=tail_gate_s[1], method=method, polarity=polarity
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(np.abs(total_area) > 0, tail_area / total_area, np.nan)
    return ratio.astype(np.float64)
