"""Non-destructive event filtering and selection mask utilities."""

from __future__ import annotations

from typing import Literal

import numpy as np

from pulselab.models.dataset import WaveformDataset
from pulselab.models.features import PulseFeatures


def filter_by_feature_range(
    features: PulseFeatures,
    column_name: str,
    min_value: float | None = None,
    max_value: float | None = None,
    invert: bool = False,
    respect_existing_mask: bool = True,
) -> np.ndarray:
    """Return a boolean mask selecting acquisitions where ``column_name`` lies in ``[min_value, max_value]``.

    Set ``invert=True`` to exclude events inside the specified bounds instead of keeping them.
    """
    values = features.column(column_name, active_only=False)
    finite = np.isfinite(values)
    in_bounds = finite.copy()
    if min_value is not None:
        in_bounds &= values >= min_value
    if max_value is not None:
        in_bounds &= values <= max_value
    mask = (finite & ~in_bounds) if invert else in_bounds
    if respect_existing_mask and features.active_mask is not None:
        mask &= features.active_mask
    return mask


def filter_by_relative_reference(
    features: PulseFeatures,
    column_name: str,
    reference_value: float,
    *,
    low_factor: float | None = None,
    high_factor: float | None = None,
    sigma_value: float | None = None,
    low_sigma: float | None = None,
    high_sigma: float | None = None,
    invert: bool = False,
    respect_existing_mask: bool = True,
) -> np.ndarray:
    """Select events around a per-run reference value (e.g. a fitted photopeak ``mu``).

    Supports two transparent modes:
    - **Multiplicative** (``low_factor`` / ``high_factor``): keeps events in
      ``[low_factor * reference_value, high_factor * reference_value]`` (e.g. ``[0.98, 1.10] * mu``).
    - **Sigma-based** (``sigma_value`` + ``low_sigma`` / ``high_sigma``): keeps events in
      ``[reference_value - low_sigma * sigma_value, reference_value + high_sigma * sigma_value]``.
    """
    ref = float(reference_value)
    if not np.isfinite(ref):
        raise ValueError(f"reference_value must be finite, got {reference_value}.")

    min_val: float | None = None
    max_val: float | None = None
    if sigma_value is not None and (low_sigma is not None or high_sigma is not None):
        sig = abs(float(sigma_value))
        if low_sigma is not None:
            min_val = ref - float(low_sigma) * sig
        if high_sigma is not None:
            max_val = ref + float(high_sigma) * sig
    else:
        if low_factor is not None:
            min_val = float(low_factor) * ref
        if high_factor is not None:
            max_val = float(high_factor) * ref
        if min_val is not None and max_val is not None and min_val > max_val:
            min_val, max_val = max_val, min_val

    return filter_by_feature_range(
        features,
        column_name=column_name,
        min_value=min_val,
        max_value=max_val,
        invert=invert,
        respect_existing_mask=respect_existing_mask,
    )


def filter_by_2d_box(
    features: PulseFeatures,
    x_column: str,
    y_column: str,
    x_range: tuple[float | None, float | None],
    y_range: tuple[float | None, float | None],
    invert: bool = False,
    respect_existing_mask: bool = True,
) -> np.ndarray:
    """Return a boolean mask selecting acquisitions inside (or outside when ``invert=True``) a 2D box."""
    x_in = filter_by_feature_range(
        features, x_column, min_value=x_range[0], max_value=x_range[1], invert=False, respect_existing_mask=False
    )
    y_in = filter_by_feature_range(
        features, y_column, min_value=y_range[0], max_value=y_range[1], invert=False, respect_existing_mask=False
    )
    box_in = x_in & y_in
    if invert:
        finite = np.isfinite(features.column(x_column, active_only=False)) & np.isfinite(
            features.column(y_column, active_only=False)
        )
        mask = finite & ~box_in
    else:
        mask = box_in
    if respect_existing_mask and features.active_mask is not None:
        mask &= features.active_mask
    return mask


def filter_saturated_waveforms(
    dataset: WaveformDataset,
    min_voltage_v: float | None = None,
    max_voltage_v: float | None = None,
    invert: bool = False,
    respect_existing_mask: bool = True,
) -> np.ndarray:
    """Return a boolean mask keeping acquisitions whose samples stay strictly within ``[min_voltage_v, max_voltage_v]``."""
    in_bounds = np.ones(dataset.num_acquisitions, dtype=bool)
    if min_voltage_v is not None:
        in_bounds &= np.min(dataset.voltages, axis=1) > min_voltage_v
    if max_voltage_v is not None:
        in_bounds &= np.max(dataset.voltages, axis=1) < max_voltage_v
    mask = ~in_bounds if invert else in_bounds
    if respect_existing_mask and dataset.active_mask is not None:
        mask &= dataset.active_mask
    return mask


def filter_waveforms_by_window(
    dataset: WaveformDataset,
    min_voltage_v: float | None = None,
    max_voltage_v: float | None = None,
    time_window_s: tuple[float | None, float | None] | None = None,
    rule: Literal["all", "any", "peak"] = "all",
    invert: bool = False,
    respect_existing_mask: bool = True,
) -> np.ndarray:
    """Filter waveforms by voltage bounds across the full record or inside an optional ``[t_start, t_end]`` window.

    Args:
        dataset: Input ``WaveformDataset``.
        min_voltage_v: Optional lower voltage threshold [V].
        max_voltage_v: Optional upper voltage threshold [V].
        time_window_s: Optional ``(t_start_s, t_end_s)`` slice restricting where samples are checked.
        rule:
            - ``"all"``: every sample in the window must lie within ``[min_voltage_v, max_voltage_v]`` (anti-saturation).
            - ``"any"``: at least one sample in the window enters ``[min_voltage_v, max_voltage_v]`` (trigger mode).
            - ``"peak"``: each waveform's peak (max sample in the window) lies within ``[min_voltage_v, max_voltage_v]``.
        invert: When ``True``, exclude matching waveforms instead of keeping them.
        respect_existing_mask: Intersect with ``dataset.active_mask`` when present.
    """
    if rule not in ("all", "any", "peak"):
        raise ValueError(f"Unknown waveform cut rule {rule!r}. Expected 'all', 'any', or 'peak'.")

    volts = dataset.voltages
    if time_window_s is not None and (time_window_s[0] is not None or time_window_s[1] is not None):
        t = dataset.time_axis_s
        t_lo = time_window_s[0]
        t_hi = time_window_s[1]
        i0 = int(np.searchsorted(t, t_lo, side="left")) if t_lo is not None else 0
        i1 = int(np.searchsorted(t, t_hi, side="right")) if t_hi is not None else len(t)
        if i1 <= i0:
            raise ValueError("Selected time window contains no waveform samples.")
        volts = volts[:, i0:i1]

    if min_voltage_v is None and max_voltage_v is None:
        cond = np.ones(dataset.num_acquisitions, dtype=bool)
    elif rule == "all":
        cond = np.ones(dataset.num_acquisitions, dtype=bool)
        if min_voltage_v is not None:
            cond &= np.min(volts, axis=1) >= min_voltage_v
        if max_voltage_v is not None:
            cond &= np.max(volts, axis=1) <= max_voltage_v
    elif rule == "peak":
        peaks = np.max(volts, axis=1)
        cond = np.ones(dataset.num_acquisitions, dtype=bool)
        if min_voltage_v is not None:
            cond &= peaks >= min_voltage_v
        if max_voltage_v is not None:
            cond &= peaks <= max_voltage_v
    else:
        sample_ok = np.ones(volts.shape, dtype=bool)
        if min_voltage_v is not None:
            sample_ok &= volts >= min_voltage_v
        if max_voltage_v is not None:
            sample_ok &= volts <= max_voltage_v
        cond = np.any(sample_ok, axis=1)

    mask = ~cond if invert else cond
    if respect_existing_mask and dataset.active_mask is not None:
        mask &= dataset.active_mask
    return mask


def combine_masks(
    *masks: np.ndarray,
    mode: Literal["and", "or"] = "and",
) -> np.ndarray:
    """Combine multiple boolean selection masks with logical AND or OR."""
    if not masks:
        raise ValueError("At least one mask must be provided to combine_masks.")
    result = np.asarray(masks[0], dtype=bool).copy()
    for next_mask in masks[1:]:
        arr = np.asarray(next_mask, dtype=bool)
        if arr.shape != result.shape:
            raise ValueError(f"Mask shape mismatch: {arr.shape} vs {result.shape}")
        if mode == "and":
            result &= arr
        elif mode == "or":
            result |= arr
        else:
            raise ValueError(f"Unknown combine mode '{mode}'. Expected 'and' or 'or'.")
    return result


def apply_selection_mask(
    dataset: WaveformDataset,
    features: PulseFeatures,
    mask: np.ndarray,
    reason: str = "selection_mask",
) -> tuple[WaveformDataset, PulseFeatures]:
    """Apply the same boolean selection mask consistently to both dataset and features."""
    return dataset.with_mask(mask, reason=reason), features.with_mask(mask)
