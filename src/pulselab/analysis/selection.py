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
    respect_existing_mask: bool = True,
) -> np.ndarray:
    """Return a boolean mask selecting acquisitions where column_name lies in [min_value, max_value]."""
    values = features.column(column_name, active_only=False)
    mask = np.isfinite(values)
    if min_value is not None:
        mask &= values >= min_value
    if max_value is not None:
        mask &= values <= max_value
    if respect_existing_mask and features.active_mask is not None:
        mask &= features.active_mask
    return mask


def filter_by_2d_box(
    features: PulseFeatures,
    x_column: str,
    y_column: str,
    x_range: tuple[float | None, float | None],
    y_range: tuple[float | None, float | None],
    respect_existing_mask: bool = True,
) -> np.ndarray:
    """Return a boolean mask selecting acquisitions inside a 2D rectangular region (e.g. Area vs Amplitude)."""
    x_mask = filter_by_feature_range(
        features, x_column, min_value=x_range[0], max_value=x_range[1], respect_existing_mask=respect_existing_mask
    )
    y_mask = filter_by_feature_range(
        features, y_column, min_value=y_range[0], max_value=y_range[1], respect_existing_mask=respect_existing_mask
    )
    return x_mask & y_mask


def filter_saturated_waveforms(
    dataset: WaveformDataset,
    min_voltage_v: float | None = None,
    max_voltage_v: float | None = None,
    respect_existing_mask: bool = True,
) -> np.ndarray:
    """Return a boolean mask keeping acquisitions whose samples stay strictly within [min_voltage_v, max_voltage_v]."""
    mask = np.ones(dataset.num_acquisitions, dtype=bool)
    if min_voltage_v is not None:
        mask &= np.min(dataset.voltages, axis=1) > min_voltage_v
    if max_voltage_v is not None:
        mask &= np.max(dataset.voltages, axis=1) < max_voltage_v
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
