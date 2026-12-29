"""1D histogram computation, multi-run histogram builders, and spectrum peak detection."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from pulselab.models.features import FeatureCollection, PulseFeatures
from pulselab.models.results import HistogramResult

DEFAULT_FEATURE_UNITS: dict[str, str] = {
    "baseline_v": "V",
    "baseline_std_v": "V",
    "baseline_deviation_v": "V",
    "peak_amplitude_v": "V",
    "peak_time_s": "s",
    "area_vs": "V·s",
    "charge_c": "C",
    "rise_time_s": "s",
    "fall_time_s": "s",
    "fwhm_s": "s",
    "time_over_threshold_s": "s",
    "photoelectrons": "p.e.",
}


def compute_histogram(
    values: np.ndarray,
    bins: int | np.ndarray = 100,
    value_range: tuple[float, float] | None = None,
    variable_name: str = "value",
    unit: str = "",
    run_name: str = "",
    density: bool = False,
) -> HistogramResult:
    """Build a HistogramResult with bin centers and Poisson uncertainties from a 1D array."""
    arr = np.asarray(values, dtype=np.float64)
    finite_values = arr[np.isfinite(arr)]
    if len(finite_values) == 0:
        raise ValueError(f"Cannot build histogram for '{variable_name}': no finite values.")

    if value_range is None:
        v_min, v_max = float(np.min(finite_values)), float(np.max(finite_values))
        if v_min == v_max:
            delta = abs(v_min) * 0.05 if v_min != 0 else 1.0
            value_range = (v_min - delta, v_max + delta)
        else:
            value_range = (v_min, v_max)

    raw_counts, bin_edges = np.histogram(finite_values, bins=bins, range=value_range)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    underflow = int(np.count_nonzero(finite_values < bin_edges[0]))
    overflow = int(np.count_nonzero(finite_values > bin_edges[-1]))

    if density:
        bin_widths = np.diff(bin_edges)
        total_area = float(np.sum(raw_counts * bin_widths))
        scale = 1.0 / total_area if total_area > 0 else 1.0
        counts = raw_counts.astype(np.float64) * scale
        uncertainties = np.sqrt(np.maximum(raw_counts, 0.0)) * scale
    else:
        counts = raw_counts.astype(np.float64)
        uncertainties = np.sqrt(np.maximum(counts, 0.0))

    return HistogramResult(
        run_name=run_name,
        variable_name=variable_name,
        unit=unit,
        bin_edges=bin_edges.astype(np.float64),
        bin_centers=bin_centers.astype(np.float64),
        counts=counts,
        uncertainties=uncertainties,
        num_entries=int(len(finite_values)),
        underflow=underflow,
        overflow=overflow,
        is_density=density,
    )


def compute_feature_histogram(
    features: PulseFeatures,
    column_name: str,
    bins: int | np.ndarray = 100,
    value_range: tuple[float, float] | None = None,
    unit: str | None = None,
    active_only: bool = True,
    density: bool = False,
) -> HistogramResult:
    """Compute a HistogramResult directly from a named column of PulseFeatures."""
    values = features.column(column_name, active_only=active_only)
    resolved_unit = unit if unit is not None else DEFAULT_FEATURE_UNITS.get(column_name, "")
    return compute_histogram(
        values,
        bins=bins,
        value_range=value_range,
        variable_name=column_name,
        unit=resolved_unit,
        run_name=features.run_name,
        density=density,
    )


def compute_multi_run_histograms(
    feature_collection: FeatureCollection,
    column_name: str,
    bins: int | np.ndarray = 100,
    value_range: tuple[float, float] | None = None,
    unit: str | None = None,
    active_only: bool = True,
    density: bool = False,
    shared_binning: bool = True,
) -> dict[str, HistogramResult]:
    """Compute aligned histograms for a metric across all runs in a FeatureCollection."""
    if len(feature_collection) == 0:
        return {}

    resolved_range = value_range
    if shared_binning and resolved_range is None and isinstance(bins, int):
        all_vals = np.concatenate(
            [feat.column(column_name, active_only=active_only) for feat in feature_collection.values()]
        )
        finite_vals = all_vals[np.isfinite(all_vals)]
        if len(finite_vals) > 0:
            resolved_range = (float(np.min(finite_vals)), float(np.max(finite_vals)))

    return {
        run_name: compute_feature_histogram(
            feat,
            column_name=column_name,
            bins=bins,
            value_range=resolved_range,
            unit=unit,
            active_only=active_only,
            density=density,
        )
        for run_name, feat in feature_collection.items()
    }


def detect_histogram_peaks(
    histogram: HistogramResult,
    prominence: float | None = None,
    distance_bins: int = 3,
    min_height: float | None = None,
    max_peaks: int | None = None,
) -> pd.DataFrame:
    """Detect prominent local maxima in a 1D histogram (useful for SiPM finger spectra)."""
    counts = histogram.counts
    resolved_prominence = prominence if prominence is not None else max(float(np.max(counts)) * 0.05, 1.0)
    peak_indices, props = find_peaks(
        counts,
        prominence=resolved_prominence,
        distance=max(1, distance_bins),
        height=min_height,
    )

    if len(peak_indices) == 0:
        return pd.DataFrame(columns=["bin_index", "center", "height", "prominence"])

    df = pd.DataFrame(
        {
            "bin_index": peak_indices.astype(int),
            "center": histogram.bin_centers[peak_indices],
            "height": counts[peak_indices],
            "prominence": props.get("prominences", np.full(len(peak_indices), np.nan)),
        }
    )

    if max_peaks is not None and len(df) > max_peaks:
        df = df.nlargest(max_peaks, "prominence").sort_values("center").reset_index(drop=True)
    else:
        df = df.sort_values("center").reset_index(drop=True)

    return df
