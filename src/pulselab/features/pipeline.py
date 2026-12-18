"""Composable high-level feature extraction pipelines built on atomic extractors."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

from pulselab.features.amplitude import compute_peak_amplitude, compute_peak_time
from pulselab.features.charge import compute_charge, compute_integral_area
from pulselab.features.timing import compute_fwhm, compute_rise_time, compute_time_over_threshold
from pulselab.models.dataset import RunCollection, WaveformDataset
from pulselab.models.features import FeatureCollection, PulseFeatures
from pulselab.processing.baseline import estimate_baseline


def extract_standard_features(
    dataset: WaveformDataset,
    baseline_window_s: tuple[float | None, float | None] | None = None,
    peak_window_s: tuple[float | None, float | None] | None = None,
    integration_gate_s: tuple[float | None, float | None] | None = None,
    polarity: Literal["positive", "negative"] = "positive",
    integration_method: Literal["trapezoid", "sum"] = "trapezoid",
    impedance_ohm: float | None = None,
    include_timing: bool = False,
    tot_threshold_v: float | None = None,
) -> PulseFeatures:
    """Compose atomic extractors into a standardized PulseFeatures table.

    Note: If baseline subtraction has not already been performed on ``dataset``,
    ``baseline_v`` and ``baseline_std_v`` are still recorded when ``baseline_window_s``
    is provided. For accurate peak and area extraction, call ``subtract_baseline`` first.
    """
    data: dict[str, np.ndarray] = {
        "acquisition_id": np.arange(dataset.num_acquisitions, dtype=np.int64),
    }

    if baseline_window_s is not None:
        baseline_v, baseline_std_v = estimate_baseline(
            dataset, window_start_s=baseline_window_s[0], window_end_s=baseline_window_s[1]
        )
        data["baseline_v"] = baseline_v
        data["baseline_std_v"] = baseline_std_v

    peak_start, peak_end = peak_window_s if peak_window_s is not None else (None, None)
    data["peak_amplitude_v"] = compute_peak_amplitude(
        dataset, search_start_s=peak_start, search_end_s=peak_end, polarity=polarity
    )
    data["peak_time_s"] = compute_peak_time(
        dataset, search_start_s=peak_start, search_end_s=peak_end, polarity=polarity
    )

    gate_start, gate_end = integration_gate_s if integration_gate_s is not None else (None, None)
    area_vs = compute_integral_area(
        dataset,
        gate_start_s=gate_start,
        gate_end_s=gate_end,
        method=integration_method,
        polarity=polarity,
    )
    data["area_vs"] = area_vs

    effective_impedance = impedance_ohm if impedance_ohm is not None else dataset.metadata.impedance_ohm
    if effective_impedance is not None and effective_impedance > 0:
        data["charge_c"] = np.asarray(compute_charge(area_vs, impedance_ohm=effective_impedance))

    if include_timing:
        data["rise_time_s"] = compute_rise_time(dataset, polarity=polarity)
        data["fwhm_s"] = compute_fwhm(dataset, polarity=polarity)

    if tot_threshold_v is not None:
        data["time_over_threshold_s"] = compute_time_over_threshold(
            dataset, threshold_v=tot_threshold_v, polarity=polarity
        )

    extraction_params = {
        "baseline_window_s": baseline_window_s,
        "peak_window_s": peak_window_s,
        "integration_gate_s": integration_gate_s,
        "polarity": polarity,
        "integration_method": integration_method,
        "impedance_ohm": effective_impedance,
        "include_timing": include_timing,
        "tot_threshold_v": tot_threshold_v,
    }

    return PulseFeatures(
        run_name=dataset.run_name,
        table=pd.DataFrame(data),
        metadata=dataset.metadata,
        active_mask=dataset.active_mask.copy() if dataset.active_mask is not None else None,
        extraction_params=extraction_params,
    )


def extract_features_for_runs(
    runs: RunCollection,
    **extractor_kwargs,
) -> FeatureCollection:
    """Extract standardized PulseFeatures across every run in a RunCollection."""
    collection = FeatureCollection()
    for run_name, dataset in runs.items():
        features = extract_standard_features(dataset, **extractor_kwargs)
        collection.add(features, name=run_name)
    return collection
