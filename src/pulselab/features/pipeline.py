"""Composable high-level feature extraction pipelines built on atomic extractors."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

import numpy as np
import pandas as pd

from pulselab.features.amplitude import _compute_peak_amplitude_and_time
from pulselab.features.charge import compute_charge, compute_integral_area
from pulselab.features.timing import compute_fwhm, compute_rise_time, compute_time_over_threshold
from pulselab.models.dataset import RunCollection, WaveformDataset
from pulselab.models.features import FeatureCollection, PulseFeatures
from pulselab.models.metadata import AcquisitionMetadata
from pulselab.models.results import AverageWaveform
from pulselab.processing.baseline import detect_anomalous_baselines, estimate_baseline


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
    *,
    baseline_fraction: float | None = None,
    clamp_windows: bool = False,
    include_baseline_deviation: bool = False,
) -> PulseFeatures:
    """Compose atomic extractors into a standardized PulseFeatures table.

    Supports both fixed time windows and leading-fraction baselines (``baseline_fraction``),
    optional ``clamp_windows=True`` for heterogeneous-duration batches, and an optional
    ``baseline_deviation_v`` diagnostic column (deviation from clean 5th/95th percentile).
    """
    data: dict[str, np.ndarray] = {
        "acquisition_id": np.arange(dataset.num_acquisitions, dtype=np.int64),
    }

    if baseline_fraction is not None:
        baseline_v, baseline_std_v = estimate_baseline(
            dataset, window_mode="fraction", fraction=float(baseline_fraction)
        )
        data["baseline_v"] = baseline_v
        data["baseline_std_v"] = baseline_std_v
    elif baseline_window_s is not None:
        baseline_v, baseline_std_v = estimate_baseline(
            dataset,
            window_start_s=baseline_window_s[0],
            window_end_s=baseline_window_s[1],
            clamp_to_axis=clamp_windows,
        )
        data["baseline_v"] = baseline_v
        data["baseline_std_v"] = baseline_std_v
    else:
        baseline_v = None

    if include_baseline_deviation:
        if baseline_v is None:
            baseline_v, _ = estimate_baseline(dataset, window_mode="fraction", fraction=0.05)
        _, bl_dev = detect_anomalous_baselines(baseline_v, polarity=polarity)
        data["baseline_deviation_v"] = bl_dev

    peak_start, peak_end = peak_window_s if peak_window_s is not None else (None, None)
    peak_amp, peak_time = _compute_peak_amplitude_and_time(
        dataset,
        search_start_s=peak_start,
        search_end_s=peak_end,
        polarity=polarity,
        clamp_to_axis=clamp_windows,
    )
    data["peak_amplitude_v"] = peak_amp
    data["peak_time_s"] = peak_time

    gate_start, gate_end = integration_gate_s if integration_gate_s is not None else (None, None)
    area_vs = compute_integral_area(
        dataset,
        gate_start_s=gate_start,
        gate_end_s=gate_end,
        method=integration_method,
        polarity=polarity,
        clamp_to_axis=clamp_windows,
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
        "baseline_fraction": baseline_fraction,
        "peak_window_s": peak_window_s,
        "integration_gate_s": integration_gate_s,
        "polarity": polarity,
        "integration_method": integration_method,
        "impedance_ohm": effective_impedance,
        "include_timing": include_timing,
        "tot_threshold_v": tot_threshold_v,
        "clamp_windows": clamp_windows,
        "include_baseline_deviation": include_baseline_deviation,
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


def extract_average_waveform_features(
    average_waveforms: AverageWaveform | Mapping[str, AverageWaveform],
    baseline_window_s: tuple[float | None, float | None] | None = None,
    peak_window_s: tuple[float | None, float | None] | None = None,
    integration_gate_s: tuple[float | None, float | None] | None = None,
    polarity: Literal["positive", "negative"] = "positive",
    integration_method: Literal["trapezoid", "sum"] = "trapezoid",
    impedance_ohm: float | None = 50.0,
    include_timing: bool = False,
) -> pd.DataFrame:
    """Extract per-run scalar pulse features with SEM uncertainty propagation from AverageWaveform(s).

    Returns a tidy DataFrame (1 row per run) with ``peak_amplitude_v``, ``peak_amplitude_v_err``,
    ``peak_time_s``, ``area_vs``, ``area_vs_err``, optional ``charge_c`` / ``charge_c_err``,
    optional ``baseline_v`` / ``baseline_std_v``, and optional ``rise_time_s`` / ``fwhm_s``.
    """
    if isinstance(average_waveforms, AverageWaveform):
        items = [(average_waveforms.run_name or "avg", average_waveforms)]
    else:
        items = list(average_waveforms.items())

    sign = 1.0 if polarity == "positive" else -1.0
    trapezoid_fn = getattr(np, "trapezoid", None) or np.trapz
    rows: list[dict[str, float | int | str]] = []

    for run_name, avg in items:
        t = np.asarray(avg.time_axis_s, dtype=np.float64)
        v = np.asarray(avg.mean_voltage_v, dtype=np.float64)
        sem = np.asarray(avg.sem_voltage_v, dtype=np.float64)
        if len(t) == 0:
            continue

        row: dict[str, float | int | str] = {
            "run_name": run_name,
            "num_waveforms_averaged": int(avg.num_waveforms_averaged),
        }

        if baseline_window_s is not None:
            bm = np.ones(len(t), dtype=bool)
            if baseline_window_s[0] is not None:
                bm &= t >= baseline_window_s[0]
            if baseline_window_s[1] is not None:
                bm &= t <= baseline_window_s[1]
            if np.any(bm):
                row["baseline_v"] = float(np.mean(v[bm]))
                row["baseline_std_v"] = float(np.std(v[bm], ddof=1)) if int(np.sum(bm)) > 1 else 0.0

        # Peak amplitude & peak time inside peak_window_s
        pm = np.ones(len(t), dtype=bool)
        if peak_window_s is not None:
            if peak_window_s[0] is not None:
                pm &= t >= peak_window_s[0]
            if peak_window_s[1] is not None:
                pm &= t <= peak_window_s[1]
        if not np.any(pm):
            pm = np.ones(len(t), dtype=bool)
        p_indices = np.flatnonzero(pm)
        signed_v = sign * v[p_indices]
        local_peak = int(np.argmax(signed_v))
        peak_idx = int(p_indices[local_peak])
        row["peak_amplitude_v"] = float(signed_v[local_peak])
        row["peak_amplitude_v_err"] = float(sem[peak_idx]) if peak_idx < len(sem) else float("nan")
        row["peak_time_s"] = float(t[peak_idx])

        # Integral area & SEM-propagated uncertainty over integration_gate_s
        gm = np.ones(len(t), dtype=bool)
        if integration_gate_s is not None:
            if integration_gate_s[0] is not None:
                gm &= t >= integration_gate_s[0]
            if integration_gate_s[1] is not None:
                gm &= t <= integration_gate_s[1]
        if not np.any(gm):
            gm = np.ones(len(t), dtype=bool)
        t_g = t[gm]
        v_g = sign * v[gm]
        sem_g = sem[gm] if len(sem) == len(t) else np.zeros_like(v_g)

        if len(t_g) >= 2:
            if integration_method == "sum":
                dt_g = float(np.median(np.diff(t_g)))
                area = float(np.sum(v_g) * dt_g)
                area_err = float(np.sqrt(np.sum((sem_g * dt_g) ** 2)))
            else:
                area = float(trapezoid_fn(v_g, x=t_g))
                weights = np.zeros(len(t_g), dtype=np.float64)
                weights[0] = 0.5 * (t_g[1] - t_g[0])
                weights[-1] = 0.5 * (t_g[-1] - t_g[-2])
                if len(t_g) > 2:
                    weights[1:-1] = 0.5 * (t_g[2:] - t_g[:-2])
                area_err = float(np.sqrt(np.sum((weights * sem_g) ** 2)))
        else:
            area, area_err = 0.0, 0.0

        row["area_vs"] = area
        row["area_vs_err"] = area_err

        if impedance_ohm is not None and impedance_ohm > 0:
            row["charge_c"] = float(area / impedance_ohm)
            row["charge_c_err"] = float(area_err / impedance_ohm)

        if include_timing and len(t) >= 3:
            dt_est = float(np.median(np.diff(t)))
            tmp_meta = AcquisitionMetadata(
                sample_interval_s=dt_est,
                record_length=len(t),
                num_acquisitions=1,
                time_start_s=float(t[0]),
                time_stop_s=float(t[-1] + dt_est),
                impedance_ohm=impedance_ohm,
                vertical_unit=avg.vertical_unit,
            )
            tmp_ds = WaveformDataset(run_name=run_name, time_axis_s=t, voltages=v[np.newaxis, :].astype(np.float32), metadata=tmp_meta)
            row["rise_time_s"] = float(compute_rise_time(tmp_ds, polarity=polarity)[0])
            row["fwhm_s"] = float(compute_fwhm(tmp_ds, polarity=polarity)[0])

        rows.append(row)

    return pd.DataFrame(rows)
