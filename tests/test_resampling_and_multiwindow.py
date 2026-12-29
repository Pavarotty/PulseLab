"""Tests for multi-window handling, vertical/horizontal resampling, feature pooling, and header-only cataloging."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import pulselab as pl


def _make_pulse_dataset(
    run_name: str,
    *,
    t_start_s: float = -100e-9,
    dt_s: float = 1e-9,
    n_samples: int = 400,
    n_acq: int = 30,
    amp_v: float = 0.20,
    tau_s: float = 30e-9,
    t0_s: float = 0.0,
    baseline_v: float = 0.005,
    vertical_unit: str = "V",
    jitter_s: float = 0.0,
    anomalous_count: int = 0,
    seed: int = 42,
) -> pl.WaveformDataset:
    rng = np.random.default_rng(seed)
    t = t_start_s + np.arange(n_samples, dtype=np.float64) * dt_s
    wfms = np.zeros((n_acq, n_samples), dtype=np.float32)
    for i in range(n_acq):
        shift = float(rng.uniform(-jitter_s, jitter_s)) if jitter_s > 0 else 0.0
        dt_rel = t - (t0_s + shift)
        shape = np.where(dt_rel >= 0.0, np.exp(-dt_rel / tau_s) - np.exp(-dt_rel / (tau_s * 0.12)), 0.0)
        pk = float(np.max(shape))
        if pk > 0:
            shape = shape / pk
        bl = baseline_v + (0.04 if i < anomalous_count else 0.0)
        wfms[i] = (bl + amp_v * shape + rng.normal(0.0, 4e-4, size=n_samples)).astype(np.float32)
    meta = pl.AcquisitionMetadata(
        sample_interval_s=dt_s,
        record_length=n_samples,
        num_acquisitions=n_acq,
        time_start_s=float(t[0]),
        time_stop_s=float(t[-1] + dt_s),
        impedance_ohm=50.0,
        vertical_unit=vertical_unit,
    )
    return pl.WaveformDataset(run_name=run_name, time_axis_s=t, voltages=wfms, metadata=meta)


def test_normalize_vertical_scale_and_resample_dataset() -> None:
    ds_mv = _make_pulse_dataset("run_mv", amp_v=200.0, baseline_v=0.0, vertical_unit="mV")
    ds_v = pl.normalize_vertical_scale(ds_mv, scale_factor=2.0)
    assert ds_v.metadata.vertical_unit == "V"
    assert np.isclose(float(np.max(ds_v.voltages)), 0.40, rtol=0.02)

    target_t = np.linspace(-50e-9, 250e-9, 151)
    ds_rs = pl.resample_dataset(ds_v, target_t, fill_value=0.0)
    assert ds_rs.record_length == 151
    assert np.allclose(ds_rs.time_axis_s, target_t)
    assert np.isclose(ds_rs.metadata.sample_interval_s, 2e-9, rtol=1e-4)


def test_standardize_run_grid_and_merge_datasets_modes() -> None:
    ds_fast = _make_pulse_dataset("fast_win", t_start_s=-50e-9, dt_s=0.5e-9, n_samples=500, n_acq=20, amp_v=0.25)
    ds_slow = _make_pulse_dataset("slow_win", t_start_s=-100e-9, dt_s=2.0e-9, n_samples=300, n_acq=15, amp_v=250.0, vertical_unit="mV")
    runs = pl.RunCollection({"fast_win": ds_fast, "slow_win": ds_slow})

    # Strict merge without resample must refuse mismatched geometry
    with pytest.raises(ValueError):
        pl.merge_datasets(runs, run_name="bad_merge", resample="none")

    # Explicit standardization (coarsest + intersection) aligns both to dt=2 ns and V units
    std_runs = pl.standardize_run_grid(runs, dt_mode="coarsest", range_mode="intersection", normalize_units=True)
    assert std_runs["fast_win"].record_length == std_runs["slow_win"].record_length
    assert np.allclose(std_runs["fast_win"].time_axis_s, std_runs["slow_win"].time_axis_s)
    assert np.isclose(std_runs["fast_win"].metadata.sample_interval_s, 2.0e-9, rtol=1e-3)
    assert std_runs["slow_win"].metadata.vertical_unit == "V"
    assert np.isclose(float(np.max(std_runs["slow_win"].voltages)), 0.25, rtol=0.05)

    # Explicit standardization (finest + union + fill_value)
    std_union = pl.standardize_run_grid(runs, dt_mode="finest", range_mode="union", fill_value=-0.01)
    assert np.isclose(std_union["fast_win"].metadata.sample_interval_s, 0.5e-9, rtol=1e-3)
    assert std_union["fast_win"].time_axis_s[0] <= -99.5e-9
    assert np.isclose(float(std_union["fast_win"].voltages[0, 0]), -0.01, atol=1e-4)

    # merge_datasets with explicit resample="coarsest" succeeds seamlessly
    merged = pl.merge_datasets(runs, run_name="merged_hetero", resample="coarsest", range_mode="intersection")
    assert merged.num_acquisitions == 35
    assert merged.tags["merged_from"] == ["fast_win", "slow_win"]


def test_fractional_baseline_anomaly_detection_clamping_and_t0_alignment() -> None:
    ds_short = _make_pulse_dataset(
        "short_run", t_start_s=-20e-9, dt_s=1e-9, n_samples=160, n_acq=40, baseline_v=0.012, anomalous_count=6, jitter_s=6e-9
    )
    ds_long = _make_pulse_dataset(
        "long_run", t_start_s=-200e-9, dt_s=2e-9, n_samples=400, n_acq=30, baseline_v=-0.008, anomalous_count=0
    )

    # Anomaly detection flags the 6 elevated-baseline acquisitions cleanly
    bl_vals, _ = pl.estimate_baseline(ds_short, window_mode="fraction", fraction=0.08, method="median")
    anom_mask, devs = pl.detect_anomalous_baselines(bl_vals, threshold_v=0.015, reference_percentile=5.0)
    assert int(np.sum(anom_mask)) == 6
    assert np.mean(devs[:6]) > 0.03

    # Fractional baseline removes offset across both runs without window errors
    runs = pl.RunCollection({"short_run": ds_short, "long_run": ds_long})
    bl_runs = runs.apply(pl.subtract_baseline, window_mode="fraction", fraction=0.08, method="median")
    assert abs(float(np.median(bl_runs["short_run"].voltages[:, :10]))) < 2e-3
    assert abs(float(np.median(bl_runs["long_run"].voltages[:, :10]))) < 2e-3

    # Clamped crop_time_window handles bounds beyond ds_short without raising
    cropped = bl_runs.apply(pl.crop_time_window, start_s=-150e-9, end_s=500e-9, clamp_to_axis=True)
    assert cropped["short_run"].record_length == ds_short.record_length
    assert cropped["long_run"].time_axis_s[0] >= -150e-9 - 1e-12

    # Sub-sample alignment with set_zero_at_crossing puts leading edge cleanly at t=0
    aligned = pl.align_waveforms(
        bl_runs["short_run"],
        method="leading_edge",
        threshold_fraction=0.5,
        polarity="positive",
        set_zero_at_crossing=True,
        subsample_interpolation=True,
        pre_trigger_fraction=0.15,
    )
    avg = pl.compute_average_waveform(aligned)
    idx_zero = int(np.argmin(np.abs(avg.time_axis_s)))
    # At t=0 the leading edge should sit near 50% of peak amplitude
    ratio_at_zero = float(avg.mean_voltage_v[idx_zero]) / float(np.max(avg.mean_voltage_v))
    assert 0.35 <= ratio_at_zero <= 0.65


def test_merge_features_across_different_windows_and_catalog_folder(tmp_path: Path) -> None:
    ds_a = _make_pulse_dataset("2026-12-17_CTC_PT802_50.1V_SC", t_start_s=-50e-9, dt_s=1e-9, n_samples=200, n_acq=25, amp_v=0.05)
    ds_b = _make_pulse_dataset("2026-12-17_CTC_PT802_50.1V_SC2", t_start_s=-120e-9, dt_s=2e-9, n_samples=300, n_acq=35, amp_v=0.05)
    ds_c = _make_pulse_dataset("2026-12-17_CTC_PT1000_52.0V_SC", t_start_s=-50e-9, dt_s=1e-9, n_samples=200, n_acq=20, amp_v=0.05)

    # Extract full-record features (independent of acquisition window) and pool via merge_features
    fc = pl.extract_features_for_runs(
        pl.RunCollection({"a": ds_a, "b": ds_b}),
        baseline_fraction=0.05,
        peak_window_s=None,
        integration_gate_s=None,
        include_baseline_deviation=True,
    )
    assert "baseline_deviation_v" in fc["a"].feature_columns
    pooled = pl.merge_features(fc, run_name="SC_pooled")
    assert pooled.num_rows == 60
    assert "source_run" in pooled.table.columns
    # feature_columns must stay strictly numeric (no string 'source_run' breaking summary/histograms!)
    assert "source_run" not in pooled.feature_columns
    assert not pooled.summary().empty

    # Save 3 .npz caches (2 identical geometry + 1 mismatched duration/dt) and run header-only catalog_folder
    pl.save_dataset_cache(ds_a, tmp_path / f"{ds_a.run_name}.npz")
    pl.save_dataset_cache(ds_b, tmp_path / f"{ds_b.run_name}.npz")
    pl.save_dataset_cache(ds_c, tmp_path / f"{ds_c.run_name}.npz")

    cat_df = pl.catalog_folder(tmp_path)
    assert len(cat_df) == 3
    row_b = cat_df[cat_df["run_name"] == ds_b.run_name].iloc[0]
    row_a = cat_df[cat_df["run_name"] == ds_a.run_name].iloc[0]
    assert row_a["warnings"] == ""
    assert "duration" in row_b["warnings"] or "dt" in row_b["warnings"]
