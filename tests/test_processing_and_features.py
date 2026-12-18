"""Tests for atomic processing, feature extraction, multi-run collections, and selection."""

from __future__ import annotations

import numpy as np

import pulselab as pl


def _make_synthetic_dataset(
    run_name: str,
    amplitudes: np.ndarray,
    baseline_offset: float = -0.002,
    tau_s: float = 40e-9,
    t0_s: float = 0.0,
) -> pl.WaveformDataset:
    dt = 1e-9
    time_axis = np.arange(-100, 400, dtype=np.float64) * dt
    voltages = np.zeros((len(amplitudes), len(time_axis)), dtype=np.float64)
    pulse_shape = np.where(time_axis >= t0_s, np.exp(-(time_axis - t0_s) / tau_s), 0.0)
    for idx, amp in enumerate(amplitudes):
        voltages[idx] = baseline_offset + amp * pulse_shape

    metadata = pl.AcquisitionMetadata(
        sample_interval_s=dt,
        record_length=len(time_axis),
        num_acquisitions=len(amplitudes),
        time_start_s=float(time_axis[0]),
        time_stop_s=float(time_axis[-1] + dt),
        impedance_ohm=50.0,
    )
    return pl.WaveformDataset(
        run_name=run_name,
        time_axis_s=time_axis,
        voltages=voltages,
        metadata=metadata,
    )


def test_baseline_subtraction_and_atomic_features() -> None:
    amplitudes = np.array([0.01, 0.02, 0.03, 0.04])
    tau_s = 40e-9
    raw = _make_synthetic_dataset("run_a", amplitudes, baseline_offset=-0.003, tau_s=tau_s)

    corrected = pl.subtract_baseline(raw, window_start_s=-90e-9, window_end_s=-10e-9)
    peaks = pl.compute_peak_amplitude(corrected, search_start_s=-5e-9, search_end_s=50e-9)
    areas = pl.compute_integral_area(corrected, gate_start_s=0.0, gate_end_s=350e-9)
    charges = pl.compute_charge(areas, impedance_ohm=50.0)

    assert np.allclose(peaks, amplitudes, rtol=1e-3)
    # Integral of A * exp(-t/tau) from 0 to 350ns ~= A * tau * (1 - exp(-350/40))
    expected_areas = amplitudes * tau_s * (1.0 - np.exp(-350e-9 / tau_s))
    assert np.allclose(areas, expected_areas, rtol=2e-2)
    assert np.allclose(charges, areas / 50.0)

    features = pl.extract_standard_features(
        corrected,
        baseline_window_s=(-90e-9, -10e-9),
        integration_gate_s=(0.0, 350e-9),
        include_timing=True,
    )
    assert "peak_amplitude_v" in features.feature_columns
    assert "area_vs" in features.feature_columns
    assert "charge_c" in features.feature_columns
    assert "fwhm_s" in features.feature_columns


def test_multi_run_collection_and_filtering() -> None:
    run1 = _make_synthetic_dataset("50.1V", np.linspace(0.01, 0.05, 20))
    run2 = _make_synthetic_dataset("51.0V", np.linspace(0.02, 0.08, 20))

    runs = pl.RunCollection({"50.1V": run1, "51.0V": run2})
    corrected_runs = runs.apply(pl.subtract_baseline, window_start_s=-90e-9, window_end_s=-10e-9)
    feat_collection = pl.extract_features_for_runs(corrected_runs, integration_gate_s=(0.0, 300e-9))

    assert feat_collection.names == ["50.1V", "51.0V"]
    long_df = feat_collection.to_long_dataframe()
    assert len(long_df) == 40
    assert set(long_df["run_name"]) == {"50.1V", "51.0V"}

    mask = pl.filter_by_feature_range(feat_collection["50.1V"], "peak_amplitude_v", min_value=0.025)
    filtered_ds, filtered_feat = pl.apply_selection_mask(corrected_runs["50.1V"], feat_collection["50.1V"], mask)
    assert filtered_ds.num_active_acquisitions == filtered_feat.num_active
    assert filtered_feat.num_active < 20
