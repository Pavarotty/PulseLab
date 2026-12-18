"""Tests for arbitrary function fitting, single-cell calibration, and crystal light yield."""

from __future__ import annotations

import numpy as np
import pandas as pd

import pulselab as pl


def test_fit_custom_arbitrary_function() -> None:
    def damped_cosine(x: np.ndarray, amp: float, decay_tau: float, omega: float, offset: float) -> np.ndarray:
        return amp * np.exp(-x / decay_tau) * np.cos(omega * x) + offset

    rng = np.random.default_rng(7)
    x = np.linspace(0.0, 10.0, 200)
    y_true = damped_cosine(x, amp=3.5, decay_tau=4.0, omega=2.0, offset=0.5)
    y_noisy = y_true + rng.normal(0.0, 0.05, size=len(x))

    result = pl.fit_custom_function(
        x=x,
        y=y_noisy,
        model_fn=damped_cosine,
        initial_guess={"amp": 3.0, "decay_tau": 3.5, "omega": 1.9, "offset": 0.4},
        sigma=np.full_like(x, 0.05),
    )

    assert result.parameter_names == ("amp", "decay_tau", "omega", "offset")
    assert np.isclose(result.parameters["amp"], 3.5, atol=0.1)
    assert np.isclose(result.parameters["decay_tau"], 4.0, atol=0.2)
    assert np.isclose(result.parameters["omega"], 2.0, atol=0.05)
    assert np.isclose(result.parameters["offset"], 0.5, atol=0.05)
    assert result.r_squared > 0.99


def test_single_cell_calibration_peak_differences_and_light_yield() -> None:
    rng = np.random.default_rng(123)
    true_cell_area = 2.5e-10  # V*s per 1 p.e.
    pedestal = 0.2e-10

    # Simulate a SiPM single-cell finger spectrum (0, 1, 2, 3 p.e.)
    samples = np.concatenate(
        [
            rng.normal(pedestal + k * true_cell_area, 0.35e-10, size=n)
            for k, n in [(0, 2500), (1, 3500), (2, 2200), (3, 1000)]
        ]
    )
    finger_hist = pl.compute_histogram(
        samples,
        bins=140,
        variable_name="area_vs",
        unit="V·s",
        run_name="single_cell_run",
    )

    calib_diffs = pl.calibrate_single_cell_from_peaks(
        finger_hist,
        peak_centers=[pedestal + k * true_cell_area for k in range(4)],
        estimator="consecutive_mean",
    )
    calib_linear = pl.calibrate_single_cell_from_peaks(
        finger_hist,
        peak_centers=[pedestal + k * true_cell_area for k in range(4)],
        estimator="linear_regression",
    )

    assert np.isclose(calib_diffs.single_cell_value, true_cell_area, rtol=0.03, atol=0.0)
    assert np.isclose(calib_linear.single_cell_value, true_cell_area, rtol=0.03, atol=0.0)
    assert len(calib_diffs.consecutive_differences) == 3

    # Simulate Na-22 511 keV photopeak corresponding to 1200 fired cells
    true_n_pe = 1200.0
    crystal_areas = rng.normal(true_n_pe * true_cell_area, 35.0 * true_cell_area, size=5000)
    meta = pl.AcquisitionMetadata(
        sample_interval_s=8e-10,
        record_length=1250,
        num_acquisitions=len(crystal_areas),
        time_start_s=-1.456e-7,
        time_stop_s=8.544e-7,
        impedance_ohm=50.0,
    )
    crystal_features = pl.PulseFeatures(
        run_name="Na22_crystal",
        table=pd.DataFrame({"area_vs": crystal_areas}),
        metadata=meta,
    )

    calibrated_features = pl.add_photoelectron_column(crystal_features, calib_diffs)
    assert "photoelectrons" in calibrated_features.feature_columns
    assert np.isclose(np.mean(calibrated_features.column("photoelectrons")), true_n_pe, rtol=0.04)

    ly_result, _, _ = pl.compute_light_yield_from_photopeak(
        crystal_features,
        single_cell_calibration=calib_diffs,
        energy_kev=511.0,
        with_linear_background=False,
        photon_detection_efficiency=0.40,
    )
    expected_ly = true_n_pe / 0.511
    assert ly_result.light_yield_pe_per_mev is not None
    assert np.isclose(ly_result.light_yield_pe_per_mev, expected_ly, rtol=0.04)
    assert ly_result.photons_per_mev is not None
    assert np.isclose(ly_result.photons_per_mev, expected_ly / 0.40, rtol=0.04)


def test_single_cell_calibration_direct_area_and_average_waveform() -> None:
    dt = 1e-9
    time_axis = np.arange(-20, 120, dtype=np.float64) * dt
    tau = 25e-9
    unit_pulse = np.where(time_axis >= 0, np.exp(-time_axis / tau), 0.0)
    amp = 0.008  # 8 mV single-cell pulse
    voltages = np.tile(amp * unit_pulse, (40, 1))
    meta = pl.AcquisitionMetadata(
        sample_interval_s=dt,
        record_length=len(time_axis),
        num_acquisitions=40,
        time_start_s=float(time_axis[0]),
        time_stop_s=float(time_axis[-1] + dt),
        impedance_ohm=50.0,
    )
    ds = pl.WaveformDataset(run_name="spe_direct", time_axis_s=time_axis, voltages=voltages, metadata=meta)
    features = pl.extract_standard_features(ds, integration_gate_s=(0.0, 110e-9))

    calib_mean = pl.calibrate_single_cell_from_area(
        features=features,
        metric_column="area_vs",
        method="feature_mean",
    )
    calib_avg_wfm = pl.calibrate_single_cell_from_area(
        dataset=ds,
        method="average_waveform_integral",
        integration_gate_s=(0.0, 110e-9),
    )

    assert np.isclose(calib_mean.single_cell_value, calib_avg_wfm.single_cell_value, rtol=1e-4, atol=0.0)
