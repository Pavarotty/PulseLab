"""Tests for Gaussian+exp fitting, background separation, peak significance, peak-relative tail fits, relative cuts, and transparent Light Yield."""

from __future__ import annotations

import numpy as np
import pandas as pd

import pulselab as pl


def test_gaussian_plus_exponential_fit_background_and_significance() -> None:
    rng = np.random.default_rng(7)
    # Synthetic spectrum: decaying exponential background + strong Gaussian photopeak at 2.5e-8 V*s
    bg_samples = rng.exponential(scale=1.2e-8, size=6000)
    bg_samples = bg_samples[(bg_samples >= 0.4e-8) & (bg_samples <= 5.0e-8)]
    sig_samples = rng.normal(loc=2.5e-8, scale=0.18e-8, size=1800)
    all_vals = np.concatenate([bg_samples, sig_samples])

    hist = pl.compute_histogram(all_vals, bins=110, value_range=(0.5e-8, 4.5e-8), variable_name="area_vs", unit="V·s")
    fit = pl.fit_gaussian_peak(hist, fit_range=(1.4e-8, 3.6e-8), with_exponential_background=True)

    assert fit.model_name == "gaussian_plus_exponential"
    assert np.isclose(fit.parameters["mean"], 2.5e-8, rtol=0.04)
    assert np.isclose(fit.parameters["sigma"], 0.18e-8, rtol=0.18)

    bg_curve = pl.evaluate_fit_background(fit)
    assert bg_curve is not None
    assert bg_curve.shape == fit.x_curve.shape
    # Background must lie strictly below total curve at the photopeak center
    idx_pk = int(np.argmin(np.abs(fit.x_curve - fit.parameters["mean"])))
    assert float(bg_curve[idx_pk]) < float(fit.y_curve[idx_pk])
    assert float(bg_curve[0]) > float(bg_curve[-1])  # decaying exponential background

    sigma_sig = pl.compute_peak_significance(fit)
    assert sigma_sig is not None and sigma_sig > 5.0

    # Pure Gaussian has no separate background
    pure_fit = pl.fit_gaussian_peak(hist, fit_range=(2.1e-8, 2.9e-8), with_linear_background=False)
    assert pl.evaluate_fit_background(pure_fit) is None


def test_double_exponential_multistart_and_peak_relative_tail_fit() -> None:
    dt = 2e-9
    t = -40e-9 + np.arange(500, dtype=np.float64) * dt
    t_pk = 10e-9
    # Rising edge up to t_pk, then fast (25 ns) + slow (180 ns) exponential decay
    y = np.where(
        t < t_pk,
        0.5 * np.exp(-((t - t_pk) / 6e-9) ** 2),
        0.35 * np.exp(-(t - t_pk) / 25e-9) + 0.15 * np.exp(-(t - t_pk) / 180e-9) + 0.002,
    )
    sem = np.full_like(y, 5e-4)
    avg = pl.AverageWaveform("decay_run", t, y, sem * 5.0, sem, 25, "leading_edge")

    guesses = pl.estimate_double_exponential_guess(t[t >= t_pk + 10e-9], y[t >= t_pk + 10e-9])
    assert len(guesses) >= 3

    fit_samples = pl.fit_average_waveform(
        avg,
        pl.double_exponential_decay_model,
        initial_guess=guesses[0],
        start_after_peak_samples=5,
        use_sem_errors=True,
    )
    taus = sorted([fit_samples.parameters["tau_fast"], fit_samples.parameters["tau_slow"]])
    assert np.isclose(taus[0], 25e-9, rtol=0.12)
    assert np.isclose(taus[1], 180e-9, rtol=0.12)
    assert fit_samples.fit_range[0] > t_pk

    fit_time = pl.fit_average_waveform(
        avg,
        pl.double_exponential_decay_model,
        initial_guess=guesses[0],
        start_after_peak_s=12e-9,
        use_sem_errors=True,
    )
    assert fit_time.fit_range[0] >= t_pk + 11e-9


def test_filter_by_relative_reference_multiplier_and_sigma() -> None:
    vals = np.linspace(0.0, 20.0, 201)
    meta = pl.AcquisitionMetadata(1e-9, 100, len(vals), 0.0, 100e-9, 50.0)
    feats = pl.PulseFeatures(
        run_name="rel_run",
        table=pd.DataFrame({"acquisition_id": np.arange(len(vals)), "area_vs": vals}),
        metadata=meta,
    )

    m_mult = pl.filter_by_relative_reference(feats, "area_vs", reference_value=10.0, low_factor=0.7, high_factor=1.3)
    kept_m = vals[m_mult]
    assert np.isclose(kept_m.min(), 7.0)
    assert np.isclose(kept_m.max(), 13.0)

    m_sig = pl.filter_by_relative_reference(
        feats, "area_vs", reference_value=10.0, sigma_value=1.5, low_sigma=2.0, high_sigma=1.0
    )
    kept_s = vals[m_sig]
    assert np.isclose(kept_s.min(), 7.0)
    assert np.isclose(kept_s.max(), 11.5)

    m_inv = pl.filter_by_relative_reference(
        feats, "area_vs", reference_value=10.0, low_factor=0.8, high_factor=1.2, invert=True
    )
    assert int(np.sum(m_inv)) + int(np.sum(~m_inv)) == len(vals)
    assert np.all((vals[m_inv] < 8.0) | (vals[m_inv] > 12.0))


def test_transparent_light_yield_factors_and_systematic_uncertainty() -> None:
    calib = pl.SingleCellCalibration(
        method="peaks_linear",
        metric_name="area_vs",
        unit="V·s",
        single_cell_value=1.0e-10,
        single_cell_uncertainty=0.02e-10,
    )
    # 200 p.e. raw -> with geometric_factor=0.5 & sipm_temp_factor=1.25 & PDE=0.40 & E=500 keV (0.5 MeV)
    ly = pl.compute_light_yield(
        total_signal_value=2.0e-8,
        total_signal_uncertainty=0.04e-8,
        single_cell_calibration=calib,
        energy_kev=500.0,
        photon_detection_efficiency=0.40,
        run_name="LYSO_test",
        geometric_factor=0.5,
        sipm_temp_factor=1.25,
        systematic_rel_uncertainty=0.05,
    )
    # N_pe = S / A_1pe = 200; LY_pe = 200 / 0.5 MeV = 400 p.e./MeV
    assert np.isclose(ly.photoelectrons, 200.0, rtol=1e-6)
    assert ly.light_yield_pe_per_mev is not None and np.isclose(ly.light_yield_pe_per_mev, 400.0, rtol=1e-6)
    # Stat rel = hypot(0.02, 0.02); total rel = hypot(stat_signal=0.02, syst=0.05, calib=0.02)
    expected_rel = float(np.hypot(np.hypot(0.02, 0.05), 0.02))
    assert np.isclose(ly.photoelectrons_uncertainty / ly.photoelectrons, expected_rel, rtol=1e-3)
    # Intrinsic photons/MeV = LY_pe * geometric_factor / (PDE * sipm_temp_factor) = 400 * 0.5 / (0.4 * 1.25) = 400 ph/MeV
    assert ly.photons_per_mev is not None
    assert np.isclose(ly.photons_per_mev, 400.0, rtol=1e-6)
    assert "Systematic" in ly.summary_text() or "Geom" in ly.summary_text() or "p.e." in ly.summary_text()
