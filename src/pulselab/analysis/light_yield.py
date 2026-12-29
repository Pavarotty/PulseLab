"""Single-cell (1 p.e.) calibration and crystal light yield estimation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np

from pulselab.analysis.averaging import compute_average_waveform
from pulselab.analysis.fitting import (
    fit_function,
    fit_gaussian_peak,
    fit_multi_gaussian_peaks,
    linear_model,
)
from pulselab.analysis.histograms import compute_feature_histogram
from pulselab.analysis.selection import filter_by_feature_range
from pulselab.models.dataset import WaveformDataset
from pulselab.models.features import PulseFeatures
from pulselab.models.results import (
    FitResult,
    HistogramResult,
    LightYieldResult,
    SingleCellCalibration,
)
from pulselab.processing.baseline import _time_window_mask


def calibrate_single_cell_from_peaks(
    histogram: HistogramResult,
    peak_centers: Sequence[float] | None = None,
    num_peaks: int | None = None,
    fit_range: tuple[float, float] | None = None,
    prominence: float | None = None,
    distance_bins: int = 3,
    estimator: Literal["consecutive_mean", "linear_regression"] = "consecutive_mean",
    precomputed_fit: FitResult | None = None,
) -> SingleCellCalibration:
    """Calibrate single-cell value from consecutive peak differences in a finger spectrum.

    Fits multiple Gaussian peaks to the single-cell histogram (e.g. 0 p.e., 1 p.e., 2 p.e., ...)
    and computes the single-cell spacing either as:
    - ``consecutive_mean``: weighted average of consecutive peak differences (mu_{k+1} - mu_k)
    - ``linear_regression``: weighted linear fit mu_k = pedestal + k * single_cell_value
    """
    fit_result = (
        precomputed_fit
        if precomputed_fit is not None
        else fit_multi_gaussian_peaks(
            histogram,
            peak_centers=peak_centers,
            num_peaks=num_peaks,
            fit_range=fit_range,
            prominence=prominence,
            distance_bins=distance_bins,
        )
    )

    mean_keys = [name for name in fit_result.parameter_names if name.startswith("mean_")]
    if len(mean_keys) < 2:
        raise ValueError(
            "At least 2 peaks are required to compute consecutive peak differences. "
            f"Found only {len(mean_keys)} peak(s)."
        )

    peak_pairs = sorted(
        (fit_result.parameters[key], fit_result.uncertainties[key]) for key in mean_keys
    )
    means = np.array([pair[0] for pair in peak_pairs], dtype=np.float64)
    mean_errs = np.array([pair[1] for pair in peak_pairs], dtype=np.float64)

    diffs = np.diff(means)
    diff_errs = np.sqrt(mean_errs[:-1] ** 2 + mean_errs[1:] ** 2)

    valid_weights = np.isfinite(diff_errs) & (diff_errs > 0)

    if estimator == "consecutive_mean":
        if np.all(valid_weights):
            weights = 1.0 / (diff_errs**2)
            single_cell_val = float(np.sum(weights * diffs) / np.sum(weights))
            single_cell_err = float(np.sqrt(1.0 / np.sum(weights)))
        else:
            single_cell_val = float(np.mean(diffs))
            single_cell_err = (
                float(np.std(diffs, ddof=1) / np.sqrt(len(diffs))) if len(diffs) > 1 else 0.0
            )
        pedestal_offset = float(means[0])
        pedestal_err = float(mean_errs[0]) if np.isfinite(mean_errs[0]) else 0.0
        method_label = "peak_differences"
    elif estimator == "linear_regression":
        peak_indices = np.arange(len(means), dtype=np.float64)
        sigma_lin = mean_errs if np.all(np.isfinite(mean_errs) & (mean_errs > 0)) else None
        lin_fit = fit_function(
            x=peak_indices,
            y=means,
            model_fn=linear_model,
            initial_guess={"slope": float(np.mean(diffs)), "intercept": float(means[0])},
            sigma=sigma_lin,
            model_name="single_cell_peak_linearity",
        )
        single_cell_val = lin_fit.parameters["slope"]
        single_cell_err = lin_fit.uncertainties["slope"]
        pedestal_offset = lin_fit.parameters["intercept"]
        pedestal_err = lin_fit.uncertainties["intercept"]
        method_label = "linear_peak_fit"
    else:
        raise ValueError(
            f"Unknown estimator '{estimator}'. Expected 'consecutive_mean' or 'linear_regression'."
        )

    return SingleCellCalibration(
        method=method_label,
        metric_name=histogram.variable_name,
        unit=histogram.unit,
        single_cell_value=single_cell_val,
        single_cell_uncertainty=single_cell_err,
        pedestal_offset=pedestal_offset,
        pedestal_uncertainty=pedestal_err,
        peak_positions=tuple(float(m) for m in means),
        peak_uncertainties=tuple(float(e) for e in mean_errs),
        consecutive_differences=tuple(float(d) for d in diffs),
        fit_result=fit_result,
        notes=f"Derived from {len(means)} fitted peaks in '{histogram.run_name}'.",
    )


def calibrate_single_cell_from_area(
    features: PulseFeatures | None = None,
    dataset: WaveformDataset | None = None,
    metric_column: str = "area_vs",
    selection_column: str | None = None,
    selection_range: tuple[float | None, float | None] | None = None,
    mask: np.ndarray | None = None,
    method: Literal["feature_mean", "gaussian_fit", "average_waveform_integral"] = "feature_mean",
    integration_gate_s: tuple[float | None, float | None] | None = None,
    polarity: Literal["positive", "negative"] = "positive",
    bins: int = 80,
) -> SingleCellCalibration:
    """Calibrate single-cell area directly from isolated 1-cell events.

    Supports three approaches:
    - ``feature_mean``: mean and SEM of the selected events' area/charge column.
    - ``gaussian_fit``: Gaussian fit to the selected 1-cell peak in the area histogram.
    - ``average_waveform_integral``: integrates the average waveform of selected 1-cell pulses
      over ``integration_gate_s``, propagating the waveform SEM into the area uncertainty.
    """
    resolved_mask = mask
    if resolved_mask is None and features is not None and selection_range is not None:
        sel_col = selection_column or metric_column
        resolved_mask = filter_by_feature_range(
            features,
            column_name=sel_col,
            min_value=selection_range[0],
            max_value=selection_range[1],
        )

    if method == "average_waveform_integral":
        if dataset is None:
            raise ValueError("dataset must be provided when method='average_waveform_integral'.")
        avg_wfm = compute_average_waveform(dataset, mask=resolved_mask)
        gate_start, gate_end = integration_gate_s if integration_gate_s is not None else (None, None)
        gate_mask = _time_window_mask(avg_wfm.time_axis_s, gate_start, gate_end)
        time_slice = avg_wfm.time_axis_s[gate_mask]
        mean_slice = avg_wfm.mean_voltage_v[gate_mask]
        sem_slice = avg_wfm.sem_voltage_v[gate_mask]
        if polarity == "negative":
            mean_slice = -mean_slice

        trapezoid_fn = getattr(np, "trapezoid", None) or np.trapz
        area_val = float(trapezoid_fn(mean_slice, x=time_slice))
        dt = dataset.metadata.sample_interval_s
        area_err = float(np.sqrt(np.sum((sem_slice * dt) ** 2)))

        return SingleCellCalibration(
            method="average_waveform_integral",
            metric_name="area_vs",
            unit="V·s",
            single_cell_value=area_val,
            single_cell_uncertainty=area_err,
            notes=(
                f"Integral of average waveform over {avg_wfm.num_waveforms_averaged} "
                f"selected single-cell pulses in '{dataset.run_name}'."
            ),
        )

    if features is None:
        raise ValueError(f"features must be provided when method='{method}'.")

    selected_features = features.with_mask(resolved_mask) if resolved_mask is not None else features
    values = selected_features.column(metric_column, active_only=True)
    finite_vals = values[np.isfinite(values)]
    if len(finite_vals) == 0:
        raise ValueError("No valid single-cell events matched the requested selection.")

    unit = "C" if metric_column == "charge_c" else "V·s" if metric_column == "area_vs" else ""

    if method == "feature_mean":
        val = float(np.mean(finite_vals))
        err = float(np.std(finite_vals, ddof=1) / np.sqrt(len(finite_vals))) if len(finite_vals) > 1 else 0.0
        return SingleCellCalibration(
            method="single_cell_area_mean",
            metric_name=metric_column,
            unit=unit,
            single_cell_value=val,
            single_cell_uncertainty=err,
            notes=f"Mean of {len(finite_vals)} selected single-cell events in '{features.run_name}'.",
        )

    if method == "gaussian_fit":
        hist = compute_feature_histogram(selected_features, metric_column, bins=bins, unit=unit)
        fit_res = fit_gaussian_peak(hist)
        return SingleCellCalibration(
            method="single_cell_area_gaussian_fit",
            metric_name=metric_column,
            unit=unit,
            single_cell_value=fit_res.parameters["mean"],
            single_cell_uncertainty=fit_res.uncertainties["mean"],
            fit_result=fit_res,
            notes=f"Gaussian peak fit on {len(finite_vals)} selected single-cell events.",
        )

    raise ValueError(
        f"Unknown method '{method}'. Expected 'feature_mean', 'gaussian_fit', or 'average_waveform_integral'."
    )


def convert_area_to_photoelectrons(
    values: np.ndarray | float,
    calibration: SingleCellCalibration,
    subtract_pedestal: bool = False,
) -> np.ndarray | float:
    """[WIP] Convert total pulse area (or charge) into number of fired cells / photoelectrons.

    Note: Work in progress — currently uses a simple linear ratio ``(value - pedestal) / single_cell_value``.
    Real SiPM response can depend non-trivially on the specific SiPM model (crosstalk, saturation,
    afterpulsing, recovery time) and will be revisited in a future revision.
    """
    if calibration.single_cell_value == 0:
        raise ValueError("SingleCellCalibration.single_cell_value cannot be zero.")
    offset = calibration.pedestal_offset if subtract_pedestal else 0.0
    if np.isscalar(values):
        return (float(values) - offset) / calibration.single_cell_value
    return (np.asarray(values, dtype=np.float64) - offset) / calibration.single_cell_value


def add_photoelectron_column(
    features: PulseFeatures,
    calibration: SingleCellCalibration,
    source_column: str | None = None,
    output_column: str = "photoelectrons",
    subtract_pedestal: bool = False,
) -> PulseFeatures:
    """Add a calibrated 'photoelectrons' column to PulseFeatures using a SingleCellCalibration."""
    col = source_column or calibration.metric_name
    raw_values = features.column(col, active_only=False)
    pe_values = np.asarray(
        convert_area_to_photoelectrons(raw_values, calibration, subtract_pedestal=subtract_pedestal),
        dtype=np.float64,
    )
    return features.add_column(
        output_column,
        pe_values,
        params={
            "source_column": col,
            "single_cell_value": calibration.single_cell_value,
            "single_cell_method": calibration.method,
            "subtract_pedestal": subtract_pedestal,
        },
    )


def compute_light_yield(
    total_signal_value: float,
    single_cell_calibration: SingleCellCalibration,
    total_signal_uncertainty: float = 0.0,
    energy_kev: float | None = None,
    photon_detection_efficiency: float | None = None,
    subtract_pedestal: bool = False,
    run_name: str = "",
    *,
    geometric_factor: float = 1.0,
    sipm_temp_factor: float = 1.0,
    systematic_rel_uncertainty: float = 0.0,
) -> LightYieldResult:
    """[WIP] Compute fired photoelectrons and crystal light yield with transparent factors and error propagation.

    Explicit formula:
    - ``sigma_tot = hypot(total_signal_uncertainty, systematic_rel_uncertainty * |total_signal_value|)``
    - ``N_pe = (S - S_ped) / A_1pe``
    - ``LY_pe = N_pe / E_MeV``
    - ``LY_ph = LY_pe * geometric_factor / (PDE * sipm_temp_factor)``
    """
    cell_val = single_cell_calibration.single_cell_value
    cell_err = single_cell_calibration.single_cell_uncertainty
    if cell_val == 0:
        raise ValueError("Single-cell calibration value must be non-zero.")
    if geometric_factor <= 0:
        raise ValueError(f"geometric_factor must be positive, got {geometric_factor}")
    if sipm_temp_factor <= 0:
        raise ValueError(f"sipm_temp_factor must be positive, got {sipm_temp_factor}")
    if systematic_rel_uncertainty < 0:
        raise ValueError(f"systematic_rel_uncertainty must be >= 0, got {systematic_rel_uncertainty}")

    stat_err = abs(float(total_signal_uncertainty))
    syst_err = abs(float(total_signal_value)) * float(systematic_rel_uncertainty)
    combined_signal_err = float(np.hypot(stat_err, syst_err))

    if subtract_pedestal:
        numerator = total_signal_value - single_cell_calibration.pedestal_offset
        num_err = float(
            np.hypot(combined_signal_err, single_cell_calibration.pedestal_uncertainty)
        )
    else:
        numerator = total_signal_value
        num_err = combined_signal_err

    n_pe = numerator / cell_val
    rel_err_num = (num_err / abs(numerator)) if numerator != 0 else 0.0
    rel_err_den = (cell_err / abs(cell_val)) if cell_val != 0 else 0.0
    n_pe_err = abs(n_pe) * float(np.hypot(rel_err_num, rel_err_den))

    ly_pe_per_mev: float | None = None
    ly_err: float | None = None
    photons_per_mev: float | None = None
    photons_err: float | None = None

    if energy_kev is not None:
        if energy_kev <= 0:
            raise ValueError(f"energy_kev must be positive, got {energy_kev}")
        energy_mev = energy_kev / 1000.0
        ly_pe_per_mev = n_pe / energy_mev
        ly_err = n_pe_err / energy_mev

        if photon_detection_efficiency is not None:
            if not (0.0 < photon_detection_efficiency <= 1.0):
                raise ValueError(
                    f"photon_detection_efficiency must be in (0, 1], got {photon_detection_efficiency}"
                )
            corr = float(geometric_factor) / (float(photon_detection_efficiency) * float(sipm_temp_factor))
            photons_per_mev = ly_pe_per_mev * corr
            photons_err = ly_err * corr

    return LightYieldResult(
        run_name=run_name,
        total_signal_value=float(total_signal_value),
        total_signal_uncertainty=float(combined_signal_err),
        signal_unit=single_cell_calibration.unit,
        single_cell_calibration=single_cell_calibration,
        photoelectrons=float(n_pe),
        photoelectrons_uncertainty=float(n_pe_err),
        energy_kev=energy_kev,
        light_yield_pe_per_mev=ly_pe_per_mev,
        light_yield_uncertainty_pe_per_mev=ly_err,
        photon_detection_efficiency=photon_detection_efficiency,
        photons_per_mev=photons_per_mev,
        photons_per_mev_uncertainty=photons_err,
        geometric_factor=float(geometric_factor),
        sipm_temp_factor=float(sipm_temp_factor),
        systematic_rel_uncertainty=float(systematic_rel_uncertainty),
        total_signal_stat_uncertainty=float(stat_err),
        total_signal_syst_uncertainty=float(syst_err),
    )


def compute_light_yield_from_photopeak(
    features: PulseFeatures,
    single_cell_calibration: SingleCellCalibration,
    metric_column: str | None = None,
    photopeak_fit_range: tuple[float, float] | None = None,
    energy_kev: float | None = 511.0,
    with_linear_background: bool = True,
    with_exponential_background: bool = False,
    bins: int = 150,
    photon_detection_efficiency: float | None = None,
    subtract_pedestal: bool = False,
    *,
    geometric_factor: float = 1.0,
    sipm_temp_factor: float = 1.0,
    systematic_rel_uncertainty: float = 0.0,
) -> tuple[LightYieldResult, HistogramResult, FitResult]:
    """End-to-end crystal light yield helper: histogram -> photopeak Gaussian fit -> ratio to 1-cell."""
    col = metric_column or single_cell_calibration.metric_name
    hist = compute_feature_histogram(
        features,
        column_name=col,
        bins=bins,
        unit=single_cell_calibration.unit,
    )
    fit_res = fit_gaussian_peak(
        hist,
        fit_range=photopeak_fit_range,
        with_linear_background=with_linear_background and not with_exponential_background,
        with_exponential_background=with_exponential_background,
    )
    ly_res = compute_light_yield(
        total_signal_value=fit_res.parameters["mean"],
        total_signal_uncertainty=fit_res.uncertainties["mean"],
        single_cell_calibration=single_cell_calibration,
        energy_kev=energy_kev,
        photon_detection_efficiency=photon_detection_efficiency,
        subtract_pedestal=subtract_pedestal,
        run_name=features.run_name,
        geometric_factor=geometric_factor,
        sipm_temp_factor=sipm_temp_factor,
        systematic_rel_uncertainty=systematic_rel_uncertainty,
    )
    return ly_res, hist, fit_res
