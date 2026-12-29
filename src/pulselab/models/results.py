"""Structured output models for averaging, histograms, fits, single-cell and light yield."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class AverageWaveform:
    """Mean waveform and statistical spread over a set of acquisitions."""

    run_name: str
    time_axis_s: np.ndarray
    mean_voltage_v: np.ndarray
    std_voltage_v: np.ndarray
    sem_voltage_v: np.ndarray
    num_waveforms_averaged: int
    alignment_method: str = "none"
    vertical_unit: str = "V"


@dataclass(frozen=True)
class HistogramResult:
    """1D distribution histogram with bin geometry and Poisson uncertainties."""

    run_name: str
    variable_name: str
    unit: str
    bin_edges: np.ndarray
    bin_centers: np.ndarray
    counts: np.ndarray
    uncertainties: np.ndarray
    num_entries: int
    underflow: int = 0
    overflow: int = 0
    is_density: bool = False

    @property
    def bin_width(self) -> float:
        return float(self.bin_edges[1] - self.bin_edges[0])


@dataclass(frozen=True)
class FitResult:
    """Result of fitting an arbitrary callable model to 1D data or a histogram."""

    model_name: str
    parameter_names: tuple[str, ...]
    parameters: dict[str, float]
    uncertainties: dict[str, float]
    covariance: np.ndarray
    x_fit: np.ndarray
    y_fit: np.ndarray
    y_predicted: np.ndarray
    residuals: np.ndarray
    x_curve: np.ndarray
    y_curve: np.ndarray
    chi2: float | None
    ndf: int
    reduced_chi2: float | None
    r_squared: float
    fit_range: tuple[float, float]
    p_value: float | None = None
    callable_model: Callable[..., np.ndarray] | None = field(default=None, repr=False, compare=False)

    def evaluate(self, x: np.ndarray | float) -> np.ndarray:
        """Evaluate the fitted model at arbitrary x coordinates."""
        if self.callable_model is None:
            raise RuntimeError("FitResult does not hold a reference to callable_model.")
        ordered_params = [self.parameters[name] for name in self.parameter_names]
        return np.asarray(self.callable_model(np.asarray(x, dtype=np.float64), *ordered_params), dtype=np.float64)

    def summary_text(self) -> str:
        """Format fitted parameters and goodness-of-fit in a human-readable block."""
        lines = [f"Model: {self.model_name}"]
        for name in self.parameter_names:
            val = self.parameters[name]
            err = self.uncertainties[name]
            lines.append(f"  {name} = {val:.6g} ± {err:.3g}")
        if self.reduced_chi2 is not None:
            lines.append(f"  chi2/ndf = {self.chi2:.2f} / {self.ndf} = {self.reduced_chi2:.3f}")
        if self.p_value is not None:
            p_str = f"{self.p_value:.2e}" if (0.0 < self.p_value < 1e-4) else f"{self.p_value:.4f}"
            lines.append(f"  p-value = {p_str}")
        return "\n".join(lines)


@dataclass(frozen=True)
class SingleCellCalibration:
    """Calibration of the single-cell (1 photoelectron) response of a SiPM / photodetector."""

    method: str
    metric_name: str
    unit: str
    single_cell_value: float
    single_cell_uncertainty: float
    pedestal_offset: float = 0.0
    pedestal_uncertainty: float = 0.0
    peak_positions: tuple[float, ...] = ()
    peak_uncertainties: tuple[float, ...] = ()
    consecutive_differences: tuple[float, ...] = ()
    fit_result: FitResult | None = None
    notes: str = ""

    def summary_text(self) -> str:
        lines = [
            f"Single-Cell Calibration ({self.method})",
            f"  Metric: {self.metric_name} [{self.unit}]",
            f"  1 cell = {self.single_cell_value:.6g} ± {self.single_cell_uncertainty:.3g} {self.unit}",
        ]
        if self.pedestal_offset != 0.0:
            lines.append(
                f"  Pedestal = {self.pedestal_offset:.6g} ± {self.pedestal_uncertainty:.3g} {self.unit}"
            )
        if self.consecutive_differences:
            diffs_str = ", ".join(f"{d:.4g}" for d in self.consecutive_differences)
            lines.append(f"  Consecutive peak diffs = [{diffs_str}]")
        if self.notes:
            lines.append(f"  Notes: {self.notes}")
        return "\n".join(lines)


@dataclass(frozen=True)
class LightYieldResult:
    """Crystal light yield estimation derived from total pulse area and single-cell calibration."""

    run_name: str
    total_signal_value: float
    total_signal_uncertainty: float
    signal_unit: str
    single_cell_calibration: SingleCellCalibration
    photoelectrons: float
    photoelectrons_uncertainty: float
    energy_kev: float | None = None
    light_yield_pe_per_mev: float | None = None
    light_yield_uncertainty_pe_per_mev: float | None = None
    photon_detection_efficiency: float | None = None
    photons_per_mev: float | None = None
    photons_per_mev_uncertainty: float | None = None
    geometric_factor: float = 1.0
    sipm_temp_factor: float = 1.0
    systematic_rel_uncertainty: float = 0.0
    total_signal_stat_uncertainty: float | None = None
    total_signal_syst_uncertainty: float | None = None

    def summary_text(self) -> str:
        lines = [
            f"Light Yield Result ({self.run_name or 'unnamed run'})",
            f"  Total signal = {self.total_signal_value:.6g} ± {self.total_signal_uncertainty:.3g} {self.signal_unit}",
        ]
        if self.total_signal_stat_uncertainty is not None and self.systematic_rel_uncertainty > 0:
            lines.append(
                f"    (stat = {self.total_signal_stat_uncertainty:.3g}, "
                f"syst [{self.systematic_rel_uncertainty * 100:.2g}%] = {self.total_signal_syst_uncertainty or 0.0:.3g})"
            )
        lines.extend(
            [
                f"  Single cell  = {self.single_cell_calibration.single_cell_value:.6g} ± "
                f"{self.single_cell_calibration.single_cell_uncertainty:.3g} {self.single_cell_calibration.unit}",
                f"  Photoelectrons (N_pe) = {self.photoelectrons:.2f} ± {self.photoelectrons_uncertainty:.2f} p.e.",
            ]
        )
        if self.energy_kev is not None and self.light_yield_pe_per_mev is not None:
            lines.append(
                f"  Light Yield (@ {self.energy_kev:.1f} keV) = "
                f"{self.light_yield_pe_per_mev:.1f} ± {self.light_yield_uncertainty_pe_per_mev:.1f} p.e./MeV"
            )
        if self.photons_per_mev is not None and self.photon_detection_efficiency is not None:
            factors = [f"PDE={self.photon_detection_efficiency:.3f}"]
            if not np.isclose(self.geometric_factor, 1.0):
                factors.append(f"geom={self.geometric_factor:.4g}")
            if not np.isclose(self.sipm_temp_factor, 1.0):
                factors.append(f"SiPM_T={self.sipm_temp_factor:.4g}")
            lines.append(
                f"  Intrinsic Yield ({', '.join(factors)}) = "
                f"{self.photons_per_mev:.1f} ± {self.photons_per_mev_uncertainty:.1f} ph/MeV"
            )
        return "\n".join(lines)
