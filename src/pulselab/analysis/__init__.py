"""Public exports for pulselab statistical analysis, fitting, and light yield tools."""

from pulselab.analysis.averaging import (
    compute_average_waveform,
    compute_multi_run_average_waveforms,
)
from pulselab.analysis.fitting import (
    double_exponential_decay_model,
    exponential_decay_model,
    fit_average_waveform,
    fit_function,
    fit_gaussian_peak,
    fit_histogram,
    fit_multi_gaussian_peaks,
    gaussian_model,
    gaussian_plus_linear_model,
    linear_model,
    make_multi_gaussian_model,
)
from pulselab.analysis.histograms import (
    compute_feature_histogram,
    compute_histogram,
    compute_multi_run_histograms,
    detect_histogram_peaks,
)
from pulselab.analysis.light_yield import (
    add_photoelectron_column,
    calibrate_single_cell_from_area,
    calibrate_single_cell_from_peaks,
    compute_light_yield,
    compute_light_yield_from_photopeak,
    convert_area_to_photoelectrons,
)
from pulselab.analysis.selection import (
    apply_selection_mask,
    combine_masks,
    filter_by_2d_box,
    filter_by_feature_range,
    filter_saturated_waveforms,
    filter_waveforms_by_window,
)

__all__ = [
    "add_photoelectron_column",
    "apply_selection_mask",
    "calibrate_single_cell_from_area",
    "calibrate_single_cell_from_peaks",
    "combine_masks",
    "compute_average_waveform",
    "compute_feature_histogram",
    "compute_histogram",
    "compute_light_yield",
    "compute_light_yield_from_photopeak",
    "compute_multi_run_average_waveforms",
    "compute_multi_run_histograms",
    "convert_area_to_photoelectrons",
    "detect_histogram_peaks",
    "double_exponential_decay_model",
    "exponential_decay_model",
    "filter_by_2d_box",
    "filter_by_feature_range",
    "filter_saturated_waveforms",
    "filter_waveforms_by_window",
    "fit_average_waveform",
    "fit_function",
    "fit_gaussian_peak",
    "fit_histogram",
    "fit_multi_gaussian_peaks",
    "gaussian_model",
    "gaussian_plus_linear_model",
    "linear_model",
    "make_multi_gaussian_model",
]
