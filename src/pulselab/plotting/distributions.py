"""Interactive Plotly visualizations for histograms, multi-run comparisons, cross-metric scatter, and calibration."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from pulselab.analysis.fitting import gaussian_model
from pulselab.analysis.histograms import DEFAULT_FEATURE_UNITS
from pulselab.models.features import FeatureCollection, PulseFeatures
from pulselab.models.results import FitResult, HistogramResult, SingleCellCalibration

DEFAULT_TEMPLATE = "plotly_white"


def _format_axis_label(name: str, unit: str = "") -> str:
    pretty = name.replace("_", " ").strip().title()
    return f"{pretty} [{unit}]" if unit else pretty


def plot_histogram(
    histogram: HistogramResult,
    fit_result: FitResult | None = None,
    show_gaussian_components: bool = False,
    selection_range: tuple[float, float] | None = None,
    log_y: bool = False,
    title: str | None = None,
) -> go.Figure:
    """Plot a single 1D histogram with optional arbitrary fit curve and selection window."""
    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=histogram.bin_centers,
            y=histogram.counts,
            width=np.diff(histogram.bin_edges),
            name=histogram.run_name or histogram.variable_name,
            marker=dict(color="rgba(31, 119, 180, 0.72)", line=dict(width=0.5, color="#1f77b4")),
        )
    )

    if fit_result is not None:
        fig.add_trace(
            go.Scatter(
                x=fit_result.x_curve,
                y=fit_result.y_curve,
                mode="lines",
                name=f"Fit: {fit_result.model_name}",
                line=dict(color="#d62728", width=2.4),
            )
        )

        if show_gaussian_components:
            mean_keys = [k for k in fit_result.parameter_names if k.startswith("mean_")]
            for key in mean_keys:
                idx = key.split("_", 1)[1]
                amp_key, sigma_key = f"amp_{idx}", f"sigma_{idx}"
                if amp_key in fit_result.parameters and sigma_key in fit_result.parameters:
                    comp_y = gaussian_model(
                        fit_result.x_curve,
                        fit_result.parameters[amp_key],
                        fit_result.parameters[key],
                        fit_result.parameters[sigma_key],
                    )
                    fig.add_trace(
                        go.Scatter(
                            x=fit_result.x_curve,
                            y=comp_y,
                            mode="lines",
                            name=f"Peak {idx} (μ={fit_result.parameters[key]:.3g})",
                            line=dict(width=1.5, dash="dot"),
                        )
                    )

    if selection_range is not None:
        fig.add_vrect(
            x0=selection_range[0],
            x1=selection_range[1],
            fillcolor="rgba(241, 196, 15, 0.18)",
            line_width=1.2,
            line_dash="dash",
            annotation_text="Selection",
        )

    y_label = "Probability Density" if histogram.is_density else "Counts"
    resolved_title = title or f"{_format_axis_label(histogram.variable_name)} — {histogram.run_name}"
    fig.update_layout(
        title=resolved_title,
        xaxis_title=_format_axis_label(histogram.variable_name, histogram.unit),
        xaxis=dict(exponentformat="power"),
        yaxis_title=y_label,
        yaxis_type="log" if log_y else "linear",
        yaxis=dict(exponentformat="power"),
        template=DEFAULT_TEMPLATE,
        bargap=0.0,
        margin=dict(l=65, r=30, t=70, b=55),
    )
    return fig


def plot_separate_histograms(
    histograms: Sequence[HistogramResult] | Mapping[str, HistogramResult],
    fit_results: Mapping[str, FitResult] | None = None,
    columns: int = 2,
    log_y: bool = False,
    title: str | None = None,
) -> go.Figure:
    """Plot multiple independent histograms in separate subplots (e.g. Area and Amplitude side by side)."""
    items = list(histograms.items()) if isinstance(histograms, Mapping) else [
        (h.variable_name or f"Histogram {i + 1}", h) for i, h in enumerate(histograms)
    ]
    if not items:
        raise ValueError("At least one HistogramResult is required.")

    n_plots = len(items)
    n_cols = max(1, min(columns, n_plots))
    n_rows = math.ceil(n_plots / n_cols)

    subplot_titles = [
        f"{label} ({hist.run_name})" if hist.run_name else label for label, hist in items
    ]
    fig = make_subplots(rows=n_rows, cols=n_cols, subplot_titles=subplot_titles)

    for idx, (label, hist) in enumerate(items):
        row = idx // n_cols + 1
        col = idx % n_cols + 1
        fig.add_trace(
            go.Bar(
                x=hist.bin_centers,
                y=hist.counts,
                width=np.diff(hist.bin_edges),
                name=label,
                marker=dict(opacity=0.78),
                showlegend=False,
            ),
            row=row,
            col=col,
        )
        if fit_results and label in fit_results:
            fit_res = fit_results[label]
            fig.add_trace(
                go.Scatter(
                    x=fit_res.x_curve,
                    y=fit_res.y_curve,
                    mode="lines",
                    name=f"{label} fit",
                    line=dict(color="#d62728", width=2.2),
                ),
                row=row,
                col=col,
            )
        fig.update_xaxes(
            title_text=_format_axis_label(hist.variable_name, hist.unit),
            exponentformat="power",
            row=row,
            col=col,
        )
        fig.update_yaxes(
            title_text="Density" if hist.is_density else "Counts",
            type="log" if log_y else "linear",
            exponentformat="power",
            row=row,
            col=col,
        )

    fig.update_layout(
        title=title or "Separate Metric Histograms",
        template=DEFAULT_TEMPLATE,
        bargap=0.0,
        height=max(420, 360 * n_rows),
        margin=dict(l=65, r=30, t=80, b=55),
    )
    return fig


def plot_multi_run_histograms(
    histograms: Mapping[str, HistogramResult],
    normalize_area: bool = False,
    overlay_mode: str = "lines",
    log_y: bool = False,
    title: str | None = None,
) -> go.Figure:
    """Compare the same metric across multiple runs on overlaid axes."""
    if not histograms:
        raise ValueError("histograms mapping cannot be empty.")

    fig = go.Figure()
    first_hist = next(iter(histograms.values()))

    for run_name, hist in histograms.items():
        y_vals = hist.counts.copy()
        if normalize_area:
            area = float(np.sum(y_vals * np.diff(hist.bin_edges)))
            if area > 0:
                y_vals = y_vals / area

        if overlay_mode == "bars":
            fig.add_trace(
                go.Bar(
                    x=hist.bin_centers,
                    y=y_vals,
                    width=np.diff(hist.bin_edges),
                    name=f"{run_name} (N={hist.num_entries})",
                    opacity=0.45,
                )
            )
        else:
            fig.add_trace(
                go.Scatter(
                    x=hist.bin_centers,
                    y=y_vals,
                    mode="lines",
                    line=dict(shape="hvh", width=2.0),
                    name=f"{run_name} (N={hist.num_entries})",
                )
            )

    y_label = "Normalized Density" if (normalize_area or first_hist.is_density) else "Counts"
    resolved_title = title or f"Multi-Run Comparison — {_format_axis_label(first_hist.variable_name)}"
    fig.update_layout(
        title=resolved_title,
        xaxis_title=_format_axis_label(first_hist.variable_name, first_hist.unit),
        xaxis=dict(exponentformat="power"),
        yaxis_title=y_label,
        yaxis_type="log" if log_y else "linear",
        yaxis=dict(exponentformat="power"),
        barmode="overlay",
        template=DEFAULT_TEMPLATE,
        margin=dict(l=65, r=30, t=70, b=55),
    )
    return fig


def plot_metric_scatter(
    features: PulseFeatures,
    x_column: str,
    y_column: str,
    color_column: str | None = None,
    mode: str = "scatter",
    selection_box: tuple[tuple[float, float], tuple[float, float]] | None = None,
    max_points: int = 20000,
    density_bins: int = 120,
    title: str | None = None,
) -> go.Figure:
    """Plot cross-metric correlation (e.g. Area vs Amplitude) as interactive WebGL scatter or 2D density."""
    df = features.active_table
    if x_column not in df.columns or y_column not in df.columns:
        raise KeyError(f"Columns '{x_column}' and '{y_column}' must exist in PulseFeatures.")

    x_vals = df[x_column].to_numpy(dtype=np.float64)
    y_vals = df[y_column].to_numpy(dtype=np.float64)
    finite = np.isfinite(x_vals) & np.isfinite(y_vals)
    x_vals = x_vals[finite]
    y_vals = y_vals[finite]

    fig = go.Figure()

    if mode == "density":
        fig.add_trace(
            go.Histogram2d(
                x=x_vals,
                y=y_vals,
                nbinsx=density_bins,
                nbinsy=density_bins,
                colorscale="Viridis",
                colorbar=dict(title="Counts"),
            )
        )
    else:
        if len(x_vals) > max_points:
            rng = np.random.default_rng(42)
            idx = np.sort(rng.choice(len(x_vals), size=max_points, replace=False))
            x_plot = x_vals[idx]
            y_plot = y_vals[idx]
            c_plot = df[color_column].to_numpy(dtype=np.float64)[finite][idx] if color_column else None
        else:
            x_plot, y_plot = x_vals, y_vals
            c_plot = df[color_column].to_numpy(dtype=np.float64)[finite] if color_column else None

        marker_cfg: dict = dict(size=4, opacity=0.55)
        if c_plot is not None:
            marker_cfg.update(
                color=c_plot,
                colorscale="Viridis",
                showscale=True,
                colorbar=dict(title=_format_axis_label(color_column, DEFAULT_FEATURE_UNITS.get(color_column, ""))),
            )

        fig.add_trace(
            go.Scattergl(
                x=x_plot,
                y=y_plot,
                mode="markers",
                name=features.run_name,
                marker=marker_cfg,
            )
        )

    if selection_box is not None:
        (x0, x1), (y0, y1) = selection_box
        fig.add_shape(
            type="rect",
            x0=x0,
            x1=x1,
            y0=y0,
            y1=y1,
            line=dict(color="#e74c3c", width=2, dash="dash"),
            fillcolor="rgba(231, 76, 60, 0.10)",
        )

    x_unit = DEFAULT_FEATURE_UNITS.get(x_column, "")
    y_unit = DEFAULT_FEATURE_UNITS.get(y_column, "")
    resolved_title = title or f"{_format_axis_label(y_column)} vs {_format_axis_label(x_column)} — {features.run_name}"
    fig.update_layout(
        title=resolved_title,
        xaxis_title=_format_axis_label(x_column, x_unit),
        xaxis=dict(exponentformat="power"),
        yaxis_title=_format_axis_label(y_column, y_unit),
        yaxis=dict(exponentformat="power"),
        template=DEFAULT_TEMPLATE,
        margin=dict(l=70, r=30, t=70, b=55),
    )
    return fig


def plot_multi_run_scatter(
    feature_collection: FeatureCollection,
    x_column: str,
    y_column: str,
    max_points_per_run: int = 5000,
    title: str | None = None,
) -> go.Figure:
    """Compare a 2D cross-metric relationship (e.g. Area vs Amplitude) across multiple runs."""
    fig = go.Figure()
    rng = np.random.default_rng(42)

    for run_name, feat in feature_collection.items():
        x_vals = feat.column(x_column, active_only=True)
        y_vals = feat.column(y_column, active_only=True)
        finite = np.isfinite(x_vals) & np.isfinite(y_vals)
        x_vals, y_vals = x_vals[finite], y_vals[finite]

        if len(x_vals) > max_points_per_run:
            idx = np.sort(rng.choice(len(x_vals), size=max_points_per_run, replace=False))
            x_vals, y_vals = x_vals[idx], y_vals[idx]

        fig.add_trace(
            go.Scattergl(
                x=x_vals,
                y=y_vals,
                mode="markers",
                name=f"{run_name} (N={feat.num_active})",
                marker=dict(size=4, opacity=0.55),
            )
        )

    x_unit = DEFAULT_FEATURE_UNITS.get(x_column, "")
    y_unit = DEFAULT_FEATURE_UNITS.get(y_column, "")
    resolved_title = title or f"Multi-Run {_format_axis_label(y_column)} vs {_format_axis_label(x_column)}"
    fig.update_layout(
        title=resolved_title,
        xaxis_title=_format_axis_label(x_column, x_unit),
        xaxis=dict(exponentformat="power"),
        yaxis_title=_format_axis_label(y_column, y_unit),
        yaxis=dict(exponentformat="power"),
        template=DEFAULT_TEMPLATE,
        margin=dict(l=70, r=30, t=70, b=55),
    )
    return fig


def plot_single_cell_calibration(
    histogram: HistogramResult,
    calibration: SingleCellCalibration,
    title: str | None = None,
) -> go.Figure:
    """Visualize a single-cell finger spectrum fit together with peak-position linearity."""
    has_peaks = len(calibration.peak_positions) >= 2
    if not has_peaks:
        return plot_histogram(
            histogram,
            fit_result=calibration.fit_result,
            show_gaussian_components=True,
            title=title or f"Single-Cell Calibration ({calibration.method})",
        )

    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.62, 0.38],
        subplot_titles=(
            f"Finger Spectrum & Multi-Gaussian Fit",
            f"Peak Linearity (1 cell = {calibration.single_cell_value:.4g} ± {calibration.single_cell_uncertainty:.2g} {calibration.unit})",
        ),
    )

    fig.add_trace(
        go.Bar(
            x=histogram.bin_centers,
            y=histogram.counts,
            width=np.diff(histogram.bin_edges),
            name="Histogram",
            marker=dict(color="rgba(31, 119, 180, 0.7)"),
        ),
        row=1,
        col=1,
    )

    if calibration.fit_result is not None:
        fig.add_trace(
            go.Scatter(
                x=calibration.fit_result.x_curve,
                y=calibration.fit_result.y_curve,
                mode="lines",
                name="Multi-Gaussian Fit",
                line=dict(color="#d62728", width=2.4),
            ),
            row=1,
            col=1,
        )

    peak_indices = np.arange(len(calibration.peak_positions), dtype=np.float64)
    peak_pos = np.asarray(calibration.peak_positions, dtype=np.float64)
    peak_err = np.asarray(calibration.peak_uncertainties, dtype=np.float64)
    line_y = calibration.pedestal_offset + peak_indices * calibration.single_cell_value

    fig.add_trace(
        go.Scatter(
            x=peak_indices,
            y=peak_pos,
            error_y=dict(type="data", array=peak_err, visible=True),
            mode="markers",
            name="Fitted Peaks",
            marker=dict(size=9, color="#1f77b4"),
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Scatter(
            x=peak_indices,
            y=line_y,
            mode="lines",
            name="Linear Calibration",
            line=dict(color="#2ca02c", width=2.0, dash="dash"),
        ),
        row=1,
        col=2,
    )

    fig.update_xaxes(title_text=_format_axis_label(histogram.variable_name, histogram.unit), exponentformat="power", row=1, col=1)
    fig.update_yaxes(title_text="Counts", exponentformat="power", row=1, col=1)
    fig.update_xaxes(title_text="Peak Index (k)", dtick=1, row=1, col=2)
    fig.update_yaxes(title_text=_format_axis_label("Peak Position", calibration.unit), exponentformat="power", row=1, col=2)

    fig.update_layout(
        title=title or f"Single-Cell Calibration — {histogram.run_name}",
        template=DEFAULT_TEMPLATE,
        bargap=0.0,
        height=460,
        margin=dict(l=65, r=30, t=80, b=55),
    )
    return fig


def plot_xy_fit(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    fit_result: FitResult | None = None,
    y_err: Sequence[float] | np.ndarray | None = None,
    x_label: str = "X",
    y_label: str = "Y",
    series_name: str = "Data",
    title: str | None = None,
    max_points: int = 15000,
) -> go.Figure:
    """Plot 1D XY scatter or parameter trend data with optional error bars and overlaid fit curve."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    err_arr = np.asarray(y_err, dtype=np.float64) if y_err is not None else None
    finite = np.isfinite(x_arr) & np.isfinite(y_arr)
    x_arr = x_arr[finite]
    y_arr = y_arr[finite]
    if err_arr is not None:
        err_arr = err_arr[finite]

    if len(x_arr) > max_points:
        rng = np.random.default_rng(42)
        idx = np.sort(rng.choice(len(x_arr), size=max_points, replace=False))
        x_plot, y_plot = x_arr[idx], y_arr[idx]
        err_plot = err_arr[idx] if err_arr is not None else None
    else:
        x_plot, y_plot, err_plot = x_arr, y_arr, err_arr

    fig = go.Figure()
    use_gl = len(x_plot) > 1000 and err_plot is None
    trace_cls = go.Scattergl if use_gl else go.Scatter
    trace_kwargs: dict = dict(
        x=x_plot,
        y=y_plot,
        mode="markers",
        name=series_name,
        marker=dict(size=7 if len(x_plot) <= 200 else 4, opacity=0.85 if len(x_plot) <= 200 else 0.55),
    )
    if err_plot is not None and np.any(np.isfinite(err_plot) & (err_plot > 0)):
        trace_kwargs["error_y"] = dict(type="data", array=np.where(np.isfinite(err_plot), err_plot, 0.0), visible=True)
    fig.add_trace(trace_cls(**trace_kwargs))

    if fit_result is not None:
        fig.add_trace(
            go.Scatter(
                x=fit_result.x_curve,
                y=fit_result.y_curve,
                mode="lines",
                name=f"Fit: {fit_result.model_name}",
                line=dict(color="#d62728", width=2.4),
            )
        )

    fig.update_layout(
        title=title or f"{y_label} vs {x_label}",
        xaxis_title=x_label,
        xaxis=dict(exponentformat="power"),
        yaxis_title=y_label,
        yaxis=dict(exponentformat="power"),
        template=DEFAULT_TEMPLATE,
        margin=dict(l=70, r=30, t=65, b=55),
    )
    return fig
