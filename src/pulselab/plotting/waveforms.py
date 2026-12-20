"""Interactive Plotly visualizations for single-run and multi-run waveforms."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import plotly.graph_objects as go

from pulselab.models.dataset import WaveformDataset
from pulselab.models.results import AverageWaveform, FitResult

DEFAULT_TEMPLATE = "plotly_white"


def _apply_common_layout(
    fig: go.Figure,
    title: str,
    xaxis_title: str,
    yaxis_title: str,
    show_legend: bool = True,
) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, x=0.01, xanchor="left", y=0.97, yanchor="top"),
        xaxis_title=xaxis_title,
        xaxis=dict(exponentformat="power"),
        yaxis_title=yaxis_title,
        yaxis=dict(exponentformat="power"),
        template=DEFAULT_TEMPLATE,
        hovermode="closest",
        showlegend=show_legend,
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
        margin=dict(l=65, r=25, t=60, b=75 if show_legend else 50),
    )
    return fig


def plot_waveforms_overlay(
    dataset: WaveformDataset,
    indices: Sequence[int] | None = None,
    max_traces: int = 30,
    thresholds_v: Sequence[float] | None = None,
    baseline_window_s: tuple[float, float] | None = None,
    integration_gate_s: tuple[float, float] | None = None,
    time_unit: str = "ns",
    title: str | None = None,
    show_legend: bool | None = None,
) -> go.Figure:
    """Plot an interactive overlay of individual waveforms with optional gates and thresholds."""
    scale = 1e9 if time_unit == "ns" else 1e6 if time_unit == "us" else 1.0
    time_scaled = dataset.time_axis_s * scale

    if indices is None:
        active_ids = dataset.active_indices
        chosen = active_ids[:max_traces]
    else:
        chosen = np.asarray(list(indices), dtype=int)[:max_traces]

    fig = go.Figure()
    for acq_id in chosen:
        fig.add_trace(
            go.Scattergl(
                x=time_scaled,
                y=dataset.voltages[acq_id],
                mode="lines",
                name=f"Acq #{int(acq_id)}",
                line=dict(width=1.1),
                opacity=0.75,
            )
        )

    if baseline_window_s is not None:
        fig.add_vrect(
            x0=baseline_window_s[0] * scale,
            x1=baseline_window_s[1] * scale,
            fillcolor="rgba(100, 149, 237, 0.14)",
            line_width=1,
            line_dash="dot",
            annotation_text="Baseline",
            annotation_position="top left",
        )

    if integration_gate_s is not None:
        fig.add_vrect(
            x0=integration_gate_s[0] * scale,
            x1=integration_gate_s[1] * scale,
            fillcolor="rgba(46, 204, 113, 0.14)",
            line_width=1,
            line_dash="dash",
            annotation_text="Integration gate",
            annotation_position="top right",
        )

    if thresholds_v is not None:
        for idx, thr in enumerate(thresholds_v, start=1):
            fig.add_hline(
                y=thr,
                line_dash="dash",
                line_color="#e74c3c",
                annotation_text=f"Threshold {idx}: {thr:.4g} {dataset.metadata.vertical_unit}",
                annotation_position="bottom right",
            )

    effective_legend = (len(chosen) <= 8) if show_legend is None else bool(show_legend)
    resolved_title = title or f"Waveforms — {dataset.run_name} (showing {len(chosen)}/{dataset.num_active_acquisitions})"
    return _apply_common_layout(
        fig,
        title=resolved_title,
        xaxis_title=f"Time [{time_unit}]",
        yaxis_title=f"Voltage [{dataset.metadata.vertical_unit}]",
        show_legend=effective_legend,
    )


def plot_average_waveform(
    average_waveform: AverageWaveform,
    show_std_band: bool = True,
    fit_result: FitResult | None = None,
    integration_gate_s: tuple[float, float] | None = None,
    time_unit: str = "ns",
    title: str | None = None,
) -> go.Figure:
    """Plot an AverageWaveform with optional ±1σ band and overlaid fit curve."""
    scale = 1e9 if time_unit == "ns" else 1e6 if time_unit == "us" else 1.0
    time_scaled = average_waveform.time_axis_s * scale
    mean_v = average_waveform.mean_voltage_v
    std_v = average_waveform.std_voltage_v

    fig = go.Figure()

    if show_std_band and np.any(std_v > 0):
        fig.add_trace(
            go.Scatter(
                x=np.concatenate([time_scaled, time_scaled[::-1]]),
                y=np.concatenate([mean_v + std_v, (mean_v - std_v)[::-1]]),
                fill="toself",
                fillcolor="rgba(31, 119, 180, 0.18)",
                line=dict(color="rgba(255,255,255,0)"),
                hoverinfo="skip",
                name="±1σ band",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=time_scaled,
            y=mean_v,
            mode="lines",
            name=f"Mean (N={average_waveform.num_waveforms_averaged})",
            line=dict(width=2.2, color="#1f77b4"),
        )
    )

    if fit_result is not None:
        fig.add_trace(
            go.Scatter(
                x=fit_result.x_curve * scale,
                y=fit_result.y_curve,
                mode="lines",
                name=f"Fit ({fit_result.model_name})",
                line=dict(width=2.2, dash="dash", color="#d62728"),
            )
        )

    if integration_gate_s is not None:
        fig.add_vrect(
            x0=integration_gate_s[0] * scale,
            x1=integration_gate_s[1] * scale,
            fillcolor="rgba(46, 204, 113, 0.14)",
            line_width=1,
            line_dash="dash",
            annotation_text="Integration gate",
        )

    resolved_title = title or f"Average Waveform — {average_waveform.run_name}"
    return _apply_common_layout(
        fig,
        title=resolved_title,
        xaxis_title=f"Time [{time_unit}]",
        yaxis_title=f"Voltage [{average_waveform.vertical_unit}]",
    )


def plot_multi_run_average_waveforms(
    average_waveforms: Mapping[str, AverageWaveform],
    normalize_peak: bool = False,
    time_unit: str = "ns",
    title: str | None = None,
) -> go.Figure:
    """Compare average waveforms from multiple runs on the same interactive axes."""
    scale = 1e9 if time_unit == "ns" else 1e6 if time_unit == "us" else 1.0
    fig = go.Figure()

    for run_name, avg in average_waveforms.items():
        y_vals = avg.mean_voltage_v.copy()
        if normalize_peak:
            peak = float(np.max(np.abs(y_vals)))
            if peak > 0:
                y_vals = y_vals / peak
        fig.add_trace(
            go.Scatter(
                x=avg.time_axis_s * scale,
                y=y_vals,
                mode="lines",
                name=f"{run_name} (N={avg.num_waveforms_averaged})",
                line=dict(width=2.0),
            )
        )

    yaxis_label = "Normalized Voltage [a.u.]" if normalize_peak else "Voltage [V]"
    resolved_title = title or "Multi-Run Average Waveform Comparison"
    return _apply_common_layout(
        fig,
        title=resolved_title,
        xaxis_title=f"Time [{time_unit}]",
        yaxis_title=yaxis_label,
    )


def plot_persistence_map(
    dataset: WaveformDataset,
    time_bins: int = 250,
    voltage_bins: int = 120,
    log_color: bool = True,
    time_unit: str = "ns",
    title: str | None = None,
) -> go.Figure:
    """Plot an oscilloscope-style 2D persistence density map over all active waveforms."""
    scale = 1e9 if time_unit == "ns" else 1e6 if time_unit == "us" else 1.0
    active_v = dataset.active_voltages
    num_wfms, rec_len = active_v.shape
    time_grid = np.broadcast_to(dataset.time_axis_s * scale, (num_wfms, rec_len)).ravel()
    volt_flat = active_v.ravel()

    hist2d, x_edges, y_edges = np.histogram2d(time_grid, volt_flat, bins=[time_bins, voltage_bins])
    z_values = np.log10(hist2d.T + 1.0) if log_color else hist2d.T

    fig = go.Figure(
        data=go.Heatmap(
            x=0.5 * (x_edges[:-1] + x_edges[1:]),
            y=0.5 * (y_edges[:-1] + y_edges[1:]),
            z=z_values,
            colorscale="Viridis",
            colorbar=dict(title="log10(hits + 1)" if log_color else "Hits"),
        )
    )
    resolved_title = title or f"Persistence Map — {dataset.run_name} (N={num_wfms})"
    return _apply_common_layout(
        fig,
        title=resolved_title,
        xaxis_title=f"Time [{time_unit}]",
        yaxis_title=f"Voltage [{dataset.metadata.vertical_unit}]",
    )
