"""Modular, extensible Output / Trend / Overlay plotting engine & inspector builder for PulseLab Studio.

Designed so future publication-grade plotting features (custom colormaps, annotations,
paper presets, font/tick controls, multi-panel exports) can be plugged in cleanly without
bloating ``pipeline.py`` or ``layout.py``.
"""

from __future__ import annotations

import math
from typing import Any

import dash_mantine_components as dmc
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import pulselab as pl
from pulselab_studio.models import AnalysisTab, BlockExecutionResult, PipelineBlock, StudioSession, TabVariable
from pulselab_studio.ui_prefabs import (
    BINS_ACTIVE_STYLE,
    BINS_DEFAULT,
    BINS_INACTIVE_STYLE,
    BINS_INPUT_STEP,
    BINS_SLIDER_MAX,
    BINS_SLIDER_MIN,
    BINS_SLIDER_STEP,
    prefab_bins_slider_input,
    prefab_card_section,
    prefab_segmented,
    prefab_switch,
    snap_bins_to_slider,
)


def build_bins_control(
    param_key: str,
    current_val: Any,
    label: str = "Bins",
    default_val: int = BINS_DEFAULT,
    slider_min: int = BINS_SLIDER_MIN,
    slider_max: int = BINS_SLIDER_MAX,
) -> Any:
    """Delegate to the centralized ``prefab_bins_slider_input`` control prefab."""
    return prefab_bins_slider_input(
        param_key,
        current_val,
        label=label,
        default_val=default_val,
        slider_min=slider_min,
        slider_max=slider_max,
        slider_step=BINS_SLIDER_STEP,
        input_step=BINS_INPUT_STEP,
    )


# ---------------------------------------------------------------------------
# Extensible Registries (Color Palettes, Normalization, Histogram & Legend Styles)
# ---------------------------------------------------------------------------

OUTPUT_COLOR_PALETTES: dict[str, dict[str, Any]] = {
    "default": {
        "label": "Studio Default",
        "kind": "discrete",
        "colors": [
            "#4dabf7",
            "#ff922b",
            "#51cf66",
            "#cc5de8",
            "#ff6b6b",
            "#20c997",
            "#fcc419",
            "#748ffc",
            "#f06595",
            "#94d82d",
        ],
    },
    "temperature_blue_red": {
        "label": "Temperature (Cold Blue → Hot Red)",
        "kind": "continuous",
        "stops": [
            (0.00, (37, 99, 235)),   # Deep cold blue
            (0.28, (56, 189, 248)),  # Cool cyan-blue
            (0.50, (226, 232, 240)), # Neutral pale slate
            (0.74, (251, 146, 60)),  # Warm orange
            (1.00, (220, 38, 38)),   # Hot red
        ],
    },
    "paper_okabe_ito": {
        "label": "Paper Colorblind-Safe (Okabe–Ito)",
        "kind": "discrete",
        "colors": [
            "#0072B2",
            "#D55E00",
            "#009E73",
            "#CC79A7",
            "#E69F00",
            "#56B4E9",
            "#F0E442",
            "#333333",
        ],
    },
    "viridis": {
        "label": "Viridis (Perceptual)",
        "kind": "continuous",
        "stops": [
            (0.00, (68, 1, 84)),
            (0.25, (59, 82, 139)),
            (0.50, (33, 145, 140)),
            (0.75, (94, 201, 98)),
            (1.00, (253, 231, 37)),
        ],
    },
    "plasma": {
        "label": "Plasma (Perceptual)",
        "kind": "continuous",
        "stops": [
            (0.00, (13, 8, 135)),
            (0.25, (126, 3, 168)),
            (0.50, (204, 71, 120)),
            (0.75, (248, 149, 64)),
            (1.00, (240, 249, 33)),
        ],
    },
    "grayscale": {
        "label": "Monochrome / Print Grayscale",
        "kind": "continuous",
        "stops": [
            (0.00, (35, 39, 47)),
            (0.50, (122, 130, 146)),
            (1.00, (212, 218, 228)),
        ],
    },
}

OUTPUT_NORM_OPTIONS: list[dict[str, str]] = [
    {"value": "none", "label": "Raw"},
    {"value": "density", "label": "Density (Area=1)"},
    {"value": "peak", "label": "Peak = 1"},
]

OUTPUT_HIST_STYLE_OPTIONS: list[dict[str, str]] = [
    {"value": "step", "label": "Step"},
    {"value": "filled", "label": "Filled"},
    {"value": "bars", "label": "Bars"},
]

OUTPUT_LEGEND_OPTIONS: list[dict[str, str]] = [
    {"value": "bottom", "label": "Bottom (horizontal)"},
    {"value": "top_right", "label": "Top-right (inside)"},
    {"value": "right", "label": "Right (outside)"},
    {"value": "none", "label": "Hidden"},
]


def _opt_float(raw: Any) -> float | None:
    if raw is None or raw == "":
        return None
    try:
        v = float(raw)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _hex_to_rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    if len(h) == 6:
        r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
        return f"rgba({r}, {g}, {b}, {max(0.0, min(1.0, alpha)):.3f})"
    return hex_color


def _interp_stops(stops: list[tuple[float, tuple[int, int, int]]], t: float) -> str:
    u = max(0.0, min(1.0, float(t)))
    for i in range(len(stops) - 1):
        t0, c0 = stops[i]
        t1, c1 = stops[i + 1]
        if u <= t1 or i == len(stops) - 2:
            span = max(t1 - t0, 1e-12)
            frac = max(0.0, min(1.0, (u - t0) / span))
            r = int(round(c0[0] + frac * (c1[0] - c0[0])))
            g = int(round(c0[1] + frac * (c1[1] - c0[1])))
            b = int(round(c0[2] + frac * (c1[2] - c0[2])))
            return f"#{r:02x}{g:02x}{b:02x}"
    r, g, b = stops[-1][1]
    return f"#{r:02x}{g:02x}{b:02x}"


def sample_palette_colors(
    palette_key: str,
    count: int,
    values: list[float | None] | None = None,
) -> list[str]:
    """Return ``count`` hex colors from ``palette_key``, optionally mapped by numeric ``values``."""
    if count <= 0:
        return []
    spec = OUTPUT_COLOR_PALETTES.get(palette_key) or OUTPUT_COLOR_PALETTES["default"]
    if spec["kind"] == "discrete":
        cols: list[str] = spec["colors"]
        return [cols[i % len(cols)] for i in range(count)]

    stops = spec["stops"]
    if values and len(values) == count:
        finite = [v for v in values if v is not None and math.isfinite(v)]
        if len(finite) >= 2 and max(finite) > min(finite):
            lo, hi = min(finite), max(finite)
            out: list[str] = []
            for idx, v in enumerate(values):
                if v is not None and math.isfinite(v):
                    t = (v - lo) / (hi - lo)
                else:
                    t = idx / max(1, count - 1)
                out.append(_interp_stops(stops, t))
            return out
    if count == 1:
        return [_interp_stops(stops, 0.15)]
    return [_interp_stops(stops, i / (count - 1)) for i in range(count)]


def _extract_run_color_values(
    session: StudioSession,
    run_names: list[str | None],
    color_by: str = "auto",
) -> list[float | None] | None:
    """Resolve numeric physical values (e.g. temperature / resistance) for continuous palettes."""
    if color_by == "order":
        return None
    if color_by == "auto":
        preferred = ("temperature_c", "temperature_k", "resistance_ohm", "voltage_v", "energy_kev")
        chosen_col = None
        for col in preferred:
            vals = [_opt_float(session.run_metadata.get(rn or "", {}).get(col)) for rn in run_names]
            if sum(v is not None for v in vals) >= 2:
                chosen_col = col
                break
        if chosen_col is None:
            return None
        return [_opt_float(session.run_metadata.get(rn or "", {}).get(chosen_col)) for rn in run_names]

    return [_opt_float(session.run_metadata.get(rn or "", {}).get(color_by)) for rn in run_names]


def resolve_overlay_norm_mode(params: dict[str, Any]) -> str:
    """Resolve normalization mode with full backward compatibility for legacy ``overlay_normalize`` bool."""
    explicit = params.get("overlay_norm_mode")
    if explicit in ("none", "density", "peak"):
        return str(explicit)
    return "density" if bool(params.get("overlay_normalize", False)) else "none"


def compute_fit_overlay_scale(
    fr: pl.FitResult,
    norm_mode: str,
    fit_hist_meta: dict[str, Any] | None = None,
    paired_hist: dict[str, float] | None = None,
    auto_match_hist: bool = True,
) -> float:
    """Compute exact multiplicative y-scale so a fitted curve matches an overlaid histogram/normalization.

    Never refits or distorts the fitted parameters — purely transforms the vertical axis
    between bin-width / density / peak-normalized representations.
    """
    y_curve = np.asarray(fr.y_curve, dtype=np.float64)
    if y_curve.size == 0:
        return 1.0

    # Estimate original bin width used during the fit
    fit_bw = _opt_float((fit_hist_meta or {}).get("bin_width"))
    if fit_bw is None and len(fr.x_fit) >= 2:
        diffs = np.diff(np.sort(np.asarray(fr.x_fit, dtype=np.float64)))
        pos_diffs = diffs[diffs > 0]
        if pos_diffs.size > 0:
            fit_bw = float(np.median(pos_diffs))

    fit_total = _opt_float((fit_hist_meta or {}).get("total_counts"))

    if norm_mode == "none":
        if auto_match_hist and paired_hist is not None and fit_bw is not None and fit_bw > 0:
            plot_bw = paired_hist.get("bin_width")
            if plot_bw is not None and plot_bw > 0:
                return float(plot_bw / fit_bw)
        return 1.0

    if norm_mode == "density":
        total_n = fit_total
        if (total_n is None or total_n <= 0) and paired_hist is not None:
            total_n = paired_hist.get("total_counts")
        if total_n is not None and total_n > 0 and fit_bw is not None and fit_bw > 0:
            return float(1.0 / (total_n * fit_bw))
        area = float(np.trapezoid(np.maximum(y_curve, 0.0), np.asarray(fr.x_curve, dtype=np.float64)))
        if area > 0 and math.isfinite(area):
            return float(1.0 / area)
        return 1.0

    if norm_mode == "peak":
        if auto_match_hist and paired_hist is not None:
            hist_max = paired_hist.get("max_count")
            plot_bw = paired_hist.get("bin_width")
            if hist_max is not None and hist_max > 0:
                bw_ratio = (plot_bw / fit_bw) if (plot_bw and fit_bw and fit_bw > 0) else 1.0
                return float(bw_ratio / hist_max)
        pk = float(np.max(np.abs(y_curve)))
        return float(1.0 / pk) if pk > 0 else 1.0

    return 1.0


def apply_output_plot_styling(
    fig: go.Figure,
    params: dict[str, Any],
    *,
    default_title: str,
    default_x: str,
    default_y: str,
    default_y2: str = "",
    dual_y: bool = False,
) -> None:
    """Apply unified axis ranges, log scales, titles, legend position, grid, and publication framing."""
    title_txt = str(params.get("plot_title") or "").strip() or default_title
    x_title = str(params.get("x_label") or "").strip() or default_x
    y_title = str(params.get("y_label") or "").strip() or default_y
    y2_title = str(params.get("y2_label") or "").strip() or default_y2

    log_x = bool(params.get("log_x", False))
    log_y = bool(params.get("log_y", False))
    show_grid = bool(params.get("show_grid", True))
    pub_frame = bool(params.get("pub_frame", False))
    legend_pos = str(params.get("legend_pos") or "bottom")

    x_min = _opt_float(params.get("x_min"))
    x_max = _opt_float(params.get("x_max"))
    y_min = _opt_float(params.get("y_min"))
    y_max = _opt_float(params.get("y_max"))

    # Resolve partial axis limits against actual trace data bounds when only one side is given
    def _trace_extrema(axis: str) -> tuple[float | None, float | None]:
        vals: list[float] = []
        for tr in fig.data:
            raw = getattr(tr, axis, None)
            if raw is None:
                continue
            try:
                arr = np.asarray(raw, dtype=np.float64)
                arr = arr[np.isfinite(arr)]
                if (axis == "x" and log_x) or (axis == "y" and log_y):
                    arr = arr[arr > 0]
                if arr.size > 0:
                    vals.append(float(np.min(arr)))
                    vals.append(float(np.max(arr)))
            except (TypeError, ValueError):
                continue
        if not vals:
            return None, None
        return min(vals), max(vals)

    x_range: list[float] | None = None
    if x_min is not None or x_max is not None:
        d_lo, d_hi = _trace_extrema("x")
        lo = x_min if x_min is not None else d_lo
        hi = x_max if x_max is not None else d_hi
        if lo is not None and hi is not None and hi > lo:
            if log_x and lo > 0 and hi > 0:
                x_range = [math.log10(lo), math.log10(hi)]
            elif not log_x:
                x_range = [lo, hi]

    y_range: list[float] | None = None
    if y_min is not None or y_max is not None:
        d_lo, d_hi = _trace_extrema("y")
        lo = y_min if y_min is not None else d_lo
        hi = y_max if y_max is not None else d_hi
        if lo is not None and hi is not None and hi > lo:
            if log_y and lo > 0 and hi > 0:
                y_range = [math.log10(lo), math.log10(hi)]
            elif not log_y:
                y_range = [lo, hi]

    show_legend = legend_pos != "none"
    if legend_pos == "top_right":
        legend_cfg: dict[str, Any] = {
            "orientation": "v",
            "yanchor": "top",
            "y": 0.98,
            "xanchor": "right",
            "x": 0.98,
        }
        margins = {"l": 65, "r": 55 if dual_y else 25, "t": 50, "b": 58}
    elif legend_pos == "right":
        legend_cfg = {
            "orientation": "v",
            "yanchor": "top",
            "y": 1.0,
            "xanchor": "left",
            "x": 1.02 if not dual_y else 1.12,
        }
        margins = {"l": 65, "r": 140, "t": 50, "b": 58}
    elif legend_pos == "none":
        legend_cfg = {}
        margins = {"l": 65, "r": 55 if dual_y else 25, "t": 50, "b": 58}
    else:
        legend_cfg = {
            "orientation": "h",
            "yanchor": "top",
            "y": -0.26,
            "xanchor": "center",
            "x": 0.5,
        }
        margins = {"l": 65, "r": 55 if dual_y else 25, "t": 50, "b": 86}

    axis_frame = (
        {"showline": True, "mirror": True, "ticks": "inside", "linewidth": 1.2}
        if pub_frame
        else {"showline": False, "mirror": False, "ticks": ""}
    )
    x_cfg: dict[str, Any] = {
        "title_text": x_title,
        "title_standoff": 10,
        "automargin": True,
        "exponentformat": "power",
        "type": "log" if log_x else "linear",
        "showgrid": show_grid,
        **axis_frame,
    }
    if x_range is not None:
        x_cfg["range"] = x_range

    y_cfg: dict[str, Any] = {
        "title_text": y_title,
        "automargin": True,
        "exponentformat": "power",
        "type": "log" if log_y else "linear",
        "showgrid": show_grid,
        **axis_frame,
    }
    if y_range is not None:
        y_cfg["range"] = y_range

    fig.update_layout(
        title=title_txt,
        template="plotly_white",
        height=372,
        showlegend=show_legend,
        legend=legend_cfg,
        margin=margins,
    )
    if dual_y:
        fig.update_xaxes(**x_cfg)
        fig.update_yaxes(**y_cfg, secondary_y=False)
        fig.update_yaxes(
            title_text=y2_title,
            exponentformat="power",
            showgrid=False,
            **axis_frame,
            secondary_y=True,
        )
    else:
        fig.update_xaxes(**x_cfg)
        fig.update_yaxes(**y_cfg)


# ---------------------------------------------------------------------------
# Overlay Renderer (with exact Fit-to-Histogram scale adaptation & palettes)
# ---------------------------------------------------------------------------


def render_output_overlay(
    session: StudioSession,
    blk: PipelineBlock,
    source_vars: list[TabVariable],
    df_all: pd.DataFrame,
    get_preview_avg: Any,
) -> tuple[BlockExecutionResult, pd.DataFrame | None, str, str]:
    """Render Output Overlay plot with automatic fit-to-histogram scale matching and styling."""
    p = blk.params
    src_names = ", ".join(v.name for v in source_vars)
    ov_metric = str(p.get("overlay_metric") or "area_vs")
    ov_bins = max(10, min(50000, int(p.get("overlay_bins") or BINS_DEFAULT)))
    norm_mode = resolve_overlay_norm_mode(p)
    hist_style = str(p.get("overlay_hist_style") or "step")
    auto_match_fit = bool(p.get("overlay_match_fit_scale", True))
    show_fit_data = bool(p.get("overlay_show_fit_data", False))
    line_width = max(0.6, min(6.0, float(p.get("line_width") or 2.0)))
    opacity = max(0.15, min(1.0, float(p.get("trace_opacity") or 0.90)))
    palette_key = str(p.get("color_palette") or "default")
    color_by = str(p.get("color_by") or "auto")
    x_min = _opt_float(p.get("x_min"))
    x_max = _opt_float(p.get("x_max"))

    has_wfm_ns = any(v.kind in ("average_waveforms", "runs") for v in source_vars)
    has_features = any(v.kind == "features" for v in source_vars)

    # Pass 1: Build raw trace descriptors & record histogram bin widths for fit scale matching
    trace_specs: list[dict[str, Any]] = []
    hist_refs_by_run: dict[str, dict[str, float]] = {}
    all_hist_refs: list[dict[str, float]] = []
    x_title, y_title = "X", "Y"

    # First collect histogram / waveform / run traces so fits can pair with them cleanly
    for var in source_vars:
        if var.kind == "features":
            fc: pl.FeatureCollection = var.value
            for rn, ft in fc.items():
                if ov_metric in ft.feature_columns and ft.num_active > 0:
                    val_range: tuple[float, float] | None = None
                    if x_min is not None or x_max is not None:
                        raw_col = ft.column(ov_metric, active_only=True)
                        fin_col = raw_col[np.isfinite(raw_col)]
                        if fin_col.size > 0:
                            lo_r = x_min if x_min is not None else float(np.min(fin_col))
                            hi_r = x_max if x_max is not None else float(np.max(fin_col))
                            if hi_r > lo_r:
                                val_range = (lo_r, hi_r)
                    h = pl.compute_feature_histogram(ft, ov_metric, bins=ov_bins, value_range=val_range)
                    bw = float(h.bin_edges[1] - h.bin_edges[0]) if len(h.bin_edges) >= 2 else 1.0
                    total_c = float(np.sum(h.counts))
                    max_c = float(np.max(h.counts)) if len(h.counts) else 0.0
                    ref_info = {"bin_width": bw, "total_counts": total_c, "max_count": max_c}
                    hist_refs_by_run[rn] = ref_info
                    all_hist_refs.append(ref_info)

                    y_v = h.counts.astype(np.float64, copy=True)
                    if norm_mode == "density":
                        denom = total_c * bw
                        if denom > 0:
                            y_v = y_v / denom
                    elif norm_mode == "peak":
                        if max_c > 0:
                            y_v = y_v / max_c

                    trace_specs.append(
                        {
                            "kind": "hist",
                            "run_name": rn,
                            "x": h.bin_centers,
                            "y": y_v,
                            "name": f"{var.name}:{rn}",
                        }
                    )
                    x_title = ov_metric
                    y_title = (
                        "Probability Density"
                        if norm_mode == "density"
                        else ("Normalized Counts (Peak = 1)" if norm_mode == "peak" else "Counts")
                    )

        elif var.kind == "average_waveforms":
            for rn, avg in var.value.items():
                yv = avg.mean_voltage_v.astype(np.float64, copy=True)
                if norm_mode == "peak":
                    pk = float(np.max(np.abs(yv)))
                    if pk > 0:
                        yv = yv / pk
                elif norm_mode == "density":
                    area = float(np.trapezoid(np.abs(yv), avg.time_axis_s * 1e9))
                    if area > 0:
                        yv = yv / area
                trace_specs.append(
                    {
                        "kind": "curve",
                        "run_name": rn,
                        "x": avg.time_axis_s * 1e9,
                        "y": yv,
                        "name": f"{var.name}:{rn}",
                    }
                )
                x_title = "Time [ns]"
                y_title = (
                    "Normalized Voltage (Peak = 1)"
                    if norm_mode == "peak"
                    else ("Normalized Area" if norm_mode == "density" else "Voltage [V]")
                )

        elif var.kind == "runs":
            for rn, ds in var.value.items():
                avg = get_preview_avg(session, ds)
                yv = avg.mean_voltage_v.astype(np.float64, copy=True)
                if norm_mode == "peak":
                    pk = float(np.max(np.abs(yv)))
                    if pk > 0:
                        yv = yv / pk
                elif norm_mode == "density":
                    area = float(np.trapezoid(np.abs(yv), avg.time_axis_s * 1e9))
                    if area > 0:
                        yv = yv / area
                trace_specs.append(
                    {
                        "kind": "curve",
                        "run_name": rn,
                        "x": avg.time_axis_s * 1e9,
                        "y": yv,
                        "name": f"{var.name}:{rn} (avg)",
                    }
                )
                x_title = "Time [ns]"
                y_title = (
                    "Normalized Voltage (Peak = 1)"
                    if norm_mode == "peak"
                    else ("Normalized Area" if norm_mode == "density" else "Voltage [V]")
                )

    # Pass 2: Add fit / fit_collection / calibration_collection / light_yield curves with exact scale matching!
    def _pair_hist_for_run(rn: str | None) -> dict[str, float] | None:
        if rn and rn in hist_refs_by_run:
            return hist_refs_by_run[rn]
        if len(all_hist_refs) == 1:
            return all_hist_refs[0]
        return None

    for var in source_vars:
        vmeta = var.metadata if isinstance(var.metadata, dict) else {}
        is_wfm_fit = vmeta.get("source_type") == "average_waveform"
        x_scale = 1e9 if (is_wfm_fit and has_wfm_ns) else 1.0

        if var.kind == "fit":
            fr: pl.FitResult = var.value
            rn = str(vmeta.get("run_name") or "") or None
            fit_hmeta = (
                {
                    "bin_width": vmeta.get("hist_bin_width"),
                    "total_counts": vmeta.get("hist_total_counts"),
                    "max_count": vmeta.get("hist_max_count"),
                }
                if vmeta.get("source_type") == "histogram"
                else None
            )
            paired = _pair_hist_for_run(rn) if (has_features and not is_wfm_fit) else None
            y_scale = (
                compute_fit_overlay_scale(
                    fr,
                    norm_mode=norm_mode,
                    fit_hist_meta=fit_hmeta,
                    paired_hist=paired,
                    auto_match_hist=auto_match_fit,
                )
                if not is_wfm_fit
                else (
                    (1.0 / float(np.max(np.abs(fr.y_curve))))
                    if (norm_mode == "peak" and len(fr.y_curve) and np.max(np.abs(fr.y_curve)) > 0)
                    else 1.0
                )
            )
            if show_fit_data:
                trace_specs.append(
                    {
                        "kind": "fit_data",
                        "run_name": rn,
                        "x": np.asarray(fr.x_fit, dtype=np.float64) * x_scale,
                        "y": np.asarray(fr.y_fit, dtype=np.float64) * y_scale,
                        "name": f"{var.name} data",
                    }
                )
            trace_specs.append(
                {
                    "kind": "fit_curve",
                    "run_name": rn,
                    "x": np.asarray(fr.x_curve, dtype=np.float64) * x_scale,
                    "y": np.asarray(fr.y_curve, dtype=np.float64) * y_scale,
                    "name": f"{var.name} ({fr.model_name})",
                }
            )
            if not has_features and not has_wfm_ns:
                x_title = str(vmeta.get("metric") or ("Time [ns]" if is_wfm_fit else "X"))
                y_title = "Density" if norm_mode == "density" else ("Normalized" if norm_mode == "peak" else "Y")

        elif var.kind == "fit_collection":
            hist_info_map = vmeta.get("hist_info") if isinstance(vmeta.get("hist_info"), dict) else {}
            for rn, fr in var.value.items():
                fit_hmeta = hist_info_map.get(rn) if isinstance(hist_info_map.get(rn), dict) else None
                paired = _pair_hist_for_run(rn) if (has_features and not is_wfm_fit) else None
                y_scale = (
                    compute_fit_overlay_scale(
                        fr,
                        norm_mode=norm_mode,
                        fit_hist_meta=fit_hmeta,
                        paired_hist=paired,
                        auto_match_hist=auto_match_fit,
                    )
                    if not is_wfm_fit
                    else (
                        (1.0 / float(np.max(np.abs(fr.y_curve))))
                        if (norm_mode == "peak" and len(fr.y_curve) and np.max(np.abs(fr.y_curve)) > 0)
                        else 1.0
                    )
                )
                if show_fit_data:
                    trace_specs.append(
                        {
                            "kind": "fit_data",
                            "run_name": rn,
                            "x": np.asarray(fr.x_fit, dtype=np.float64) * x_scale,
                            "y": np.asarray(fr.y_fit, dtype=np.float64) * y_scale,
                            "name": f"{var.name}:{rn} data",
                        }
                    )
                trace_specs.append(
                    {
                        "kind": "fit_curve",
                        "run_name": rn,
                        "x": np.asarray(fr.x_curve, dtype=np.float64) * x_scale,
                        "y": np.asarray(fr.y_curve, dtype=np.float64) * y_scale,
                        "name": f"{var.name}:{rn}",
                    }
                )
            if not has_features and not has_wfm_ns:
                x_title = str(vmeta.get("metric") or ("Time [ns]" if is_wfm_fit else "X"))
                y_title = "Density" if norm_mode == "density" else ("Normalized" if norm_mode == "peak" else "Y")

    if not trace_specs:
        raise ValueError(f"Selected variables [{src_names}] have no plottable curves for Overlay mode.")

    # Assign cohesive colors from selected palette (supporting temperature-ordered continuous scales!)
    run_keys = [ts.get("run_name") for ts in trace_specs]
    color_vals = _extract_run_color_values(session, run_keys, color_by=color_by)
    colors = sample_palette_colors(palette_key, len(trace_specs), values=color_vals)

    fig = go.Figure()
    for ts, col_hex in zip(trace_specs, colors):
        tkind = ts["kind"]
        if tkind == "hist":
            if hist_style == "bars":
                fig.add_trace(
                    go.Bar(
                        x=ts["x"],
                        y=ts["y"],
                        name=ts["name"],
                        marker={"color": col_hex, "opacity": opacity * 0.72},
                    )
                )
            elif hist_style == "filled":
                fig.add_trace(
                    go.Scatter(
                        x=ts["x"],
                        y=ts["y"],
                        mode="lines",
                        name=ts["name"],
                        line={"shape": "hvh", "width": line_width, "color": col_hex},
                        fill="tozeroy",
                        fillcolor=_hex_to_rgba(col_hex, min(0.35, opacity * 0.35)),
                        opacity=opacity,
                    )
                )
            else:
                fig.add_trace(
                    go.Scatter(
                        x=ts["x"],
                        y=ts["y"],
                        mode="lines",
                        name=ts["name"],
                        line={"shape": "hvh", "width": line_width, "color": col_hex},
                        opacity=opacity,
                    )
                )
        elif tkind == "fit_data":
            fig.add_trace(
                go.Scatter(
                    x=ts["x"],
                    y=ts["y"],
                    mode="markers",
                    name=ts["name"],
                    marker={"size": 4.5, "color": col_hex, "opacity": min(0.75, opacity)},
                )
            )
        elif tkind == "fit_curve":
            fig.add_trace(
                go.Scatter(
                    x=ts["x"],
                    y=ts["y"],
                    mode="lines",
                    name=ts["name"],
                    line={"width": max(line_width, 2.2), "color": col_hex},
                    opacity=min(1.0, opacity + 0.08),
                )
            )
        else:
            fig.add_trace(
                go.Scatter(
                    x=ts["x"],
                    y=ts["y"],
                    mode="lines",
                    name=ts["name"],
                    line={"width": line_width, "color": col_hex},
                    opacity=opacity,
                )
            )

    if hist_style == "bars":
        fig.update_layout(barmode="overlay")

    apply_output_plot_styling(
        fig,
        p,
        default_title=f"Comparison Overlay — {src_names}",
        default_x=x_title,
        default_y=y_title,
        dual_y=False,
    )
    summary = f"Overlay ({len(trace_specs)} trace(s))"
    op_desc = f"Overlaid {len(trace_specs)} curve(s) from [{src_names}]."
    return (
        BlockExecutionResult(
            figure=fig,
            summary_text=op_desc,
            metadata={"output_mode": "overlay", "source_vars": [v.name for v in source_vars]},
        ),
        df_all if not df_all.empty else None,
        summary,
        op_desc,
    )


# ---------------------------------------------------------------------------
# Contextual, Collapsible Inspector Controls for Output Block
# ---------------------------------------------------------------------------


def build_output_inspector_controls(
    session: StudioSession,
    tab: AnalysisTab,
    blk: PipelineBlock,
    avail_vars: list[TabVariable],
    src_vars: list[TabVariable],
    param_opts: list[dict[str, str]],
    metric_opts: list[str],
) -> list[Any]:
    """Build modular, context-aware Settings controls for the Output block."""
    p = blk.params
    omode = p.get("output_mode", "table")
    src_kinds = {v.kind for v in src_vars}

    all_var_opts = [
        {
            "value": v.name,
            "label": f"{v.name} [{v.kind}]"
            + (
                f" ({session.tabs[v.producer_tab_id].title})"
                if v.producer_tab_id != tab.tab_id and v.producer_tab_id in session.tabs
                else ""
            ),
        }
        for v in avail_vars
    ]

    paper_enabled = bool(p.get("paper_mode_enabled", False))
    paper_card_fit = str(p.get("paper_card_fit") or "fit_width")
    if paper_card_fit not in ("fit_width", "fit_height", "compact", "actual"):
        paper_card_fit = "fit_width"

    controls: list[Any] = [
        dmc.Group(
            [
                dmc.Button(
                    "Open Figure Composer",
                    id={"type": "btn-open-figure-studio", "block_id": blk.block_id, "src": "inspector"},
                    size="xs",
                    color="indigo",
                    variant="filled",
                    style={"flex": 1},
                ),
            ],
            gap=4,
        ),
        prefab_switch(
            {"type": "param-switch-instant", "key": "paper_mode_enabled"},
            label="Show Figure Composer preview on card",
            checked=paper_enabled,
        ),
    ]
    if paper_enabled:
        controls.append(
            prefab_card_section(
                [
                    dmc.Text("Figure Composer Card Display", size="xs", fw=600),
                    prefab_segmented(
                        {"type": "param-instant", "key": "paper_card_fit"},
                        value=paper_card_fit,
                        data=[
                            {"value": "fit_width", "label": "Fit Width"},
                            {"value": "fit_height", "label": "Fit Height"},
                            {"value": "compact", "label": "Compact"},
                            {"value": "actual", "label": "Actual"},
                        ],
                    ),
                    prefab_switch(
                        {"type": "param-switch-instant", "key": "paper_card_full_width"},
                        label="Span full canvas width (in 2-Col view)",
                        checked=bool(p.get("paper_card_full_width", True)),
                    ),
                ],
                gap=6,
            )
        )
    controls.extend(
        [
            dmc.Divider(),
            dmc.SegmentedControl(
                id={"type": "param-instant", "key": "output_mode"},
                value=omode,
                size="xs",
                data=[
                    {"value": "table", "label": "Table"},
                    {"value": "trend", "label": "Trend Plot"},
                    {"value": "overlay", "label": "Overlay"},
                ],
            ),
            dmc.MultiSelect(
                id={"type": "param-instant", "key": "source_vars"},
                label="Source variable(s)",
                placeholder="Auto (latest fit / result)",
                value=[v for v in (p.get("source_vars") or []) if any(o["value"] == v for o in all_var_opts)],
                data=all_var_opts,
                size="xs",
            ),
        ]
    )

    if omode == "table":
        return controls

    accordion_items: list[Any] = []

    if omode == "trend":
        x_opts: list[dict[str, str]] = [
            {"value": "run_index", "label": "Run Index (0, 1, 2...)"},
            {"value": "run_name", "label": "Run Name"},
            {"value": "manual", "label": "Manual X values"},
        ]
        for mc in session.run_metadata_columns:
            x_opts.append({"value": f"meta:{mc}", "label": f"Metadata · {mc}"})
        for po in param_opts:
            x_opts.append({"value": f"param:{po['value']}", "label": f"Param · {po['label']}"})
        cur_x = p.get("x_source", "run_index")
        controls.append(
            dmc.Select(id={"type": "param-instant", "key": "x_source"}, label="X axis", value=cur_x, data=x_opts, size="xs")
        )
        if cur_x == "manual":
            controls.append(
                dmc.TextInput(
                    id={"type": "param-deferred", "key": "manual_x"},
                    label="Manual X values (comma-separated)",
                    placeholder="e.g. 20, 25, 30, 35",
                    value=str(p.get("manual_x") or ""),
                    size="xs",
                )
            )
        controls.extend(
            [
                dmc.MultiSelect(
                    id={"type": "param-instant", "key": "y_series"},
                    label="Y series (Left axis)",
                    placeholder="Auto (first parameter)",
                    value=[v for v in (p.get("y_series") or []) if any(o["value"] == v for o in param_opts)],
                    data=param_opts,
                    size="xs",
                ),
                dmc.Switch(
                    id={"type": "param-switch-instant", "key": "dual_y"},
                    label="Enable secondary Y axis (right)",
                    checked=bool(p.get("dual_y", False)),
                    size="xs",
                ),
            ]
        )
        if p.get("dual_y"):
            controls.append(
                dmc.MultiSelect(
                    id={"type": "param-instant", "key": "y2_series"},
                    label="Y2 series (Right axis)",
                    value=[v for v in (p.get("y2_series") or []) if any(o["value"] == v for o in param_opts)],
                    data=param_opts,
                    size="xs",
                )
            )
        controls.extend(
            [
                dmc.Switch(
                    id={"type": "param-switch-instant", "key": "show_error_bars"},
                    label="Show ± uncertainty error bars",
                    checked=bool(p.get("show_error_bars", True)),
                    size="xs",
                ),
                dmc.SegmentedControl(
                    id={"type": "param-instant", "key": "plot_style"},
                    value=p.get("plot_style", "markers+lines"),
                    size="xs",
                    data=[
                        {"value": "markers+lines", "label": "Pts + Line"},
                        {"value": "markers", "label": "Points"},
                        {"value": "lines", "label": "Line"},
                    ],
                ),
            ]
        )

    elif omode == "overlay":
        has_feat = "features" in src_kinds
        has_fit = bool(src_kinds & {"fit", "fit_collection"})
        has_scalable = bool(src_kinds & {"features", "fit", "fit_collection", "average_waveforms", "runs"})

        if has_feat:
            controls.append(
                dmc.Select(
                    id={"type": "param-instant", "key": "overlay_metric"},
                    label="Histogram metric",
                    value=p.get("overlay_metric", "area_vs"),
                    data=metric_opts,
                    size="xs",
                )
            )

        if has_scalable:
            scaling_children: list[Any] = [
                dmc.Text("Normalization", size="xs", fw=600),
                dmc.SegmentedControl(
                    id={"type": "param-instant", "key": "overlay_norm_mode"},
                    value=resolve_overlay_norm_mode(p),
                    size="xs",
                    data=OUTPUT_NORM_OPTIONS,
                ),
            ]
            if has_feat:
                scaling_children.extend(
                    [
                        build_bins_control(
                            "overlay_bins",
                            p.get("overlay_bins"),
                            label="Histogram bins",
                            default_val=BINS_DEFAULT,
                        ),
                        dmc.Text("Histogram style", size="xs", fw=600),
                        dmc.SegmentedControl(
                            id={"type": "param-instant", "key": "overlay_hist_style"},
                            value=str(p.get("overlay_hist_style") or "step"),
                            size="xs",
                            data=OUTPUT_HIST_STYLE_OPTIONS,
                        ),
                    ]
                )
            if has_fit:
                if has_feat:
                    scaling_children.append(
                        dmc.Switch(
                            id={"type": "param-switch-instant", "key": "overlay_match_fit_scale"},
                            label="Auto-match fit scale to histogram",
                            checked=bool(p.get("overlay_match_fit_scale", True)),
                            size="xs",
                        )
                    )
                scaling_children.append(
                    dmc.Switch(
                        id={"type": "param-switch-instant", "key": "overlay_show_fit_data"},
                        label="Show raw fit data markers",
                        checked=bool(p.get("overlay_show_fit_data", False)),
                        size="xs",
                    )
                )
            accordion_items.append(
                dmc.AccordionItem(
                    value="out-scaling",
                    children=[
                        dmc.AccordionControl("Histogram & Scaling" if has_feat else "Scaling & Fit Display"),
                        dmc.AccordionPanel(dmc.Stack(scaling_children, gap="xs")),
                    ],
                )
            )

    # Collapsible Section: Axes & Limits (for both Trend Plot and Overlay!)
    axes_children: list[Any] = [
        dmc.Group(
            [
                dmc.TextInput(
                    id={"type": "param-deferred", "key": "x_min"},
                    label="X min",
                    placeholder="Auto",
                    value="" if p.get("x_min") is None else f"{p['x_min']:.8g}",
                    size="xs",
                    style={"flex": 1},
                ),
                dmc.TextInput(
                    id={"type": "param-deferred", "key": "x_max"},
                    label="X max",
                    placeholder="Auto",
                    value="" if p.get("x_max") is None else f"{p['x_max']:.8g}",
                    size="xs",
                    style={"flex": 1},
                ),
            ],
            gap="xs",
        ),
        dmc.Group(
            [
                dmc.TextInput(
                    id={"type": "param-deferred", "key": "y_min"},
                    label="Y min",
                    placeholder="Auto",
                    value="" if p.get("y_min") is None else f"{p['y_min']:.8g}",
                    size="xs",
                    style={"flex": 1},
                ),
                dmc.TextInput(
                    id={"type": "param-deferred", "key": "y_max"},
                    label="Y max",
                    placeholder="Auto",
                    value="" if p.get("y_max") is None else f"{p['y_max']:.8g}",
                    size="xs",
                    style={"flex": 1},
                ),
            ],
            gap="xs",
        ),
        dmc.Group(
            [
                dmc.Switch(id={"type": "param-switch-instant", "key": "log_x"}, label="Log X", checked=bool(p.get("log_x", False)), size="xs"),
                dmc.Switch(id={"type": "param-switch-instant", "key": "log_y"}, label="Log Y", checked=bool(p.get("log_y", False)), size="xs"),
            ],
            gap="md",
        ),
        dmc.TextInput(
            id={"type": "param-deferred", "key": "plot_title"},
            label="Custom title",
            placeholder="Auto",
            value=str(p.get("plot_title") or ""),
            size="xs",
        ),
        dmc.Group(
            [
                dmc.TextInput(
                    id={"type": "param-deferred", "key": "x_label"},
                    label="X label",
                    placeholder="Auto",
                    value=str(p.get("x_label") or ""),
                    size="xs",
                    style={"flex": 1},
                ),
                dmc.TextInput(
                    id={"type": "param-deferred", "key": "y_label"},
                    label="Y label",
                    placeholder="Auto",
                    value=str(p.get("y_label") or ""),
                    size="xs",
                    style={"flex": 1},
                ),
            ],
            gap="xs",
        ),
    ]
    if omode == "trend" and p.get("dual_y"):
        axes_children.append(
            dmc.TextInput(
                id={"type": "param-deferred", "key": "y2_label"},
                label="Y2 label (Right axis)",
                placeholder="Auto",
                value=str(p.get("y2_label") or ""),
                size="xs",
            )
        )
    accordion_items.append(
        dmc.AccordionItem(
            value="out-axes",
            children=[
                dmc.AccordionControl("Axes, Ranges & Labels"),
                dmc.AccordionPanel(dmc.Stack(axes_children, gap="xs")),
            ],
        )
    )

    # Collapsible Section: Colors & Style (extensible foundation for paper-ready plots!)
    pal_key = str(p.get("color_palette") or "default")
    pal_opts = [{"value": k, "label": v["label"]} for k, v in OUTPUT_COLOR_PALETTES.items()]
    style_children: list[Any] = [
        dmc.Select(
            id={"type": "param-instant", "key": "color_palette"},
            label="Color palette",
            value=pal_key,
            data=pal_opts,
            size="xs",
        ),
    ]
    if OUTPUT_COLOR_PALETTES.get(pal_key, {}).get("kind") == "continuous" and omode == "overlay":
        cby_opts = [
            {"value": "auto", "label": "Auto (Temperature / Resistance / Voltage)"},
            {"value": "order", "label": "Trace order"},
        ] + [{"value": mc, "label": f"Metadata · {mc}"} for mc in session.run_metadata_columns]
        style_children.append(
            dmc.Select(
                id={"type": "param-instant", "key": "color_by"},
                label="Map color scale by",
                value=str(p.get("color_by") or "auto"),
                data=cby_opts,
                size="xs",
            )
        )

    lw_val = float(p.get("line_width") or 2.0)
    op_val = float(p.get("trace_opacity") or 0.90)
    style_children.extend(
        [
            dmc.Text(f"Line width: {lw_val:.1f} px", id={"type": "slider-readout", "key": "line_width"}, size="xs", fw=600),
            dmc.Slider(
                id={"type": "param-deferred", "key": "line_width"},
                min=0.8,
                max=4.5,
                step=0.2,
                value=lw_val,
                updatemode="drag",
                labelAlwaysOn=False,
                mb=4,
            ),
            dmc.Text(f"Opacity: {op_val:.2f}", id={"type": "slider-readout", "key": "trace_opacity"}, size="xs", fw=600),
            dmc.Slider(
                id={"type": "param-deferred", "key": "trace_opacity"},
                min=0.2,
                max=1.0,
                step=0.05,
                value=op_val,
                updatemode="drag",
                labelAlwaysOn=False,
                mb=4,
            ),
            dmc.Select(
                id={"type": "param-instant", "key": "legend_pos"},
                label="Legend position",
                value=str(p.get("legend_pos") or "bottom"),
                data=OUTPUT_LEGEND_OPTIONS,
                size="xs",
            ),
            dmc.Group(
                [
                    dmc.Switch(
                        id={"type": "param-switch-instant", "key": "show_grid"},
                        label="Show grid",
                        checked=bool(p.get("show_grid", True)),
                        size="xs",
                    ),
                    dmc.Switch(
                        id={"type": "param-switch-instant", "key": "pub_frame"},
                        label="Boxed frame",
                        checked=bool(p.get("pub_frame", False)),
                        size="xs",
                    ),
                ],
                gap="md",
            ),
        ]
    )
    accordion_items.append(
        dmc.AccordionItem(
            value="out-style",
            children=[
                dmc.AccordionControl("Colors & Style"),
                dmc.AccordionPanel(dmc.Stack(style_children, gap="xs")),
            ],
        )
    )

    valid_section_ids = {item.value for item in accordion_items}
    saved_open = p.get("_open_sections")
    if isinstance(saved_open, list):
        open_sections = [s for s in saved_open if s in valid_section_ids]
    else:
        open_sections = ["out-scaling"] if (omode == "overlay" and "out-scaling" in valid_section_ids) else []

    controls.append(
        dmc.Accordion(
            id={"type": "output-accordion", "block_id": blk.block_id},
            variant="separated",
            radius="sm",
            multiple=True,
            value=open_sections,
            persistence=True,
            persistence_type="memory",
            children=accordion_items,
        )
    )
    return controls
