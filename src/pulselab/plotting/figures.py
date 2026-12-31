"""Modular, thread-safe Matplotlib figure builder and exporter for PulseLab.

Composes three open registries:
- ``pulselab.plotting.styles`` (style presets, unit scaling, diverging colormaps)
- ``pulselab.plotting.layouts`` (GridSpec multi-panel layouts)
- ``pulselab.plotting.layers`` (panel renderers & annotation overlays)

Uses ``matplotlib.figure.Figure`` + ``FigureCanvasAgg`` directly (never global ``pyplot`` state)
so it is completely thread-safe for Dash callbacks, scripts, and Colab notebooks.
"""

from __future__ import annotations

import base64
import copy
import io
from pathlib import Path
from typing import Any

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from pulselab.plotting.layers import ANNOTATION_RENDERERS, PANEL_RENDERERS, _place_legend
from pulselab.plotting.layouts import FIGURE_LAYOUT_REGISTRY, build_layout_axes
from pulselab.plotting.styles import get_figure_style, get_rc_context

FIGURE_COMPOSER_VERSION = "v1.2"
FIGURE_STUDIO_VERSION = FIGURE_COMPOSER_VERSION  # Backward-compatible alias


def default_panel_spec(panel_kind: str = "overlay", **overrides: Any) -> dict[str, Any]:
    """Create a clean default configuration dictionary for a single subplot panel."""
    base: dict[str, Any] = {
        "panel_kind": panel_kind,  # "overlay" | "trend"
        "row": 0,
        "width_ratio": 1.0,
        "source_vars": [],  # empty => inherit all supplied data_sources
        "selected_runs": [],  # empty => all runs
        "title": "",
        "x_label": "",
        "y_label": "",
        "x_min": None,
        "x_max": None,
        "y_min": None,
        "y_max": None,
        "log_x": False,
        "log_y": False,
        "x_unit": "native",
        "x_custom_factor": 1.0,
        "y_unit": "native",
        "y_custom_factor": 1.0,
        # Overlay / histogram / waveform / fit options
        "metric": "area_vs",
        "bins": 200,
        "norm_mode": "none",  # "none" | "density" | "peak"
        "hist_style": "filled",  # "filled" | "step" | "bars" | "errorbars"
        "show_fit_background": True,
        "show_fit_data": False,  # legacy alias for fit_data_style="errorbars"
        "fit_data_style": "none",  # "none" | "errorbars" | "step" | "filled"
        "match_runs_to_fits": False,
        "fit_zoom_mode": "none",  # "none" | "tight" | "context" | "wide"
        "show_peak_vlines": False,
        "show_fit_sigma_in_legend": False,
        "show_std_band": True,
        "band_type": "std",  # "std" | "sem"
        "line_width": 1.6,
        "alpha": 0.90,
        # Trend options
        "x_column": "",
        "x_err_column": "",
        "y_columns": [],
        "show_error_bars": True,
        "show_x_error_bars": True,
        "connect_lines": False,
        "marker_size": 6.0,
        "alternate_hollow_markers": True,
        # Legend & per-series style/visibility options
        "legend_pos": "best",
        "legend_ncol": 1,
        "legend_title": "",
        "legend_template": "auto",
        "series_order": [],
        "series_overrides": {},
    }
    base.update(overrides)
    return base


def default_figure_spec(
    layout: str = "single",
    style_preset: str = "paper_serif",
    panel_kind: str = "overlay",
) -> dict[str, Any]:
    """Build a complete default Figure Composer / Matplotlib figure specification dictionary."""
    defn = FIGURE_LAYOUT_REGISTRY.get(layout, FIGURE_LAYOUT_REGISTRY["single"])
    style = get_figure_style(style_preset)
    panels = [default_panel_spec(panel_kind=panel_kind) for _ in range(defn.default_panel_count)]
    return {
        "layout": defn.key,
        "layout_opts": {"hspace": None, "wspace": None},
        "suptitle": "",
        "style_preset": style_preset,
        "style_overrides": {
            "width_in": style["width_in"],
            "height_in": style["height_in"],
            "font_family": style["font_family"],
            "base_fontsize": style["base_fontsize"],
            "title_fontsize": style["title_fontsize"],
            "label_fontsize": style["label_fontsize"],
            "tick_fontsize": style["tick_fontsize"],
            "legend_fontsize": style["legend_fontsize"],
            "box_frame": style["box_frame"],
            "tick_direction": style["tick_direction"],
            "minor_ticks": style["minor_ticks"],
            "grid_style": style["grid_style"],
            "grid_alpha": style["grid_alpha"],
            "dpi": style["dpi"],
        },
        "global": {
            "color_mode": "palette",  # "palette" | "colormap"
            "use_colorbar": False,
            "colormap": "coolwarm",
            "color_by": "temperature_c",
            "cbar_label": "Temperature [°C]",
            "cbar_vmin": None,
            "cbar_vcenter": None,
            "cbar_vmax": None,
        },
        "panels": panels,
        "annotations": [],
    }


def _count_small_multiple_rows(data_sources: dict[str, Any], panel_cfg: dict[str, Any]) -> int:
    req = panel_cfg.get("source_vars")
    keys = [k for k in req if k in data_sources] if req else list(data_sources.keys())
    total = 0
    for k in keys:
        entry = data_sources[k]
        val = entry["value"] if (isinstance(entry, dict) and "value" in entry) else entry
        if hasattr(val, "names"):
            total += len(val.names)
        elif isinstance(val, dict):
            total += len(val)
    return max(1, min(32, total))


def build_matplotlib_figure(
    spec: dict[str, Any],
    data_sources: dict[str, Any],
    run_metadata: dict[str, dict[str, Any]] | None = None,
) -> Figure:
    """Render a complete single- or multi-panel Matplotlib ``Figure`` from a declarative ``spec`` dict.

    All styling, layout, layer, and annotation behaviors resolve through the open registries in
    ``pulselab.plotting.styles``, ``layouts``, and ``layers``.
    """
    cfg = copy.deepcopy(spec) if spec else default_figure_spec()
    meta = run_metadata or {}

    style_cfg = get_figure_style(cfg.get("style_preset"), cfg.get("style_overrides"))
    layout_key = str(cfg.get("layout") or "single")
    layout_def = FIGURE_LAYOUT_REGISTRY.get(layout_key, FIGURE_LAYOUT_REGISTRY["single"])
    layout_opts = dict(cfg.get("layout_opts") or {})
    global_cfg = dict(cfg.get("global") or {})
    panels_cfg = list(cfg.get("panels") or [default_panel_spec()])

    width_in = max(2.0, min(20.0, float(style_cfg.get("width_in") or 7.4)))
    height_in = max(1.8, min(24.0, float(style_cfg.get("height_in") or 4.9)))

    if layout_def.is_dynamic_multiples:
        n_rows = _count_small_multiple_rows(data_sources, panels_cfg[0])
        layout_opts["n_rows"] = n_rows
        if "height_in" not in (cfg.get("style_overrides") or {}):
            height_in = max(height_in, min(22.0, 1.15 * n_rows + 0.8))
    elif layout_key == "dynamic_grid":
        panel_layout = [
            {
                "row": int(pc.get("row") or 0),
                "width_ratio": max(0.1, float(pc.get("width_ratio") or 1.0)),
            }
            for pc in panels_cfg
        ]
        layout_opts["panel_layout"] = panel_layout
        n_rows_dyn = len({it["row"] for it in panel_layout})
        if n_rows_dyn >= 2 and "height_in" not in (cfg.get("style_overrides") or {}):
            height_in = max(height_in, min(20.0, 3.4 * n_rows_dyn + 0.6))

    rc_dict = get_rc_context(style_cfg)
    with mpl.rc_context(rc_dict):
        fig = Figure(figsize=(width_in, height_in), dpi=int(style_cfg.get("dpi") or 150), layout="constrained")
        FigureCanvasAgg(fig)
        # Apply generous constrained_layout padding so multi-row titles & upper X labels never collide
        raw_hs = layout_opts.get("hspace")
        raw_ws = layout_opts.get("wspace")
        try:
            eff_hspace = max(0.0, min(0.6, float(raw_hs))) if raw_hs not in (None, "") else 0.10
        except (TypeError, ValueError):
            eff_hspace = 0.10
        try:
            eff_wspace = max(0.0, min(0.6, float(raw_ws))) if raw_ws not in (None, "") else 0.06
        except (TypeError, ValueError):
            eff_wspace = 0.06
        eng = fig.get_layout_engine()
        if eng is not None and hasattr(eng, "set"):
            eng.set(
                h_pad=max(0.10, 0.12 + 0.15 * eff_hspace),
                w_pad=max(0.08, 0.09 + 0.15 * eff_wspace),
                hspace=eff_hspace,
                wspace=eff_wspace,
            )
        axes = build_layout_axes(fig, layout_key, layout_opts)

        panel_contexts: list[dict[str, Any]] = []
        shared_sm = None

        if layout_def.is_dynamic_multiples:
            renderer = PANEL_RENDERERS["small_multiples"]
            ctx = renderer(axes, panels_cfg[0], style_cfg, data_sources, meta, global_cfg)
            panel_contexts = [ctx] * len(axes)
            shared_sm = ctx.get("scalar_mappable")
        else:
            for idx, ax in enumerate(axes):
                pcfg = panels_cfg[idx] if idx < len(panels_cfg) else default_panel_spec()
                pkind = str(pcfg.get("panel_kind") or "overlay")
                renderer = PANEL_RENDERERS.get(pkind, PANEL_RENDERERS["overlay"])
                ctx = renderer(ax, pcfg, style_cfg, data_sources, meta, global_cfg)
                ctx["run_metadata"] = meta
                panel_contexts.append(ctx)
                if shared_sm is None and ctx.get("scalar_mappable") is not None:
                    shared_sm = ctx["scalar_mappable"]

        # Apply registered annotations to their target panel(s)
        annotations = list(cfg.get("annotations") or [])
        re_legend_panels: set[int] = set()
        for ann in annotations:
            if not isinstance(ann, dict) or not bool(ann.get("enabled", True)):
                continue
            akind = str(ann.get("kind") or "")
            fn = ANNOTATION_RENDERERS.get(akind)
            if fn is None:
                continue
            p_idx = int(ann.get("panel_index") or 0)
            if 0 <= p_idx < len(axes):
                pcfg = panels_cfg[p_idx] if p_idx < len(panels_cfg) else default_panel_spec()
                fn(axes[p_idx], ann, panel_contexts[p_idx], pcfg)
                if ann.get("label"):
                    re_legend_panels.add(p_idx)

        for p_idx in re_legend_panels:
            pcfg = panels_cfg[p_idx] if p_idx < len(panels_cfg) else default_panel_spec()
            _place_legend(axes[p_idx], pcfg, style_cfg, legend_entries=panel_contexts[p_idx].get("legend_entries"))

        # Shared continuous colorbar (e.g. Temperature [°C])
        if bool(global_cfg.get("use_colorbar", False)) and shared_sm is not None:
            cbar = fig.colorbar(shared_sm, ax=axes, pad=0.02, aspect=28)
            cbar_lbl = str(global_cfg.get("cbar_label") or "").strip()
            if cbar_lbl:
                cbar.set_label(cbar_lbl, fontsize=float(style_cfg.get("label_fontsize") or 11.0))
            cbar.ax.tick_params(labelsize=float(style_cfg.get("tick_fontsize") or 9.5))

        suptitle = str(cfg.get("suptitle") or "").strip()
        if suptitle:
            fig.suptitle(suptitle, fontsize=float(style_cfg.get("title_fontsize") or 12.5) + 0.5)

    return fig


def export_matplotlib_figure(
    fig: Figure,
    output_path: str | Path,
    *,
    dpi: int = 300,
    transparent: bool = False,
) -> Path:
    """Save a Matplotlib ``Figure`` to ``.png``, ``.pdf``, ``.svg``, or ``.eps``."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    FigureCanvasAgg(fig)
    fig.savefig(path, dpi=int(dpi), transparent=transparent, bbox_inches="tight")
    return path


def figure_to_bytes(
    fig: Figure,
    *,
    fmt: str = "png",
    dpi: int = 300,
    transparent: bool = False,
) -> bytes:
    """Render a Matplotlib ``Figure`` directly into in-memory bytes (``png``, ``pdf``, ``svg``, ``eps``)."""
    buf = io.BytesIO()
    FigureCanvasAgg(fig)
    fig.savefig(buf, format=fmt.lower().lstrip("."), dpi=int(dpi), transparent=transparent, bbox_inches="tight")
    return buf.getvalue()


def figure_to_base64_data_uri(
    fig: Figure,
    *,
    fmt: str = "png",
    dpi: int = 160,
) -> str:
    """Render a Matplotlib ``Figure`` as a browser-ready ``data:image/...;base64,...`` URI."""
    ext = fmt.lower().lstrip(".")
    raw = figure_to_bytes(fig, fmt=ext, dpi=dpi)
    mime = "image/svg+xml" if ext == "svg" else f"image/{ext}"
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:{mime};base64,{b64}"
