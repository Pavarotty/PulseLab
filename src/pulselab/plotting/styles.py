"""Extensible style presets, physical axis unit conversions, and colormap helpers for Matplotlib figures."""

from __future__ import annotations

import math
from typing import Any

import matplotlib as mpl
from matplotlib import cm
from matplotlib.colors import Normalize, TwoSlopeNorm
import matplotlib.ticker as mticker
import numpy as np

# ---------------------------------------------------------------------------
# Extensible Style Presets Registry
# ---------------------------------------------------------------------------

FIGURE_STYLE_PRESETS: dict[str, dict[str, Any]] = {
    "paper_serif": {
        "label": "Paper Serif (Physics / LaTeX)",
        "width_in": 7.4,
        "height_in": 4.9,
        "font_family": "serif",
        "mathtext_fontset": "cm",
        "base_fontsize": 10.5,
        "title_fontsize": 12.5,
        "label_fontsize": 11.0,
        "tick_fontsize": 9.5,
        "legend_fontsize": 8.8,
        "box_frame": True,
        "tick_direction": "in",
        "top_right_ticks": True,
        "minor_ticks": True,
        "grid_style": "dashed",
        "grid_alpha": 0.45,
        "grid_color": "#b0b7c3",
        "spine_linewidth": 0.95,
        "dpi": 300,
        "palette": [
            "#1f77b4",
            "#c0392b",
            "#0b2545",
            "#2e8b57",
            "#d97706",
            "#7c3aed",
            "#0891b2",
            "#4b5563",
        ],
    },
    "aps_single": {
        "label": "APS Single-Column (3.4 in)",
        "width_in": 3.4,
        "height_in": 2.65,
        "font_family": "serif",
        "mathtext_fontset": "stix",
        "base_fontsize": 8.5,
        "title_fontsize": 9.5,
        "label_fontsize": 9.0,
        "tick_fontsize": 8.0,
        "legend_fontsize": 7.5,
        "box_frame": True,
        "tick_direction": "in",
        "top_right_ticks": True,
        "minor_ticks": True,
        "grid_style": "dotted",
        "grid_alpha": 0.35,
        "grid_color": "#adb5bd",
        "spine_linewidth": 0.8,
        "dpi": 600,
        "palette": [
            "#0072B2",
            "#D55E00",
            "#009E73",
            "#CC79A7",
            "#E69F00",
            "#56B4E9",
            "#333333",
        ],
    },
    "nature_sans": {
        "label": "Clean Sans (Nature / Slides)",
        "width_in": 7.2,
        "height_in": 4.6,
        "font_family": "sans-serif",
        "mathtext_fontset": "dejavusans",
        "base_fontsize": 10.5,
        "title_fontsize": 12.0,
        "label_fontsize": 11.0,
        "tick_fontsize": 9.5,
        "legend_fontsize": 9.0,
        "box_frame": False,
        "tick_direction": "out",
        "top_right_ticks": False,
        "minor_ticks": False,
        "grid_style": "dashed",
        "grid_alpha": 0.35,
        "grid_color": "#cbd5e1",
        "spine_linewidth": 0.9,
        "dpi": 300,
        "palette": [
            "#0072B2",
            "#E69F00",
            "#009E73",
            "#D55E00",
            "#CC79A7",
            "#56B4E9",
            "#333333",
        ],
    },
    "thesis_wide": {
        "label": "Thesis Wide (8.4 × 5.4 in)",
        "width_in": 8.4,
        "height_in": 5.4,
        "font_family": "serif",
        "mathtext_fontset": "cm",
        "base_fontsize": 11.5,
        "title_fontsize": 13.5,
        "label_fontsize": 12.0,
        "tick_fontsize": 10.5,
        "legend_fontsize": 9.5,
        "box_frame": True,
        "tick_direction": "in",
        "top_right_ticks": True,
        "minor_ticks": True,
        "grid_style": "dashed",
        "grid_alpha": 0.45,
        "grid_color": "#b8c0cc",
        "spine_linewidth": 1.0,
        "dpi": 300,
        "palette": [
            "#2563eb",
            "#dc2626",
            "#0f172a",
            "#059669",
            "#d97706",
            "#7c3aed",
            "#0891b2",
        ],
    },
}


def register_figure_style(key: str, preset: dict[str, Any]) -> None:
    """Register or override a named Matplotlib figure style preset (inherits defaults from ``paper_serif``)."""
    if not key or not isinstance(preset, dict):
        raise ValueError("Style key must be a non-empty string and preset must be a dict.")
    merged = dict(FIGURE_STYLE_PRESETS.get("paper_serif", {}))
    merged.update(preset)
    FIGURE_STYLE_PRESETS[str(key)] = merged


def get_figure_style(key: str | None = None, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return a merged style dict from ``FIGURE_STYLE_PRESETS`` plus optional ``overrides``."""
    base = dict(FIGURE_STYLE_PRESETS.get(str(key or "paper_serif"), FIGURE_STYLE_PRESETS["paper_serif"]))
    if overrides:
        for k, v in overrides.items():
            if v is not None and v != "":
                base[k] = v
    return base


# ---------------------------------------------------------------------------
# Extensible Axis Unit Scaling Registry (e.g. V·s -> mV·ns)
# ---------------------------------------------------------------------------

AXIS_UNIT_CONVERSIONS: dict[str, dict[str, Any]] = {
    "native": {"label": "Native (×1)", "factor": 1.0, "unit": ""},
    "mv_ns": {"label": "V·s → mV·ns (×10¹²)", "factor": 1e12, "unit": "mV·ns"},
    "nv_s": {"label": "V·s → nV·s (×10⁹)", "factor": 1e9, "unit": "nV·s"},
    "pc": {"label": "C → pC (×10¹²)", "factor": 1e12, "unit": "pC"},
    "fc": {"label": "C → fC (×10¹⁵)", "factor": 1e15, "unit": "fC"},
    "ns": {"label": "s → ns (×10⁹)", "factor": 1e9, "unit": "ns"},
    "us": {"label": "s → µs (×10⁶)", "factor": 1e6, "unit": "µs"},
    "ms": {"label": "s → ms (×10³)", "factor": 1e3, "unit": "ms"},
    "mv": {"label": "V → mV (×10³)", "factor": 1e3, "unit": "mV"},
    "custom": {"label": "Custom factor", "factor": 1.0, "unit": ""},
}


def register_axis_unit(key: str, label: str, factor: float, unit: str = "") -> None:
    """Register a reusable axis unit scaling conversion."""
    AXIS_UNIT_CONVERSIONS[str(key)] = {
        "label": str(label),
        "factor": float(factor),
        "unit": str(unit),
    }


def resolve_axis_unit(unit_key: str | None, custom_factor: float | None = None) -> tuple[float, str]:
    """Return ``(scale_factor, unit_suffix)`` for an axis unit conversion key."""
    key = str(unit_key or "native")
    if key == "custom":
        try:
            f = float(custom_factor) if custom_factor not in (None, "") else 1.0
            return (f if math.isfinite(f) and f != 0 else 1.0), ""
        except (TypeError, ValueError):
            return 1.0, ""
    entry = AXIS_UNIT_CONVERSIONS.get(key)
    if entry is None:
        return 1.0, ""
    return float(entry["factor"]), str(entry["unit"])


# ---------------------------------------------------------------------------
# Colormaps & Diverging Normalizers (e.g. Temperature Blue -> White -> Red)
# ---------------------------------------------------------------------------

FIGURE_COLORMAPS: dict[str, str] = {
    "coolwarm": "Coolwarm (Cold Blue → Hot Red)",
    "coolwarm_r": "Coolwarm Reversed (Hot Red → Cold Blue)",
    "RdBu_r": "RdBu Reversed (Blue → White → Red)",
    "seismic": "Seismic (Deep Blue → White → Deep Red)",
    "viridis": "Viridis (Perceptual)",
    "plasma": "Plasma (Perceptual)",
    "cividis": "Cividis (Colorblind-Safe)",
    "Greys": "Grayscale (Print)",
}


def _opt_float(raw: Any) -> float | None:
    if raw is None or raw == "":
        return None
    try:
        v = float(raw)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def build_color_mapper(
    values: list[float | None],
    cmap_name: str = "coolwarm",
    *,
    vmin: float | None = None,
    vcenter: float | None = None,
    vmax: float | None = None,
    margin_frac: float = 0.02,
) -> tuple[cm.ScalarMappable, list[Any]]:
    """Build a Matplotlib ``ScalarMappable`` (linear or diverging ``TwoSlopeNorm``) and per-item RGBA colors."""
    finite = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    cmap = mpl.colormaps.get_cmap(cmap_name if cmap_name in mpl.colormaps else "coolwarm")

    lo = _opt_float(vmin)
    hi = _opt_float(vmax)
    mid = _opt_float(vcenter)

    if finite:
        data_lo, data_hi = min(finite), max(finite)
        span = max(data_hi - data_lo, 1e-9)
        if lo is None:
            lo = data_lo - margin_frac * span
        if hi is None:
            hi = data_hi + margin_frac * span
    else:
        lo = 0.0 if lo is None else lo
        hi = 1.0 if hi is None else hi

    if hi <= lo:
        hi = lo + 1.0

    if mid is not None and lo < mid < hi:
        norm: Normalize = TwoSlopeNorm(vmin=lo, vcenter=mid, vmax=hi)
    else:
        norm = Normalize(vmin=lo, vmax=hi)

    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])

    colors: list[Any] = []
    n = max(len(values), 1)
    for idx, val in enumerate(values):
        if val is not None and math.isfinite(float(val)):
            colors.append(cmap(norm(float(val))))
        else:
            colors.append(cmap(idx / max(n - 1, 1)))
    return sm, colors


def get_rc_context(style_cfg: dict[str, Any]) -> dict[str, Any]:
    """Build a thread-safe ``matplotlib.rc_context`` dictionary from ``style_cfg``."""
    family = str(style_cfg.get("font_family") or "serif")
    mathset = str(style_cfg.get("mathtext_fontset") or ("cm" if family == "serif" else "dejavusans"))
    base_fs = float(style_cfg.get("base_fontsize") or 10.5)
    return {
        "font.family": family,
        "font.size": base_fs,
        "mathtext.fontset": mathset,
        "axes.titlesize": float(style_cfg.get("title_fontsize") or (base_fs + 2.0)),
        "axes.labelsize": float(style_cfg.get("label_fontsize") or (base_fs + 0.5)),
        "xtick.labelsize": float(style_cfg.get("tick_fontsize") or (base_fs - 1.0)),
        "ytick.labelsize": float(style_cfg.get("tick_fontsize") or (base_fs - 1.0)),
        "legend.fontsize": float(style_cfg.get("legend_fontsize") or (base_fs - 1.5)),
        "axes.linewidth": float(style_cfg.get("spine_linewidth") or 0.95),
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.edgecolor": "white",
    }


def apply_axes_style(
    ax: Any,
    style_cfg: dict[str, Any],
    panel_cfg: dict[str, Any],
    *,
    default_title: str = "",
    default_xlabel: str = "",
    default_ylabel: str = "",
) -> None:
    """Apply crisp publication-grade typography, spines, ticks, grid, log scales, and limits to ``ax``."""
    box_frame = bool(style_cfg.get("box_frame", True))
    tick_dir = str(style_cfg.get("tick_direction") or "in")
    top_right = bool(style_cfg.get("top_right_ticks", box_frame))
    minor_ticks = bool(style_cfg.get("minor_ticks", True))
    grid_style = str(style_cfg.get("grid_style") or "dashed")
    grid_alpha = float(style_cfg.get("grid_alpha") if style_cfg.get("grid_alpha") is not None else 0.45)
    grid_color = str(style_cfg.get("grid_color") or "#b0b7c3")
    spine_lw = float(style_cfg.get("spine_linewidth") or 0.95)

    for side in ("top", "right", "bottom", "left"):
        spine = ax.spines[side]
        if side in ("top", "right") and not box_frame:
            spine.set_visible(False)
        else:
            spine.set_visible(True)
            spine.set_linewidth(spine_lw)
            spine.set_color("#111827")

    ax.tick_params(
        which="major",
        direction=tick_dir,
        top=top_right and box_frame,
        right=top_right and box_frame,
        length=4.5,
        width=spine_lw * 0.85,
        color="#111827",
        labelcolor="#111827",
    )
    if minor_ticks:
        try:
            ax.minorticks_on()
            ax.tick_params(
                which="minor",
                direction=tick_dir,
                top=top_right and box_frame,
                right=top_right and box_frame,
                length=2.4,
                width=spine_lw * 0.6,
                color="#4b5563",
            )
        except Exception:
            pass
    else:
        ax.minorticks_off()

    ls_map = {"dashed": "--", "dotted": ":", "solid": "-", "none": ""}
    ls = ls_map.get(grid_style, "--")
    if ls:
        ax.grid(True, which="major", linestyle=ls, linewidth=0.65, color=grid_color, alpha=grid_alpha)
        ax.set_axisbelow(True)
    else:
        ax.grid(False)

    if bool(panel_cfg.get("log_x", False)):
        ax.set_xscale("log")
    if bool(panel_cfg.get("log_y", False)):
        ax.set_yscale("log")

    x_min = _opt_float(panel_cfg.get("x_min"))
    x_max = _opt_float(panel_cfg.get("x_max"))
    if x_min is not None or x_max is not None:
        cur_lo, cur_hi = ax.get_xlim()
        lo = x_min if x_min is not None else cur_lo
        hi = x_max if x_max is not None else cur_hi
        if not bool(panel_cfg.get("log_x", False)) or (lo > 0 and hi > 0):
            if hi > lo:
                ax.set_xlim(lo, hi)

    y_min = _opt_float(panel_cfg.get("y_min"))
    y_max = _opt_float(panel_cfg.get("y_max"))
    if y_min is not None or y_max is not None:
        cur_lo, cur_hi = ax.get_ylim()
        lo = y_min if y_min is not None else cur_lo
        hi = y_max if y_max is not None else cur_hi
        if not bool(panel_cfg.get("log_y", False)) or (lo > 0 and hi > 0):
            if hi > lo:
                ax.set_ylim(lo, hi)

    title_txt = str(panel_cfg.get("title") or "").strip() or default_title
    x_lbl = str(panel_cfg.get("x_label") or "").strip() or default_xlabel
    y_lbl = str(panel_cfg.get("y_label") or "").strip() or default_ylabel

    if title_txt:
        ax.set_title(title_txt, pad=7.0)
    if x_lbl:
        ax.set_xlabel(x_lbl, labelpad=5.0)
    if y_lbl:
        ax.set_ylabel(y_lbl, labelpad=5.0)

    # Ensure clean scientific notation on linear axes when numbers are very small or large
    for axis_obj, is_log in ((ax.xaxis, bool(panel_cfg.get("log_x", False))), (ax.yaxis, bool(panel_cfg.get("log_y", False)))):
        if not is_log:
            fmt = axis_obj.get_major_formatter()
            if isinstance(fmt, mticker.ScalarFormatter):
                fmt.set_powerlimits((-3, 4))
                fmt.set_useMathText(True)
