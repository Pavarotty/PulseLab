"""Extensible data-layer and annotation renderers for Matplotlib figures."""

from __future__ import annotations

from collections.abc import Callable
import math
import re
from typing import Any

import numpy as np
import pandas as pd

import pulselab as pl
from pulselab.analysis.fitting import compute_peak_significance, evaluate_fit_background
from pulselab.plotting.styles import (
    apply_axes_style,
    build_color_mapper,
    resolve_axis_unit,
)

PanelRendererFn = Callable[..., dict[str, Any]]
AnnotationRendererFn = Callable[..., None]

PANEL_RENDERERS: dict[str, PanelRendererFn] = {}
ANNOTATION_RENDERERS: dict[str, AnnotationRendererFn] = {}


def register_panel_renderer(kind: str, fn: PanelRendererFn) -> None:
    """Register a custom panel data renderer (e.g. 'overlay', 'trend', 'small_multiples')."""
    PANEL_RENDERERS[str(kind)] = fn


def register_annotation_renderer(kind: str, fn: AnnotationRendererFn) -> None:
    """Register a custom annotation renderer (e.g. 'vline', 'hline', 'hband', 'textbox')."""
    ANNOTATION_RENDERERS[str(kind)] = fn


def _opt_float(raw: Any) -> float | None:
    if raw is None or raw == "":
        return None
    try:
        v = float(raw)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


_PT_NAME_RE = re.compile(r"(?:^|[_\-\s])PT(\d+(?:\.\d+)?)(?:Ohm)?(?:$|[_\-\s])", re.IGNORECASE)
_OHM_NAME_RE = re.compile(r"(?:^|[_\-\s])(\d+(?:\.\d+)?)Ohm(?:$|[_\-\s])", re.IGNORECASE)
_VOLT_NAME_RE = re.compile(r"(?:^|[_\-\s])(\d+(?:\.\d+)?)V(?:$|[_\-\s])", re.IGNORECASE)


def _pt1000_ohm_to_celsius(r_ohm: float) -> float:
    """Standard IEC 60751 / Callendar-Van Dusen inversion for PT1000 fallback labels."""
    r0, a, b, c = 1000.0, 3.9083e-3, -5.775e-7, -4.183e-12
    if r_ohm >= r0:
        disc = a * a - 4.0 * b * (1.0 - r_ohm / r0)
        if disc >= 0.0:
            return float((-a + math.sqrt(disc)) / (2.0 * b))
    t_cur = (r_ohm - r0) / (r0 * a)
    for _ in range(10):
        f_val = r0 * (1.0 + a * t_cur + b * t_cur**2 + c * (t_cur - 100.0) * t_cur**3) - r_ohm
        df_val = r0 * (a + 2.0 * b * t_cur + c * (4.0 * t_cur**3 - 300.0 * t_cur**2))
        if abs(df_val) < 1e-18:
            break
        t_cur -= f_val / df_val
    return float(t_cur)


def _resolve_temperature_c(meta: dict[str, Any], run_name: str) -> float | None:
    tc = _opt_float(meta.get("temperature_c"))
    if tc is not None:
        return tc
    tk = _opt_float(meta.get("temperature_k"))
    if tk is not None:
        return tk - 273.15
    r_ohm = _opt_float(meta.get("resistance_ohm"))
    if r_ohm is None and run_name:
        m = _PT_NAME_RE.search(run_name) or _OHM_NAME_RE.search(run_name)
        if m:
            r_ohm = _opt_float(m.group(1))
    if r_ohm is not None and 100.0 <= r_ohm <= 3000.0:
        return _pt1000_ohm_to_celsius(r_ohm)
    return None


def _format_run_label(
    template: str,
    *,
    var_name: str,
    run_name: str | None,
    run_metadata: dict[str, dict[str, Any]],
    fallback: str,
) -> str:
    rn = run_name or ""
    meta = run_metadata.get(rn, {}) if rn else {}
    tpl = str(template or "auto")
    if tpl == "run_name" and rn:
        return rn
    if tpl == "temperature":
        tc = _resolve_temperature_c(meta, rn)
        if tc is not None:
            return f"{tc:.1f} °C"
        tk = _opt_float(meta.get("temperature_k"))
        if tk is not None:
            return f"{tk:.1f} K"
        return rn or fallback
    if tpl == "temperature_plain":
        tc = _resolve_temperature_c(meta, rn)
        if tc is not None:
            return f"{tc:.1f}"
        return rn or fallback
    if tpl == "pt_voltage":
        pt = _opt_float(meta.get("resistance_ohm"))
        if pt is None and rn:
            m_pt = _PT_NAME_RE.search(rn) or _OHM_NAME_RE.search(rn)
            if m_pt:
                pt = _opt_float(m_pt.group(1))
        vv = _opt_float(meta.get("voltage_v"))
        if vv is None and rn:
            m_v = _VOLT_NAME_RE.search(rn)
            if m_v:
                vv = _opt_float(m_v.group(1))
        parts: list[str] = []
        if pt is not None:
            parts.append(f"PT{pt:g}")
        if vv is not None:
            parts.append(f"{vv:.1f} V")
        return " ".join(parts) if parts else (rn or fallback)
    if tpl == "var_name":
        return var_name
    return fallback


def _extract_meta_values(
    run_names: list[str | None],
    run_metadata: dict[str, dict[str, Any]],
    color_col: str,
) -> list[float | None]:
    col = str(color_col or "auto")
    if col == "auto":
        for cand in ("temperature_c", "temperature_k", "resistance_ohm", "voltage_v", "energy_kev"):
            if cand == "temperature_c":
                vals = [_resolve_temperature_c(run_metadata.get(rn or "", {}), rn or "") for rn in run_names]
            else:
                vals = [_opt_float(run_metadata.get(rn or "", {}).get(cand)) for rn in run_names]
            if sum(v is not None for v in vals) >= 2:
                return vals
        return [None] * len(run_names)
    if col == "temperature_c":
        return [_resolve_temperature_c(run_metadata.get(rn or "", {}), rn or "") for rn in run_names]
    return [_opt_float(run_metadata.get(rn or "", {}).get(col)) for rn in run_names]


def _fit_scale_factor(
    fr: pl.FitResult,
    norm_mode: str,
    fit_hist_meta: dict[str, Any] | None,
    paired_hist: dict[str, float] | None,
    auto_match_hist: bool = True,
) -> float:
    y_curve = np.asarray(fr.y_curve, dtype=np.float64)
    if y_curve.size == 0:
        return 1.0
    fit_bw = _opt_float((fit_hist_meta or {}).get("bin_width"))
    if fit_bw is None and len(fr.x_fit) >= 2:
        diffs = np.diff(np.sort(np.asarray(fr.x_fit, dtype=np.float64)))
        pos = diffs[diffs > 0]
        if pos.size > 0:
            fit_bw = float(np.median(pos))
    fit_total = _opt_float((fit_hist_meta or {}).get("total_counts"))

    if norm_mode == "none":
        if auto_match_hist and paired_hist is not None and fit_bw and fit_bw > 0:
            plot_bw = paired_hist.get("bin_width")
            if plot_bw and plot_bw > 0:
                return float(plot_bw / fit_bw)
        return 1.0
    if norm_mode == "density":
        total_n = fit_total if (fit_total and fit_total > 0) else (paired_hist.get("total_counts") if paired_hist else None)
        if total_n and total_n > 0 and fit_bw and fit_bw > 0:
            return float(1.0 / (total_n * fit_bw))
        area = float(np.trapezoid(np.maximum(y_curve, 0.0), np.asarray(fr.x_curve, dtype=np.float64)))
        return float(1.0 / area) if (area > 0 and math.isfinite(area)) else 1.0
    if norm_mode == "peak":
        if auto_match_hist and paired_hist is not None:
            hmax = paired_hist.get("max_count")
            pbw = paired_hist.get("bin_width")
            if hmax and hmax > 0:
                bw_ratio = (pbw / fit_bw) if (pbw and fit_bw and fit_bw > 0) else 1.0
                return float(bw_ratio / hmax)
        pk = float(np.max(np.abs(y_curve)))
        return float(1.0 / pk) if pk > 0 else 1.0
    return 1.0


def _resolve_panel_sources(
    panel_cfg: dict[str, Any],
    data_sources: dict[str, Any],
) -> list[tuple[str, Any, dict[str, Any]]]:
    """Resolve ``(name, value, meta)`` tuples selected for a panel (defaulting to all data_sources)."""
    requested = panel_cfg.get("source_vars")
    keys = [k for k in requested if k in data_sources] if requested else list(data_sources.keys())
    resolved: list[tuple[str, Any, dict[str, Any]]] = []
    for k in keys:
        entry = data_sources[k]
        if isinstance(entry, dict) and "value" in entry and "kind" in entry:
            resolved.append((k, entry["value"], dict(entry.get("metadata") or {}, kind=entry["kind"])))
        else:
            resolved.append((k, entry, {"kind": _infer_object_kind(entry)}))
    return resolved


def _infer_object_kind(obj: Any) -> str:
    if isinstance(obj, pl.FeatureCollection):
        return "features"
    if isinstance(obj, pl.RunCollection):
        return "runs"
    if isinstance(obj, pl.FitResult):
        return "fit"
    if isinstance(obj, pl.SingleCellCalibration):
        return "calibration"
    if isinstance(obj, pl.LightYieldResult):
        return "light_yield"
    if isinstance(obj, pd.DataFrame):
        return "table"
    if isinstance(obj, dict) and obj:
        first = next(iter(obj.values()))
        if isinstance(first, pl.AverageWaveform):
            return "average_waveforms"
        if isinstance(first, pl.FitResult):
            return "fit_collection"
        if isinstance(first, pl.SingleCellCalibration):
            return "calibration_collection"
        if isinstance(first, pl.LightYieldResult):
            return "light_yield_collection"
    return "unknown"


def _place_legend(ax: Any, panel_cfg: dict[str, Any], style_cfg: dict[str, Any]) -> None:
    pos = str(panel_cfg.get("legend_pos") or "best")
    if pos == "none":
        return
    handles, labels = ax.get_legend_handles_labels()
    if not handles:
        return
    ncol = max(1, min(6, int(panel_cfg.get("legend_ncol") or 1)))
    frame_alpha = float(panel_cfg.get("legend_alpha") if panel_cfg.get("legend_alpha") is not None else 0.88)
    fs = float(style_cfg.get("legend_fontsize") or 8.8)

    if pos == "outside_right":
        ax.legend(
            loc="upper left",
            bbox_to_anchor=(1.02, 1.0),
            ncol=ncol,
            frameon=True,
            framealpha=frame_alpha,
            fontsize=fs,
            borderaxespad=0.0,
        )
    elif pos == "outside_bottom":
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.18),
            ncol=max(ncol, 2),
            frameon=True,
            framealpha=frame_alpha,
            fontsize=fs,
        )
    else:
        loc_map = {
            "best": "best",
            "upper_right": "upper right",
            "upper_left": "upper left",
            "upper_center": "upper center",
            "lower_right": "lower right",
            "lower_left": "lower left",
        }
        ax.legend(
            loc=loc_map.get(pos, "best"),
            ncol=ncol,
            frameon=True,
            framealpha=frame_alpha,
            fontsize=fs,
            edgecolor="#cbd5e1",
        )


# ---------------------------------------------------------------------------
# Panel Renderer 1: Overlay (Histograms + Fits + Background + Average Waveforms)
# ---------------------------------------------------------------------------


def render_overlay_panel(
    ax: Any,
    panel_cfg: dict[str, Any],
    style_cfg: dict[str, Any],
    data_sources: dict[str, Any],
    run_metadata: dict[str, dict[str, Any]],
    global_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Render overlaid histograms, fitted curves (+ dotted background & peak lines), or waveforms."""
    sources = _resolve_panel_sources(panel_cfg, data_sources)
    metric = str(panel_cfg.get("metric") or "area_vs")
    bins = max(10, min(5000, int(panel_cfg.get("bins") or 150)))
    norm_mode = str(panel_cfg.get("norm_mode") or "none")
    hist_style = str(panel_cfg.get("hist_style") or "filled")  # filled | step | bars | errorbars
    show_fit_bg = bool(panel_cfg.get("show_fit_background", True))
    show_fit_data = bool(panel_cfg.get("show_fit_data", False))
    show_peak_vlines = bool(panel_cfg.get("show_peak_vlines", False))
    show_std_band = bool(panel_cfg.get("show_std_band", True))
    band_type = str(panel_cfg.get("band_type") or "std")  # std | sem
    line_width = float(panel_cfg.get("line_width") or 1.6)
    alpha = float(panel_cfg.get("alpha") if panel_cfg.get("alpha") is not None else 0.9)
    run_filter = set(panel_cfg.get("selected_runs") or [])
    label_tpl = str(panel_cfg.get("legend_template") or "auto")

    x_factor, x_unit_sfx = resolve_axis_unit(panel_cfg.get("x_unit"), panel_cfg.get("x_custom_factor"))
    y_factor, y_unit_sfx = resolve_axis_unit(panel_cfg.get("y_unit"), panel_cfg.get("y_custom_factor"))
    x_min_disp = _opt_float(panel_cfg.get("x_min"))
    x_max_disp = _opt_float(panel_cfg.get("x_max"))
    x_min_raw = (x_min_disp / x_factor) if (x_min_disp is not None and x_factor != 0) else None
    x_max_raw = (x_max_disp / x_factor) if (x_max_disp is not None and x_factor != 0) else None

    use_colorbar = bool(global_cfg.get("use_colorbar", False))
    cmap_name = str(global_cfg.get("colormap") or "coolwarm")
    color_col = str(global_cfg.get("color_by") or "temperature_c")
    palette = list(style_cfg.get("palette") or ["#1f77b4", "#c0392b", "#0b2545", "#2e8b57"])

    # Collect traces first so colors (palette or continuous colormap) and fit-to-hist scaling are consistent
    items: list[dict[str, Any]] = []
    hist_refs: dict[str, dict[str, float]] = {}
    all_hist_refs: list[dict[str, float]] = []
    fit_mus: list[tuple[float, str]] = []
    default_x = "X"
    default_y = "Y"
    has_features = any(meta.get("kind") == "features" for _, _, meta in sources)

    # Pass 1: histograms & waveforms
    for vname, val, vmeta in sources:
        vkind = vmeta.get("kind")
        if vkind == "features":
            for rn, ft in val.items():
                if run_filter and rn not in run_filter:
                    continue
                if metric not in ft.feature_columns or ft.num_active == 0:
                    continue
                raw_col = ft.column(metric, active_only=True)
                fin = raw_col[np.isfinite(raw_col)]
                if fin.size == 0:
                    continue
                val_range = None
                if x_min_raw is not None or x_max_raw is not None:
                    lo_r = x_min_raw if x_min_raw is not None else float(np.min(fin))
                    hi_r = x_max_raw if x_max_raw is not None else float(np.max(fin))
                    if hi_r > lo_r:
                        val_range = (lo_r, hi_r)
                h = pl.compute_feature_histogram(ft, metric, bins=bins, value_range=val_range)
                bw = float(h.bin_edges[1] - h.bin_edges[0]) if len(h.bin_edges) >= 2 else 1.0
                total_c = float(np.sum(h.counts))
                max_c = float(np.max(h.counts)) if len(h.counts) else 0.0
                ref = {"bin_width": bw, "total_counts": total_c, "max_count": max_c}
                hist_refs[rn] = ref
                all_hist_refs.append(ref)

                y_v = h.counts.astype(np.float64, copy=True)
                y_e = h.uncertainties.astype(np.float64, copy=True)
                if norm_mode == "density":
                    denom = total_c * bw
                    if denom > 0:
                        y_v = y_v / denom
                        y_e = y_e / denom
                elif norm_mode == "peak" and max_c > 0:
                    y_v = y_v / max_c
                    y_e = y_e / max_c

                items.append(
                    {
                        "kind": "hist",
                        "var_name": vname,
                        "run_name": rn,
                        "x_edges": h.bin_edges * x_factor,
                        "x": h.bin_centers * x_factor,
                        "y": y_v * y_factor,
                        "yerr": y_e * y_factor,
                        "label": _format_run_label(
                            label_tpl, var_name=vname, run_name=rn, run_metadata=run_metadata, fallback=rn
                        ),
                    }
                )
                default_x = f"{metric.replace('_', ' ').title()} [{x_unit_sfx}]" if x_unit_sfx else metric
                default_y = (
                    "Probability Density"
                    if norm_mode == "density"
                    else ("Normalized Counts" if norm_mode == "peak" else "Counts")
                )

        elif vkind == "average_waveforms":
            for rn, avg in val.items():
                if run_filter and rn not in run_filter:
                    continue
                t_arr = avg.time_axis_s * x_factor
                y_arr = avg.mean_voltage_v.astype(np.float64, copy=True)
                band_arr = (
                    avg.sem_voltage_v.astype(np.float64, copy=True)
                    if band_type == "sem"
                    else avg.std_voltage_v.astype(np.float64, copy=True)
                )
                if norm_mode == "peak":
                    pk = float(np.max(np.abs(y_arr)))
                    if pk > 0:
                        y_arr = y_arr / pk
                        band_arr = band_arr / pk
                elif norm_mode == "density":
                    area = float(np.trapezoid(np.abs(y_arr), t_arr))
                    if area > 0:
                        y_arr = y_arr / area
                        band_arr = band_arr / area

                items.append(
                    {
                        "kind": "waveform",
                        "var_name": vname,
                        "run_name": rn,
                        "x": t_arr,
                        "y": y_arr * y_factor,
                        "band": band_arr * y_factor,
                        "label": _format_run_label(
                            label_tpl, var_name=vname, run_name=rn, run_metadata=run_metadata, fallback=rn
                        ),
                    }
                )
                default_x = f"Time [{x_unit_sfx or 's'}]"
                default_y = (
                    "Normalized Amplitude"
                    if norm_mode == "peak"
                    else (f"Voltage [{y_unit_sfx or 'V'}]" if norm_mode == "none" else "Normalized Area")
                )

        elif vkind == "runs":
            for rn, ds in val.items():
                if run_filter and rn not in run_filter:
                    continue
                avg = pl.compute_average_waveform(ds)
                t_arr = avg.time_axis_s * x_factor
                y_arr = avg.mean_voltage_v.astype(np.float64, copy=True)
                band_arr = (
                    avg.sem_voltage_v.astype(np.float64, copy=True)
                    if band_type == "sem"
                    else avg.std_voltage_v.astype(np.float64, copy=True)
                )
                if norm_mode == "peak":
                    pk = float(np.max(np.abs(y_arr)))
                    if pk > 0:
                        y_arr = y_arr / pk
                        band_arr = band_arr / pk
                items.append(
                    {
                        "kind": "waveform",
                        "var_name": vname,
                        "run_name": rn,
                        "x": t_arr,
                        "y": y_arr * y_factor,
                        "band": band_arr * y_factor,
                        "label": _format_run_label(
                            label_tpl, var_name=vname, run_name=rn, run_metadata=run_metadata, fallback=rn
                        ),
                    }
                )
                default_x = f"Time [{x_unit_sfx or 's'}]"
                default_y = "Normalized Amplitude" if norm_mode == "peak" else f"Voltage [{y_unit_sfx or 'V'}]"

    # Pass 2: fits (single or batch)
    def _pair_hist(rn: str | None) -> dict[str, float] | None:
        if rn and rn in hist_refs:
            return hist_refs[rn]
        if len(all_hist_refs) == 1:
            return all_hist_refs[0]
        return None

    fit_items: list[dict[str, Any]] = []
    for vname, val, vmeta in sources:
        vkind = vmeta.get("kind")
        is_wfm_fit = vmeta.get("source_type") == "average_waveform"
        if vkind == "fit":
            inferred_rn = str(vmeta.get("run_name") or "")
            if not inferred_rn and len(hist_refs) == 1:
                inferred_rn = next(iter(hist_refs))
            elif not inferred_rn and len(items) == 1:
                inferred_rn = str(items[0].get("run_name") or "")
            pairs = [(inferred_rn, val)]
            hist_info_map = {
                inferred_rn: {
                    "bin_width": vmeta.get("hist_bin_width"),
                    "total_counts": vmeta.get("hist_total_counts"),
                    "max_count": vmeta.get("hist_max_count"),
                }
            }
        elif vkind == "fit_collection":
            pairs = list(val.items())
            hist_info_map = vmeta.get("hist_info") if isinstance(vmeta.get("hist_info"), dict) else {}
        else:
            continue

        for rn, fr in pairs:
            if run_filter and rn and rn not in run_filter:
                continue
            f_hmeta = hist_info_map.get(rn) if isinstance(hist_info_map, dict) else None
            paired = _pair_hist(rn) if (has_features and not is_wfm_fit) else None
            yscale = (
                _fit_scale_factor(fr, norm_mode, f_hmeta, paired, auto_match_hist=True)
                if not is_wfm_fit
                else (
                    (1.0 / float(np.max(np.abs(fr.y_curve))))
                    if (norm_mode == "peak" and len(fr.y_curve) and np.max(np.abs(fr.y_curve)) > 0)
                    else 1.0
                )
            )
            mu = fr.parameters.get("mean")
            mu_err = fr.uncertainties.get("mean")
            sig_val = compute_peak_significance(fr)
            lbl_base = _format_run_label(
                label_tpl,
                var_name=vname,
                run_name=rn or None,
                run_metadata=run_metadata,
                fallback=f"{vname}" + (f" ({rn})" if rn else ""),
            )
            if mu is not None and math.isfinite(mu):
                mu_disp = mu * x_factor
                fit_mus.append((mu_disp, lbl_base))
                unit_tag = f" {x_unit_sfx}" if x_unit_sfx else ""
                if mu_err is not None and math.isfinite(mu_err):
                    lbl_full = f"{lbl_base}: {mu_disp:.4g} ± {mu_err * x_factor:.2g}{unit_tag}"
                else:
                    lbl_full = f"{lbl_base}: {mu_disp:.4g}{unit_tag}"
                if sig_val is not None and sig_val > 0 and bool(panel_cfg.get("show_fit_sigma_in_legend", False)):
                    lbl_full += f" [{sig_val:.1f}σ]"
            else:
                lbl_full = lbl_base

            bg_y = evaluate_fit_background(fr) if show_fit_bg else None
            fit_items.append(
                {
                    "kind": "fit",
                    "var_name": vname,
                    "run_name": rn or None,
                    "x": np.asarray(fr.x_curve, dtype=np.float64) * x_factor,
                    "y": np.asarray(fr.y_curve, dtype=np.float64) * yscale * y_factor,
                    "x_data": np.asarray(fr.x_fit, dtype=np.float64) * x_factor,
                    "y_data": np.asarray(fr.y_fit, dtype=np.float64) * yscale * y_factor,
                    "yerr_data": np.sqrt(np.maximum(np.asarray(fr.y_fit, dtype=np.float64), 0.0)) * yscale * y_factor,
                    "bg_y": (bg_y * yscale * y_factor) if bg_y is not None else None,
                    "mu_disp": (mu * x_factor) if (mu is not None and math.isfinite(mu)) else None,
                    "label": lbl_full,
                }
            )
            if not items:
                default_x = f"{str(vmeta.get('metric') or 'X')} [{x_unit_sfx}]" if x_unit_sfx else str(vmeta.get("metric") or "X")
                default_y = "Counts" if not is_wfm_fit else f"Voltage [{y_unit_sfx or 'V'}]"

    # Resolve colors for base items
    sm = None
    if items and use_colorbar:
        meta_vals = _extract_meta_values([it["run_name"] for it in items], run_metadata, color_col)
        if any(v is not None for v in meta_vals):
            sm, item_colors = build_color_mapper(
                meta_vals,
                cmap_name=cmap_name,
                vmin=_opt_float(global_cfg.get("cbar_vmin")),
                vcenter=_opt_float(global_cfg.get("cbar_vcenter")),
                vmax=_opt_float(global_cfg.get("cbar_vmax")),
            )
        else:
            item_colors = [palette[i % len(palette)] for i in range(len(items))]
    else:
        item_colors = [palette[i % len(palette)] for i in range(len(items))]

    # Plot base items
    for it, col in zip(items, item_colors):
        if it["kind"] == "hist":
            if hist_style == "filled":
                ax.stairs(
                    it["y"],
                    it["x_edges"],
                    fill=True,
                    color=col,
                    alpha=min(0.88, alpha),
                    linewidth=0.6,
                    label=it["label"] if not fit_items else None,
                )
            elif hist_style == "bars":
                widths = np.diff(it["x_edges"])
                ax.bar(
                    it["x"],
                    it["y"],
                    width=widths,
                    color=col,
                    alpha=min(0.75, alpha),
                    edgecolor=col,
                    linewidth=0.4,
                    label=it["label"] if not fit_items else None,
                )
            elif hist_style == "errorbars":
                pos = it["y"] > 0
                ax.errorbar(
                    it["x"][pos],
                    it["y"][pos],
                    yerr=it["yerr"][pos],
                    fmt="o",
                    ms=3.2,
                    lw=0.85,
                    color=col,
                    alpha=alpha,
                    label=it["label"] if not fit_items else None,
                )
            else:
                ax.stairs(
                    it["y"],
                    it["x_edges"],
                    fill=False,
                    color=col,
                    linewidth=line_width,
                    alpha=alpha,
                    label=it["label"],
                )
        elif it["kind"] == "waveform":
            ax.plot(it["x"], it["y"], color=col, linewidth=line_width, alpha=alpha, label=it["label"])
            if show_std_band and np.any(it["band"] > 0):
                ax.fill_between(
                    it["x"],
                    it["y"] - it["band"],
                    it["y"] + it["band"],
                    color=col,
                    alpha=min(0.22, alpha * 0.25),
                    linewidth=0.0,
                )

    # Distinct high-contrast fit palette (red / dark navy / forest / amber like PT842_2026-12-22.png)
    fit_palette = ["#c0392b", "#0b2545", "#047857", "#b45309", "#6d28d9", "#be123c"]
    for idx, fi in enumerate(fit_items):
        fcol = fit_palette[idx % len(fit_palette)]
        if show_fit_data:
            ax.errorbar(
                fi["x_data"],
                fi["y_data"],
                yerr=fi["yerr_data"] if norm_mode == "none" else None,
                fmt="o",
                ms=3.0,
                lw=0.8,
                color="#2563eb",
                alpha=0.85,
                zorder=3,
            )
        ax.plot(
            fi["x"],
            fi["y"],
            color=fcol,
            linewidth=max(line_width, 1.8),
            label=fi["label"],
            zorder=5,
        )
        if fi["bg_y"] is not None:
            ax.plot(
                fi["x"],
                fi["bg_y"],
                color=fcol,
                linestyle=":",
                linewidth=max(1.2, line_width * 0.85),
                label="background" if idx == 0 else None,
                zorder=4,
            )
        if show_peak_vlines and fi["mu_disp"] is not None:
            ax.axvline(fi["mu_disp"], color=fcol, linestyle="-", linewidth=1.0, alpha=0.85, zorder=4)

    apply_axes_style(ax, style_cfg, panel_cfg, default_xlabel=default_x, default_ylabel=default_y)
    _place_legend(ax, panel_cfg, style_cfg)
    return {
        "scalar_mappable": sm,
        "fit_mus": fit_mus,
        "y_values": [],
        "points": [],
    }


# ---------------------------------------------------------------------------
# Panel Renderer 2: XY Trend (Error Bars, Hollow/Filled Markers, Colorbar)
# ---------------------------------------------------------------------------


def _resolve_trend_dataframe(
    sources: list[tuple[str, Any, dict[str, Any]]],
    run_metadata: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    """Assemble a tidy per-run DataFrame from any combination of tables, fits, calibrations, and LY."""
    rows_by_run: dict[str, dict[str, Any]] = {}

    def _ensure_row(rn: str) -> dict[str, Any]:
        if rn not in rows_by_run:
            rows_by_run[rn] = {"run_name": rn, **dict(run_metadata.get(rn, {}))}
        return rows_by_run[rn]

    for vname, val, vmeta in sources:
        vkind = vmeta.get("kind")
        if vkind == "table" and isinstance(val, pd.DataFrame):
            if "run_name" in val.columns:
                for _, r in val.iterrows():
                    rn = str(r["run_name"])
                    entry = _ensure_row(rn)
                    for col in val.columns:
                        if col != "run_name" and col not in entry:
                            entry[col] = r[col]
                        if col != "run_name":
                            entry[f"{vname}__{col}"] = r[col]
            else:
                for idx, r in val.iterrows():
                    rn = f"row_{idx}"
                    entry = _ensure_row(rn)
                    for col in val.columns:
                        entry[col] = r[col]
                        entry[f"{vname}__{col}"] = r[col]
        elif vkind == "fit_collection":
            for rn, fr in val.items():
                entry = _ensure_row(rn)
                for pname in fr.parameter_names:
                    entry[f"{vname}__{pname}"] = float(fr.parameters[pname])
                    entry[f"{vname}__{pname}_err"] = float(fr.uncertainties[pname])
                if fr.reduced_chi2 is not None:
                    entry[f"{vname}__reduced_chi2"] = float(fr.reduced_chi2)
        elif vkind == "calibration_collection":
            for rn, cal in val.items():
                entry = _ensure_row(rn)
                entry[f"{vname}__single_cell_value"] = float(cal.single_cell_value)
                entry[f"{vname}__single_cell_value_err"] = float(cal.single_cell_uncertainty)
        elif vkind == "light_yield_collection":
            for rn, ly in val.items():
                entry = _ensure_row(rn)
                entry[f"{vname}__photoelectrons"] = float(ly.photoelectrons)
                entry[f"{vname}__photoelectrons_err"] = float(ly.photoelectrons_uncertainty)
                if ly.light_yield_pe_per_mev is not None:
                    entry[f"{vname}__light_yield_pe_per_mev"] = float(ly.light_yield_pe_per_mev)
                    entry[f"{vname}__light_yield_pe_per_mev_err"] = float(ly.light_yield_uncertainty_pe_per_mev or 0.0)
                if ly.photons_per_mev is not None:
                    entry[f"{vname}__photons_per_mev"] = float(ly.photons_per_mev)
                    entry[f"{vname}__photons_per_mev_err"] = float(ly.photons_per_mev_uncertainty or 0.0)

    return pd.DataFrame(list(rows_by_run.values())) if rows_by_run else pd.DataFrame()


def render_trend_panel(
    ax: Any,
    panel_cfg: dict[str, Any],
    style_cfg: dict[str, Any],
    data_sources: dict[str, Any],
    run_metadata: dict[str, dict[str, Any]],
    global_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Render XY trend scatter/line plots with X/Y error bars, hollow/filled markers, and continuous colorbars."""
    sources = _resolve_panel_sources(panel_cfg, data_sources)
    df = _resolve_trend_dataframe(sources, run_metadata)
    if df.empty:
        ax.text(0.5, 0.5, "No tabular / series data available for Trend panel.", ha="center", va="center", transform=ax.transAxes)
        apply_axes_style(ax, style_cfg, panel_cfg)
        return {"scalar_mappable": None, "fit_mus": [], "y_values": [], "points": []}

    x_col = str(panel_cfg.get("x_column") or "").strip()
    if not x_col or x_col not in df.columns:
        for cand in ("temperature_c", "temperature_k", "resistance_ohm", "voltage_v", "x"):
            if cand in df.columns:
                x_col = cand
                break
    x_err_col = str(panel_cfg.get("x_err_column") or "").strip()
    if not x_err_col and x_col and f"{x_col}_err" in df.columns:
        x_err_col = f"{x_col}_err"

    y_cols_raw = panel_cfg.get("y_columns") or []
    y_cols = [c for c in y_cols_raw if c in df.columns]
    if not y_cols:
        skip = {"run_name", "x", "x_err", x_col, x_err_col, "date", "sample", "sources", "run_type"}
        y_cols = [
            c
            for c in df.columns
            if c not in skip
            and not c.endswith("_err")
            and pd.api.types.is_numeric_dtype(df[c])
        ][:2]

    x_factor, x_unit_sfx = resolve_axis_unit(panel_cfg.get("x_unit"), panel_cfg.get("x_custom_factor"))
    y_factor, y_unit_sfx = resolve_axis_unit(panel_cfg.get("y_unit"), panel_cfg.get("y_custom_factor"))
    show_yerr = bool(panel_cfg.get("show_error_bars", True))
    show_xerr = bool(panel_cfg.get("show_x_error_bars", True))
    connect_lines = bool(panel_cfg.get("connect_lines", False))
    marker_size = float(panel_cfg.get("marker_size") or 6.0)
    line_width = float(panel_cfg.get("line_width") or 1.4)
    hollow_alt = bool(panel_cfg.get("alternate_hollow_markers", True))
    markers_cycle = list(panel_cfg.get("markers") or ["o", "o", "s", "^", "D", "v"])
    palette = list(style_cfg.get("palette") or ["#1f77b4", "#c0392b", "#2e8b57", "#d97706"])

    use_colorbar = bool(global_cfg.get("use_colorbar", False))
    cmap_name = str(global_cfg.get("colormap") or "coolwarm")
    color_col = str(global_cfg.get("color_by") or "temperature_c")
    label_tpl = str(panel_cfg.get("legend_template") or "auto")

    run_names = [str(r) for r in df["run_name"].tolist()] if "run_name" in df.columns else [f"#{i}" for i in range(len(df))]
    if x_col and x_col in df.columns and pd.api.types.is_numeric_dtype(df[x_col]):
        x_vals = pd.to_numeric(df[x_col], errors="coerce").to_numpy(dtype=np.float64) * x_factor
        order = np.argsort(np.where(np.isfinite(x_vals), x_vals, np.inf))
        df = df.iloc[order].reset_index(drop=True)
        run_names = [run_names[i] for i in order]
        x_vals = x_vals[order]
    else:
        x_vals = np.arange(len(df), dtype=np.float64)

    x_errs = (
        pd.to_numeric(df[x_err_col], errors="coerce").to_numpy(dtype=np.float64) * x_factor
        if (show_xerr and x_err_col and x_err_col in df.columns)
        else None
    )

    sm = None
    point_colors: list[Any] | None = None
    if use_colorbar:
        cvals = (
            pd.to_numeric(df[color_col], errors="coerce").tolist()
            if (color_col in df.columns)
            else _extract_meta_values(run_names, run_metadata, color_col)
        )
        if any(v is not None and math.isfinite(float(v)) for v in cvals):
            sm, point_colors = build_color_mapper(
                [float(v) if (v is not None and math.isfinite(float(v))) else None for v in cvals],
                cmap_name=cmap_name,
                vmin=_opt_float(global_cfg.get("cbar_vmin")),
                vcenter=_opt_float(global_cfg.get("cbar_vcenter")),
                vmax=_opt_float(global_cfg.get("cbar_vmax")),
            )

    all_y_vals: list[float] = []
    recorded_points: list[dict[str, Any]] = []

    for s_idx, ycol in enumerate(y_cols):
        y_vals = pd.to_numeric(df[ycol], errors="coerce").to_numpy(dtype=np.float64) * y_factor
        err_col = f"{ycol}_err"
        y_errs = (
            pd.to_numeric(df[err_col], errors="coerce").to_numpy(dtype=np.float64) * y_factor
            if (show_yerr and err_col in df.columns)
            else None
        )
        finite_mask = np.isfinite(x_vals) & np.isfinite(y_vals)
        if not np.any(finite_mask):
            continue

        all_y_vals.extend(y_vals[finite_mask].tolist())
        mk = markers_cycle[s_idx % len(markers_cycle)]
        is_hollow = hollow_alt and (s_idx % 2 == 1)
        series_col = palette[s_idx % len(palette)]
        pretty_y = ycol.replace("__", " · ").replace("_", " ")

        if point_colors is not None:
            if connect_lines:
                ax.plot(x_vals[finite_mask], y_vals[finite_mask], color="#94a3b8", lw=line_width * 0.75, zorder=2)
            for idx in np.flatnonzero(finite_mask):
                pcol = point_colors[idx]
                pt_lbl = _format_run_label(
                    label_tpl,
                    var_name=pretty_y,
                    run_name=run_names[idx],
                    run_metadata=run_metadata,
                    fallback=f"{run_names[idx]} ({pretty_y})" if len(y_cols) > 1 else run_names[idx],
                )
                ax.errorbar(
                    x_vals[idx],
                    y_vals[idx],
                    xerr=float(x_errs[idx]) if (x_errs is not None and np.isfinite(x_errs[idx])) else None,
                    yerr=float(y_errs[idx]) if (y_errs is not None and np.isfinite(y_errs[idx])) else None,
                    fmt=mk,
                    ms=marker_size,
                    color=pcol,
                    mfc="none" if is_hollow else pcol,
                    mec=pcol,
                    mew=1.3 if is_hollow else 0.9,
                    elinewidth=1.25,
                    capsize=0.0,
                    label=pt_lbl if len(run_names) <= 24 else None,
                    zorder=4,
                )
                recorded_points.append(
                    {"x": float(x_vals[idx]), "y": float(y_vals[idx]), "run_name": run_names[idx], "series": ycol}
                )
        else:
            fmt = f"{mk}-" if connect_lines else mk
            ax.errorbar(
                x_vals[finite_mask],
                y_vals[finite_mask],
                xerr=x_errs[finite_mask] if x_errs is not None else None,
                yerr=y_errs[finite_mask] if y_errs is not None else None,
                fmt=fmt,
                ms=marker_size,
                lw=line_width,
                color=series_col,
                mfc="none" if is_hollow else series_col,
                mec=series_col,
                mew=1.3 if is_hollow else 0.9,
                elinewidth=1.2,
                capsize=2.0,
                label=pretty_y,
                zorder=4,
            )
            for idx in np.flatnonzero(finite_mask):
                recorded_points.append(
                    {"x": float(x_vals[idx]), "y": float(y_vals[idx]), "run_name": run_names[idx], "series": ycol}
                )

    def_x = f"{x_col.replace('_', ' ').title()} [{x_unit_sfx}]" if (x_col and x_unit_sfx) else (x_col or "Run Index")
    def_y = f"{y_cols[0].replace('__', ' · ')} [{y_unit_sfx}]" if (y_cols and y_unit_sfx) else (y_cols[0] if y_cols else "Value")
    apply_axes_style(ax, style_cfg, panel_cfg, default_xlabel=def_x, default_ylabel=def_y)
    _place_legend(ax, panel_cfg, style_cfg)
    return {
        "scalar_mappable": sm,
        "fit_mus": [],
        "y_values": all_y_vals,
        "points": recorded_points,
    }


# ---------------------------------------------------------------------------
# Panel Renderer 3: Small Multiples (Stacked Per-Run Waveforms/Histograms)
# ---------------------------------------------------------------------------


def render_small_multiples_panels(
    axes: list[Any],
    panel_cfg: dict[str, Any],
    style_cfg: dict[str, Any],
    data_sources: dict[str, Any],
    run_metadata: dict[str, dict[str, Any]],
    global_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Render one run per stacked subplot sharing X (e.g. Average_non_superposed)."""
    sources = _resolve_panel_sources(panel_cfg, data_sources)
    x_factor, x_unit_sfx = resolve_axis_unit(panel_cfg.get("x_unit"), panel_cfg.get("x_custom_factor"))
    y_factor, y_unit_sfx = resolve_axis_unit(panel_cfg.get("y_unit"), panel_cfg.get("y_custom_factor"))
    norm_mode = str(panel_cfg.get("norm_mode") or "peak")
    show_std_band = bool(panel_cfg.get("show_std_band", True))
    line_width = float(panel_cfg.get("line_width") or 1.4)
    cmap_name = str(global_cfg.get("colormap") or "coolwarm")
    color_col = str(global_cfg.get("color_by") or "temperature_c")
    label_tpl = str(panel_cfg.get("legend_template") or "temperature_plain")

    entries: list[dict[str, Any]] = []
    for vname, val, vmeta in sources:
        vkind = vmeta.get("kind")
        if vkind == "average_waveforms":
            for rn, avg in val.items():
                y_arr = avg.mean_voltage_v.astype(np.float64, copy=True)
                b_arr = avg.std_voltage_v.astype(np.float64, copy=True)
                if norm_mode == "peak":
                    pk = float(np.max(np.abs(y_arr)))
                    if pk > 0:
                        y_arr = y_arr / pk
                        b_arr = b_arr / pk
                entries.append(
                    {
                        "run_name": rn,
                        "x": avg.time_axis_s * x_factor,
                        "y": y_arr * y_factor,
                        "band": b_arr * y_factor,
                        "label": _format_run_label(label_tpl, var_name=vname, run_name=rn, run_metadata=run_metadata, fallback=rn),
                    }
                )
        elif vkind == "runs":
            for rn, ds in val.items():
                avg = pl.compute_average_waveform(ds)
                y_arr = avg.mean_voltage_v.astype(np.float64, copy=True)
                b_arr = avg.std_voltage_v.astype(np.float64, copy=True)
                if norm_mode == "peak":
                    pk = float(np.max(np.abs(y_arr)))
                    if pk > 0:
                        y_arr = y_arr / pk
                        b_arr = b_arr / pk
                entries.append(
                    {
                        "run_name": rn,
                        "x": avg.time_axis_s * x_factor,
                        "y": y_arr * y_factor,
                        "band": b_arr * y_factor,
                        "label": _format_run_label(label_tpl, var_name=vname, run_name=rn, run_metadata=run_metadata, fallback=rn),
                    }
                )

    # Sort entries by metadata color column if available (cold -> warm)
    cvals = _extract_meta_values([e["run_name"] for e in entries], run_metadata, color_col)
    if any(v is not None for v in cvals):
        order = sorted(range(len(entries)), key=lambda i: (cvals[i] is None, cvals[i] if cvals[i] is not None else 0.0))
        entries = [entries[i] for i in order]
        cvals = [cvals[i] for i in order]

    sm, cols = build_color_mapper(
        cvals,
        cmap_name=cmap_name,
        vmin=_opt_float(global_cfg.get("cbar_vmin")),
        vcenter=_opt_float(global_cfg.get("cbar_vcenter")),
        vmax=_opt_float(global_cfg.get("cbar_vmax")),
    )

    n = min(len(axes), len(entries))
    for i in range(n):
        ax = axes[i]
        e = entries[i]
        col = cols[i]
        ax.plot(e["x"], e["y"], color=col, lw=line_width, label=e["label"])
        if show_std_band and np.any(e["band"] > 0):
            ax.fill_between(e["x"], e["y"] - e["band"], e["y"] + e["band"], color=col, alpha=0.22, lw=0.0)
        is_last = i == n - 1
        sub_cfg = dict(panel_cfg)
        sub_cfg["title"] = panel_cfg.get("title", "") if i == 0 else ""
        sub_cfg["x_label"] = (panel_cfg.get("x_label") or f"Time [{x_unit_sfx or 's'}]") if is_last else ""
        sub_cfg["y_label"] = ""
        apply_axes_style(ax, style_cfg, sub_cfg)
        if not is_last:
            ax.tick_params(labelbottom=False)
        ax.legend(loc="upper right", frameon=True, framealpha=0.85, fontsize=float(style_cfg.get("legend_fontsize") or 8.5))

    return {"scalar_mappable": sm if bool(global_cfg.get("use_colorbar", False)) else None, "fit_mus": [], "y_values": [], "points": []}


register_panel_renderer("overlay", render_overlay_panel)
register_panel_renderer("trend", render_trend_panel)
register_panel_renderer("small_multiples", render_small_multiples_panels)


# ---------------------------------------------------------------------------
# Extensible Annotation Renderers
# ---------------------------------------------------------------------------


def _render_vline(ax: Any, ann: dict[str, Any], ctx: dict[str, Any], panel_cfg: dict[str, Any]) -> None:
    x_raw = _opt_float(ann.get("value"))
    if x_raw is None:
        return
    ax.axvline(
        x_raw,
        color=str(ann.get("color") or "#111827"),
        linestyle=str(ann.get("linestyle") or "--"),
        linewidth=float(ann.get("linewidth") or 1.1),
        alpha=float(ann.get("alpha") or 0.9),
        label=str(ann.get("label") or "") or None,
        zorder=6,
    )


def _render_hline(ax: Any, ann: dict[str, Any], ctx: dict[str, Any], panel_cfg: dict[str, Any]) -> None:
    y_raw = _opt_float(ann.get("value"))
    if y_raw is None and str(ann.get("mode") or "") == "auto_mean" and ctx.get("y_values"):
        y_raw = float(np.mean(ctx["y_values"]))
    if y_raw is None:
        return
    ax.axhline(
        y_raw,
        color=str(ann.get("color") or "#111827"),
        linestyle=str(ann.get("linestyle") or "-"),
        linewidth=float(ann.get("linewidth") or 1.2),
        alpha=float(ann.get("alpha") or 0.9),
        label=str(ann.get("label") or "") or None,
        zorder=6,
    )


def _render_hband(ax: Any, ann: dict[str, Any], ctx: dict[str, Any], panel_cfg: dict[str, Any]) -> None:
    lo = _opt_float(ann.get("min_val"))
    hi = _opt_float(ann.get("max_val"))
    if (lo is None or hi is None) and ann.get("center") not in (None, "") and ann.get("rel_pct") not in (None, ""):
        c = _opt_float(ann.get("center"))
        pct = _opt_float(ann.get("rel_pct"))
        if c is not None and pct is not None:
            lo, hi = c * (1.0 - pct / 100.0), c * (1.0 + pct / 100.0)
    elif (lo is None or hi is None) and str(ann.get("mode") or "") == "auto_mean_pct" and ctx.get("y_values"):
        c = float(np.mean(ctx["y_values"]))
        pct = _opt_float(ann.get("rel_pct")) or 5.0
        lo, hi = c * (1.0 - pct / 100.0), c * (1.0 + pct / 100.0)
    if lo is None or hi is None:
        return
    ax.axhspan(
        lo,
        hi,
        color=str(ann.get("color") or "#9ca3af"),
        alpha=float(ann.get("alpha") or 0.22),
        label=str(ann.get("label") or "") or None,
        zorder=1,
    )


def _render_vband(ax: Any, ann: dict[str, Any], ctx: dict[str, Any], panel_cfg: dict[str, Any]) -> None:
    lo = _opt_float(ann.get("min_val"))
    hi = _opt_float(ann.get("max_val"))
    if lo is None or hi is None:
        return
    ax.axvspan(
        lo,
        hi,
        color=str(ann.get("color") or "#9ca3af"),
        alpha=float(ann.get("alpha") or 0.18),
        label=str(ann.get("label") or "") or None,
        zorder=1,
    )


def _render_point_labels(ax: Any, ann: dict[str, Any], ctx: dict[str, Any], panel_cfg: dict[str, Any]) -> None:
    points = ctx.get("points") or []
    run_meta = ctx.get("run_metadata") or {}
    cols = [c.strip() for c in str(ann.get("meta_cols") or "resistance_ohm,voltage_v").split(",") if c.strip()]
    fs = float(ann.get("fontsize") or 7.5)
    for pt in points:
        rn = pt["run_name"]
        meta = run_meta.get(rn, {})
        parts: list[str] = []
        for c in cols:
            v = meta.get(c)
            if v is not None and str(v).strip() != "":
                if c == "resistance_ohm":
                    parts.append(f"PT{float(v):g}")
                elif c == "voltage_v":
                    parts.append(f"{float(v):.1f} V")
                elif c == "temperature_c":
                    parts.append(f"{float(v):.1f} °C")
                else:
                    parts.append(str(v))
        txt = "\n".join(parts) if parts else rn
        ax.annotate(
            txt,
            (pt["x"], pt["y"]),
            textcoords="offset points",
            xytext=(5, 4),
            fontsize=fs,
            color=str(ann.get("color") or "#1f2937"),
            zorder=7,
        )


def _render_textbox(ax: Any, ann: dict[str, Any], ctx: dict[str, Any], panel_cfg: dict[str, Any]) -> None:
    text = str(ann.get("text") or "").strip()
    if not text:
        return
    x = _opt_float(ann.get("x"))
    y = _opt_float(ann.get("y"))
    loc = str(ann.get("loc") or "upper_left")
    loc_coords = {
        "upper_left": (0.04, 0.94, "left", "top"),
        "upper_right": (0.96, 0.94, "right", "top"),
        "lower_left": (0.04, 0.06, "left", "bottom"),
        "lower_right": (0.96, 0.06, "right", "bottom"),
    }
    dx, dy, ha, va = loc_coords.get(loc, (0.04, 0.94, "left", "top"))
    px = x if x is not None else dx
    py = y if y is not None else dy
    use_data = bool(ann.get("data_coords", False))
    ax.text(
        px,
        py,
        text,
        transform=ax.transData if use_data else ax.transAxes,
        ha=ha,
        va=va,
        fontsize=float(ann.get("fontsize") or 9.0),
        color=str(ann.get("color") or "#111827"),
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#cbd5e1", "alpha": 0.9},
        zorder=8,
    )


register_annotation_renderer("vline", _render_vline)
register_annotation_renderer("hline", _render_hline)
register_annotation_renderer("hband", _render_hband)
register_annotation_renderer("vband", _render_vband)
register_annotation_renderer("point_labels", _render_point_labels)
register_annotation_renderer("textbox", _render_textbox)
