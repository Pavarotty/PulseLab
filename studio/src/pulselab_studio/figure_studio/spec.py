"""Specification normalization, dynamic GridSpec composer helpers, and data-source resolution for Figure Composer."""

from __future__ import annotations

import copy
from typing import Any

import pandas as pd

import pulselab as pl
from pulselab.plotting.figures import default_figure_spec, default_panel_spec
from pulselab.plotting.layouts import FIGURE_LAYOUT_REGISTRY
from pulselab.plotting.styles import get_figure_style
from pulselab_studio.models import AnalysisTab, PipelineBlock, StudioSession, TabVariable

# Quick-start templates that populate the dynamic GridSpec composer (never locking the user in!)
GRID_QUICK_TEMPLATES: dict[str, dict[str, Any]] = {
    "single": {
        "label": "1×1",
        "layout": "dynamic_grid",
        "slots": [{"row": 0, "width_ratio": 1.0}],
        "row_ratios": [1.0],
    },
    "side_by_side": {
        "label": "1×2",
        "layout": "dynamic_grid",
        "slots": [{"row": 0, "width_ratio": 1.0}, {"row": 0, "width_ratio": 1.0}],
        "row_ratios": [1.0],
    },
    "stacked": {
        "label": "2×1",
        "layout": "dynamic_grid",
        "slots": [{"row": 0, "width_ratio": 1.0}, {"row": 1, "width_ratio": 1.0}],
        "row_ratios": [1.0, 1.0],
    },
    "overview_zoom_2": {
        "label": "1 + 2 Zoom",
        "layout": "dynamic_grid",
        "slots": [
            {"row": 0, "width_ratio": 1.0},
            {"row": 1, "width_ratio": 1.0, "zoom": True},
            {"row": 1, "width_ratio": 1.0, "zoom": True},
        ],
        "row_ratios": [1.15, 1.0],
    },
    "overview_zoom_3": {
        "label": "1 + 3 Zoom",
        "layout": "dynamic_grid",
        "slots": [
            {"row": 0, "width_ratio": 1.0},
            {"row": 1, "width_ratio": 1.0, "zoom": True},
            {"row": 1, "width_ratio": 1.0, "zoom": True},
            {"row": 1, "width_ratio": 1.0, "zoom": True},
        ],
        "row_ratios": [1.15, 1.0],
    },
    "grid_2x2": {
        "label": "2×2",
        "layout": "dynamic_grid",
        "slots": [
            {"row": 0, "width_ratio": 1.0},
            {"row": 0, "width_ratio": 1.0},
            {"row": 1, "width_ratio": 1.0},
            {"row": 1, "width_ratio": 1.0},
        ],
        "row_ratios": [1.0, 1.0],
    },
    "small_multiples": {
        "label": "Auto Multiples",
        "layout": "small_multiples",
        "slots": [{"row": 0, "width_ratio": 1.0}],
        "row_ratios": [1.0],
    },
}

_LEGACY_ROW_MAPS: dict[str, list[int]] = {
    "single": [0],
    "side_by_side": [0, 0],
    "stacked": [0, 1],
    "overview_zoom_1": [0, 1],
    "overview_zoom_2": [0, 1, 1],
}


def _infer_panel_kind_from_output(blk: PipelineBlock, src_vars: list[TabVariable]) -> str:
    omode = str(blk.params.get("output_mode") or "table")
    if omode == "trend":
        return "trend"
    if omode == "overlay":
        return "overlay"
    kinds = {v.kind for v in src_vars}
    if kinds & {"features", "average_waveforms", "runs", "fit"}:
        return "overlay"
    return "trend"


def normalize_panel_rows(spec: dict[str, Any]) -> None:
    """Compact panel row indices to contiguous ``0..R-1`` and keep ``row_ratios`` aligned."""
    panels = list(spec.get("panels") or [])
    if not panels:
        return
    unique_rows = sorted({int(pc.get("row") or 0) for pc in panels})
    remap = {old_r: new_r for new_r, old_r in enumerate(unique_rows)}
    for pc in panels:
        pc["row"] = remap[int(pc.get("row") or 0)]
        pc["width_ratio"] = max(0.1, float(pc.get("width_ratio") or 1.0))

    n_rows = len(unique_rows)
    lopts = spec.setdefault("layout_opts", {})
    old_ratios = list(lopts.get("row_ratios") or [])
    lopts["row_ratios"] = [
        max(0.1, float(old_ratios[i])) if i < len(old_ratios) and old_ratios[i] not in (None, "") else 1.0
        for i in range(n_rows)
    ]

    # Auto-bump dimensions sensibly when growing multi-row / multi-col grids
    so = spec.setdefault("style_overrides", {})
    max_cols = max(sum(1 for pc in panels if pc["row"] == r) for r in range(n_rows))
    if n_rows >= 2 and float(so.get("height_in") or 4.9) < 6.5:
        so["height_in"] = min(18.0, round(3.4 * n_rows + 0.4, 2))
    if max_cols >= 2 and float(so.get("width_in") or 7.4) < 9.2:
        so["width_in"] = min(16.0, round(4.8 * max_cols, 2))


def promote_to_dynamic_grid(spec: dict[str, Any]) -> None:
    """Convert any legacy named layout into ``dynamic_grid`` while preserving its exact row arrangement."""
    layout_key = str(spec.get("layout") or "dynamic_grid")
    if layout_key == "dynamic_grid":
        normalize_panel_rows(spec)
        return
    panels = list(spec.get("panels") or [])
    if not panels:
        panels = [default_panel_spec()]
    row_map = _LEGACY_ROW_MAPS.get(layout_key)
    for idx, pc in enumerate(panels):
        if row_map and idx < len(row_map):
            pc["row"] = row_map[idx]
        else:
            pc.setdefault("row", 0)
        pc.setdefault("width_ratio", 1.0)
    spec["layout"] = "dynamic_grid"
    spec["panels"] = panels
    normalize_panel_rows(spec)


def _sync_panels_for_layout(spec: dict[str, Any], default_kind: str = "overlay") -> None:
    layout_key = str(spec.get("layout") or "dynamic_grid")
    panels = list(spec.get("panels") or [])
    if not panels:
        panels = [default_panel_spec(panel_kind=default_kind)]

    if layout_key == "dynamic_grid":
        for pc in panels:
            pc.setdefault("row", 0)
            pc.setdefault("width_ratio", 1.0)
        spec["panels"] = panels
        normalize_panel_rows(spec)
        return

    defn = FIGURE_LAYOUT_REGISTRY.get(layout_key, FIGURE_LAYOUT_REGISTRY["single"])
    target_n = max(1, defn.default_panel_count)
    while len(panels) < target_n:
        base_clone = copy.deepcopy(panels[0])
        if layout_key.startswith("overview_zoom"):
            base_clone["log_y"] = False
            base_clone["hist_style"] = "errorbars"
            base_clone["show_fit_background"] = True
            base_clone["show_peak_vlines"] = True
            base_clone["title"] = f"Zoom Panel {len(panels)}"
        else:
            base_clone["title"] = f"Panel {len(panels) + 1}"
        panels.append(base_clone)
    spec["panels"] = panels[:target_n]
    so = spec.setdefault("style_overrides", {})
    if layout_key in ("stacked", "overview_zoom_1", "overview_zoom_2") and float(so.get("height_in") or 4.9) < 6.5:
        so["height_in"] = 7.2
    elif layout_key == "side_by_side" and float(so.get("width_in") or 7.4) < 9.5:
        so["width_in"] = 10.5


def apply_grid_template(spec: dict[str, Any], tpl_key: str) -> None:
    """Apply a quick-start GridSpec template cleanly while preserving existing panel source data."""
    tpl = GRID_QUICK_TEMPLATES.get(tpl_key)
    if tpl is None:
        return
    base_panels = list(spec.get("panels") or [default_panel_spec()])
    if tpl["layout"] == "small_multiples":
        spec["layout"] = "small_multiples"
        spec["panels"] = [copy.deepcopy(base_panels[0])]
        spec["panels"][0]["row"] = 0
        spec["panels"][0]["width_ratio"] = 1.0
        return

    slots = list(tpl["slots"])
    new_panels: list[dict[str, Any]] = []
    for i, slot in enumerate(slots):
        if i < len(base_panels):
            pc = copy.deepcopy(base_panels[i])
        else:
            pc = copy.deepcopy(base_panels[0])
            if slot.get("zoom"):
                pc["log_y"] = False
                pc["hist_style"] = "errorbars"
                pc["fit_data_style"] = "errorbars"
                pc["fit_zoom_mode"] = "context"
                pc["match_runs_to_fits"] = True
                pc["show_fit_background"] = True
                pc["show_peak_vlines"] = True
                pc["title"] = f"Zoom {i}"
            else:
                pc["title"] = f"Panel {i + 1}"
        pc["row"] = int(slot.get("row", 0))
        pc["width_ratio"] = float(slot.get("width_ratio", 1.0))
        new_panels.append(pc)

    spec["layout"] = "dynamic_grid"
    spec["panels"] = new_panels
    spec.setdefault("layout_opts", {})["row_ratios"] = list(tpl.get("row_ratios") or [1.0])
    normalize_panel_rows(spec)


def add_panel_to_spec(spec: dict[str, Any], *, new_row: bool = False, clone_from: int = 0) -> int:
    """Append a new panel either on the same row as ``clone_from`` or on a new row below."""
    promote_to_dynamic_grid(spec)
    panels = list(spec.get("panels") or [])
    src_idx = max(0, min(clone_from, len(panels) - 1))
    clone = copy.deepcopy(panels[src_idx])
    clone["title"] = f"Panel {len(panels) + 1}"
    clone["width_ratio"] = 1.0
    if new_row:
        max_row = max(int(pc.get("row") or 0) for pc in panels)
        clone["row"] = max_row + 1
    else:
        clone["row"] = int(panels[src_idx].get("row") or 0)
    panels.append(clone)
    spec["panels"] = panels
    normalize_panel_rows(spec)
    return len(panels) - 1


def remove_panel_from_spec(spec: dict[str, Any], idx: int) -> int:
    """Remove panel ``idx`` (if at least 2 panels exist) and remap annotation indices cleanly."""
    promote_to_dynamic_grid(spec)
    panels = list(spec.get("panels") or [])
    if len(panels) <= 1 or not (0 <= idx < len(panels)):
        return max(0, min(idx, len(panels) - 1))
    panels.pop(idx)
    spec["panels"] = panels
    # Keep annotations attached to their panels
    kept_anns: list[dict[str, Any]] = []
    for ann in list(spec.get("annotations") or []):
        if not isinstance(ann, dict):
            continue
        pi = int(ann.get("panel_index") or 0)
        if pi == idx:
            continue
        if pi > idx:
            ann = dict(ann)
            ann["panel_index"] = pi - 1
        kept_anns.append(ann)
    spec["annotations"] = kept_anns
    normalize_panel_rows(spec)
    return max(0, min(idx, len(panels) - 1))


def move_panel_in_spec(spec: dict[str, Any], idx: int, direction: int) -> int:
    """Swap panel ``idx`` with ``idx + direction`` in order (swapping annotations too)."""
    promote_to_dynamic_grid(spec)
    panels = list(spec.get("panels") or [])
    target = idx + direction
    if not (0 <= idx < len(panels)) or not (0 <= target < len(panels)):
        return max(0, min(idx, len(panels) - 1))
    panels[idx], panels[target] = panels[target], panels[idx]
    spec["panels"] = panels
    for ann in list(spec.get("annotations") or []):
        if not isinstance(ann, dict):
            continue
        pi = int(ann.get("panel_index") or 0)
        if pi == idx:
            ann["panel_index"] = target
        elif pi == target:
            ann["panel_index"] = idx
    normalize_panel_rows(spec)
    return target


def shift_panel_row_in_spec(spec: dict[str, Any], idx: int, delta_row: int) -> None:
    """Move panel ``idx`` up one row (``delta_row=-1``) or down one row (``delta_row=+1``)."""
    promote_to_dynamic_grid(spec)
    panels = list(spec.get("panels") or [])
    if not (0 <= idx < len(panels)):
        return
    cur_r = int(panels[idx].get("row") or 0)
    if delta_row < 0:
        if cur_r > 0:
            panels[idx]["row"] = cur_r - 1
        else:
            # If this panel shares row 0 with siblings, bump it into a new top row
            siblings = sum(1 for pc in panels if int(pc.get("row") or 0) == 0)
            if siblings > 1:
                for i, pc in enumerate(panels):
                    if i != idx:
                        pc["row"] = int(pc.get("row") or 0) + 1
                panels[idx]["row"] = 0
    elif delta_row > 0:
        panels[idx]["row"] = cur_r + 1
    spec["panels"] = panels
    normalize_panel_rows(spec)


def ensure_paper_spec(
    blk: PipelineBlock,
    src_vars: list[TabVariable],
    session: StudioSession,
) -> dict[str, Any]:
    """Return a valid, normalized Figure Composer ``paper_spec`` dict seeded from ``blk.params``."""
    raw = blk.params.get("paper_spec")
    default_kind = _infer_panel_kind_from_output(blk, src_vars)

    if not isinstance(raw, dict) or not raw.get("panels"):
        spec = default_figure_spec(layout="dynamic_grid", style_preset="paper_serif", panel_kind=default_kind)
        p = blk.params
        p0 = spec["panels"][0]
        p0["row"] = 0
        p0["width_ratio"] = 1.0
        p0["source_vars"] = [v.name for v in src_vars]
        p0["metric"] = str(p.get("overlay_metric") or "area_vs")
        p0["bins"] = int(p.get("overlay_bins") or 200)
        p0["log_x"] = bool(p.get("log_x", False))
        p0["log_y"] = bool(p.get("log_y", False))
        p0["x_min"] = p.get("x_min")
        p0["x_max"] = p.get("x_max")
        p0["y_min"] = p.get("y_min")
        p0["y_max"] = p.get("y_max")
        p0["title"] = str(p.get("plot_title") or "")
        p0["x_label"] = str(p.get("x_label") or "")
        p0["y_label"] = str(p.get("y_label") or "")
        p0["show_error_bars"] = bool(p.get("show_error_bars", True))

        x_src = str(p.get("x_source") or "")
        if x_src.startswith("meta:"):
            p0["x_column"] = x_src[5:]
        elif x_src.startswith("param:"):
            p0["x_column"] = x_src[6:].replace("::", "__")
        if p.get("y_series"):
            p0["y_columns"] = [str(s).replace("::", "__") for s in (p.get("y_series") or [])]

        pal = str(p.get("color_palette") or "")
        if "temperature" in pal or ("temperature_c" in session.run_metadata_columns and len(session.raw_runs) >= 3):
            spec["global"]["use_colorbar"] = "temperature" in pal
            spec["global"]["color_mode"] = "colormap" if ("temperature" in pal) else "palette"
            spec["global"]["color_by"] = "temperature_c" if "temperature_c" in session.run_metadata_columns else "resistance_ohm"
        blk.params["paper_spec"] = spec
        return spec

    spec = copy.deepcopy(raw)
    _sync_panels_for_layout(spec, default_kind=default_kind)
    return spec


def apply_style_preset_to_spec(spec: dict[str, Any], preset_key: str) -> dict[str, Any]:
    """Update ``style_preset`` and reset ``style_overrides`` to the chosen preset's defaults."""
    out = copy.deepcopy(spec)
    style = get_figure_style(preset_key)
    out["style_preset"] = str(preset_key)
    out["style_overrides"] = {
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
    }
    return out


def collect_figure_data_sources(
    session: StudioSession,
    tab: AnalysisTab,
    blk: PipelineBlock,
    src_vars: list[TabVariable],
) -> dict[str, dict[str, Any]]:
    """Build the ``data_sources`` dict expected by ``pl.build_matplotlib_figure``."""
    out: dict[str, dict[str, Any]] = {}
    for var in src_vars:
        if var.is_preview or var.value is None:
            continue
        out[var.name] = {
            "kind": var.kind,
            "value": var.value,
            "metadata": dict(var.metadata or {}),
        }
    for v in session.available_variables_for_block(tab, blk.block_id):
        if v.name not in out and not v.is_preview and v.value is not None:
            out[v.name] = {
                "kind": v.kind,
                "value": v.value,
                "metadata": dict(v.metadata or {}),
            }
    return out


def available_trend_columns(
    data_sources: dict[str, dict[str, Any]],
    run_metadata: dict[str, dict[str, Any]],
    selected_var_names: list[str] | None = None,
) -> tuple[list[str], list[str]]:
    """Return ``(x_col_options, y_col_options)`` discovered from selected variables & Run Metadata."""
    meta_cols: list[str] = []
    for entry in run_metadata.values():
        for k in entry:
            if k not in meta_cols:
                meta_cols.append(k)

    param_cols: list[str] = []
    keys = [k for k in (selected_var_names or []) if k in data_sources] or list(data_sources.keys())
    for k in keys:
        item = data_sources[k]
        kind = item["kind"]
        val = item["value"]
        if kind == "table" and isinstance(val, pd.DataFrame):
            for col in val.columns:
                cs = str(col)
                if cs != "run_name" and not cs.endswith("_err"):
                    for cand in (cs, f"{k}__{cs}"):
                        if cand not in param_cols:
                            param_cols.append(cand)
        elif kind == "fit_collection" and isinstance(val, dict) and val:
            first_fr: pl.FitResult = next(iter(val.values()))
            for pname in first_fr.parameter_names:
                c = f"{k}__{pname}"
                if c not in param_cols:
                    param_cols.append(c)
        elif kind == "calibration_collection":
            c = f"{k}__single_cell_value"
            if c not in param_cols:
                param_cols.append(c)
        elif kind == "light_yield_collection":
            for suffix in ("photoelectrons", "light_yield_pe_per_mev", "photons_per_mev"):
                c = f"{k}__{suffix}"
                if c not in param_cols:
                    param_cols.append(c)

    x_cols = list(dict.fromkeys([*meta_cols, *param_cols]))
    y_cols = list(dict.fromkeys([*param_cols, *meta_cols]))
    return x_cols, y_cols


def available_panel_runs(
    panel_cfg: dict[str, Any],
    data_sources: dict[str, dict[str, Any]],
) -> list[str]:
    """Return the actual analysis-stage run names present in the panel's selected ``source_vars``.

    Unlike reading ``session.raw_runs``, this reflects post-merge, post-split, and filtered
    pipeline outputs so run selection always matches what the panel can actually plot.
    """
    req = [k for k in (panel_cfg.get("source_vars") or []) if k in data_sources]
    keys = req if req else list(data_sources.keys())
    found: list[str] = []
    seen: set[str] = set()

    def _add(rn: Any) -> None:
        s = str(rn or "").strip()
        if s and s not in seen:
            seen.add(s)
            found.append(s)

    for k in keys:
        item = data_sources.get(k)
        if not isinstance(item, dict):
            continue
        kind = str(item.get("kind") or "")
        val = item.get("value")
        meta = item.get("metadata") or {}
        if val is None:
            continue
        if kind in ("features", "runs") and hasattr(val, "names"):
            for rn in val.names:
                _add(rn)
        elif kind in ("average_waveforms", "fit_collection", "calibration_collection", "light_yield_collection") and isinstance(val, dict):
            for rn in val.keys():
                _add(rn)
        elif kind == "fit":
            _add(meta.get("run_name"))
        elif kind == "table" and isinstance(val, pd.DataFrame) and "run_name" in val.columns:
            for rn in val["run_name"].tolist():
                _add(rn)

    return found


def move_series_in_panel(
    panel_cfg: dict[str, Any],
    current_keys: list[str],
    series_key: str,
    direction: int,
) -> bool:
    """Move ``series_key`` up (``-1``) or down (``+1``) inside ``panel_cfg['series_order']``."""
    order = list(current_keys)
    if series_key not in order:
        return False
    idx = order.index(series_key)
    target = idx + direction
    if not (0 <= target < len(order)):
        return False
    order[idx], order[target] = order[target], order[idx]
    panel_cfg["series_order"] = order
    return True


def update_series_override(
    panel_cfg: dict[str, Any],
    series_key: str,
    field: str,
    value: Any,
) -> bool:
    """Update a single per-series override field (``color``, ``in_legend``, ``label``, ``visible``)."""
    overrides = panel_cfg.setdefault("series_overrides", {})
    entry = dict(overrides.get(series_key) or {})
    if entry.get(field) == value:
        return False
    if field in ("color", "label") and (value is None or str(value).strip() == ""):
        entry.pop(field, None)
    else:
        entry[field] = value
    if entry:
        overrides[series_key] = entry
    else:
        overrides.pop(series_key, None)
    return True


def reset_panel_series_style(panel_cfg: dict[str, Any]) -> None:
    """Clear all manual series colors, custom legend labels, visibility flags, and ordering for one panel."""
    panel_cfg["series_order"] = []
    panel_cfg["series_overrides"] = {}


def create_default_annotation(kind: str, panel_index: int = 0) -> dict[str, Any]:
    """Create a clean, ready-to-edit annotation dictionary with sensible defaults for ``kind``."""
    k = str(kind or "hline").strip().lower()
    if k == "hline":
        return {
            "kind": "hline",
            "panel_index": int(panel_index),
            "enabled": True,
            "mode": "auto_mean",  # "fixed" | "auto_mean"
            "value": None,
            "label": "Mean",
            "color": "#111827",
            "linestyle": "--",
            "linewidth": 1.2,
            "alpha": 0.9,
        }
    if k == "vline":
        return {
            "kind": "vline",
            "panel_index": int(panel_index),
            "enabled": True,
            "value": 0.0,
            "label": "",
            "color": "#c0392b",
            "linestyle": "--",
            "linewidth": 1.2,
            "alpha": 0.9,
        }
    if k == "hband":
        return {
            "kind": "hband",
            "panel_index": int(panel_index),
            "enabled": True,
            "mode": "auto_mean_pct",  # "minmax" | "center_pct" | "auto_mean_pct"
            "min_val": None,
            "max_val": None,
            "center": None,
            "rel_pct": 5.0,
            "label": "±5% band",
            "color": "#9ca3af",
            "alpha": 0.22,
        }
    if k == "vband":
        return {
            "kind": "vband",
            "panel_index": int(panel_index),
            "enabled": True,
            "min_val": 0.0,
            "max_val": 1.0,
            "label": "",
            "color": "#9ca3af",
            "alpha": 0.18,
        }
    if k == "point_labels":
        return {
            "kind": "point_labels",
            "panel_index": int(panel_index),
            "enabled": True,
            "meta_cols": ["resistance_ohm", "voltage_v"],
            "fontsize": 7.5,
            "offset_x": 5.0,
            "offset_y": 4.0,
            "color": "#1f2937",
        }
    return {
        "kind": "textbox",
        "panel_index": int(panel_index),
        "enabled": True,
        "text": "Annotation",
        "loc": "upper_left",
        "x": None,
        "y": None,
        "data_coords": False,
        "fontsize": 9.0,
        "color": "#111827",
        "show_box": True,
        "alpha": 0.9,
    }


def duplicate_annotation(spec: dict[str, Any], ann_idx: int) -> int | None:
    """Insert a deep copy of annotation ``ann_idx`` immediately after it."""
    anns = list(spec.get("annotations") or [])
    if not (0 <= ann_idx < len(anns)):
        return None
    dup = copy.deepcopy(anns[ann_idx])
    anns.insert(ann_idx + 1, dup)
    spec["annotations"] = anns
    return ann_idx + 1
