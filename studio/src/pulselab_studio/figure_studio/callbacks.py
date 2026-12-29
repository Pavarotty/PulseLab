"""Modular Dash callbacks for Figure Studio."""

from __future__ import annotations

from typing import Any

import dash
import dash_mantine_components as dmc
from dash import ALL, Input, Output, State, ctx, dcc, html, no_update

from pulselab_studio.figure_studio.controls import render_figure_studio_controls
from pulselab_studio.figure_studio.modal import (
    export_figure_studio_bytes,
    render_figure_studio_preview,
)
from pulselab_studio.figure_studio.spec import (
    _sync_panels_for_layout,
    add_panel_to_spec,
    apply_grid_template,
    apply_style_preset_to_spec,
    collect_figure_data_sources,
    ensure_paper_spec,
    move_panel_in_spec,
    remove_panel_from_spec,
    shift_panel_row_in_spec,
)
from pulselab_studio.models import SessionStore
from pulselab_studio.pipeline import collect_output_source_vars, execute_tab_pipeline

_OPT_FLOAT_KEYS = frozenset(
    {"x_min", "x_max", "y_min", "y_max", "cbar_vmin", "cbar_vcenter", "cbar_vmax"}
)
_INT_KEYS = frozenset({"bins", "legend_ncol", "dpi", "row"})
_FLOAT_KEYS = frozenset(
    {
        "width_in",
        "height_in",
        "width_ratio",
        "title_fontsize",
        "label_fontsize",
        "tick_fontsize",
        "line_width",
        "alpha",
        "marker_size",
    }
)
_LIST_KEYS = frozenset({"source_vars", "selected_runs", "y_columns"})


def _has_real_click() -> bool:
    return bool(ctx.triggered) and ctx.triggered[0].get("value") not in (None, 0)


def _opt_float(raw: Any) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return float(raw)
    txt = str(raw).strip()
    if not txt:
        return None
    try:
        return float(txt)
    except ValueError:
        return None


def _discover_metric_opts(data_sources: dict[str, dict[str, Any]]) -> list[str]:
    cols: list[str] = []
    for item in data_sources.values():
        if item.get("kind") == "features" and item.get("value") is not None:
            fc = item["value"]
            for ft in fc.values():
                for c in ft.feature_columns:
                    if c not in cols:
                        cols.append(c)
    if not cols:
        cols = ["area_vs", "peak_amplitude_v", "charge_c", "baseline_v", "baseline_deviation_v"]
    return cols


def _build_preview_elements(uri: str | None, err: str | None) -> tuple[Any, Any]:
    if uri:
        preview = html.Img(
            src=uri,
            style={
                "maxWidth": "100%",
                "maxHeight": "68vh",
                "objectFit": "contain",
                "display": "block",
                "margin": "0 auto",
            },
        )
        status = dmc.Alert(err, color="yellow", variant="light", p="xs") if err else ""
        return preview, status
    preview = dmc.Text(
        "Unable to render figure preview — check source variables or limits.",
        size="xs",
        c="dimmed",
    )
    status = dmc.Alert(err or "No data available to render.", color="red", variant="light", p="xs")
    return preview, status


def _build_annotation_from_fields(fields: dict[str, Any], panel_index: int) -> dict[str, Any]:
    kind = str(fields.get("kind") or "hline")
    v1 = _opt_float(fields.get("val1"))
    v2 = _opt_float(fields.get("val2"))
    label = str(fields.get("label") or "").strip()
    loc = str(fields.get("loc") or "upper_left")
    color = str(fields.get("color") or "#111827").strip() or "#111827"

    if kind == "hline":
        ann: dict[str, Any] = {
            "kind": "hline",
            "panel_index": panel_index,
            "color": color,
            "label": label,
        }
        if v1 is None:
            ann["mode"] = "auto_mean"
        else:
            ann["value"] = v1
        return ann

    if kind == "vline":
        return {
            "kind": "vline",
            "panel_index": panel_index,
            "value": v1 if v1 is not None else 0.0,
            "color": color,
            "label": label,
        }

    if kind == "hband":
        ann = {
            "kind": "hband",
            "panel_index": panel_index,
            "color": color if color != "#111827" else "#9ca3af",
            "label": label,
        }
        if v1 is None:
            ann["mode"] = "auto_mean_pct"
            ann["rel_pct"] = abs(v2) if v2 is not None else 5.0
        elif v2 is not None and v2 > v1:
            ann["min_val"] = v1
            ann["max_val"] = v2
        else:
            ann["center"] = v1
            ann["rel_pct"] = abs(v2) if v2 is not None else 5.0
        return ann

    if kind == "vband":
        lo = v1 if v1 is not None else 0.0
        hi = v2 if v2 is not None else (lo + 1.0)
        return {
            "kind": "vband",
            "panel_index": panel_index,
            "min_val": min(lo, hi),
            "max_val": max(lo, hi),
            "color": color if color != "#111827" else "#9ca3af",
            "label": label,
        }

    if kind == "point_labels":
        return {
            "kind": "point_labels",
            "panel_index": panel_index,
            "meta_cols": label or "resistance_ohm,voltage_v",
            "color": color,
        }

    return {
        "kind": "textbox",
        "panel_index": panel_index,
        "text": label or "Annotation",
        "loc": loc,
        "color": color,
    }


def register_figure_studio_callbacks(app: dash.Dash, store: SessionStore) -> None:
    """Register all Dash callbacks for the centered Figure Studio modal."""

    @app.callback(
        Output("modal-figure-studio", "opened", allow_duplicate=True),
        Output("fs-controls-container", "children", allow_duplicate=True),
        Output("fs-preview-container", "children", allow_duplicate=True),
        Output("fs-status-alert", "children", allow_duplicate=True),
        Output("fs-switch-show-on-card", "checked", allow_duplicate=True),
        Input({"type": "btn-open-figure-studio", "block_id": ALL, "src": ALL}, "n_clicks"),
        State("session-id-store", "data"),
        prevent_initial_call=True,
    )
    def open_figure_studio_cb(_clicks, session_id: str):
        if not _has_real_click() or not isinstance(ctx.triggered_id, dict):
            return no_update, no_update, no_update, no_update, no_update
        bid = str(ctx.triggered_id.get("block_id") or "")
        session = store.get_or_create(session_id)
        tab = session.active_tab
        blk = tab.get_block(bid)
        if blk is None or blk.block_type != "output_view":
            return no_update, no_update, no_update, no_update, no_update

        session.active_figure_studio_block_id = bid
        session.figure_studio_active_panel = 0
        src_vars = collect_output_source_vars(session, tab, blk, tab.variables)
        spec = ensure_paper_spec(blk, src_vars, session)
        blk.params["paper_spec"] = spec
        data_sources = collect_figure_data_sources(session, tab, blk, src_vars)
        metric_opts = _discover_metric_opts(data_sources)

        controls = render_figure_studio_controls(session, tab, blk, spec, data_sources, metric_opts)
        uri, err = render_figure_studio_preview(session, tab, blk, src_vars, dpi=150)
        preview, status = _build_preview_elements(uri, err)
        show_on_card = bool(blk.params.get("paper_mode_enabled", True))
        return True, controls, preview, status, show_on_card

    @app.callback(
        Output("fs-preview-container", "children", allow_duplicate=True),
        Output("fs-status-alert", "children", allow_duplicate=True),
        Output("fs-controls-container", "children", allow_duplicate=True),
        Input({"type": "fs-ctrl", "scope": ALL, "key": ALL, "idx": ALL}, "value"),
        Input({"type": "fs-switch", "scope": ALL, "key": ALL, "idx": ALL}, "checked"),
        Input({"type": "fs-preset", "idx": ALL}, "value"),
        Input({"type": "fs-grid-tpl", "tpl": ALL}, "n_clicks"),
        Input({"type": "fs-panel-act", "act": ALL, "idx": ALL}, "n_clicks"),
        Input({"type": "fs-row-ratio", "row": ALL}, "value"),
        Input({"type": "fs-btn-add-ann", "idx": ALL}, "n_clicks"),
        Input({"type": "fs-btn-del-ann", "idx": ALL}, "n_clicks"),
        Input("fs-btn-reset", "n_clicks"),
        State({"type": "fs-ann-field", "key": ALL}, "value"),
        State("session-id-store", "data"),
        prevent_initial_call=True,
    )
    def update_figure_studio_cb(
        _ctrl_vals,
        _switch_vals,
        _preset_vals,
        _tpl_clicks,
        _panel_act_clicks,
        _row_ratio_vals,
        _add_ann_clicks,
        _del_ann_clicks,
        _reset_clicks,
        _ann_field_vals,
        session_id: str,
    ):
        if not ctx.triggered:
            return no_update, no_update, no_update
        trig = ctx.triggered_id
        session = store.get_or_create(session_id)
        tab = session.active_tab
        blk = tab.get_block(session.active_figure_studio_block_id)
        if blk is None or blk.block_type != "output_view":
            return no_update, no_update, no_update

        # Guard button triggers against mount-time None/0 events
        if trig == "fs-btn-reset" or (
            isinstance(trig, dict)
            and trig.get("type") in ("fs-btn-add-ann", "fs-btn-del-ann", "fs-grid-tpl", "fs-panel-act")
        ):
            if not _has_real_click():
                return no_update, no_update, no_update

        src_vars = collect_output_source_vars(session, tab, blk, tab.variables)
        spec = ensure_paper_spec(blk, src_vars, session)
        data_sources = collect_figure_data_sources(session, tab, blk, src_vars)
        metric_opts = _discover_metric_opts(data_sources)
        rebuild_controls = False

        if trig == "fs-btn-reset":
            blk.params["paper_spec"] = None
            session.figure_studio_active_panel = 0
            spec = ensure_paper_spec(blk, src_vars, session)
            rebuild_controls = True
        elif isinstance(trig, dict):
            ttype = trig.get("type")
            raw_val = ctx.triggered[0].get("value")

            if ttype == "fs-grid-tpl":
                tpl_key = str(trig.get("tpl") or "single")
                apply_grid_template(spec, tpl_key)
                n_panels = max(1, len(spec.get("panels") or []))
                session.figure_studio_active_panel = min(int(session.figure_studio_active_panel or 0), n_panels - 1)
                rebuild_controls = True

            elif ttype == "fs-panel-act":
                act = str(trig.get("act") or "")
                idx = int(trig.get("idx", 0))
                if act == "select":
                    if idx == session.figure_studio_active_panel:
                        return no_update, no_update, no_update
                    session.figure_studio_active_panel = idx
                    controls = render_figure_studio_controls(session, tab, blk, spec, data_sources, metric_opts)
                    return no_update, no_update, controls
                if act == "add_same":
                    session.figure_studio_active_panel = add_panel_to_spec(spec, new_row=False, clone_from=idx)
                    rebuild_controls = True
                elif act == "add_row":
                    session.figure_studio_active_panel = add_panel_to_spec(spec, new_row=True, clone_from=idx)
                    rebuild_controls = True
                elif act == "dup":
                    session.figure_studio_active_panel = add_panel_to_spec(spec, new_row=False, clone_from=idx)
                    rebuild_controls = True
                elif act == "del":
                    session.figure_studio_active_panel = remove_panel_from_spec(spec, idx)
                    rebuild_controls = True
                elif act == "move_up":
                    session.figure_studio_active_panel = move_panel_in_spec(spec, idx, -1)
                    rebuild_controls = True
                elif act == "move_down":
                    session.figure_studio_active_panel = move_panel_in_spec(spec, idx, +1)
                    rebuild_controls = True
                elif act == "row_up":
                    shift_panel_row_in_spec(spec, idx, -1)
                    session.figure_studio_active_panel = idx
                    rebuild_controls = True
                elif act == "row_down":
                    shift_panel_row_in_spec(spec, idx, +1)
                    session.figure_studio_active_panel = idx
                    rebuild_controls = True
                else:
                    return no_update, no_update, no_update

            elif ttype == "fs-row-ratio":
                r_pos = int(trig.get("row", 0))
                val_f = _opt_float(raw_val)
                if val_f is None or val_f <= 0:
                    return no_update, no_update, no_update
                lopts = spec.setdefault("layout_opts", {})
                rr = list(lopts.get("row_ratios") or [])
                while len(rr) <= r_pos:
                    rr.append(1.0)
                if rr[r_pos] == val_f:
                    return no_update, no_update, no_update
                rr[r_pos] = max(0.1, val_f)
                lopts["row_ratios"] = rr

            elif ttype == "fs-preset":
                if not raw_val or str(raw_val) == str(spec.get("style_preset")):
                    return no_update, no_update, no_update
                spec = apply_style_preset_to_spec(spec, str(raw_val))
                rebuild_controls = True

            elif ttype == "fs-btn-add-ann":
                ann_fields = {item["id"]["key"]: item.get("value") for item in ctx.states_list[0]}
                p_idx = int(session.figure_studio_active_panel or 0)
                ann = _build_annotation_from_fields(ann_fields, panel_index=p_idx)
                spec.setdefault("annotations", []).append(ann)
                rebuild_controls = True

            elif ttype == "fs-btn-del-ann":
                d_idx = int(trig.get("idx", -1))
                anns = list(spec.get("annotations") or [])
                if 0 <= d_idx < len(anns):
                    anns.pop(d_idx)
                    spec["annotations"] = anns
                    rebuild_controls = True
                else:
                    return no_update, no_update, no_update

            elif ttype in ("fs-ctrl", "fs-switch"):
                scope = str(trig.get("scope") or "")
                key = str(trig.get("key") or "")
                idx = int(trig.get("idx", 0))

                if ttype == "fs-switch":
                    val: Any = bool(raw_val)
                elif key in _OPT_FLOAT_KEYS:
                    val = _opt_float(raw_val)
                elif key in _INT_KEYS:
                    num = _opt_float(raw_val)
                    val = int(round(num)) if num is not None else None
                elif key in _FLOAT_KEYS:
                    val = _opt_float(raw_val)
                elif key in _LIST_KEYS:
                    val = list(raw_val or [])
                else:
                    val = raw_val

                if scope == "layout":
                    if spec.get(key) == val:
                        return no_update, no_update, no_update
                    spec[key] = val
                    if key == "layout":
                        _sync_panels_for_layout(spec)
                        n_panels = max(1, len(spec.get("panels") or []))
                        session.figure_studio_active_panel = min(int(session.figure_studio_active_panel or 0), n_panels - 1)
                        rebuild_controls = True
                elif scope == "global":
                    gcfg = spec.setdefault("global", {})
                    if gcfg.get(key) == val:
                        return no_update, no_update, no_update
                    gcfg[key] = val
                elif scope == "style":
                    so = spec.setdefault("style_overrides", {})
                    if val is None or so.get(key) == val:
                        return no_update, no_update, no_update
                    so[key] = val
                elif scope == "panel":
                    panels = spec.setdefault("panels", [])
                    if 0 <= idx < len(panels):
                        if panels[idx].get(key) == val:
                            return no_update, no_update, no_update
                        panels[idx][key] = val
                        if key in ("panel_kind", "source_vars", "title", "width_ratio"):
                            rebuild_controls = True
                    else:
                        return no_update, no_update, no_update
            else:
                return no_update, no_update, no_update

        blk.params["paper_spec"] = spec
        uri, err = render_figure_studio_preview(session, tab, blk, src_vars, dpi=150)
        preview, status = _build_preview_elements(uri, err)
        controls_out = (
            render_figure_studio_controls(session, tab, blk, spec, data_sources, metric_opts)
            if rebuild_controls
            else no_update
        )
        return preview, status, controls_out

    @app.callback(
        Output("modal-figure-studio", "opened", allow_duplicate=True),
        Output("rev-store", "data", allow_duplicate=True),
        Input("fs-btn-apply-close", "n_clicks"),
        State("fs-switch-show-on-card", "checked"),
        State("session-id-store", "data"),
        State("rev-store", "data"),
        prevent_initial_call=True,
    )
    def apply_close_figure_studio_cb(_n, show_on_card: bool, session_id: str, rev: dict[str, Any]):
        if not _has_real_click():
            return no_update, no_update
        session = store.get_or_create(session_id)
        tab = session.active_tab
        blk = tab.get_block(session.active_figure_studio_block_id)
        if blk is not None and blk.block_type == "output_view":
            blk.params["paper_mode_enabled"] = bool(show_on_card)
            blk.invalidate_cache()
            execute_tab_pipeline(session, tab.tab_id)
            return False, {"rev": int((rev or {}).get("rev", 0)) + 1, "targets": ["pipeline", "canvas", "inspector"]}
        return False, no_update

    @app.callback(
        Output("download-paper-figure", "data"),
        Output("fs-status-alert", "children", allow_duplicate=True),
        Input("fs-btn-dl-png300", "n_clicks"),
        Input("fs-btn-dl-png600", "n_clicks"),
        Input("fs-btn-dl-pdf", "n_clicks"),
        Input("fs-btn-dl-svg", "n_clicks"),
        State("session-id-store", "data"),
        prevent_initial_call=True,
    )
    def download_paper_figure_cb(_p300, _p600, _pdf, _svg, session_id: str):
        if not _has_real_click():
            return no_update, no_update
        session = store.get_or_create(session_id)
        tab = session.active_tab
        blk = tab.get_block(session.active_figure_studio_block_id)
        if blk is None or blk.block_type != "output_view":
            return no_update, dmc.Alert("No active Output block selected.", color="yellow", variant="light", p="xs")

        trig = str(ctx.triggered_id or "")
        fmt_map = {
            "fs-btn-dl-png300": ("png", 300, "image/png"),
            "fs-btn-dl-png600": ("png", 600, "image/png"),
            "fs-btn-dl-pdf": ("pdf", 300, "application/pdf"),
            "fs-btn-dl-svg": ("svg", 300, "image/svg+xml"),
        }
        fmt, dpi, mime = fmt_map.get(trig, ("png", 300, "image/png"))
        try:
            src_vars = collect_output_source_vars(session, tab, blk, tab.variables)
            raw, fname = export_figure_studio_bytes(session, tab, blk, src_vars, fmt=fmt, dpi=dpi)
            kb = len(raw) / 1024.0
            return (
                dcc.send_bytes(raw, fname, type=mime),
                dmc.Alert(f"Exported '{fname}' ({kb:.1f} KB).", color="teal", variant="light", p="xs"),
            )
        except Exception as exc:
            return no_update, dmc.Alert(str(exc), title="Figure Export Error", color="red", variant="light", p="xs")
