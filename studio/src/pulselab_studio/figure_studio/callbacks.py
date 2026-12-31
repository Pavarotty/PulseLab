"""Modular Dash callbacks for Figure Composer."""

from __future__ import annotations

from typing import Any

import dash
import dash_mantine_components as dmc
from dash import ALL, Input, Output, State, ctx, dcc, html, no_update

from pulselab.plotting.layers import describe_panel_series
from pulselab.plotting.styles import get_figure_style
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
    create_default_annotation,
    duplicate_annotation,
    ensure_paper_spec,
    move_panel_in_spec,
    move_series_in_panel,
    remove_panel_from_spec,
    reset_panel_series_style,
    shift_panel_row_in_spec,
    update_series_override,
)
from pulselab_studio.models import SessionStore
from pulselab_studio.pipeline import collect_output_source_vars, execute_tab_pipeline

_OPT_FLOAT_KEYS = frozenset(
    {"x_min", "x_max", "y_min", "y_max", "cbar_vmin", "cbar_vcenter", "cbar_vmax", "hspace", "wspace"}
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

_ANN_OPT_FLOAT_FIELDS = frozenset({"value", "min_val", "max_val", "center", "x", "y"})
_ANN_FLOAT_FIELDS = frozenset({"linewidth", "alpha", "fontsize", "rel_pct", "offset_x", "offset_y"})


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


def register_figure_studio_callbacks(app: dash.Dash, store: SessionStore) -> None:
    """Register all Dash callbacks for the centered Figure Composer modal."""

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
        Input({"type": "fs-series-act", "act": ALL, "p": ALL, "s": ALL}, "n_clicks"),
        Input({"type": "fs-series-leg", "p": ALL, "s": ALL}, "checked"),
        Input({"type": "fs-series-col", "p": ALL, "s": ALL}, "value"),
        Input({"type": "fs-series-lbl", "p": ALL, "s": ALL}, "value"),
        Input({"type": "fs-series-reset", "p": ALL}, "n_clicks"),
        Input({"type": "fs-ann-add", "kind": ALL}, "n_clicks"),
        Input({"type": "fs-ann-scope", "idx": ALL}, "value"),
        Input({"type": "fs-ann-act", "act": ALL, "idx": ALL}, "n_clicks"),
        Input({"type": "fs-ann-sw", "idx": ALL, "field": ALL}, "checked"),
        Input({"type": "fs-ann-edit", "idx": ALL, "field": ALL}, "value"),
        Input("fs-btn-reset", "n_clicks"),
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
        _series_act_clicks,
        _series_leg_vals,
        _series_col_vals,
        _series_lbl_vals,
        _series_reset_clicks,
        _ann_add_clicks,
        _ann_scope_vals,
        _ann_act_clicks,
        _ann_sw_vals,
        _ann_edit_vals,
        _reset_clicks,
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

        click_types = {
            "fs-grid-tpl",
            "fs-panel-act",
            "fs-series-act",
            "fs-series-reset",
            "fs-ann-add",
            "fs-ann-act",
        }
        if trig == "fs-btn-reset" or (isinstance(trig, dict) and trig.get("type") in click_types):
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
                if act in ("select", "select_bar"):
                    if idx == session.figure_studio_active_panel:
                        return no_update, no_update, no_update
                    session.figure_studio_active_panel = idx
                    controls = render_figure_studio_controls(session, tab, blk, spec, data_sources, metric_opts)
                    return no_update, no_update, controls
                if act in ("add_same", "add_quick"):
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

            # --- Per-series Colors, Legend Order, Selective Visibility & Custom Labels ---
            elif ttype in ("fs-series-act", "fs-series-leg", "fs-series-col", "fs-series-lbl", "fs-series-reset"):
                p_i = int(trig.get("p", 0))
                panels = spec.setdefault("panels", [])
                if not (0 <= p_i < len(panels)):
                    return no_update, no_update, no_update
                pcfg = panels[p_i]
                if ttype == "fs-series-reset":
                    reset_panel_series_style(pcfg)
                    rebuild_controls = True
                else:
                    s_i = int(trig.get("s", -1))
                    scfg = get_figure_style(spec.get("style_preset"), spec.get("style_overrides"))
                    s_list = describe_panel_series(
                        pcfg,
                        data_sources,
                        run_metadata=session.run_metadata,
                        style_cfg=scfg,
                        global_cfg=dict(spec.get("global") or {}),
                    )
                    if not (0 <= s_i < len(s_list)):
                        return no_update, no_update, no_update
                    s_ent = s_list[s_i]
                    s_key = str(s_ent["key"])
                    all_keys = [str(e["key"]) for e in s_list]

                    if ttype == "fs-series-act":
                        act = str(trig.get("act") or "")
                        delta = -1 if act == "up" else (+1 if act == "down" else 0)
                        if delta == 0 or not move_series_in_panel(pcfg, all_keys, s_key, delta):
                            return no_update, no_update, no_update
                        rebuild_controls = True
                    elif ttype == "fs-series-leg":
                        checked = bool(raw_val)
                        if checked == bool(s_ent.get("in_legend", True)):
                            return no_update, no_update, no_update
                        update_series_override(pcfg, s_key, "in_legend", checked)
                    elif ttype == "fs-series-col":
                        c_str = str(raw_val or "").strip()
                        cur_c = str(s_ent.get("color") or "").strip()
                        if not c_str or c_str.lower() == cur_c.lower():
                            return no_update, no_update, no_update
                        update_series_override(pcfg, s_key, "color", c_str)
                    elif ttype == "fs-series-lbl":
                        lbl_s = str(raw_val or "")
                        if lbl_s == str(s_ent.get("custom_label") or ""):
                            return no_update, no_update, no_update
                        update_series_override(pcfg, s_key, "label", lbl_s)

            # --- Redesigned Inline-Editable Notes / Annotations ---
            elif ttype == "fs-ann-add":
                akind = str(trig.get("kind") or "hline")
                p_idx = int(session.figure_studio_active_panel or 0)
                spec.setdefault("annotations", []).append(create_default_annotation(akind, panel_index=p_idx))
                rebuild_controls = True

            elif ttype == "fs-ann-scope":
                new_scope = "all" if str(raw_val or "panel") == "all" else "panel"
                if new_scope == session.figure_composer_notes_scope:
                    return no_update, no_update, no_update
                session.figure_composer_notes_scope = new_scope
                controls = render_figure_studio_controls(session, tab, blk, spec, data_sources, metric_opts)
                return no_update, no_update, controls

            elif ttype == "fs-ann-act":
                act = str(trig.get("act") or "")
                a_idx = int(trig.get("idx", -1))
                anns = list(spec.get("annotations") or [])
                if act == "del" and 0 <= a_idx < len(anns):
                    anns.pop(a_idx)
                    spec["annotations"] = anns
                    rebuild_controls = True
                elif act == "dup" and duplicate_annotation(spec, a_idx) is not None:
                    rebuild_controls = True
                else:
                    return no_update, no_update, no_update

            elif ttype in ("fs-ann-sw", "fs-ann-edit"):
                a_idx = int(trig.get("idx", -1))
                field = str(trig.get("field") or "")
                anns = spec.setdefault("annotations", [])
                if not (0 <= a_idx < len(anns)) or not isinstance(anns[a_idx], dict):
                    return no_update, no_update, no_update
                ann = anns[a_idx]

                if ttype == "fs-ann-sw":
                    bval = bool(raw_val)
                    if bool(ann.get(field, True if field in ("enabled", "show_box") else False)) == bval:
                        return no_update, no_update, no_update
                    ann[field] = bval
                    if field == "enabled":
                        rebuild_controls = True
                else:
                    if field == "panel_index":
                        p_new = int(round(_opt_float(raw_val) or 0))
                        if int(ann.get("panel_index") or 0) == p_new:
                            return no_update, no_update, no_update
                        ann["panel_index"] = p_new
                        rebuild_controls = True
                    elif field == "meta_cols":
                        new_cols = list(raw_val or [])
                        if ann.get("meta_cols") == new_cols:
                            return no_update, no_update, no_update
                        ann["meta_cols"] = new_cols
                    elif field in _ANN_OPT_FLOAT_FIELDS:
                        fv = _opt_float(raw_val)
                        if ann.get(field) == fv:
                            return no_update, no_update, no_update
                        ann[field] = fv
                    elif field in _ANN_FLOAT_FIELDS:
                        fv = _opt_float(raw_val)
                        if fv is None or ann.get(field) == fv:
                            return no_update, no_update, no_update
                        ann[field] = fv
                    elif field == "mode":
                        mval = str(raw_val or "")
                        if ann.get("mode") == mval:
                            return no_update, no_update, no_update
                        ann["mode"] = mval
                        if ann.get("kind") == "hline":
                            if mval == "auto_mean":
                                ann["value"] = None
                            elif ann.get("value") is None:
                                ann["value"] = 0.0
                        elif ann.get("kind") == "hband":
                            if mval == "auto_mean_pct":
                                ann["min_val"] = None
                                ann["max_val"] = None
                                ann["center"] = None
                            elif mval == "center_pct":
                                ann["min_val"] = None
                                ann["max_val"] = None
                                if ann.get("center") is None:
                                    ann["center"] = 0.0
                            elif mval == "minmax":
                                if ann.get("min_val") is None:
                                    ann["min_val"] = 0.0
                                if ann.get("max_val") is None:
                                    ann["max_val"] = 1.0
                        rebuild_controls = True
                    else:
                        sval = str(raw_val or "")
                        if ann.get(field) == sval:
                            return no_update, no_update, no_update
                        ann[field] = sval
                        if field == "loc":
                            rebuild_controls = True

            # --- Standard Layout / Global / Style / Panel Controls ---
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
                elif scope == "layout_opt":
                    lopts = spec.setdefault("layout_opts", {})
                    if lopts.get(key) == val:
                        return no_update, no_update, no_update
                    lopts[key] = val
                elif scope == "global":
                    gcfg = spec.setdefault("global", {})
                    if gcfg.get(key) == val:
                        return no_update, no_update, no_update
                    gcfg[key] = val
                    if key in ("color_mode", "use_colorbar", "colormap", "color_by"):
                        rebuild_controls = True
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
                        if key in (
                            "panel_kind",
                            "source_vars",
                            "selected_runs",
                            "title",
                            "width_ratio",
                            "fit_data_style",
                            "match_runs_to_fits",
                            "show_fit_background",
                            "hist_style",
                            "legend_template",
                            "show_fit_sigma_in_legend",
                            "y_columns",
                        ):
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
