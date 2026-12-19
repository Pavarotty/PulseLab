"""Dash v4 callbacks for PulseLab Studio v2.1 (zero duplicate IDs, live Patch() previews, zero snap-back)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import dash
import dash_mantine_components as dmc
import nbformat
from dash import ALL, MATCH, Input, Output, Patch, State, ctx, dcc, no_update

import pulselab as pl
from pulselab_studio.codegen_export import build_multi_tab_export
from pulselab_studio.layout import (
    list_immediate_subfolders,
    render_card_footer,
    render_center_canvas,
    render_pipeline_list,
    render_settings_inspector,
    render_top_tab_strip,
    render_variables_inspector,
)
from pulselab_studio.models import PendingVisualEdit, SessionStore
from pulselab_studio.pipeline import (
    execute_tab_pipeline,
    get_range_spec_for_block,
    parse_line_drag,
    parse_plot_box_selection,
    selection_changes_hybrid_lines,
)


def _alert(msg: str, color: str = "blue", title: str | None = None) -> dmc.Alert:
    return dmc.Alert(msg, title=title, color=color, variant="light", p="xs")


def _bump(rev_data: dict[str, Any] | None, targets: str | list[str] = "all") -> dict[str, Any]:
    return {"rev": int((rev_data or {}).get("rev", 0)) + 1, "targets": targets}


def _has_real_click() -> bool:
    return bool(ctx.triggered) and ctx.triggered[0].get("value") not in (None, 0)


def register_callbacks(app: dash.Dash, store: SessionStore) -> None:
    """Attach all interactive callbacks for PulseLab Studio v2.1."""

    # ------------------------------------------------------------------
    # 1. Collapsible Sidebars & Center Code/Export Modal
    # ------------------------------------------------------------------

    @app.callback(
        Output("studio-appshell", "navbar"),
        Output("studio-appshell", "aside"),
        Output("sidebar-ui-store", "data"),
        Input("btn-toggle-left", "n_clicks"),
        Input("btn-toggle-right", "n_clicks"),
        State("sidebar-ui-store", "data"),
        prevent_initial_call=True,
    )
    def toggle_sidebars(_nl, _nr, ui_state: dict[str, Any]):
        left_open = bool((ui_state or {}).get("left_open", True))
        right_open = bool((ui_state or {}).get("right_open", True))
        if ctx.triggered_id == "btn-toggle-left":
            left_open = not left_open
        elif ctx.triggered_id == "btn-toggle-right":
            right_open = not right_open
        navbar_cfg = {"width": 310, "breakpoint": "sm", "collapsed": {"desktop": not left_open, "mobile": not left_open}}
        aside_cfg = {"width": 350, "breakpoint": "sm", "collapsed": {"desktop": not right_open, "mobile": not right_open}}
        return navbar_cfg, aside_cfg, {"left_open": left_open, "right_open": right_open}

    @app.callback(
        Output("modal-code-export", "opened"),
        Input("btn-open-export-modal", "n_clicks"),
        State("modal-code-export", "opened"),
        prevent_initial_call=True,
    )
    def toggle_export_modal(_n, is_open: bool):
        return not bool(is_open)

    # ------------------------------------------------------------------
    # 2. Shared Data Pool: Fast Folder Nav (FUSE-friendly), Google Drive Sync, Scan, Load, Cache
    # ------------------------------------------------------------------

    @app.callback(
        Output("input-folder-path", "value", allow_duplicate=True),
        Output("select-subfolder", "data"),
        Output("select-subfolder", "value"),
        Output("select-subfolder", "placeholder"),
        Input("btn-folder-up", "n_clicks"),
        Input("select-subfolder", "value"),
        Input("input-folder-path", "value"),
        prevent_initial_call=True,
    )
    def navigate_folder_cb(_n_up, chosen_sub: str | None, cur_folder: str | None):
        trig = ctx.triggered_id
        cur = Path(cur_folder or ".").expanduser()
        target = cur
        if trig == "btn-folder-up":
            target = cur.parent if cur.parent != cur else cur
        elif trig == "select-subfolder":
            if not chosen_sub:
                return no_update, no_update, no_update, no_update
            target = Path(chosen_sub).expanduser()
        elif trig == "input-folder-path":
            target = cur
        subs = list_immediate_subfolders(target)
        ph = "Jump to subfolder..." if subs else "No subfolders"
        path_out = str(target) if trig in ("btn-folder-up", "select-subfolder") else no_update
        return path_out, subs, None, ph

    @app.callback(
        Output("select-rclone-remote", "data"),
        Output("select-rclone-remote", "value"),
        Output("input-gdrive-source", "value", allow_duplicate=True),
        Input("btn-refresh-rclone", "n_clicks"),
        Input("select-rclone-remote", "value"),
        State("input-gdrive-source", "value"),
        prevent_initial_call=True,
    )
    def rclone_remote_helper_cb(_n_ref, chosen_remote: str | None, cur_source: str | None):
        trig = ctx.triggered_id
        if trig == "btn-refresh-rclone":
            remotes = pl.list_rclone_remotes()
            first = remotes[0] if remotes else None
            src_val = first if (first and not cur_source) else no_update
            return remotes, first, src_val
        if trig == "select-rclone-remote" and chosen_remote:
            if not cur_source or not cur_source.startswith(chosen_remote):
                return no_update, no_update, chosen_remote
        return no_update, no_update, no_update

    @app.callback(
        Output("rev-store", "data", allow_duplicate=True),
        Output("data-status-alert", "children", allow_duplicate=True),
        Output("input-folder-path", "value", allow_duplicate=True),
        Output("input-colab-data-dir", "value", allow_duplicate=True),
        Input("btn-sync-gdrive", "n_clicks"),
        State("session-id-store", "data"),
        State("rev-store", "data"),
        State("input-gdrive-source", "value"),
        State("select-gdrive-backend", "value"),
        State("input-gdrive-creds", "value"),
        State("input-folder-pattern", "value"),
        State("input-max-acquisitions", "value"),
        prevent_initial_call=True,
    )
    def sync_gdrive_cb(
        _n,
        session_id: str,
        rev: dict[str, Any],
        source: str | None,
        backend: str,
        creds_path: str | None,
        pattern: str,
        max_acq: Any,
    ):
        if not source or not source.strip():
            return (
                no_update,
                _alert("Enter an rclone path (e.g. 'gdrive:PulseLabData') or a Google Drive folder URL.", "yellow"),
                no_update,
                no_update,
            )
        session = store.get_or_create(session_id)
        max_acq_int = int(max_acq) if max_acq not in (None, "") else None
        try:
            local_dir, names = session.sync_and_load_gdrive(
                source=source.strip(),
                backend=backend or "auto",
                pattern=pattern or "*",
                max_acquisitions=max_acq_int,
                credentials_path=creds_path.strip() if creds_path and creds_path.strip() else None,
            )
            execute_tab_pipeline(session, session.active_tab_id)
            return (
                _bump(rev),
                _alert(f"Synced from Google Drive → {local_dir} and loaded {len(names)} run(s)!", "teal"),
                str(local_dir),
                session.suggested_colab_data_dir,
            )
        except Exception as exc:
            return no_update, _alert(str(exc), "red", title="Google Drive Sync Error"), no_update, no_update

    @app.callback(
        Output("select-discovered-file", "data"),
        Output("select-discovered-file", "value"),
        Output("data-status-alert", "children", allow_duplicate=True),
        Input("btn-scan-folder", "n_clicks"),
        State("input-folder-path", "value"),
        State("input-folder-pattern", "value"),
        State("switch-folder-recursive", "checked"),
        prevent_initial_call=True,
    )
    def scan_folder_cb(_n, folder_path: str, pattern: str, recursive: bool):
        try:
            files = pl.discover_run_files(folder_path or ".", pattern=pattern or "*", recursive=bool(recursive))
            if not files:
                return [], None, _alert("No supported oscilloscope or .npz files found.", "yellow")
            opts = [{"value": str(p), "label": p.name} for p in files]
            return opts, str(files[0]), _alert(f"Discovered {len(files)} run file(s).", "teal")
        except Exception as exc:
            return [], None, _alert(str(exc), "red", title="Scan Error")

    @app.callback(
        Output("metadata-preview-code", "children"),
        Input("btn-inspect-meta", "n_clicks"),
        State("select-discovered-file", "value"),
        prevent_initial_call=True,
    )
    def inspect_meta_cb(_n, selected_file: str | None):
        if not selected_file:
            return "Scan a folder and select a file first."
        try:
            return json.dumps(pl.inspect_metadata(selected_file).summary_dict(), indent=2)
        except Exception as exc:
            return f"Metadata inspection error: {exc}"

    @app.callback(
        Output("rev-store", "data", allow_duplicate=True),
        Output("data-status-alert", "children"),
        Output("input-colab-data-dir", "value", allow_duplicate=True),
        Input("btn-load-folder", "n_clicks"),
        Input("btn-load-single", "n_clicks"),
        Input("btn-load-demo", "n_clicks"),
        Input("btn-remove-run", "n_clicks"),
        Input("btn-clear-runs", "n_clicks"),
        Input("btn-save-cache", "n_clicks"),
        State("session-id-store", "data"),
        State("rev-store", "data"),
        State("input-folder-path", "value"),
        State("input-folder-pattern", "value"),
        State("switch-folder-recursive", "checked"),
        State("input-max-acquisitions", "value"),
        State("select-discovered-file", "value"),
        State("select-manage-run", "value"),
        prevent_initial_call=True,
    )
    def data_pool_actions_cb(
        _n_fld,
        _n_sgl,
        _n_demo,
        _n_rem,
        _n_clr,
        _n_cache,
        session_id: str,
        rev: dict[str, Any],
        folder_path: str,
        pattern: str,
        recursive: bool,
        max_acq: Any,
        selected_file: str | None,
        manage_run: str | None,
    ):
        session = store.get_or_create(session_id)
        trig = ctx.triggered_id
        max_acq_int = int(max_acq) if max_acq not in (None, "") else None
        try:
            if trig == "btn-load-folder":
                names = session.load_folder(
                    folder_path or ".", pattern=pattern or "*", recursive=bool(recursive), max_acquisitions=max_acq_int
                )
                execute_tab_pipeline(session, session.active_tab_id)
                return (
                    _bump(rev),
                    _alert(f"Loaded {len(names)} run(s) into shared Data Pool.", "teal"),
                    session.suggested_colab_data_dir,
                )
            if trig == "btn-load-single":
                if not selected_file:
                    return no_update, _alert("Select a discovered file first.", "yellow"), no_update
                ds = session.load_file(selected_file, max_acquisitions=max_acq_int)
                execute_tab_pipeline(session, session.active_tab_id)
                return _bump(rev), _alert(f"Loaded '{ds.run_name}' ({ds.num_acquisitions} acq).", "teal"), no_update
            if trig == "btn-load-demo":
                names = session.load_demo_multi_run_set()
                execute_tab_pipeline(session, session.active_tab_id)
                return _bump(rev), _alert(f"Loaded 4 demo runs: {', '.join(names)}", "teal"), no_update
            if trig == "btn-remove-run":
                if not manage_run or manage_run not in session.raw_runs:
                    return no_update, _alert("Select a run to remove.", "yellow"), no_update
                session.remove_run(manage_run)
                execute_tab_pipeline(session, session.active_tab_id)
                return _bump(rev), _alert(f"Removed '{manage_run}'.", "blue"), no_update
            if trig == "btn-clear-runs":
                session.clear_all_runs()
                return _bump(rev), _alert("Cleared shared Data Pool.", "blue"), no_update
            if trig == "btn-save-cache":
                if not manage_run or manage_run not in session.raw_runs:
                    return no_update, _alert("Select a run to cache.", "yellow"), no_update
                out = session.save_run_cache(manage_run, (folder_path or ".") + "/cache")
                return no_update, _alert(f"Saved cache: {out}", "teal"), no_update
        except Exception as exc:
            return no_update, _alert(str(exc), "red", title="Data Pool Error"), no_update
        return no_update, no_update, no_update

    @app.callback(
        Output("rev-store", "data", allow_duplicate=True),
        Input("select-tab-runs", "value"),
        State("session-id-store", "data"),
        State("rev-store", "data"),
        prevent_initial_call=True,
    )
    def update_tab_runs_cb(selected_runs: list[str] | None, session_id: str, rev: dict[str, Any]):
        session = store.get_or_create(session_id)
        tab = session.active_tab
        cleaned = list(selected_runs or [])
        if cleaned == tab.selected_runs:
            return no_update
        session.set_tab_runs(tab.tab_id, cleaned)
        execute_tab_pipeline(session, tab.tab_id)
        return _bump(rev)

    # ------------------------------------------------------------------
    # 3. Top Analysis Tab Bar
    # ------------------------------------------------------------------

    @app.callback(
        Output("rev-store", "data", allow_duplicate=True),
        Input({"type": "btn-switch-tab", "tab_id": ALL}, "n_clicks"),
        Input("btn-new-tab", "n_clicks"),
        Input("btn-dup-tab", "n_clicks"),
        Input("btn-tab-left", "n_clicks"),
        Input("btn-tab-right", "n_clicks"),
        Input("btn-close-tab", "n_clicks"),
        Input("btn-rename-tab", "n_clicks"),
        Input("seg-grid-cols", "value"),
        State("input-rename-tab", "value"),
        State("session-id-store", "data"),
        State("rev-store", "data"),
        prevent_initial_call=True,
    )
    def tab_bar_actions_cb(
        _switch_clicks,
        _n_new,
        _n_dup,
        _n_left,
        _n_right,
        _n_close,
        _n_rename,
        grid_cols: str,
        rename_val: str | None,
        session_id: str,
        rev: dict[str, Any],
    ):
        session = store.get_or_create(session_id)
        trig = ctx.triggered_id

        if isinstance(trig, dict) and trig.get("type") == "btn-switch-tab":
            if not _has_real_click():
                return no_update
            tid = trig["tab_id"]
            if tid in session.tabs and tid != session.active_tab_id:
                session.active_tab_id = tid
                execute_tab_pipeline(session, tid)
                return _bump(rev)
            return no_update

        if trig == "btn-new-tab":
            tab = session.create_tab(starter_blocks=False)
            execute_tab_pipeline(session, tab.tab_id)
            return _bump(rev)
        if trig == "btn-dup-tab":
            tab = session.duplicate_tab(session.active_tab_id)
            execute_tab_pipeline(session, tab.tab_id)
            return _bump(rev)
        if trig == "btn-tab-left":
            session.move_tab(session.active_tab_id, -1)
            return _bump(rev)
        if trig == "btn-tab-right":
            session.move_tab(session.active_tab_id, +1)
            return _bump(rev)
        if trig == "btn-close-tab":
            session.close_tab(session.active_tab_id)
            execute_tab_pipeline(session, session.active_tab_id)
            return _bump(rev)
        if trig == "btn-rename-tab":
            if rename_val and rename_val.strip():
                session.rename_tab(session.active_tab_id, rename_val)
                return _bump(rev)
            return no_update
        if trig == "seg-grid-cols":
            cols = int(grid_cols or 2)
            if session.active_tab.grid_columns != cols:
                session.active_tab.grid_columns = cols
                return _bump(rev)
            return no_update
        return no_update

    # ------------------------------------------------------------------
    # 4. Left Pipeline & Center Card Block Actions (STRICTLY DISTINCT IDs!)
    # ------------------------------------------------------------------

    @app.callback(
        Output("rev-store", "data", allow_duplicate=True),
        Output("right-sidebar-tabs", "value", allow_duplicate=True),
        Input({"type": "btn-add-block", "block_type": ALL}, "n_clicks"),
        Input({"type": "btn-pipe-select", "block_id": ALL}, "n_clicks"),
        Input({"type": "btn-pipe-toggle", "block_id": ALL}, "n_clicks"),
        Input({"type": "btn-pipe-up", "block_id": ALL}, "n_clicks"),
        Input({"type": "btn-pipe-down", "block_id": ALL}, "n_clicks"),
        Input({"type": "btn-pipe-del", "block_id": ALL}, "n_clicks"),
        Input({"type": "btn-card-select", "block_id": ALL}, "n_clicks"),
        Input({"type": "btn-card-del", "block_id": ALL}, "n_clicks"),
        Input({"type": "btn-card-pin", "block_id": ALL}, "n_clicks"),
        Input({"type": "btn-card-picker", "block_id": ALL}, "n_clicks"),
        Input({"type": "btn-clear-cut", "block_id": ALL}, "n_clicks"),
        Input("btn-run-pipeline", "n_clicks"),
        State("session-id-store", "data"),
        State("rev-store", "data"),
        prevent_initial_call=True,
    )
    def block_actions_cb(
        _add,
        _p_sel,
        _p_tog,
        _p_up,
        _p_dn,
        _p_del,
        _c_sel,
        _c_del,
        _c_pin,
        _c_pick,
        _clr_cut,
        _n_run,
        session_id: str,
        rev: dict[str, Any],
    ):
        if not _has_real_click():
            return no_update, no_update

        session = store.get_or_create(session_id)
        tab = session.active_tab
        trig = ctx.triggered_id

        if trig == "btn-run-pipeline":
            for b in tab.blocks:
                b.invalidate_cache()
            execute_tab_pipeline(session, tab.tab_id)
            return _bump(rev, targets=["pipeline", "canvas", "inspector", "vars"]), no_update

        if isinstance(trig, dict):
            ttype = trig.get("type")
            if ttype == "btn-add-block":
                session.add_block(tab.tab_id, trig["block_type"])
                execute_tab_pipeline(session, tab.tab_id)
                return _bump(rev, targets=["tabs", "pipeline", "canvas", "inspector", "vars"]), "right-settings"
            if ttype in ("btn-pipe-select", "btn-card-select"):
                bid = trig["block_id"]
                prev_sel = tab.selected_block_id
                if bid == prev_sel:
                    return no_update, "right-settings"
                tab.selected_block_id = bid
                if selection_changes_hybrid_lines(tab, prev_sel, bid):
                    execute_tab_pipeline(session, tab.tab_id)
                    return _bump(rev, targets=["pipeline", "canvas", "inspector"]), "right-settings"
                # Fast path: ZERO math & ZERO Plotly redraw — only swap inspector + card border!
                return _bump(rev, targets=["pipeline", "inspector", "borders"]), "right-settings"
            if ttype == "btn-pipe-toggle":
                session.toggle_block(tab.tab_id, trig["block_id"])
                execute_tab_pipeline(session, tab.tab_id)
                return _bump(rev, targets=["pipeline", "canvas", "inspector", "vars"]), no_update
            if ttype == "btn-pipe-up":
                session.move_block(tab.tab_id, trig["block_id"], -1)
                execute_tab_pipeline(session, tab.tab_id)
                return _bump(rev, targets=["pipeline", "canvas", "inspector", "vars"]), no_update
            if ttype == "btn-pipe-down":
                session.move_block(tab.tab_id, trig["block_id"], +1)
                execute_tab_pipeline(session, tab.tab_id)
                return _bump(rev, targets=["pipeline", "canvas", "inspector", "vars"]), no_update
            if ttype in ("btn-pipe-del", "btn-card-del"):
                session.remove_block(tab.tab_id, trig["block_id"])
                execute_tab_pipeline(session, tab.tab_id)
                return _bump(rev, targets=["tabs", "pipeline", "canvas", "inspector", "vars"]), no_update
            if ttype == "btn-card-pin":
                session.toggle_pin_block(tab.tab_id, trig["block_id"])
                execute_tab_pipeline(session, tab.tab_id)
                return _bump(rev, targets=["pipeline", "canvas", "inspector", "vars"]), no_update
            if ttype == "btn-card-picker":
                prev_sel = tab.selected_block_id
                session.toggle_inline_picker(tab.tab_id, trig["block_id"])
                tab.selected_block_id = trig["block_id"]
                execute_tab_pipeline(session, tab.tab_id)
                tlist = ["canvas", "inspector"] if prev_sel == trig["block_id"] else ["pipeline", "canvas", "inspector"]
                return _bump(rev, targets=tlist), no_update
            if ttype == "btn-clear-cut":
                session.update_block_params(
                    tab.tab_id,
                    trig["block_id"],
                    {"x_min": None, "x_max": None, "y_min": None, "y_max": None},
                )
                execute_tab_pipeline(session, tab.tab_id)
                return _bump(rev, targets=["pipeline", "canvas", "inspector", "vars"]), no_update
        return no_update, no_update

    # Inline Quick Dropdowns inside Left Pipeline, Peak/Gate switcher & Picker Run Selector on Operation Card
    @app.callback(
        Output("rev-store", "data", allow_duplicate=True),
        Input({"type": "pipe-quick-select", "block_id": ALL, "key": ALL}, "value"),
        Input({"type": "seg-card-range-target", "block_id": ALL}, "value"),
        Input({"type": "select-picker-run", "block_id": ALL}, "value"),
        State("session-id-store", "data"),
        State("rev-store", "data"),
        prevent_initial_call=True,
    )
    def inline_quick_controls_cb(_quick_vals, _range_targets, _picker_runs, session_id: str, rev: dict[str, Any]):
        if not ctx.triggered:
            return no_update
        trig = ctx.triggered_id
        val = ctx.triggered[0].get("value")
        if not isinstance(trig, dict):
            return no_update

        session = store.get_or_create(session_id)
        tab = session.active_tab
        blk = tab.get_block(trig.get("block_id"))
        if blk is None:
            return no_update

        if trig.get("type") == "seg-card-range-target":
            if val and val != blk.active_range_target:
                blk.active_range_target = str(val)
                execute_tab_pipeline(session, tab.tab_id)
                return _bump(rev, targets=["canvas", "inspector"])
            return no_update

        if trig.get("type") == "select-picker-run":
            if val and val != blk.picker_run:
                blk.picker_run = str(val)
                execute_tab_pipeline(session, tab.tab_id)
                return _bump(rev, targets=["canvas"])
            return no_update

        if trig.get("type") == "pipe-quick-select":
            key = trig["key"]
            parsed: Any = int(val) if key == "max_traces" and val not in (None, "") else val
            if blk.params.get(key) != parsed:
                blk.params[key] = parsed
                execute_tab_pipeline(session, tab.tab_id)
                return _bump(rev, targets=["canvas", "inspector"])
        return no_update

    # ------------------------------------------------------------------
    # 5. Instant Lightweight Settings vs Heavy Deferred Sliders (Patch() + Apply)
    # ------------------------------------------------------------------

    @app.callback(
        Output("rev-store", "data", allow_duplicate=True),
        Output("inspector-status-alert", "children", allow_duplicate=True),
        Input({"type": "param-instant", "key": ALL}, "value"),
        Input({"type": "param-switch-instant", "key": ALL}, "checked"),
        State("session-id-store", "data"),
        State("rev-store", "data"),
        prevent_initial_call=True,
    )
    def instant_settings_cb(_vals, _switches, session_id: str, rev: dict[str, Any]):
        """Auto-apply lightweight Settings controls (dropdowns, toggles, scope, modes) with zero friction."""
        if not ctx.triggered:
            return no_update, no_update
        trig = ctx.triggered_id
        if not isinstance(trig, dict):
            return no_update, no_update

        key = trig.get("key")
        val = ctx.triggered[0].get("value")
        session = store.get_or_create(session_id)
        tab = session.active_tab
        blk = tab.get_block(tab.selected_block_id)
        if blk is None or key is None:
            return no_update, no_update

        # Equality guard so inspector re-renders never trigger spurious recomputes
        if key == "__input_var__":
            cleaned = str(val or "").strip()
            if cleaned == blk.input_var:
                return no_update, no_update
            blk.input_var = cleaned
        elif key == "__output_var__":
            if not session.rename_block_output_var(tab.tab_id, blk.block_id, str(val or "")):
                return no_update, no_update
        elif key == "__pin_output__":
            bval = bool(val)
            if bval == blk.pin_output:
                return no_update, no_update
            blk.pin_output = bval
        elif key == "__scope_mode__":
            sval = str(val or "batch")
            if sval == blk.scope_mode:
                return no_update, no_update
            blk.scope_mode = sval
        elif key == "__target_runs__":
            lval = list(val or [])
            if lval == blk.target_runs:
                return no_update, no_update
            blk.target_runs = lval
        elif key == "__active_range_target__":
            aval = str(val or "gate")
            if aval == blk.active_range_target:
                return no_update, no_update
            blk.active_range_target = aval
        else:
            if trig.get("type") == "param-switch-instant":
                val = bool(val)
            elif val is None and key in ("run_name", "calib_name"):
                val = ""
            if blk.params.get(key) == val:
                return no_update, no_update
            blk.params[key] = val

        execute_tab_pipeline(session, tab.tab_id)
        if blk.last_error:
            return _bump(rev, targets=["pipeline", "canvas", "inspector", "vars"]), _alert(blk.last_error, "red", title="Block Error")
        return _bump(rev, targets=["pipeline", "canvas", "inspector", "vars"]), no_update

    @app.callback(
        Output({"type": "slider-readout", "key": ALL}, "children"),
        Output({"type": "picker-graph", "block_id": ALL}, "figure", allow_duplicate=True),
        Output({"type": "canvas-graph", "block_id": ALL}, "figure", allow_duplicate=True),
        Input({"type": "param-deferred", "key": ALL}, "value"),
        State("session-id-store", "data"),
        prevent_initial_call=True,
    )
    def live_slider_preview_cb(_vals, session_id: str):
        """Instant live readout & Patch() shape preview while dragging heavy RangeSliders (no recompute until Apply)."""
        readout_ids = [o["id"]["key"] for o in ctx.outputs_list[0]]
        picker_ids = [o["id"]["block_id"] for o in ctx.outputs_list[1]]
        canvas_ids = [o["id"]["block_id"] for o in ctx.outputs_list[2]]

        readout_out: list[Any] = [no_update] * len(readout_ids)
        picker_out: list[Any] = [no_update] * len(picker_ids)
        canvas_out: list[Any] = [no_update] * len(canvas_ids)

        trig = ctx.triggered_id
        if not isinstance(trig, dict) or trig.get("type") != "param-deferred":
            return readout_out, picker_out, canvas_out

        key = trig["key"]
        val = ctx.triggered[0].get("value")
        if val is None:
            return readout_out, picker_out, canvas_out

        session = store.get_or_create(session_id)
        tab = session.active_tab
        blk = tab.get_block(tab.selected_block_id)
        if blk is None:
            return readout_out, picker_out, canvas_out

        if key in readout_ids:
            r_idx = readout_ids.index(key)
            if key.startswith("range:") and isinstance(val, (list, tuple)) and len(val) == 2:
                _, k0, _ = key.split(":", 2)
                unit = "V" if k0 == "min_v" else "ns"
                prefix = {
                    "window_start_ns": "Baseline Window",
                    "start_ns": "Crop Window",
                    "peak_start_ns": "Peak Window",
                    "gate_start_ns": "Integration Gate",
                    "min_v": "Voltage Limits",
                }.get(k0, "Range")
                readout_out[r_idx] = f"{prefix} [{unit}]: [{float(val[0]):.3g}, {float(val[1]):.3g}]"
            else:
                prefix = {
                    "window_samples": "Window [samples]",
                    "cutoff_mhz": "Low-Pass Cutoff [MHz]",
                    "threshold_fraction": "Threshold fraction",
                    "max_traces": "Max overlay traces",
                    "bins": "Bins",
                    "num_peaks": "Peaks",
                    "pde": "SiPM PDE",
                }.get(key, key)
                readout_out[r_idx] = f"{prefix}: {val}"

        if key.startswith("range:") and isinstance(val, (list, tuple)) and len(val) == 2:
            _, k_start, k_end = key.split(":", 2)
            v0, v1 = float(val[0]), float(val[1])
            if blk.params.get(k_start) == v0 and blk.params.get(k_end) == v1:
                return readout_out, picker_out, canvas_out

            spec = get_range_spec_for_block(blk)
            if spec and spec["start_key"] == k_start:
                axis = spec["axis"]

                def _patch_for_bindings(bindings: list[dict[str, Any]], fig: Any) -> Any:
                    matched = [b for b in bindings if b["target_block_id"] == blk.block_id and b["start_key"] == k_start]
                    if not matched:
                        return no_update
                    p = Patch()
                    for b in matched:
                        sidx = b["shape_index"]
                        raw_v = v0 if b["bound_role"] == "start" else v1
                        disp_v = raw_v * float(b["ns_to_disp"])
                        if axis == "x":
                            p["layout"]["shapes"][sidx]["x0"] = disp_v
                            p["layout"]["shapes"][sidx]["x1"] = disp_v
                            if fig is not None and sidx < len(fig.layout.shapes):
                                fig.layout.shapes[sidx].x0 = disp_v
                                fig.layout.shapes[sidx].x1 = disp_v
                        else:
                            p["layout"]["shapes"][sidx]["y0"] = disp_v
                            p["layout"]["shapes"][sidx]["y1"] = disp_v
                            if fig is not None and sidx < len(fig.layout.shapes):
                                fig.layout.shapes[sidx].y0 = disp_v
                                fig.layout.shapes[sidx].y1 = disp_v
                    return p

                for i, pid in enumerate(picker_ids):
                    res = tab.block_results.get(pid)
                    if res and res.picker_shape_bindings:
                        picker_out[i] = _patch_for_bindings(res.picker_shape_bindings, res.picker_figure)
                for i, cid in enumerate(canvas_ids):
                    res = tab.block_results.get(cid)
                    if res and res.shape_bindings:
                        canvas_out[i] = _patch_for_bindings(res.shape_bindings, res.figure)

        return readout_out, picker_out, canvas_out

    @app.callback(
        Output("rev-store", "data", allow_duplicate=True),
        Output("inspector-status-alert", "children"),
        Input("btn-apply-inspector", "n_clicks"),
        State({"type": "param-deferred", "key": ALL}, "value"),
        State("session-id-store", "data"),
        State("rev-store", "data"),
        prevent_initial_call=True,
    )
    def apply_settings_cb(_n, _deferred_values, session_id: str, rev: dict[str, Any]):
        session = store.get_or_create(session_id)
        tab = session.active_tab
        blk = tab.get_block(tab.selected_block_id)
        if blk is None:
            return no_update, _alert("No block selected.", "yellow")

        updates: dict[str, Any] = {}
        for item in ctx.states_list[0]:
            key = item["id"]["key"]
            val = item.get("value")
            if key.startswith("range:") and isinstance(val, (list, tuple)) and len(val) == 2:
                _, k_start, k_end = key.split(":", 2)
                updates[k_start] = float(val[0])
                updates[k_end] = float(val[1])
            else:
                updates[key] = val

        session.update_block_params(tab.tab_id, blk.block_id, updates)
        tab.pending_edits.pop(blk.block_id, None)
        execute_tab_pipeline(session, tab.tab_id)
        if blk.last_error:
            return _bump(rev, targets=["pipeline", "canvas", "inspector", "vars"]), _alert(blk.last_error, "red", title="Block Error")
        return _bump(rev, targets=["pipeline", "canvas", "inspector", "vars"]), _alert(f"Applied heavy settings to '{blk.label}'.", "teal")

    # ------------------------------------------------------------------
    # 6. Direct Graphical Drag & Box Select (MATCH Footer — ZERO Snap-Back & ZERO Jitter!)
    # ------------------------------------------------------------------

    @app.callback(
        Output({"type": "card-footer", "block_id": MATCH}, "children", allow_duplicate=True),
        Input({"type": "picker-graph", "block_id": MATCH}, "relayoutData"),
        State("session-id-store", "data"),
        prevent_initial_call=True,
    )
    def capture_picker_drag_cb(relayout_data: dict[str, Any] | None, session_id: str):
        if not relayout_data or not isinstance(ctx.triggered_id, dict):
            return no_update
        block_id = ctx.triggered_id["block_id"]
        session = store.get_or_create(session_id)
        tab = session.active_tab
        edit = parse_line_drag(tab, block_id, relayout_data, is_picker=True)
        if edit is None:
            return no_update
        session.stage_visual_edit(tab.tab_id, block_id, edit)
        # Update ONLY this card's fixed-height footer -> graph stays untouched (ZERO snap-back!)
        return render_card_footer(block_id, edit, "")

    @app.callback(
        Output({"type": "card-footer", "block_id": MATCH}, "children", allow_duplicate=True),
        Input({"type": "canvas-graph", "block_id": MATCH}, "relayoutData"),
        Input({"type": "canvas-graph", "block_id": MATCH}, "selectedData"),
        State("session-id-store", "data"),
        prevent_initial_call=True,
    )
    def capture_canvas_interaction_cb(
        relayout_data: dict[str, Any] | None,
        selected_data: dict[str, Any] | None,
        session_id: str,
    ):
        if not ctx.triggered or not isinstance(ctx.triggered_id, dict):
            return no_update
        block_id = ctx.triggered_id["block_id"]
        prop_id = ctx.triggered[0].get("prop_id", "")
        session = store.get_or_create(session_id)
        tab = session.active_tab

        edit = None
        if prop_id.endswith(".relayoutData"):
            edit = parse_line_drag(tab, block_id, relayout_data, is_picker=False)
        elif prop_id.endswith(".selectedData"):
            edit = parse_plot_box_selection(tab, block_id, selected_data)

        if edit is None:
            return no_update
        session.stage_visual_edit(tab.tab_id, block_id, edit)
        return render_card_footer(block_id, edit, "")

    @app.callback(
        Output("rev-store", "data", allow_duplicate=True),
        Input({"type": "btn-card-apply", "block_id": ALL}, "n_clicks"),
        Input({"type": "btn-card-apply-fit", "block_id": ALL}, "n_clicks"),
        Input({"type": "btn-card-apply-ly", "block_id": ALL}, "n_clicks"),
        Input({"type": "btn-card-discard", "block_id": ALL}, "n_clicks"),
        State("session-id-store", "data"),
        State("rev-store", "data"),
        prevent_initial_call=True,
    )
    def commit_or_discard_card_visual_cb(_a, _af, _al, _d, session_id: str, rev: dict[str, Any]):
        if not _has_real_click() or not isinstance(ctx.triggered_id, dict):
            return no_update
        session = store.get_or_create(session_id)
        tab = session.active_tab
        ttype = ctx.triggered_id["type"]
        bid = ctx.triggered_id["block_id"]

        if ttype == "btn-card-discard":
            session.discard_visual_edit(tab.tab_id, bid)
            execute_tab_pipeline(session, tab.tab_id)
            return _bump(rev)

        action_map = {
            "btn-card-apply": "cut",
            "btn-card-apply-fit": "fit_range",
            "btn-card-apply-ly": "ly_range",
        }
        session.apply_visual_edit(tab.tab_id, bid, target_action=action_map.get(ttype, "cut"))
        execute_tab_pipeline(session, tab.tab_id)
        return _bump(rev)

    # ------------------------------------------------------------------
    # 7. Variables Tab Inspector Selection (Lazy Table Rendering)
    # ------------------------------------------------------------------

    @app.callback(
        Output("variables-inspector-container", "children", allow_duplicate=True),
        Input("select-inspect-var", "value"),
        Input("right-sidebar-tabs", "value"),
        State("session-id-store", "data"),
        prevent_initial_call=True,
    )
    def select_variable_cb(var_name: str | None, right_tab: str | None, session_id: str):
        if right_tab != "right-variables" and ctx.triggered_id == "right-sidebar-tabs":
            return no_update
        session = store.get_or_create(session_id)
        tab = session.active_tab
        if var_name:
            tab.selected_var_name = var_name
        return render_variables_inspector(session, tab)

    # ------------------------------------------------------------------
    # 8. Fast Card Border Highlight (0 Plotly Redraws on Selection!) & Targeted Workbench Sync
    # ------------------------------------------------------------------

    @app.callback(
        Output({"type": "cell-card", "block_id": ALL}, "style"),
        Input("rev-store", "data"),
        State("session-id-store", "data"),
        prevent_initial_call=True,
    )
    def sync_card_borders_cb(rev_data: dict[str, Any] | None, session_id: str):
        targets = (rev_data or {}).get("targets", "all")
        if targets == "all" or (isinstance(targets, list) and "borders" not in targets):
            return [no_update] * len(ctx.outputs_list)
        session = store.get_or_create(session_id)
        sel_id = session.active_tab.selected_block_id
        return [
            {"borderColor": "#228be6", "borderWidth": "2px"} if o["id"]["block_id"] == sel_id else {}
            for o in ctx.outputs_list
        ]

    @app.callback(
        Output("badge-global-runs", "children"),
        Output("badge-global-runs", "color"),
        Output("top-tab-strip", "children"),
        Output("select-tab-runs", "data"),
        Output("select-tab-runs", "value"),
        Output("select-manage-run", "data"),
        Output("pipeline-list-container", "children"),
        Output("center-canvas-grid", "children"),
        Output("inspector-container", "children"),
        Output("select-inspect-var", "data"),
        Output("select-inspect-var", "value"),
        Output("variables-inspector-container", "children"),
        Output("select-export-tabs", "data"),
        Output("select-export-tabs", "value"),
        Input("rev-store", "data"),
        State("session-id-store", "data"),
        State("select-export-tabs", "value"),
        State("right-sidebar-tabs", "value"),
    )
    def sync_workbench_cb(
        rev_data: dict[str, Any] | None,
        session_id: str,
        cur_export_tabs: list[str] | None,
        right_tab: str | None,
    ):
        session = store.get_or_create(session_id)
        tab = session.active_tab
        targets = (rev_data or {}).get("targets", "all")
        is_all = targets == "all"
        tset = set(targets) if isinstance(targets, list) else set()

        upd_data = is_all or ("data" in tset)
        upd_tabs = is_all or ("tabs" in tset)
        upd_pipe = is_all or ("pipeline" in tset)
        upd_canvas = is_all or ("canvas" in tset)
        upd_insp = is_all or ("inspector" in tset)
        upd_vars = is_all or ("vars" in tset)

        run_names = session.raw_runs.names if upd_data else None
        if upd_data and run_names is not None:
            n_runs = len(run_names)
            badge_txt: Any = f"{n_runs} run{'s' if n_runs != 1 else ''}"
            badge_col: Any = "blue" if n_runs > 0 else "gray"
            tab_runs_data: Any = run_names
            tab_runs_val: Any = tab.selected_runs
            manage_data: Any = run_names
        else:
            badge_txt = badge_col = tab_runs_data = tab_runs_val = manage_data = no_update

        if upd_vars:
            all_vars = dict(tab.variables)
            for name, art in session.shared_artifacts.items():
                if name not in all_vars:
                    all_vars[name] = art
            var_opts: Any = [{"value": v.name, "label": f"{v.name} ({v.kind})"} for v in all_vars.values()]
            var_val: Any = tab.selected_var_name if tab.selected_var_name in all_vars else (next(iter(all_vars), None))
            if var_val:
                tab.selected_var_name = var_val
            vars_panel: Any = render_variables_inspector(session, tab) if right_tab == "right-variables" else no_update
        else:
            var_opts = var_val = vars_panel = no_update

        if upd_tabs:
            top_strip: Any = render_top_tab_strip(session)
            export_opts: Any = [
                {"value": tid, "label": f"{idx + 1}. {session.tabs[tid].title}"}
                for idx, tid in enumerate(session.tab_order)
            ]
            valid_cur = [tid for tid in (cur_export_tabs or []) if tid in session.tabs]
            export_val: Any = valid_cur if valid_cur else list(session.tab_order)
        else:
            top_strip = export_opts = export_val = no_update

        return (
            badge_txt,
            badge_col,
            top_strip,
            tab_runs_data,
            tab_runs_val,
            manage_data,
            render_pipeline_list(session, tab) if upd_pipe else no_update,
            render_center_canvas(tab) if upd_canvas else no_update,
            render_settings_inspector(session, tab) if upd_insp else no_update,
            var_opts,
            var_val,
            vars_panel,
            export_opts,
            export_val,
        )

    # ------------------------------------------------------------------
    # 9. Center Modal: Dependency Validation, Live Code, CodeRunner & Downloads
    # ------------------------------------------------------------------

    @app.callback(
        Output("select-export-tabs", "value", allow_duplicate=True),
        Input("btn-fix-export-deps", "n_clicks"),
        State("select-export-tabs", "value"),
        State("session-id-store", "data"),
        prevent_initial_call=True,
    )
    def fix_export_deps_cb(_n, selected_tabs: list[str] | None, session_id: str):
        session = store.get_or_create(session_id)
        return session.validate_export_selection(list(selected_tabs or [])).required_tab_ids

    @app.callback(
        Output("export-validation-alert", "children"),
        Output("btn-fix-export-deps", "style"),
        Output("textarea-live-code", "value"),
        Input("rev-store", "data"),
        Input("modal-code-export", "opened"),
        Input("select-export-tabs", "value"),
        Input("input-proj-title", "value"),
        Input("select-exec-mode", "value"),
        Input("input-colab-data-dir", "value"),
        Input("input-github-url", "value"),
        Input("switch-auto-install", "checked"),
        Input("switch-mount-drive", "checked"),
        State("session-id-store", "data"),
    )
    def sync_export_and_code_cb(
        _rev,
        opened: bool,
        selected_tabs: list[str] | None,
        title: str,
        exec_mode: str,
        data_dir: str,
        github_url: str,
        auto_install: bool,
        mount_drive: bool,
        session_id: str,
    ):
        # Skip all codegen work while the Export modal is closed (0 ms overhead on normal clicks!)
        if not opened:
            return no_update, no_update, no_update
        session = store.get_or_create(session_id)
        chosen = list(selected_tabs or session.tab_order)
        val = session.validate_export_selection(chosen)

        if val.valid:
            ordered_names = " → ".join(session.tabs[t].title for t in val.ordered_tab_ids)
            alert = _alert(f"Export order valid: {ordered_names}", "teal")
            fix_style = {"display": "none"}
        else:
            alert = _alert(" ".join(val.messages), "red" if val.order_violations else "orange", title="Dependency Check")
            fix_style = {"display": "block"} if val.missing_dependencies else {"display": "none"}

        script, _ = build_multi_tab_export(
            session,
            selected_tab_ids=val.ordered_tab_ids,
            title=title or "PulseLab Analysis",
            execution_mode=exec_mode or "colab_drive",
            data_dir=data_dir or "/content/drive/MyDrive/PulseLabData",
            github_repo_url=github_url or "https://github.com/Pavarotty/PulseLab.git",
            auto_install=bool(auto_install),
            mount_drive=bool(mount_drive),
        )
        return alert, fix_style, script

    @app.callback(
        Output("code-runner-status", "children"),
        Output("code-runner-output", "children"),
        Output("code-runner-figures", "children"),
        Input("btn-run-code", "n_clicks"),
        State("textarea-live-code", "value"),
        State("session-id-store", "data"),
        prevent_initial_call=True,
    )
    def run_code_cb(_n, code: str, session_id: str):
        session = store.get_or_create(session_id)
        tab = session.active_tab
        ns: dict[str, Any] = {
            "raw_runs_pool": session.raw_runs,
            "runs": tab.last_processed_runs,
            "features": tab.last_features,
        }
        for vname, var in tab.variables.items():
            ns[vname] = var.value
        for vname, art in session.shared_artifacts.items():
            ns.setdefault(vname, art.value)

        outcome = pl.CodeRunner(initial_namespace=ns).execute(code or "")
        if outcome.success:
            status = _alert(f"Executed cleanly ({len(outcome.figures)} figure(s)).", "teal")
            text = outcome.stdout or "(Succeeded with no stdout.)"
        else:
            status = _alert("Execution raised an error.", "red")
            text = outcome.error_traceback or outcome.stderr or "Unknown error."
        figs = [
            dmc.Paper(
                withBorder=True,
                p="xs",
                mt="xs",
                children=[dmc.Text(name, size="xs", fw=600), dcc.Graph(figure=fig, style={"height": "320px"})],
            )
            for name, fig in outcome.figures.items()
        ]
        return status, text, figs

    @app.callback(
        Output("download-ipynb", "data"),
        Input("btn-download-ipynb", "n_clicks"),
        State("select-export-tabs", "value"),
        State("input-proj-title", "value"),
        State("select-exec-mode", "value"),
        State("input-colab-data-dir", "value"),
        State("input-github-url", "value"),
        State("switch-auto-install", "checked"),
        State("switch-mount-drive", "checked"),
        State("session-id-store", "data"),
        prevent_initial_call=True,
    )
    def download_ipynb_cb(
        _n, selected_tabs, title, exec_mode, data_dir, github_url, auto_install, mount_drive, session_id: str
    ):
        session = store.get_or_create(session_id)
        val = session.validate_export_selection(list(selected_tabs or []))
        if not val.valid:
            return no_update
        _, notebook = build_multi_tab_export(
            session,
            selected_tab_ids=val.ordered_tab_ids,
            title=title or "PulseLab Analysis",
            execution_mode=exec_mode or "colab_drive",
            data_dir=data_dir or "/content/drive/MyDrive/PulseLabData",
            github_repo_url=github_url or "https://github.com/Pavarotty/PulseLab.git",
            auto_install=bool(auto_install),
            mount_drive=bool(mount_drive),
        )
        slug = (title or "pulselab_analysis").lower().replace(" ", "_")
        return {"content": nbformat.writes(notebook), "filename": f"{slug}_colab.ipynb"}

    @app.callback(
        Output("download-py", "data"),
        Input("btn-download-py", "n_clicks"),
        State("select-export-tabs", "value"),
        State("textarea-live-code", "value"),
        State("input-proj-title", "value"),
        State("session-id-store", "data"),
        prevent_initial_call=True,
    )
    def download_py_cb(_n, selected_tabs, code: str, title: str, session_id: str):
        session = store.get_or_create(session_id)
        val = session.validate_export_selection(list(selected_tabs or []))
        if not val.valid:
            return no_update
        slug = (title or "pulselab_analysis").lower().replace(" ", "_")
        return {"content": code or "", "filename": f"{slug}.py"}

    @app.callback(
        Output("download-csv", "data"),
        Input("btn-download-csv", "n_clicks"),
        State("session-id-store", "data"),
        prevent_initial_call=True,
    )
    def download_csv_cb(_n, session_id: str):
        session = store.get_or_create(session_id)
        tab = session.active_tab
        if len(tab.last_features) == 0:
            return no_update
        df = tab.last_features.to_long_dataframe(active_only=True)
        slug = tab.title.lower().replace(" ", "_")
        return dcc.send_data_frame(df.to_csv, f"{slug}_features.csv", index=False)
