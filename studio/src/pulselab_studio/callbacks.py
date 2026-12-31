"""Dash v4 callbacks for PulseLab Studio v3.0.

Zero duplicate IDs, live Patch() previews, zero snap-back, foolproof permanent Settings status indicator,
Loaded Data & Run Metadata actions, and targeted low-latency panel updates.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import dash
import dash_mantine_components as dmc
import nbformat
from dash import ALL, Input, Output, Patch, State, ctx, dcc, no_update

import pulselab as pl
from pulselab_studio.codegen_export import build_multi_tab_export
from pulselab_studio.figure_studio import register_figure_studio_callbacks
from pulselab_studio.layout import (
    list_immediate_subfolders,
    render_card_footer,
    render_catalog_modal_body,
    render_center_canvas,
    render_loaded_data_panel,
    render_pipeline_list,
    render_settings_inspector,
    render_settings_status_bar,
    render_top_tab_strip,
    render_variables_inspector,
)
from pulselab_studio.models import (
    COMPUTE_PRESETS,
    SessionStore,
    StudioSession,
    detect_similar_run_groups,
)
from pulselab_studio.output_builder import (
    BINS_ACTIVE_STYLE,
    BINS_INACTIVE_STYLE,
    BINS_SLIDER_MAX,
    BINS_SLIDER_MIN,
    BINS_SLIDER_STEP,
    snap_bins_to_slider,
)
from pulselab_studio.pipeline import (
    compute_settings_status,
    execute_tab_pipeline,
    get_range_spec_for_block,
    parse_line_drag,
    parse_plot_box_selection,
    selection_changes_hybrid_lines,
)
from pulselab_studio.project_io import (
    is_directory_writable,
    load_project_bytes,
    load_project_file,
    reimport_project_data,
    resolve_writable_project_dir,
    save_project_file,
    serialize_session_to_project_bytes,
)
from pulselab_studio.theme import (
    apply_theme_to_figure,
    build_mantine_theme,
    build_theme_css_vars,
    resolve_theme,
)


def _alert(msg: str, color: str = "blue", title: str | None = None) -> dmc.Alert:
    return dmc.Alert(msg, title=title, color=color, variant="light", p="xs")


def _bump(rev_data: dict[str, Any] | None, targets: str | list[str] = "all") -> dict[str, Any]:
    return {"rev": int((rev_data or {}).get("rev", 0)) + 1, "targets": targets}


def _has_real_click() -> bool:
    return bool(ctx.triggered) and ctx.triggered[0].get("value") not in (None, 0)


def _parse_optional_float_strict(raw: Any, label: str) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return float(raw)
    txt = str(raw).strip()
    if not txt:
        return None
    try:
        return float(txt)
    except ValueError as exc:
        raise ValueError(f"Invalid number for '{label}': {raw!r}") from exc


def register_callbacks(app: dash.Dash, store: SessionStore) -> None:
    """Attach all interactive callbacks for PulseLab Studio v3.0."""

    # ------------------------------------------------------------------
    # 1. Collapsible Sidebars & Center Code/Export Modal
    # ------------------------------------------------------------------

    @app.callback(
        Output("studio-appshell", "navbar"),
        Output("studio-appshell", "aside"),
        Output("sidebar-ui-store", "data"),
        Input("btn-toggle-left", "n_clicks"),
        Input("btn-toggle-right", "n_clicks"),
        Input("sidebar-width-store", "data"),
        State("sidebar-ui-store", "data"),
        prevent_initial_call=True,
    )
    def toggle_sidebars(_nl, _nr, width_state: dict[str, Any] | None, ui_state: dict[str, Any]):
        left_open = bool((ui_state or {}).get("left_open", True))
        right_open = bool((ui_state or {}).get("right_open", True))
        if ctx.triggered_id == "btn-toggle-left":
            left_open = not left_open
        elif ctx.triggered_id == "btn-toggle-right":
            right_open = not right_open
        left_w = max(220, min(600, int((width_state or {}).get("left_width") or 320)))
        right_w = max(240, min(640, int((width_state or {}).get("right_width") or 355)))
        navbar_cfg = {"width": left_w, "breakpoint": "sm", "collapsed": {"desktop": not left_open, "mobile": not left_open}}
        aside_cfg = {"width": right_w, "breakpoint": "sm", "collapsed": {"desktop": not right_open, "mobile": not right_open}}
        return navbar_cfg, aside_cfg, {"left_open": left_open, "right_open": right_open}

    @app.callback(
        Output("modal-code-export", "opened"),
        Input("btn-open-export-modal", "n_clicks"),
        State("modal-code-export", "opened"),
        prevent_initial_call=True,
    )
    def toggle_export_modal(_n, is_open: bool):
        return not bool(is_open)

    @app.callback(
        Output("studio-mantine-provider", "forceColorScheme"),
        Output("studio-mantine-provider", "theme"),
        Output("studio-theme-root", "style"),
        Output("rev-store", "data", allow_duplicate=True),
        Input("select-studio-theme", "value"),
        State("session-id-store", "data"),
        State("rev-store", "data"),
        prevent_initial_call=True,
    )
    def switch_theme_cb(theme_choice: str | None, session_id: str, rev: dict[str, Any]):
        if not theme_choice:
            return no_update, no_update, no_update, no_update
        session = store.get_or_create(session_id)
        new_theme = resolve_theme(theme_choice)
        session.active_theme = new_theme
        return (
            str(new_theme.get("color_scheme") or "dark"),
            build_mantine_theme(new_theme),
            build_theme_css_vars(new_theme),
            _bump(rev, targets=["canvas"]),
        )

    @app.callback(
        Output("modal-project-io", "opened", allow_duplicate=True),
        Input("btn-open-project-modal", "n_clicks"),
        State("modal-project-io", "opened"),
        prevent_initial_call=True,
    )
    def toggle_project_modal(_n, is_open: bool):
        return not bool(is_open)

    @app.callback(
        Output("download-project", "data"),
        Output("project-io-status", "children", allow_duplicate=True),
        Output("input-project-save-path", "value", allow_duplicate=True),
        Input("btn-download-project", "n_clicks"),
        Input("btn-save-project-path", "n_clicks"),
        State("input-project-filename", "value"),
        State("input-project-save-path", "value"),
        State("switch-project-previews", "checked"),
        State("input-proj-title", "value"),
        State("session-id-store", "data"),
        prevent_initial_call=True,
    )
    def download_project_cb(
        _n_dl,
        _n_path,
        filename_raw: str | None,
        save_path_raw: str | None,
        include_previews: bool,
        proj_title: str | None,
        session_id: str,
    ):
        if not _has_real_click():
            return no_update, no_update, no_update
        session = store.get_or_create(session_id)
        trig = ctx.triggered_id
        try:
            stem = str(filename_raw or "pulselab_project").strip() or "pulselab_project"
            fname = stem if stem.lower().endswith(".pulselab") else f"{stem}.pulselab"
            prev_note = "with interactive previews" if include_previews else "structure only (no previews)"

            if trig == "btn-save-project-path":
                redirected_from_ro = False
                if not save_path_raw or not save_path_raw.strip():
                    base_dir = resolve_writable_project_dir(session.loaded_folder)
                    target_path = base_dir / fname
                else:
                    target_path = Path(save_path_raw.strip()).expanduser()
                    if target_path.exists() and target_path.is_dir():
                        target_path = target_path / fname
                    if not is_directory_writable(target_path.parent):
                        # Never fail just because loaded_folder / mount is a read-only rclone Drive!
                        in_ro_data = False
                        if session.loaded_folder:
                            try:
                                lf = Path(session.loaded_folder).expanduser().resolve()
                                tp = target_path.parent.resolve()
                                in_ro_data = (tp == lf) or (lf in tp.parents)
                            except OSError:
                                in_ro_data = False
                        if in_ro_data or StudioSession._detect_drive_mount_subpath(target_path.parent) is not None:
                            target_path = resolve_writable_project_dir() / (target_path.name or fname)
                            redirected_from_ro = True
                saved = save_project_file(
                    session,
                    target_path,
                    title=proj_title or stem,
                    include_previews=bool(include_previews),
                )
                kb = saved.stat().st_size / 1024.0
                if redirected_from_ro:
                    return (
                        no_update,
                        _alert(
                            f"Data mount is read-only — saved project locally to '{saved}' ({kb:.1f} KB, {prev_note}).",
                            "teal",
                        ),
                        str(saved),
                    )
                return no_update, _alert(f"Saved directly to '{saved}' ({kb:.1f} KB, {prev_note}).", "teal"), str(saved)

            data_bytes = serialize_session_to_project_bytes(
                session,
                title=proj_title or stem,
                include_previews=bool(include_previews),
            )
            kb = len(data_bytes) / 1024.0
            return (
                dcc.send_bytes(data_bytes, fname, type="application/octet-stream"),
                _alert(f"Saved '{fname}' ({kb:.1f} KB, {prev_note}).", "teal"),
                no_update,
            )
        except Exception as exc:
            return no_update, _alert(str(exc), "red", title="Project Save Error"), no_update

    @app.callback(
        Output("rev-store", "data", allow_duplicate=True),
        Output("project-io-status", "children", allow_duplicate=True),
        Output("modal-project-io", "opened", allow_duplicate=True),
        Output("data-status-alert", "children", allow_duplicate=True),
        Output("input-folder-path", "value", allow_duplicate=True),
        Output("input-processed-dir", "value", allow_duplicate=True),
        Output("select-folder-layout", "value", allow_duplicate=True),
        Output("switch-prefer-cache", "checked", allow_duplicate=True),
        Output("input-colab-data-dir", "value", allow_duplicate=True),
        Output("input-proj-title", "value", allow_duplicate=True),
        Output("input-project-save-path", "value", allow_duplicate=True),
        Output("input-project-filename", "value", allow_duplicate=True),
        Input("upload-project-file", "contents"),
        Input("btn-open-project-path", "n_clicks"),
        State("upload-project-file", "filename"),
        State("input-project-open-path", "value"),
        State("session-id-store", "data"),
        State("rev-store", "data"),
        prevent_initial_call=True,
    )
    def open_project_cb(
        upload_contents: str | None,
        _n_open_path,
        upload_filename: str | None,
        local_path: str | None,
        session_id: str,
        rev: dict[str, Any],
    ):
        trig = ctx.triggered_id
        session = store.get_or_create(session_id)
        try:
            opened_save_path: Any = no_update
            if trig == "upload-project-file":
                if not upload_contents:
                    return (no_update,) * 12
                _header, b64_payload = upload_contents.split(",", 1) if "," in upload_contents else ("", upload_contents)
                raw_bytes = base64.b64decode(b64_payload)
                fname_up = upload_filename or "project.pulselab"
                info = load_project_bytes(session, raw_bytes, filename=fname_up)
                if session.restored_project_path and is_directory_writable(Path(session.restored_project_path).parent):
                    opened_save_path = session.restored_project_path
                else:
                    base_dir = resolve_writable_project_dir(session.loaded_folder)
                    opened_save_path = str(base_dir / fname_up)
            elif trig == "btn-open-project-path":
                if not _has_real_click() or not local_path or not local_path.strip():
                    return (
                        no_update,
                        _alert("Enter a local path to a .pulselab file first.", "yellow"),
                        no_update,
                        no_update,
                        no_update,
                        no_update,
                        no_update,
                        no_update,
                        no_update,
                        no_update,
                        no_update,
                        no_update,
                    )
                info = load_project_file(session, local_path.strip())
                cand_path = Path(session.restored_project_path or local_path.strip()).expanduser()
                if is_directory_writable(cand_path.parent):
                    opened_save_path = str(cand_path)
                else:
                    opened_save_path = str(resolve_writable_project_dir() / cand_path.name)
            else:
                return (no_update,) * 12

            opened_stem = Path(str(info.get("filename") or "pulselab_project")).stem
            # Keep re-import UI clean: only the top center banner & the Data tab 'Saved Project Data' card show it
            return (
                _bump(rev),
                "",
                False,
                "",
                session.loaded_folder or no_update,
                session.processed_dir or no_update,
                session.folder_layout or "auto",
                bool(session.prefer_processed_cache),
                session.suggested_colab_data_dir or no_update,
                info["title"] or no_update,
                opened_save_path,
                opened_stem or no_update,
            )
        except Exception as exc:
            err = _alert(str(exc), "red", title="Project Load Error")
            return no_update, err, no_update, no_update, no_update, no_update, no_update, no_update, no_update, no_update, no_update, no_update

    @app.callback(
        Output("rev-store", "data", allow_duplicate=True),
        Output("data-status-alert", "children", allow_duplicate=True),
        Input({"type": "btn-reimport-project-data", "idx": ALL}, "n_clicks"),
        State("session-id-store", "data"),
        State("rev-store", "data"),
        State("input-folder-path", "value"),
        State("input-processed-dir", "value"),
        State("switch-prefer-cache", "checked"),
        prevent_initial_call=True,
    )
    def reimport_project_data_cb(
        _clicks,
        session_id: str,
        rev: dict[str, Any],
        folder_path: str | None,
        processed_dir: str | None,
        prefer_cache: bool | None,
    ):
        if not _has_real_click():
            return no_update, no_update
        session = store.get_or_create(session_id)
        try:
            ok, msg = reimport_project_data(
                session,
                folder_override=folder_path,
                processed_dir_override=processed_dir,
                prefer_processed_cache=prefer_cache,
            )
            if ok:
                return _bump(rev), _alert(msg, "teal", title="Data Re-imported")
            return no_update, _alert(msg, "yellow", title="Data Not Found")
        except Exception as exc:
            return no_update, _alert(str(exc), "red", title="Re-import Error")

    # ------------------------------------------------------------------
    # 2. Shared Data Pool: Folder Nav, Scan, Load, Loaded Data Actions, Run Metadata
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
            was_restored = session.needs_data_reimport
            local_dir, names = session.sync_and_load_gdrive(
                source=source.strip(),
                backend=backend or "auto",
                pattern=pattern or "*",
                max_acquisitions=max_acq_int,
                credentials_path=creds_path.strip() if creds_path and creds_path.strip() else None,
            )
            if was_restored:
                for tid in session.tab_order:
                    execute_tab_pipeline(session, tid)
            else:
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
        Output("folder-catalog-body", "children", allow_duplicate=True),
        Output("modal-folder-catalog", "opened", allow_duplicate=True),
        Input("btn-scan-folder", "n_clicks"),
        State("session-id-store", "data"),
        State("input-folder-path", "value"),
        State("input-folder-pattern", "value"),
        State("select-folder-layout", "value"),
        prevent_initial_call=True,
    )
    def scan_folder_cb(_n, session_id: str, folder_path: str, pattern: str, folder_layout: str | None):
        session = store.get_or_create(session_id)
        try:
            rows = session.scan_folder_catalog(
                folder_path or ".",
                pattern=pattern or "*",
                folder_layout=folder_layout or "auto",
            )
            if not rows:
                return [], None, _alert("No supported oscilloscope or .npz files found.", "yellow"), render_catalog_modal_body(session), False
            opts = [{"value": r["path"], "label": r["filename"]} for r in rows]
            n_warn = sum(1 for r in rows if r.get("warnings"))
            warn_note = f" ({n_warn} flagged)" if n_warn else ""
            return (
                opts,
                rows[0]["path"],
                _alert(f"Scanned {len(rows)} run file(s){warn_note}. Review in Folder Catalog.", "teal"),
                render_catalog_modal_body(session),
                True,
            )
        except Exception as exc:
            return [], None, _alert(str(exc), "red", title="Scan Error"), no_update, False

    @app.callback(
        Output("folder-catalog-body", "children", allow_duplicate=True),
        Output("modal-folder-catalog", "opened", allow_duplicate=True),
        Output("rev-store", "data", allow_duplicate=True),
        Output("data-status-alert", "children", allow_duplicate=True),
        Output("input-colab-data-dir", "value", allow_duplicate=True),
        Input({"type": "chk-catalog-include", "filename": ALL}, "checked"),
        Input({"type": "btn-catalog-action", "action": ALL}, "n_clicks"),
        Input({"type": "btn-catalog-override", "filename": ALL}, "n_clicks"),
        Input({"type": "cat-rule-switch", "key": ALL}, "checked"),
        Input({"type": "cat-rule-input", "key": ALL}, "value"),
        Input({"type": "cat-edit-field", "filename": ALL, "field": ALL}, "value"),
        State("session-id-store", "data"),
        State("rev-store", "data"),
        State("input-folder-path", "value"),
        State("input-folder-pattern", "value"),
        State("select-folder-layout", "value"),
        State("input-processed-dir", "value"),
        State("switch-prefer-cache", "checked"),
        State("input-max-acquisitions", "value"),
        prevent_initial_call=True,
    )
    def catalog_modal_actions_cb(
        _chk_vals,
        _btn_clicks,
        _ov_clicks,
        _rule_sw,
        _rule_in,
        _edit_vals,
        session_id: str,
        rev: dict[str, Any],
        folder_path: str,
        pattern: str,
        folder_layout: str | None,
        processed_dir: str | None,
        prefer_cache: bool,
        max_acq: Any,
    ):
        if not ctx.triggered or not isinstance(ctx.triggered_id, dict):
            return no_update, no_update, no_update, no_update, no_update
        trig = ctx.triggered_id
        ttype = trig.get("type")
        session = store.get_or_create(session_id)

        if ttype == "chk-catalog-include":
            fn = str(trig.get("filename") or "")
            checked = bool(ctx.triggered[0].get("value"))
            excl = set(session.excluded_catalog_files)
            changed = False
            if checked and fn in excl:
                excl.discard(fn)
                changed = True
            elif not checked and fn not in excl:
                excl.add(fn)
                changed = True
            if not changed:
                return no_update, no_update, no_update, no_update, no_update
            session.excluded_catalog_files = sorted(excl)
            return render_catalog_modal_body(session), no_update, no_update, no_update, no_update

        if ttype == "btn-catalog-override":
            if not _has_real_click():
                return no_update, no_update, no_update, no_update, no_update
            fn = str(trig.get("filename") or "")
            cur_ov = str(session.catalog_status_overrides.get(fn) or "")
            if cur_ov in ("ok", "warn"):
                session.catalog_status_overrides.pop(fn, None)
            else:
                row_match = next((r for r in session.folder_catalog if r.get("filename") == fn), None)
                has_w = bool(row_match and row_match.get("warnings"))
                session.catalog_status_overrides[fn] = "ok" if has_w else "warn"
            return render_catalog_modal_body(session), no_update, no_update, no_update, no_update

        if ttype == "cat-rule-switch":
            rkey = str(trig.get("key") or "")
            bval = bool(ctx.triggered[0].get("value"))
            if bool(session.catalog_warning_rules.get(rkey)) == bval:
                return no_update, no_update, no_update, no_update, no_update
            session.catalog_warning_rules[rkey] = bval
            return render_catalog_modal_body(session), no_update, no_update, no_update, no_update

        if ttype == "cat-rule-input":
            rkey = str(trig.get("key") or "")
            sval = str(ctx.triggered[0].get("value") or "").strip()
            if str(session.catalog_warning_rules.get(rkey) or "") == sval:
                return no_update, no_update, no_update, no_update, no_update
            session.catalog_warning_rules[rkey] = sval
            return render_catalog_modal_body(session), no_update, no_update, no_update, no_update

        if ttype == "cat-edit-field":
            fn = str(trig.get("filename") or "")
            fld = str(trig.get("field") or "")
            raw_v = ctx.triggered[0].get("value")
            txt = "" if raw_v is None else str(raw_v).strip()
            ov = session.catalog_metadata_overrides.setdefault(fn, {})
            if fld in ("resistance_ohm", "voltage_v"):
                if not txt:
                    parsed_v: Any = None
                else:
                    try:
                        parsed_v = float(txt)
                    except ValueError:
                        return no_update, no_update, no_update, no_update, no_update
            else:
                parsed_v = txt
            if ov.get(fld) == parsed_v and fld in ov:
                return no_update, no_update, no_update, no_update, no_update
            ov[fld] = parsed_v
            session.evaluate_catalog_warnings()
            # Only re-render when run_type changes (can affect grouping warnings) so typing never loses focus
            if fld == "run_type":
                return render_catalog_modal_body(session), no_update, no_update, no_update, no_update
            return no_update, no_update, no_update, no_update, no_update

        if ttype == "btn-catalog-action":
            if not _has_real_click():
                return no_update, no_update, no_update, no_update, no_update
            action = str(trig.get("action") or "")
            if action == "toggle_edit":
                session.catalog_edit_mode = not bool(session.catalog_edit_mode)
                return render_catalog_modal_body(session), no_update, no_update, no_update, no_update
            if action == "toggle_rules":
                session.catalog_override_open = not bool(session.catalog_override_open)
                return render_catalog_modal_body(session), no_update, no_update, no_update, no_update
            if action == "ack_all_warn":
                session.evaluate_catalog_warnings()
                for r in session.folder_catalog:
                    if r.get("status") == "ok" and r.get("warnings"):
                        session.catalog_status_overrides[r["filename"]] = "ok"
                return render_catalog_modal_body(session), no_update, no_update, no_update, no_update
            if action == "reset_overrides":
                session.catalog_status_overrides.clear()
                session.catalog_warning_rules.update(
                    {
                        "group_by_type": True,
                        "check_duration": True,
                        "check_dt": True,
                        "check_unit": True,
                        "check_pretrigger": True,
                        "expected_duration_ns": "",
                        "expected_dt_ns": "",
                        "expected_unit": "",
                    }
                )
                return render_catalog_modal_body(session), no_update, no_update, no_update, no_update
            if action == "select_all":
                session.excluded_catalog_files = []
                return render_catalog_modal_body(session), no_update, no_update, no_update, no_update
            if action == "exclude_warn":
                session.evaluate_catalog_warnings()
                session.excluded_catalog_files = sorted(
                    {r["filename"] for r in session.folder_catalog if r.get("warnings") or r.get("status") != "ok"}
                )
                return render_catalog_modal_body(session), no_update, no_update, no_update, no_update
            if action == "load_selected":
                if processed_dir and processed_dir.strip():
                    session.processed_dir = processed_dir.strip()
                session.prefer_processed_cache = bool(prefer_cache)
                session.folder_layout = folder_layout or "auto"
                max_acq_int = int(max_acq) if max_acq not in (None, "") else None
                try:
                    was_restored = session.needs_data_reimport
                    names = session.load_folder(
                        folder_path or ".",
                        pattern=pattern or "*",
                        max_acquisitions=max_acq_int,
                        folder_layout=session.folder_layout,
                        processed_dir=session.processed_dir,
                        prefer_processed_cache=session.prefer_processed_cache,
                        exclude_files=session.excluded_catalog_files,
                    )
                    if was_restored:
                        for tid in session.tab_order:
                            execute_tab_pipeline(session, tid)
                    else:
                        execute_tab_pipeline(session, session.active_tab_id)
                    hits = session.last_cache_hits
                    hit_note = f" ({hits} from .npz cache, {len(names) - hits} raw)" if hits else ""
                    excl_note = f" · skipped {len(session.excluded_catalog_files)} excluded" if session.excluded_catalog_files else ""
                    return (
                        no_update,
                        False,
                        _bump(rev),
                        _alert(f"Loaded {len(names)} run(s){hit_note}{excl_note}.", "teal"),
                        session.suggested_colab_data_dir,
                    )
                except Exception as exc:
                    return no_update, no_update, no_update, _alert(str(exc), "red", title="Catalog Load Error"), no_update

        return no_update, no_update, no_update, no_update, no_update

    @app.callback(
        Output("metadata-preview-code", "children"),
        Input("btn-inspect-meta", "n_clicks"),
        State("select-discovered-file", "value"),
        prevent_initial_call=True,
    )
    def inspect_meta_cb(_n, selected_file: str | None):
        if not selected_file:
            return "Click 'Scan Files' and pick a file first."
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
        Input({"type": "btn-run-remove", "run_name": ALL}, "n_clicks"),
        Input({"type": "btn-run-cache", "run_name": ALL}, "n_clicks"),
        Input({"type": "btn-save-all-cache", "idx": ALL}, "n_clicks"),
        Input({"type": "btn-clear-runs", "idx": ALL}, "n_clicks"),
        State("session-id-store", "data"),
        State("rev-store", "data"),
        State("input-folder-path", "value"),
        State("input-folder-pattern", "value"),
        State("select-folder-layout", "value"),
        State("input-processed-dir", "value"),
        State("switch-prefer-cache", "checked"),
        State("input-max-acquisitions", "value"),
        State("select-discovered-file", "value"),
        prevent_initial_call=True,
    )
    def data_pool_actions_cb(
        _n_fld,
        _n_sgl,
        _rem_clicks,
        _cache_clicks,
        _save_all_clicks,
        _clr_clicks,
        session_id: str,
        rev: dict[str, Any],
        folder_path: str,
        pattern: str,
        folder_layout: str | None,
        processed_dir: str | None,
        prefer_cache: bool,
        max_acq: Any,
        selected_file: str | None,
    ):
        if not _has_real_click():
            return no_update, no_update, no_update
        session = store.get_or_create(session_id)
        if processed_dir and processed_dir.strip():
            session.processed_dir = processed_dir.strip()
        session.prefer_processed_cache = bool(prefer_cache)
        session.folder_layout = folder_layout or "auto"
        trig = ctx.triggered_id
        max_acq_int = int(max_acq) if max_acq not in (None, "") else None
        try:
            if trig == "btn-load-folder":
                was_restored = session.needs_data_reimport
                names = session.load_folder(
                    folder_path or ".",
                    pattern=pattern or "*",
                    max_acquisitions=max_acq_int,
                    folder_layout=session.folder_layout,
                    processed_dir=session.processed_dir,
                    prefer_processed_cache=session.prefer_processed_cache,
                )
                if was_restored:
                    for tid in session.tab_order:
                        execute_tab_pipeline(session, tid)
                else:
                    execute_tab_pipeline(session, session.active_tab_id)
                hits = session.last_cache_hits
                hit_note = f" ({hits} from .npz cache, {len(names) - hits} raw)" if hits else ""
                return (
                    _bump(rev),
                    _alert(f"Loaded {len(names)} run(s){hit_note}.", "teal"),
                    session.suggested_colab_data_dir,
                )
            if trig == "btn-load-single":
                if not selected_file:
                    return no_update, _alert("Scan a folder and select a file first.", "yellow"), no_update
                was_restored = session.needs_data_reimport
                ds = session.load_file(
                    selected_file,
                    max_acquisitions=max_acq_int,
                    processed_dir=session.processed_dir,
                    prefer_processed_cache=session.prefer_processed_cache,
                )
                if was_restored:
                    for tid in session.tab_order:
                        execute_tab_pipeline(session, tid)
                else:
                    execute_tab_pipeline(session, session.active_tab_id)
                hit_note = " (from .npz cache)" if session.last_cache_hits else ""
                return _bump(rev), _alert(f"Loaded '{ds.run_name}' ({ds.num_acquisitions} acq){hit_note}.", "teal"), no_update
            if isinstance(trig, dict):
                ttype = trig.get("type")
                if ttype == "btn-run-remove":
                    rn = trig["run_name"]
                    if rn in session.raw_runs:
                        session.remove_run(rn)
                        execute_tab_pipeline(session, session.active_tab_id)
                        return _bump(rev), _alert(f"Removed '{rn}'.", "blue"), no_update
                elif ttype == "btn-run-cache":
                    rn = trig["run_name"]
                    if rn in session.raw_runs:
                        out = session.save_run_cache(rn, session.processed_dir)
                        return no_update, _alert(f"Saved .npz: {out}", "teal"), no_update
                elif ttype == "btn-save-all-cache":
                    out_dir, count = session.save_all_runs_cache(session.processed_dir)
                    return no_update, _alert(f"Saved {count} run(s) as .npz in {out_dir}.", "teal"), no_update
                elif ttype == "btn-clear-runs":
                    session.clear_all_runs()
                    return _bump(rev), _alert("Cleared all loaded runs.", "blue"), no_update
        except Exception as exc:
            return no_update, _alert(str(exc), "red", title="Data Pool Error"), no_update
        return no_update, no_update, no_update

    @app.callback(
        Output("rev-store", "data", allow_duplicate=True),
        Output("data-status-alert", "children", allow_duplicate=True),
        Input({"type": "btn-add-meta-col", "idx": ALL}, "n_clicks"),
        Input({"type": "btn-auto-parse-meta", "idx": ALL}, "n_clicks"),
        Input({"type": "btn-del-meta-col", "col": ALL}, "n_clicks"),
        Input({"type": "input-meta-val", "run_name": ALL, "col": ALL}, "value"),
        Input({"type": "select-meta-sort", "idx": ALL}, "value"),
        Input({"type": "btn-meta-sort-dir", "idx": ALL}, "n_clicks"),
        State({"type": "input-new-meta-col", "idx": ALL}, "value"),
        State("session-id-store", "data"),
        State("rev-store", "data"),
        prevent_initial_call=True,
    )
    def run_metadata_cb(
        _n_add,
        _n_parse,
        _n_del,
        _meta_vals,
        _sort_col_vals,
        _sort_dir_clicks,
        new_col_vals: list[str] | None,
        session_id: str,
        rev: dict[str, Any],
    ):
        if not ctx.triggered or not isinstance(ctx.triggered_id, dict):
            return no_update, no_update
        trig = ctx.triggered_id
        ttype = trig.get("type")
        session = store.get_or_create(session_id)

        if ttype == "select-meta-sort":
            val = str(ctx.triggered[0].get("value") or "run_name")
            if val == session.meta_sort_col:
                return no_update, no_update
            session.meta_sort_col = val
            return _bump(rev, targets=["data"]), no_update

        if ttype == "btn-meta-sort-dir":
            if not _has_real_click():
                return no_update, no_update
            session.meta_sort_asc = not session.meta_sort_asc
            return _bump(rev, targets=["data"]), no_update

        if ttype == "btn-add-meta-col":
            if not _has_real_click():
                return no_update, no_update
            raw_col = (new_col_vals[0] if new_col_vals else "") or ""
            if not raw_col.strip():
                return no_update, _alert("Enter a parameter column name (e.g. temperature_c).", "yellow")
            col = session.add_metadata_column(raw_col)
            execute_tab_pipeline(session, session.active_tab_id)
            return _bump(rev, targets=["data", "canvas", "inspector", "vars"]), _alert(f"Added metadata column '{col}'.", "teal")

        if ttype == "btn-auto-parse-meta":
            if not _has_real_click():
                return no_update, no_update
            added = session.auto_parse_run_metadata()
            execute_tab_pipeline(session, session.active_tab_id)
            msg = f"Parsed metadata columns: {', '.join(added)}" if added else "Parsed run names (no new columns found)."
            return _bump(rev, targets=["data", "canvas", "inspector", "vars"]), _alert(msg, "teal" if added else "blue")

        if ttype == "btn-del-meta-col":
            if not _has_real_click():
                return no_update, no_update
            col = trig["col"]
            session.remove_metadata_column(col)
            execute_tab_pipeline(session, session.active_tab_id)
            return _bump(rev, targets=["data", "canvas", "inspector", "vars"]), _alert(f"Removed metadata column '{col}'.", "blue")

        if ttype == "input-meta-val":
            rn = trig["run_name"]
            col = trig["col"]
            val = ctx.triggered[0].get("value")
            cur = session.run_metadata.get(rn, {}).get(col)
            cur_s = "" if cur is None else str(cur)
            new_s = "" if val is None else str(val).strip()
            if new_s == cur_s:
                return no_update, no_update
            session.set_run_metadata_value(rn, col, val)
            execute_tab_pipeline(session, session.active_tab_id)
            return _bump(rev, targets=["canvas", "inspector", "vars"]), no_update

        return no_update, no_update

    @app.callback(
        Output("rev-store", "data", allow_duplicate=True),
        Output("data-status-alert", "children", allow_duplicate=True),
        Input({"type": "pt1000-param", "key": ALL}, "value"),
        Input({"type": "btn-convert-pt1000", "idx": ALL}, "n_clicks"),
        State({"type": "pt1000-param", "key": ALL}, "value"),
        State("session-id-store", "data"),
        State("rev-store", "data"),
        prevent_initial_call=True,
    )
    def pt1000_converter_cb(_param_vals, _btn_clicks, _state_vals, session_id: str, rev: dict[str, Any]):
        if not ctx.triggered or not isinstance(ctx.triggered_id, dict):
            return no_update, no_update
        trig = ctx.triggered_id
        ttype = trig.get("type")
        session = store.get_or_create(session_id)

        if ttype == "pt1000-param":
            key = str(trig.get("key") or "")
            raw = ctx.triggered[0].get("value")
            if key in ("source_col", "mode"):
                val: Any = str(raw or "")
                if session.pt1000_params.get(key) == val:
                    return no_update, no_update
                session.pt1000_params[key] = val
                if key == "mode":
                    return _bump(rev, targets=["data"]), no_update
                return no_update, no_update
            try:
                num = float(str(raw).strip())
            except (TypeError, ValueError):
                return no_update, no_update
            session.pt1000_params[key] = num
            return no_update, no_update

        if ttype == "btn-convert-pt1000":
            if not _has_real_click():
                return no_update, no_update
            for item in ctx.states_list[0]:
                k = str(item["id"]["key"])
                v = item.get("value")
                if k in ("source_col", "mode") and v is not None:
                    session.pt1000_params[k] = str(v)
                elif v not in (None, ""):
                    try:
                        session.pt1000_params[k] = float(str(v).strip())
                    except ValueError:
                        pass
            try:
                n_conv = session.convert_pt1000_metadata()
                execute_tab_pipeline(session, session.active_tab_id)
                if n_conv == 0:
                    return no_update, _alert(
                        f"No numeric resistance values found in column '{session.pt1000_params.get('source_col', 'resistance_ohm')}'.",
                        "yellow",
                    )
                return (
                    _bump(rev, targets=["data", "canvas", "inspector", "vars"]),
                    _alert(
                        f"Converted PT1000 → temperature_c & temperature_k for {n_conv} run(s) ({session.pt1000_params.get('mode', 'iec60751')}).",
                        "teal",
                    ),
                )
            except Exception as exc:
                return no_update, _alert(str(exc), "red", title="PT1000 Conversion Error")

        return no_update, no_update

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
            tab = session.create_tab()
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
    # 4. Left Pipeline & Center Card Block Actions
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
        Input({"type": "btn-card-collapse", "block_id": ALL}, "n_clicks"),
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
        _c_coll,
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
                return _bump(rev, targets=["pipeline", "inspector", "borders"]), "right-settings"
            if ttype == "btn-pipe-toggle":
                t_blk = tab.get_block(trig["block_id"])
                is_comp = bool(t_blk and t_blk.block_type == "compute_fn")
                session.toggle_block(tab.tab_id, trig["block_id"])
                execute_tab_pipeline(session, tab.tab_id)
                tlist = ["data", "pipeline", "canvas", "inspector", "vars"] if is_comp else ["pipeline", "canvas", "inspector", "vars"]
                return _bump(rev, targets=tlist), no_update
            if ttype == "btn-pipe-up":
                session.move_block(tab.tab_id, trig["block_id"], -1)
                execute_tab_pipeline(session, tab.tab_id)
                return _bump(rev, targets=["pipeline", "canvas", "inspector", "vars"]), no_update
            if ttype == "btn-pipe-down":
                session.move_block(tab.tab_id, trig["block_id"], +1)
                execute_tab_pipeline(session, tab.tab_id)
                return _bump(rev, targets=["pipeline", "canvas", "inspector", "vars"]), no_update
            if ttype in ("btn-pipe-del", "btn-card-del"):
                d_blk = tab.get_block(trig["block_id"])
                is_comp = bool(d_blk and d_blk.block_type == "compute_fn")
                session.remove_block(tab.tab_id, trig["block_id"])
                execute_tab_pipeline(session, tab.tab_id)
                tlist = ["data", "tabs", "pipeline", "canvas", "inspector", "vars"] if is_comp else ["tabs", "pipeline", "canvas", "inspector", "vars"]
                return _bump(rev, targets=tlist), no_update
            if ttype == "btn-card-collapse":
                session.toggle_block_collapsed(tab.tab_id, trig["block_id"])
                return _bump(rev, targets=["canvas"]), no_update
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
                target_blk = tab.get_block(trig["block_id"])
                if target_blk and target_blk.block_type == "curve_fit":
                    session.update_block_params(
                        tab.tab_id, trig["block_id"], {"fit_min": None, "fit_max": None, "run_ranges": {}}
                    )
                else:
                    session.update_block_params(
                        tab.tab_id,
                        trig["block_id"],
                        {
                            "x_min": None,
                            "x_max": None,
                            "y_min": None,
                            "y_max": None,
                            "use_x_min": False,
                            "use_x_max": False,
                            "use_y_min": False,
                            "use_y_max": False,
                        },
                    )
                tab.pending_edits.pop(trig["block_id"], None)
                tab.selection_reset_seq += 1
                execute_tab_pipeline(session, tab.tab_id)
                return _bump(rev, targets=["pipeline", "canvas", "inspector", "vars"]), no_update
        return no_update, no_update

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
    # 5. Instant Settings, Live Deferred Preview, Foolproof Permanent Status Indicator & Apply Settings
    # ------------------------------------------------------------------

    @app.callback(
        Output("rev-store", "data", allow_duplicate=True),
        Output("settings-status-indicator", "children", allow_duplicate=True),
        Input({"type": "param-instant", "key": ALL}, "value"),
        Input({"type": "param-switch-instant", "key": ALL}, "checked"),
        State("session-id-store", "data"),
        State("rev-store", "data"),
        prevent_initial_call=True,
    )
    def instant_settings_cb(_vals, _switches, session_id: str, rev: dict[str, Any]):
        """Auto-apply lightweight Settings controls (dropdowns, toggles, scope, modes) with foolproof status."""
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

        if key == "__input_var__":
            cleaned = str(val or "").strip()
            if cleaned == blk.input_var:
                return no_update, no_update
            blk.input_var = cleaned
        elif key == "__output_var__":
            if not session.rename_block_output_var(tab.tab_id, blk.block_id, str(val or "")):
                return no_update, no_update
        elif key == "__comment__":
            new_c = str(val or "")
            if new_c == blk.comment:
                return no_update, no_update
            blk.comment = new_c
            return _bump(rev, targets=["canvas"]), no_update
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
        elif key == "keep_inside":
            bval = str(val or "keep") == "keep"
            if bool(blk.params.get("keep_inside", True)) == bval:
                return no_update, no_update
            blk.params["keep_inside"] = bval
        elif key == "preset" and blk.block_type == "compute_fn":
            pval = str(val or "custom")
            if blk.params.get("preset") == pval:
                return no_update, no_update
            blk.params["preset"] = pval
            spec = COMPUTE_PRESETS.get(pval)
            if spec:
                blk.params["code"] = spec["code"]
                blk.params["sync_to_metadata"] = bool(spec.get("sync_to_metadata", False))
        else:
            if trig.get("type") == "param-switch-instant":
                val = bool(val)
            elif val is None and key in ("run_name", "calib_name", "x_column", "y_column", "y_err_column", "inspect_run", "active_edit_run", "ref_fit_var", "sipm_temp_factor_col"):
                val = ""
            elif val is None and key in ("source_vars", "y_series", "y2_series", "metrics", "selected_names", "source_runs"):
                val = []
            if blk.params.get(key) == val:
                return no_update, no_update
            blk.params[key] = val
            if (
                blk.block_type == "merge_runs"
                and blk.params.get("_groups_pending_review")
                and key in ("replace_originals", "resample_mode", "range_mode", "save_npz", "emit_standalone_var")
            ):
                st, col, msg = compute_settings_status(tab, blk)
                return _bump(rev, targets=["inspector"]), render_settings_status_bar(st, col, msg)
            # When enabling a Visual Cut threshold switch while its value is empty,
            # auto-seed it to the exact coordinate drawn on the picker for 100% 1-to-1 sync!
            if (
                blk.block_type == "visual_cut"
                and val is True
                and key in ("use_x_min", "use_x_max", "use_y_min", "use_y_max")
            ):
                bkey = key[4:]
                if blk.params.get(bkey) is None:
                    res = tab.block_results.get(blk.block_id)
                    pbounds = (res.metadata.get("param_bounds") or {}) if res else {}
                    axis_b = pbounds.get("x" if bkey.startswith("x_") else "y")
                    if axis_b is not None:
                        lo_b, hi_b = float(axis_b[0]), float(axis_b[1])
                        span_b = max(hi_b - lo_b, 1e-15)
                        frac = 0.20 if bkey == "y_min" else 0.15
                        raw_seed = (lo_b + frac * span_b) if bkey.endswith("_min") else (hi_b - 0.15 * span_b)
                        blk.params[bkey] = float(f"{raw_seed:.4g}")

        execute_tab_pipeline(session, tab.tab_id)
        st, col, msg = compute_settings_status(tab, blk)
        tlist = ["data", "pipeline", "canvas", "inspector", "vars"] if blk.block_type in ("compute_fn", "merge_runs") else ["pipeline", "canvas", "inspector", "vars"]
        return _bump(rev, targets=tlist), render_settings_status_bar(st, col, msg)

    @app.callback(
        Output("output-accordion-ack-store", "data"),
        Input({"type": "output-accordion", "block_id": ALL}, "value"),
        State("session-id-store", "data"),
        prevent_initial_call=True,
    )
    def remember_output_accordion_cb(_vals, session_id: str):
        """Persist open/closed Output settings accordion sections in-memory without recomputing."""
        if not ctx.triggered:
            return no_update
        trig = ctx.triggered_id
        if not isinstance(trig, dict):
            return no_update
        blk_id = trig.get("block_id")
        val = ctx.triggered[0].get("value")
        session = store.get_or_create(session_id)
        blk = session.active_tab.get_block(blk_id)
        if blk is None:
            return no_update
        blk.params["_open_sections"] = list(val) if isinstance(val, list) else ([val] if val else [])
        return no_update

    @app.callback(
        Output({"type": "slider-readout", "key": ALL}, "children"),
        Output({"type": "picker-graph", "block_id": ALL}, "figure", allow_duplicate=True),
        Output({"type": "canvas-graph", "block_id": ALL}, "figure", allow_duplicate=True),
        Output("settings-status-indicator", "children", allow_duplicate=True),
        Input({"type": "param-deferred", "key": ALL}, "value"),
        State("session-id-store", "data"),
        prevent_initial_call=True,
    )
    def live_deferred_preview_cb(_vals, session_id: str):
        """Instant live readout, Patch() shape preview, and foolproof dirty/synced status check."""
        readout_ids = [o["id"]["key"] for o in ctx.outputs_list[0]]
        picker_ids = [o["id"]["block_id"] for o in ctx.outputs_list[1]]
        canvas_ids = [o["id"]["block_id"] for o in ctx.outputs_list[2]]

        readout_out: list[Any] = [no_update] * len(readout_ids)
        picker_out: list[Any] = [no_update] * len(picker_ids)
        canvas_out: list[Any] = [no_update] * len(canvas_ids)

        trig = ctx.triggered_id
        if not isinstance(trig, dict) or trig.get("type") != "param-deferred":
            return readout_out, picker_out, canvas_out, no_update

        session = store.get_or_create(session_id)
        tab = session.active_tab
        blk = tab.get_block(tab.selected_block_id)
        if blk is None:
            return readout_out, picker_out, canvas_out, no_update

        # Always compute exact foolproof Settings status against ALL current draft controls
        draft_pairs = [(item["id"]["key"], item.get("value")) for item in ctx.inputs_list[0]]
        st, col, msg = compute_settings_status(tab, blk, draft_controls=draft_pairs)
        status_ui = render_settings_status_bar(st, col, msg)

        key = trig["key"]
        val = ctx.triggered[0].get("value")
        if val is None:
            return readout_out, picker_out, canvas_out, status_ui

        if key in readout_ids:
            r_idx = readout_ids.index(key)
            if key.startswith("range:") and isinstance(val, (list, tuple)) and len(val) == 2:
                _, k0, _ = key.split(":", 2)
                unit = "V" if k0 in ("min_v", "y_min") else "ns"
                prefix = {
                    "window_start_ns": "Baseline Window",
                    "start_ns": "Crop Window",
                    "peak_start_ns": "Peak Window",
                    "gate_start_ns": "Integration Gate",
                }.get(k0, "Range")
                readout_out[r_idx] = f"{prefix} [{unit}]: [{float(val[0]):.3g}, {float(val[1]):.3g}]"
            else:
                prefix = {
                    "window_samples": "Window [samples]",
                    "cutoff_mhz": "Low-Pass Cutoff [MHz]",
                    "threshold_fraction": "Threshold fraction",
                    "fraction": "Leading baseline fraction",
                    "max_traces": "Max overlay traces",
                    "bins": "Histogram bins" if blk.block_type == "curve_fit" else "Bins",
                    "overlay_bins": "Histogram bins",
                    "num_peaks": "Peaks",
                    "pde": "SiPM PDE",
                    "line_width": "Line width",
                    "trace_opacity": "Opacity",
                }.get(key, key)
                if key == "line_width":
                    readout_out[r_idx] = f"{prefix}: {float(val):.1f} px"
                elif key == "trace_opacity":
                    readout_out[r_idx] = f"{prefix}: {float(val):.2f}"
                else:
                    readout_out[r_idx] = f"{prefix}: {val}"

        if key.startswith("range:") and isinstance(val, (list, tuple)) and len(val) == 2:
            _, k_start, k_end = key.split(":", 2)
            v0, v1 = float(val[0]), float(val[1])
            if blk.params.get(k_start) == v0 and blk.params.get(k_end) == v1:
                return readout_out, picker_out, canvas_out, status_ui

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

        elif blk.block_type == "visual_cut" and key in ("x_min", "x_max", "y_min", "y_max"):
            try:
                num_v = float(str(val).strip())
            except (TypeError, ValueError):
                num_v = None
            if num_v is not None and blk.block_id in picker_ids:
                p_idx = picker_ids.index(blk.block_id)
                res = tab.block_results.get(blk.block_id)
                if res and res.picker_shape_bindings:
                    matched = [b for b in res.picker_shape_bindings if b.get("single_key") == key]
                    if matched:
                        patch = Patch()
                        for b in matched:
                            sidx = b["shape_index"]
                            disp_v = num_v * float(b["ns_to_disp"])
                            if b["axis"] == "x":
                                patch["layout"]["shapes"][sidx]["x0"] = disp_v
                                patch["layout"]["shapes"][sidx]["x1"] = disp_v
                            else:
                                patch["layout"]["shapes"][sidx]["y0"] = disp_v
                                patch["layout"]["shapes"][sidx]["y1"] = disp_v
                        picker_out[p_idx] = patch

        return readout_out, picker_out, canvas_out, status_ui

    @app.callback(
        Output("rev-store", "data", allow_duplicate=True),
        Output("settings-status-indicator", "children", allow_duplicate=True),
        Input("btn-apply-inspector", "n_clicks"),
        State({"type": "param-deferred", "key": ALL}, "value"),
        State("session-id-store", "data"),
        State("rev-store", "data"),
        prevent_initial_call=True,
    )
    def apply_settings_cb(_n, _deferred_values, session_id: str, rev: dict[str, Any]):
        """Force-apply ALL current settings on the selected block and recompute."""
        session = store.get_or_create(session_id)
        tab = session.active_tab
        blk = tab.get_block(tab.selected_block_id)
        if blk is None:
            return no_update, render_settings_status_bar("idle", "gray", "No block selected")

        numeric_keys = {"x_min", "x_max", "y_min", "y_max", "fit_min", "fit_max", "range_start_ns", "range_end_ns", "impedance_ohm"}
        int_bin_keys = {"bins", "overlay_bins"}
        updates: dict[str, Any] = {}
        per_run_updates: dict[str, list[float | None]] = {}
        mgrp_name_updates: dict[str, str] = {}
        mgrp_runs_updates: dict[str, list[str]] = {}

        try:
            for item in ctx.states_list[0]:
                key = item["id"]["key"]
                val = item.get("value")
                if key.startswith("range:") and isinstance(val, (list, tuple)) and len(val) == 2:
                    _, k_start, k_end = key.split(":", 2)
                    updates[k_start] = float(val[0])
                    updates[k_end] = float(val[1])
                elif key.startswith("per_run_fit:"):
                    _, role, rn = key.split(":", 2)
                    cur_pair = per_run_updates.setdefault(rn, list((blk.params.get("run_ranges") or {}).get(rn, [None, None])))
                    parsed_num = _parse_optional_float_strict(val, f"{rn} {role}")
                    if role == "min":
                        cur_pair[0] = parsed_num
                    else:
                        cur_pair[1] = parsed_num
                elif key.startswith("mgrp_name:"):
                    gid = key.split(":", 1)[1]
                    mgrp_name_updates[gid] = str(val or "").strip()
                elif key.startswith("mgrp_runs:"):
                    gid = key.split(":", 1)[1]
                    mgrp_runs_updates[gid] = [str(r) for r in (val or [])] if isinstance(val, (list, tuple)) else []
                elif key in int_bin_keys:
                    parsed_b = _parse_optional_float_strict(val, key)
                    if parsed_b is None or parsed_b < BINS_SLIDER_MIN:
                        raise ValueError(f"'{key}' must be an integer >= {BINS_SLIDER_MIN} (got {val!r}).")
                    updates[key] = max(BINS_SLIDER_MIN, min(50000, int(round(parsed_b))))
                elif key in numeric_keys:
                    updates[key] = _parse_optional_float_strict(val, key)
                else:
                    updates[key] = val
        except ValueError as exc:
            blk.last_error = str(exc)
            st, col, msg = compute_settings_status(tab, blk)
            return no_update, render_settings_status_bar(st, col, msg)

        if per_run_updates:
            rr = dict(blk.params.get("run_ranges") or {})
            for rn, pair in per_run_updates.items():
                if pair[0] is not None and pair[1] is not None:
                    rr[rn] = sorted((float(pair[0]), float(pair[1])))
                else:
                    rr.pop(rn, None)
            updates["run_ranges"] = rr

        if blk.block_type == "merge_runs":
            if mgrp_name_updates or mgrp_runs_updates:
                new_groups: list[dict[str, Any]] = []
                for gi, grp in enumerate(blk.params.get("merge_groups") or []):
                    if not isinstance(grp, dict):
                        continue
                    gcopy = dict(grp)
                    gid = str(gcopy.get("id") or f"grp_{gi + 1}")
                    gcopy["id"] = gid
                    if gid in mgrp_name_updates:
                        gcopy["output_name"] = mgrp_name_updates[gid] or f"merged_group_{gi + 1}"
                    if gid in mgrp_runs_updates:
                        gcopy["source_runs"] = list(mgrp_runs_updates[gid])
                    new_groups.append(gcopy)
                updates["merge_groups"] = new_groups
            updates["_groups_pending_review"] = False

        session.update_block_params(tab.tab_id, blk.block_id, updates)
        tab.pending_edits.pop(blk.block_id, None)
        # Force fresh recomputation of the selected block on explicit Apply Settings
        blk.invalidate_cache()
        execute_tab_pipeline(session, tab.tab_id)
        st, col, msg = compute_settings_status(tab, blk)
        tlist = ["data", "pipeline", "canvas", "inspector", "vars"] if blk.block_type in ("compute_fn", "merge_runs") else ["pipeline", "canvas", "inspector", "vars"]
        return _bump(rev, targets=tlist), render_settings_status_bar(st, col, msg)

    @app.callback(
        Output({"type": "bins-slider", "key": ALL}, "value"),
        Output({"type": "bins-slider", "key": ALL}, "color"),
        Output({"type": "bins-slider", "key": ALL}, "style"),
        Output({"type": "bins-override-hint", "key": ALL}, "children"),
        Output({"type": "param-deferred", "key": ALL}, "value", allow_duplicate=True),
        Input({"type": "bins-slider", "key": ALL}, "value"),
        Input({"type": "param-deferred", "key": ALL}, "value"),
        State("session-id-store", "data"),
        prevent_initial_call=True,
    )
    def sync_bins_slider_and_input_cb(_slider_vals, _deferred_vals, session_id: str):
        """Two-way sync between Bins Slider (10-1000, step 10) and 1-bin precision NumberInput override.

        - When the manual value exceeds 1000, the slider visually dims/grays out without
          changing its value (so it never clobbers the manual override), while staying
          clickable/draggable to snap back into [10, 1000] at any time.
        - When typing a fine-precision integer inside [10, 1000] that is not a multiple of 10
          (e.g. 253), a one-shot echo guard lets the slider thumb visually track the nearest
          10-bin step (250) without the programmatic echo snapping the NumberInput back to 250.
        """
        slider_keys = [o["id"]["key"] for o in ctx.outputs_list[0]]
        hint_keys = [o["id"]["key"] for o in ctx.outputs_list[3]]
        def_keys = [o["id"]["key"] for o in ctx.outputs_list[4]]

        s_val_out: list[Any] = [no_update] * len(slider_keys)
        s_col_out: list[Any] = [no_update] * len(slider_keys)
        s_sty_out: list[Any] = [no_update] * len(slider_keys)
        h_out: list[Any] = [no_update] * len(hint_keys)
        d_out: list[Any] = [no_update] * len(def_keys)

        trig = ctx.triggered_id
        if not isinstance(trig, dict):
            return s_val_out, s_col_out, s_sty_out, h_out, d_out

        ttype = trig.get("type")
        key = trig.get("key")
        if key not in slider_keys:
            return s_val_out, s_col_out, s_sty_out, h_out, d_out

        session = store.get_or_create(session_id)
        s_idx = slider_keys.index(key)
        h_idx = hint_keys.index(key) if key in hint_keys else -1
        d_idx = def_keys.index(key) if key in def_keys else -1

        cur_slider = ctx.inputs_list[0][s_idx].get("value")
        cur_deferred = ctx.inputs_list[1][d_idx].get("value") if d_idx >= 0 else None

        if ttype == "bins-slider":
            if cur_slider is None:
                return s_val_out, s_col_out, s_sty_out, h_out, d_out
            sv_int = snap_bins_to_slider(
                int(round(float(cur_slider))),
                slider_min=BINS_SLIDER_MIN,
                slider_max=BINS_SLIDER_MAX,
                step=BINS_SLIDER_STEP,
            )
            try:
                cur_d_int = int(round(float(cur_deferred))) if cur_deferred not in (None, "") else None
            except (TypeError, ValueError):
                cur_d_int = None
            pending_echo = session._bins_slider_echo.pop(str(key), None)
            if pending_echo is not None and pending_echo == (sv_int, cur_d_int):
                return s_val_out, s_col_out, s_sty_out, h_out, d_out
            if cur_d_int == sv_int:
                return s_val_out, s_col_out, s_sty_out, h_out, d_out
            s_col_out[s_idx] = "blue"
            s_sty_out[s_idx] = dict(BINS_ACTIVE_STYLE)
            if h_idx >= 0:
                h_out[h_idx] = ""
            if d_idx >= 0:
                d_out[d_idx] = sv_int
            return s_val_out, s_col_out, s_sty_out, h_out, d_out

        if ttype == "param-deferred":
            try:
                num_val = int(round(float(cur_deferred))) if cur_deferred not in (None, "") else None
            except (TypeError, ValueError):
                num_val = None
            if num_val is None or num_val < BINS_SLIDER_MIN:
                s_col_out[s_idx] = "gray"
                s_sty_out[s_idx] = dict(BINS_INACTIVE_STYLE)
                if h_idx >= 0:
                    h_out[h_idx] = ""
                return s_val_out, s_col_out, s_sty_out, h_out, d_out
            if num_val > BINS_SLIDER_MAX:
                s_col_out[s_idx] = "gray"
                s_sty_out[s_idx] = dict(BINS_INACTIVE_STYLE)
                if h_idx >= 0:
                    h_out[h_idx] = f"(manual > {BINS_SLIDER_MAX})"
                return s_val_out, s_col_out, s_sty_out, h_out, d_out
            # Value inside [10, 1000]: wake slider up and snap thumb without clobbering 1-bin precision
            s_col_out[s_idx] = "blue"
            s_sty_out[s_idx] = dict(BINS_ACTIVE_STYLE)
            if h_idx >= 0:
                h_out[h_idx] = ""
            snapped = snap_bins_to_slider(
                num_val, slider_min=BINS_SLIDER_MIN, slider_max=BINS_SLIDER_MAX, step=BINS_SLIDER_STEP
            )
            try:
                cur_s_int = int(round(float(cur_slider))) if cur_slider is not None else None
            except (TypeError, ValueError):
                cur_s_int = None
            if cur_s_int != snapped:
                if snapped != num_val:
                    session._bins_slider_echo[str(key)] = (snapped, num_val)
                s_val_out[s_idx] = snapped
            return s_val_out, s_col_out, s_sty_out, h_out, d_out

        return s_val_out, s_col_out, s_sty_out, h_out, d_out

    @app.callback(
        Output("rev-store", "data", allow_duplicate=True),
        Output("settings-status-indicator", "children", allow_duplicate=True),
        Input({"type": "btn-merge-action", "action": ALL}, "n_clicks"),
        Input({"type": "btn-merge-group-del", "gid": ALL}, "n_clicks"),
        Input({"type": "chk-merge-group-en", "gid": ALL}, "checked"),
        State({"type": "param-deferred", "key": ALL}, "value"),
        State("session-id-store", "data"),
        State("rev-store", "data"),
        prevent_initial_call=True,
    )
    def merge_runs_group_actions_cb(_act_clicks, _del_clicks, _en_vals, _deferred_vals, session_id: str, rev: dict[str, Any]):
        """Handle opt-in similar-run auto-detection and editable multi-group management for Merge Runs."""
        if not ctx.triggered or not isinstance(ctx.triggered_id, dict):
            return no_update, no_update
        trig = ctx.triggered_id
        ttype = trig.get("type")
        if ttype in ("btn-merge-action", "btn-merge-group-del") and not _has_real_click():
            return no_update, no_update

        session = store.get_or_create(session_id)
        tab = session.active_tab
        blk = tab.get_block(tab.selected_block_id)
        if blk is None or blk.block_type != "merge_runs":
            return no_update, no_update

        # Absorb any unapplied draft edits in group name / runs controls before mutating group list
        groups = [dict(g) for g in (blk.params.get("merge_groups") or []) if isinstance(g, dict)]
        for item in ctx.states_list[0]:
            k = item["id"]["key"]
            v = item.get("value")
            if k.startswith("mgrp_name:"):
                gid = k.split(":", 1)[1]
                for g in groups:
                    if str(g.get("id")) == gid:
                        g["output_name"] = str(v or "")
            elif k.startswith("mgrp_runs:"):
                gid = k.split(":", 1)[1]
                for g in groups:
                    if str(g.get("id")) == gid:
                        g["source_runs"] = [str(r) for r in (v or [])] if isinstance(v, (list, tuple)) else []

        if ttype == "btn-merge-action":
            action = str(trig.get("action") or "")
            if action == "autodetect":
                in_name = tab.resolved_inputs.get(blk.block_id) or blk.input_var or "raw_runs"
                in_var_obj = tab.variables.get(in_name) or session.shared_artifacts.get(in_name)
                if in_var_obj is not None and not in_var_obj.is_preview and in_var_obj.value is not None and hasattr(in_var_obj.value, "names"):
                    avail_names = list(in_var_obj.value.names)
                else:
                    avail_names = list((tab.resolved_scopes.get(blk.block_id) or ("", session.raw_runs.names))[1])
                detected = detect_similar_run_groups(avail_names)
                blk.params["merge_mode"] = "groups"
                blk.params["merge_groups"] = detected
                blk.params["_groups_pending_review"] = bool(detected)
                if detected:
                    msg = f"Detected {len(detected)} group(s) — review & click Apply Settings"
                    return _bump(rev, targets=["inspector"]), render_settings_status_bar("dirty", "orange", msg)
                return _bump(rev, targets=["inspector"]), render_settings_status_bar(
                    "idle", "blue", "No similarly named runs found — add groups manually"
                )
            if action == "add_group":
                existing_nums = [
                    int(str(g.get("id", "")).split("_")[-1])
                    for g in groups
                    if str(g.get("id", "")).split("_")[-1].isdigit()
                ]
                next_num = (max(existing_nums) + 1) if existing_nums else (len(groups) + 1)
                groups.append(
                    {
                        "id": f"grp_{next_num}",
                        "enabled": True,
                        "output_name": f"merged_group_{len(groups) + 1}",
                        "source_runs": [],
                    }
                )
                blk.params["merge_mode"] = "groups"
                blk.params["merge_groups"] = groups
                blk.params["_groups_pending_review"] = True
                return _bump(rev, targets=["inspector"]), render_settings_status_bar(
                    "dirty", "orange", "Review merge groups & click Apply Settings"
                )
            if action == "clear_groups":
                blk.params["merge_groups"] = []
                blk.params["_groups_pending_review"] = True
                return _bump(rev, targets=["inspector"]), render_settings_status_bar(
                    "dirty", "orange", "Cleared groups — click Apply Settings"
                )
            return no_update, no_update

        if ttype == "btn-merge-group-del":
            gid = str(trig.get("gid") or "")
            new_groups = [g for g in groups if str(g.get("id")) != gid]
            if len(new_groups) == len(groups):
                return no_update, no_update
            blk.params["merge_groups"] = new_groups
            blk.params["_groups_pending_review"] = True
            return _bump(rev, targets=["inspector"]), render_settings_status_bar(
                "dirty", "orange", "Review merge groups & click Apply Settings"
            )

        if ttype == "chk-merge-group-en":
            gid = str(trig.get("gid") or "")
            checked = bool(ctx.triggered[0].get("value"))
            changed = False
            for g in groups:
                if str(g.get("id")) == gid and bool(g.get("enabled", True)) != checked:
                    g["enabled"] = checked
                    changed = True
            if not changed:
                return no_update, no_update
            blk.params["merge_groups"] = groups
            blk.params["_groups_pending_review"] = True
            return _bump(rev, targets=["inspector"]), render_settings_status_bar(
                "dirty", "orange", "Review merge groups & click Apply Settings"
            )

        return no_update, no_update

    # ------------------------------------------------------------------
    # 6. Direct Graphical Drag & Box Select (Atomic Footer + Status — ZERO Snap-Back & ZERO Jitter!)
    # ------------------------------------------------------------------

    @app.callback(
        Output({"type": "card-footer", "block_id": ALL}, "children", allow_duplicate=True),
        Output("settings-status-indicator", "children", allow_duplicate=True),
        Input({"type": "picker-graph", "block_id": ALL}, "relayoutData"),
        Input({"type": "picker-graph", "block_id": ALL}, "selectedData"),
        Input({"type": "canvas-graph", "block_id": ALL}, "relayoutData"),
        Input({"type": "canvas-graph", "block_id": ALL}, "selectedData"),
        State("session-id-store", "data"),
        prevent_initial_call=True,
    )
    def capture_graph_interaction_cb(
        _p_relayout,
        _p_selected,
        _c_relayout,
        _c_selected,
        session_id: str,
    ):
        footer_ids = [o["id"]["block_id"] for o in ctx.outputs_list[0]]
        footer_out: list[Any] = [no_update] * len(footer_ids)
        if not ctx.triggered or not isinstance(ctx.triggered_id, dict):
            return footer_out, no_update

        trig = ctx.triggered_id
        block_id = trig.get("block_id")
        ttype = trig.get("type")
        prop_id = ctx.triggered[0].get("prop_id", "")
        val = ctx.triggered[0].get("value")
        if not block_id or not val:
            return footer_out, no_update

        session = store.get_or_create(session_id)
        tab = session.active_tab
        is_picker = ttype == "picker-graph"

        edit = None
        if prop_id.endswith(".relayoutData"):
            edit = parse_line_drag(tab, block_id, val, is_picker=is_picker)
        elif prop_id.endswith(".selectedData"):
            edit = parse_plot_box_selection(tab, block_id, val)
        if edit is None:
            return footer_out, no_update

        session.stage_visual_edit(tab.tab_id, block_id, edit)
        if block_id in footer_ids:
            footer_out[footer_ids.index(block_id)] = render_card_footer(block_id, edit, "", tab=tab)

        sel_blk = tab.get_block(tab.selected_block_id)
        status_ui = no_update
        if sel_blk is not None and (sel_blk.block_id == block_id or edit.payload.get("target_block_id") == sel_blk.block_id):
            st, col, msg = compute_settings_status(tab, sel_blk)
            status_ui = render_settings_status_bar(st, col, msg)
        return footer_out, status_ui

    @app.callback(
        Output("rev-store", "data", allow_duplicate=True),
        Input({"type": "btn-card-apply", "block_id": ALL}, "n_clicks"),
        Input({"type": "btn-card-apply-fit", "block_id": ALL}, "n_clicks"),
        Input({"type": "btn-card-new-fit", "block_id": ALL}, "n_clicks"),
        Input({"type": "btn-card-discard", "block_id": ALL}, "n_clicks"),
        State("session-id-store", "data"),
        State("rev-store", "data"),
        prevent_initial_call=True,
    )
    def commit_or_discard_card_visual_cb(_a, _af, _anf, _d, session_id: str, rev: dict[str, Any]):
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
            "btn-card-new-fit": "new_fit",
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
        if var_name and var_name != tab.selected_var_name:
            tab.selected_var_name = var_name
            tab.var_sort_col = None
            tab.var_sort_asc = True
        return render_variables_inspector(session, tab)

    @app.callback(
        Output("rev-store", "data", allow_duplicate=True),
        Input({"type": "btn-sort-table", "scope": ALL, "col": ALL}, "n_clicks"),
        State("session-id-store", "data"),
        State("rev-store", "data"),
        prevent_initial_call=True,
    )
    def sort_table_cb(_clicks, session_id: str, rev: dict[str, Any]):
        """Instant zero-recompute column sort for EVERY canvas & Variables inspector table."""
        if not _has_real_click() or not isinstance(ctx.triggered_id, dict):
            return no_update
        scope = str(ctx.triggered_id.get("scope") or "")
        col = int(ctx.triggered_id.get("col", 0))
        session = store.get_or_create(session_id)
        tab = session.active_tab

        if scope == "var_inspect":
            if tab.var_sort_col == col:
                tab.var_sort_asc = not tab.var_sort_asc
            else:
                tab.var_sort_col = col
                tab.var_sort_asc = True
            return _bump(rev, targets=["vars"])

        if scope == "var_overview":
            if tab.overview_sort_col == col:
                tab.overview_sort_asc = not tab.overview_sort_asc
            else:
                tab.overview_sort_col = col
                tab.overview_sort_asc = True
            return _bump(rev, targets=["vars"])

        blk = tab.get_block(scope)
        if blk is None:
            return no_update
        if blk.sort_col == col:
            blk.sort_asc = not blk.sort_asc
        else:
            blk.sort_col = col
            blk.sort_asc = True
        return _bump(rev, targets=["canvas"])

    # ------------------------------------------------------------------
    # 8. Fast Card Border Highlight (0 Plotly Redraws!) & Targeted Workbench Sync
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
        tab = session.active_tab
        sel_id = tab.selected_block_id
        styles: list[dict[str, str]] = []
        for o in ctx.outputs_list:
            bid = o["id"]["block_id"]
            blk = tab.get_block(bid)
            is_sel = bid == sel_id
            if blk and blk.block_type == "section_note":
                styles.append(
                    {
                        "borderColor": "#228be6",
                        "borderWidth": "2px",
                        "borderLeft": "4px solid #228be6",
                        "backgroundColor": "rgba(99, 102, 241, 0.13)",
                        "marginTop": "6px",
                    }
                    if is_sel
                    else {
                        "borderColor": "rgba(99, 102, 241, 0.36)",
                        "borderLeft": "4px solid #6366f1",
                        "backgroundColor": "rgba(99, 102, 241, 0.08)",
                        "marginTop": "6px",
                    }
                )
            elif blk and not blk.produces_plot:
                bg = "var(--pl-bg-error)" if blk.last_error else "var(--pl-bg-subtle)"
                styles.append(
                    {"borderColor": "#228be6", "borderWidth": "2px", "backgroundColor": bg}
                    if is_sel
                    else {"backgroundColor": bg}
                )
            else:
                styles.append({"borderColor": "#228be6", "borderWidth": "2px"} if is_sel else {})
        return styles

    @app.callback(
        Output("badge-global-runs", "children"),
        Output("badge-global-runs", "color"),
        Output("top-tab-strip", "children"),
        Output("loaded-data-panel", "children"),
        Output("select-tab-runs", "data"),
        Output("select-tab-runs", "value"),
        Output("pipeline-list-container", "children"),
        Output("center-canvas-grid", "children"),
        Output("inspector-container", "children"),
        Output("btn-apply-inspector", "style"),
        Output("settings-status-indicator", "children"),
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

        if upd_data:
            run_names = session.raw_runs.names
            n_runs = len(run_names)
            badge_txt: Any = f"{n_runs} run{'s' if n_runs != 1 else ''}"
            badge_col: Any = "blue" if n_runs > 0 else "gray"
            loaded_panel: Any = render_loaded_data_panel(session, tab)
            tab_runs_data: Any = run_names
            tab_runs_val: Any = tab.selected_runs
        else:
            badge_txt = badge_col = loaded_panel = tab_runs_data = tab_runs_val = no_update

        if upd_insp:
            sel_blk = tab.get_block(tab.selected_block_id)
            insp_ui: Any = render_settings_inspector(session, tab)
            apply_btn_style: Any = {"display": "block"} if sel_blk is not None else {"display": "none"}
            st, col, msg = compute_settings_status(tab, sel_blk)
            status_bar: Any = render_settings_status_bar(st, col, msg)
        else:
            insp_ui = apply_btn_style = status_bar = no_update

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
            loaded_panel,
            tab_runs_data,
            tab_runs_val,
            render_pipeline_list(session, tab) if upd_pipe else no_update,
            render_center_canvas(tab, session=session) if upd_canvas else no_update,
            insp_ui,
            apply_btn_style,
            status_bar,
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
        Output("rev-store", "data", allow_duplicate=True),
        Input("pipeline-reorder-store", "data"),
        State("session-id-store", "data"),
        State("rev-store", "data"),
        prevent_initial_call=True,
    )
    def reorder_pipeline_block_cb(payload: dict[str, Any] | None, session_id: str, rev: dict[str, Any]):
        if not isinstance(payload, dict):
            return no_update
        block_id = str(payload.get("block_id") or "").strip()
        target_index = payload.get("target_index")
        if not block_id or target_index is None:
            return no_update
        session = store.get_or_create(session_id)
        tab = session.active_tab
        if not session.reorder_block(tab.tab_id, block_id, int(target_index)):
            return no_update
        execute_tab_pipeline(session, tab.tab_id)
        return _bump(rev, targets=["pipeline", "canvas", "inspector", "vars"])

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
        Output("input-colab-data-dir", "value", allow_duplicate=True),
        Output("input-export-processed-dir", "value", allow_duplicate=True),
        Input("select-exec-mode", "value"),
        State("session-id-store", "data"),
        prevent_initial_call=True,
    )
    def sync_export_paths_for_mode_cb(exec_mode: str, session_id: str):
        session = store.get_or_create(session_id)
        if exec_mode == "local":
            data_val = session.loaded_folder or str(Path.cwd())
            proc_val = session.processed_dir if (session.prefer_processed_cache and session.processed_dir) else ""
            return data_val, proc_val
        return session.suggested_colab_data_dir or "/content/drive/MyDrive/PulseLabData", ""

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
        Input("input-export-processed-dir", "value"),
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
        export_processed_dir: str,
        github_url: str,
        auto_install: bool,
        mount_drive: bool,
        session_id: str,
    ):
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
            processed_dir=str(export_processed_dir or "").strip(),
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
            "run_metadata": session.run_metadata,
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
        active_theme = session.active_theme if (isinstance(session.active_theme, dict) and session.active_theme) else resolve_theme()
        figs = [
            dmc.Paper(
                withBorder=True,
                p="xs",
                mt="xs",
                children=[
                    dmc.Text(name, size="xs", fw=600),
                    dcc.Graph(figure=apply_theme_to_figure(fig, active_theme), style={"height": "320px"}),
                ],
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
        State("input-export-processed-dir", "value"),
        State("input-github-url", "value"),
        State("switch-auto-install", "checked"),
        State("switch-mount-drive", "checked"),
        State("session-id-store", "data"),
        prevent_initial_call=True,
    )
    def download_ipynb_cb(
        _n,
        selected_tabs,
        title,
        exec_mode,
        data_dir,
        export_processed_dir,
        github_url,
        auto_install,
        mount_drive,
        session_id: str,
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
            processed_dir=str(export_processed_dir or "").strip(),
        )
        slug = (title or "pulselab_analysis").lower().replace(" ", "_")
        return {
            "content": nbformat.writes(notebook),
            "filename": f"{slug}_colab.ipynb",
            "type": "application/x-ipynb+json",
        }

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
        return {"content": code or "", "filename": f"{slug}.py", "type": "text/x-python;charset=utf-8"}

    @app.callback(
        Output("download-csv", "data"),
        Output("code-runner-status", "children", allow_duplicate=True),
        Input("btn-download-csv", "n_clicks"),
        State("select-export-tabs", "value"),
        State("session-id-store", "data"),
        prevent_initial_call=True,
    )
    def download_csv_cb(_n, selected_tabs: list[str] | None, session_id: str):
        if not _has_real_click():
            return no_update, no_update
        session = store.get_or_create(session_id)
        candidate_tabs = [session.active_tab]
        for tid in list(selected_tabs or session.tab_order):
            t = session.tabs.get(tid)
            if t is not None and t not in candidate_tabs:
                candidate_tabs.append(t)

        # 1. Prefer extracted FeatureCollection (active tab first, then any selected tab)
        for t in candidate_tabs:
            if len(t.last_features) > 0:
                df = t.last_features.to_long_dataframe(active_only=True)
                slug = t.title.lower().replace(" ", "_")
                fname = f"{slug}_features.csv"
                return (
                    {"content": df.to_csv(index=False), "filename": fname, "type": "text/csv;charset=utf-8"},
                    _alert(f"Exported '{fname}' ({len(df):,} rows).", "teal"),
                )

        # 2. Fallback to the latest tabular variable (e.g. Extract Features on avg/fits, Compute, or Output table)
        for t in candidate_tabs:
            for vname in reversed(list(t.variables.keys())):
                var = t.variables[vname]
                if var.kind == "table" and hasattr(var.value, "to_csv") and len(var.value) > 0:
                    slug = t.title.lower().replace(" ", "_")
                    fname = f"{slug}_{vname}.csv"
                    return (
                        {"content": var.value.to_csv(index=False), "filename": fname, "type": "text/csv;charset=utf-8"},
                        _alert(f"Exported table '{vname}' as '{fname}' ({len(var.value):,} rows).", "teal"),
                    )

        return (
            no_update,
            _alert(
                "No extracted features or table available to export as CSV yet. Add an Extract Features, Compute, or Output block first.",
                "yellow",
            ),
        )

    # 10. Figure Composer modal callbacks
    register_figure_studio_callbacks(app, store)
