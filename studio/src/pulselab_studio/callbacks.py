"""Dash callback registrations wiring PulseLab Studio UI controls to StudioWorkspace & pulselab."""

from __future__ import annotations

import json
from typing import Any

import dash
import dash_mantine_components as dmc
import nbformat
from dash import Input, Output, State, ctx, dcc, html, no_update

import pulselab as pl
from pulselab_studio.layout import empty_figure
from pulselab_studio.state import WorkspaceStore


def _alert(message: str, color: str = "blue", title: str | None = None) -> dmc.Alert:
    return dmc.Alert(message, title=title, color=color, variant="light", p="xs")


def _bump_rev(rev_data: dict[str, Any] | None) -> dict[str, Any]:
    current = int((rev_data or {}).get("rev", 0))
    return {"rev": current + 1}


def _parse_optional_float(val: Any) -> float | None:
    if val is None:
        return None
    s = str(val).strip()
    if not s:
        return None
    return float(s)


def _format_table_from_records(columns: list[str], rows: list[list[Any]]) -> dmc.Table:
    return dmc.Table(
        striped=True,
        highlightOnHover=True,
        withTableBorder=True,
        withColumnBorders=True,
        data={"head": columns, "body": rows},
    )


def register_callbacks(app: dash.Dash, store: WorkspaceStore) -> None:
    """Attach all interactive callbacks for PulseLab Studio to ``app``."""

    # ------------------------------------------------------------------
    # 1. Data & Runs: Scan, Inspect, Load, Demo, Cache, Remove
    # ------------------------------------------------------------------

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
    def scan_folder(_n: int, folder_path: str, pattern: str, recursive: bool):
        try:
            files = pl.discover_run_files(
                folder_path or ".",
                pattern=pattern or "*",
                recursive=bool(recursive),
            )
            if not files:
                return [], None, _alert("No recognized .csv or .npz run files found in that folder.", "yellow")
            options = [{"value": str(p), "label": p.name} for p in files]
            return (
                options,
                str(files[0]),
                _alert(f"Found {len(files)} loadable run file(s). Click 'Load Entire Folder' or load individually.", "teal"),
            )
        except Exception as exc:
            return [], None, _alert(str(exc), "red", title="Folder Scan Error")

    @app.callback(
        Output("metadata-preview-code", "children"),
        Input("btn-inspect-meta", "n_clicks"),
        State("select-discovered-file", "value"),
        prevent_initial_call=True,
    )
    def inspect_metadata_cb(_n: int, selected_file: str | None):
        if not selected_file:
            return "Select a discovered file first."
        try:
            meta = pl.inspect_metadata(selected_file)
            return json.dumps(meta.summary_dict(), indent=2)
        except Exception as exc:
            return f"Metadata inspection failed: {exc}"

    @app.callback(
        Output("workspace-rev-store", "data"),
        Output("data-status-alert", "children"),
        Input("btn-load-folder", "n_clicks"),
        Input("btn-load-single", "n_clicks"),
        Input("btn-load-demo", "n_clicks"),
        Input("btn-remove-run", "n_clicks"),
        Input("btn-clear-runs", "n_clicks"),
        Input("btn-save-cache", "n_clicks"),
        State("session-id-store", "data"),
        State("workspace-rev-store", "data"),
        State("input-folder-path", "value"),
        State("input-folder-pattern", "value"),
        State("switch-folder-recursive", "checked"),
        State("input-max-acquisitions", "value"),
        State("select-discovered-file", "value"),
        State("input-custom-run-name", "value"),
        State("select-manage-run", "value"),
        State("input-cache-dir", "value"),
        prevent_initial_call=True,
    )
    def manage_runs_cb(
        _n_folder,
        _n_single,
        _n_demo,
        _n_remove,
        _n_clear,
        _n_cache,
        session_id: str,
        rev_data: dict[str, Any],
        folder_path: str,
        pattern: str,
        recursive: bool,
        max_acq: Any,
        selected_file: str | None,
        custom_run_name: str | None,
        manage_run: str | None,
        cache_dir: str | None,
    ):
        ws = store.get_or_create(session_id)
        trigger = ctx.triggered_id
        max_acq_int = int(max_acq) if max_acq not in (None, "") else None

        try:
            if trigger == "btn-load-folder":
                names = ws.load_folder(
                    folder_path or ".",
                    pattern=pattern or "*",
                    recursive=bool(recursive),
                    max_acquisitions=max_acq_int,
                )
                return _bump_rev(rev_data), _alert(
                    f"Loaded {len(names)} run(s) from folder: {', '.join(names)}", "teal"
                )

            if trigger == "btn-load-single":
                if not selected_file:
                    return no_update, _alert("Scan a folder and select a file first.", "yellow")
                ds = ws.load_file(
                    selected_file,
                    run_name=(custom_run_name.strip() if custom_run_name and custom_run_name.strip() else None),
                    max_acquisitions=max_acq_int,
                )
                return _bump_rev(rev_data), _alert(
                    f"Loaded run '{ds.run_name}' ({ds.num_acquisitions} acquisitions × {ds.record_length} samples).",
                    "teal",
                )

            if trigger == "btn-load-demo":
                names = ws.load_demo_multi_run_set()
                return _bump_rev(rev_data), _alert(
                    f"Loaded 4 synthetic runs ({', '.join(names)}) with baseline subtraction and features ready!",
                    "teal",
                    title="Demo Multi-Run Dataset Ready",
                )

            if trigger == "btn-remove-run":
                if not manage_run or manage_run not in ws.raw_runs:
                    return no_update, _alert("Select a loaded run to remove.", "yellow")
                ws.remove_run(manage_run)
                return _bump_rev(rev_data), _alert(f"Removed run '{manage_run}'.", "blue")

            if trigger == "btn-clear-runs":
                ws.clear_all_runs()
                return _bump_rev(rev_data), _alert("Cleared all loaded runs and analysis results.", "blue")

            if trigger == "btn-save-cache":
                if not manage_run or manage_run not in ws.raw_runs:
                    return no_update, _alert("Select a loaded run to cache.", "yellow")
                out_path = ws.save_run_cache(manage_run, cache_dir or "./cache")
                return no_update, _alert(f"Saved binary cache to {out_path}", "teal")

        except Exception as exc:
            return no_update, _alert(str(exc), "red", title="Data Operation Error")

        return no_update, no_update

    # ------------------------------------------------------------------
    # 2. Global Workspace Sync (Badges, Dropdowns, Tables)
    # ------------------------------------------------------------------

    @app.callback(
        Output("header-runs-badge", "children"),
        Output("header-runs-badge", "color"),
        Output("header-features-badge", "children"),
        Output("header-features-badge", "color"),
        Output("select-manage-run", "data"),
        Output("select-manage-run", "value"),
        Output("select-wfm-run", "data"),
        Output("select-wfm-run", "value"),
        Output("select-dist-run", "data"),
        Output("select-dist-run", "value"),
        Output("select-cut-run", "data"),
        Output("select-cut-run", "value"),
        Output("select-fit-run", "data"),
        Output("select-fit-run", "value"),
        Output("select-spe-run", "data"),
        Output("select-spe-run", "value"),
        Output("select-ly-run", "data"),
        Output("select-ly-run", "value"),
        Output("select-ly-calib", "data"),
        Output("select-ly-calib", "value"),
        Output("select-dist-metric", "data"),
        Output("multiselect-dist-metrics", "data"),
        Output("select-scatter-x", "data"),
        Output("select-scatter-y", "data"),
        Output("select-fit-metric", "data"),
        Output("select-spe-metric", "data"),
        Output("loaded-runs-table", "children"),
        Output("features-summary-table", "children"),
        Input("workspace-rev-store", "data"),
        State("session-id-store", "data"),
        State("select-wfm-run", "value"),
        State("select-dist-run", "value"),
        State("select-fit-run", "value"),
        State("select-spe-run", "value"),
        State("select-ly-run", "value"),
        State("select-ly-calib", "value"),
    )
    def sync_ui_from_workspace(
        _rev: dict[str, Any],
        session_id: str,
        cur_wfm: str | None,
        cur_dist: str | None,
        cur_fit: str | None,
        cur_spe: str | None,
        cur_ly: str | None,
        cur_calib: str | None,
    ):
        ws = store.get_or_create(session_id)
        run_names = ws.processed_runs.names
        n_runs = len(run_names)
        n_feats = len(ws.features)

        runs_badge = f"{n_runs} run{'s' if n_runs != 1 else ''} loaded"
        runs_color = "blue" if n_runs > 0 else "gray"
        feats_badge = f"Features ready ({n_feats})" if n_feats > 0 else "No features"
        feats_color = "teal" if n_feats > 0 else "gray"

        def _pick(cur: str | None, preferred_sub: str | None = None) -> str | None:
            if cur in run_names:
                return cur
            if preferred_sub:
                for rn in run_names:
                    if preferred_sub.lower() in rn.lower():
                        return rn
            return run_names[0] if run_names else None

        calib_names = list(ws.calibrations.keys())
        calib_val = cur_calib if cur_calib in calib_names else (calib_names[-1] if calib_names else None)

        # Gather available numeric feature columns across loaded FeatureCollection
        metric_cols: list[str] = []
        for feat in ws.features.values():
            for col in feat.feature_columns:
                if col not in metric_cols:
                    metric_cols.append(col)
        if not metric_cols:
            metric_cols = ["area_vs", "peak_amplitude_v", "charge_c", "peak_time_s"]

        # Loaded runs table
        if n_runs == 0:
            runs_table: Any = dmc.Text("No runs loaded yet.", size="sm", c="dimmed")
        else:
            rows = []
            for rn in run_names:
                ds = ws.processed_runs[rn]
                meta = ds.metadata
                cut_label = ws.active_cuts.get(rn, "—")
                rows.append(
                    [
                        rn,
                        f"{ds.num_active_acquisitions} / {ds.num_acquisitions}",
                        str(ds.record_length),
                        f"{meta.sampling_rate_hz / 1e9:.3g} GS/s",
                        f"{meta.impedance_ohm:.0f} Ω" if meta.impedance_ohm else "—",
                        meta.source_format,
                        cut_label,
                    ]
                )
            runs_table = _format_table_from_records(
                ["Run Name", "Active / Total", "Samples", "Sampling Rate", "Impedance", "Format", "Active Cut"],
                rows,
            )

        # Features summary table
        if n_feats == 0:
            feats_table: Any = dmc.Text("Click 'Extract Features for All Runs' to compute summary metrics.", size="xs", c="dimmed")
        else:
            key_cols = [c for c in ["peak_amplitude_v", "area_vs", "charge_c", "photoelectrons"] if c in metric_cols]
            summary_df = ws.features.summary_table(columns=key_cols)
            headers = ["Run", "Active Events"]
            for c in key_cols:
                headers.append(f"{c} (mean ± std)")
            body = []
            for _, row in summary_df.iterrows():
                r_cells = [str(row["run_name"]), str(int(row["num_events"]))]
                for c in key_cols:
                    m = row.get(f"{c}_mean")
                    s = row.get(f"{c}_std")
                    r_cells.append(f"{m:.4g} ± {s:.3g}" if (m is not None and s is not None) else "—")
                body.append(r_cells)
            feats_table = _format_table_from_records(headers, body)

        return (
            runs_badge,
            runs_color,
            feats_badge,
            feats_color,
            run_names,
            _pick(None),
            run_names,
            _pick(cur_wfm),
            run_names,
            _pick(cur_dist),
            run_names,
            _pick(cur_dist),
            run_names,
            _pick(cur_fit, "LYSO"),
            run_names,
            _pick(cur_spe, "SPE"),
            run_names,
            _pick(cur_ly, "LYSO"),
            calib_names,
            calib_val,
            metric_cols,
            metric_cols,
            metric_cols,
            metric_cols,
            metric_cols,
            metric_cols,
            runs_table,
            feats_table,
        )

    # ------------------------------------------------------------------
    # 3. Waveforms & Pre-Processing
    # ------------------------------------------------------------------

    @app.callback(
        Output("workspace-rev-store", "data", allow_duplicate=True),
        Output("preprocessing-status-alert", "children"),
        Input("btn-apply-preprocessing", "n_clicks"),
        State("session-id-store", "data"),
        State("workspace-rev-store", "data"),
        State("switch-invert-polarity", "checked"),
        State("switch-subtract-baseline", "checked"),
        State("input-bl-start-ns", "value"),
        State("input-bl-end-ns", "value"),
        State("select-bl-method", "value"),
        State("select-filter-type", "value"),
        State("input-filter-param", "value"),
        State("select-align-method", "value"),
        State("input-sat-min-v", "value"),
        State("input-sat-max-v", "value"),
        prevent_initial_call=True,
    )
    def apply_preprocessing_cb(
        _n: int,
        session_id: str,
        rev_data: dict[str, Any],
        invert_pol: bool,
        sub_bl: bool,
        bl_start: Any,
        bl_end: Any,
        bl_method: str,
        filter_type: str,
        filter_param: Any,
        align_method: str,
        sat_min: Any,
        sat_max: Any,
    ):
        ws = store.get_or_create(session_id)
        if len(ws.raw_runs) == 0:
            return no_update, _alert("Load at least one run first.", "yellow")
        try:
            cfg = {
                "invert_polarity": bool(invert_pol),
                "subtract_baseline": bool(sub_bl),
                "baseline_start_ns": bl_start,
                "baseline_end_ns": bl_end,
                "baseline_method": bl_method,
                "filter_type": filter_type,
                "filter_param": filter_param,
                "align_method": align_method,
                "sat_min_v": sat_min,
                "sat_max_v": sat_max,
            }
            ws.apply_preprocessing(cfg)
            if len(ws.features) > 0:
                ws.extract_features(ws.feature_cfg)
            return _bump_rev(rev_data), _alert(
                f"Applied pre-processing pipeline to {len(ws.processed_runs)} run(s).", "teal"
            )
        except Exception as exc:
            return no_update, _alert(str(exc), "red", title="Pre-Processing Error")

    @app.callback(
        Output("graph-waveforms", "figure"),
        Input("workspace-rev-store", "data"),
        Input("wfm-view-mode", "value"),
        Input("select-wfm-run", "value"),
        Input("input-max-traces", "value"),
        Input("select-time-unit", "value"),
        Input("switch-show-gates", "checked"),
        Input("switch-norm-peak", "checked"),
        Input("input-bl-start-ns", "value"),
        Input("input-bl-end-ns", "value"),
        Input("input-gate-start-ns", "value"),
        Input("input-gate-end-ns", "value"),
        State("session-id-store", "data"),
    )
    def render_waveforms_cb(
        _rev,
        view_mode: str,
        run_name: str | None,
        max_traces: Any,
        time_unit: str,
        show_gates: bool,
        norm_peak: bool,
        bl_start_ns: Any,
        bl_end_ns: Any,
        gate_start_ns: Any,
        gate_end_ns: Any,
        session_id: str,
    ):
        ws = store.get_or_create(session_id)
        if len(ws.processed_runs) == 0:
            return empty_figure()

        bl_win = (
            (float(bl_start_ns) * 1e-9, float(bl_end_ns) * 1e-9)
            if show_gates and bl_start_ns not in (None, "") and bl_end_ns not in (None, "")
            else None
        )
        gate_win = (
            (float(gate_start_ns) * 1e-9, float(gate_end_ns) * 1e-9)
            if show_gates and gate_start_ns not in (None, "") and gate_end_ns not in (None, "")
            else None
        )

        try:
            if view_mode == "multi_average":
                avgs = pl.compute_multi_run_average_waveforms(ws.processed_runs)
                return pl.plot_multi_run_average_waveforms(
                    avgs, normalize_peak=bool(norm_peak), time_unit=time_unit or "ns"
                )

            selected = run_name if run_name in ws.processed_runs else ws.processed_runs.names[0]
            ds = ws.processed_runs[selected]

            if view_mode == "average":
                avg = pl.compute_average_waveform(ds)
                return pl.plot_average_waveform(
                    avg, integration_gate_s=gate_win, time_unit=time_unit or "ns"
                )
            if view_mode == "persistence":
                return pl.plot_persistence_map(ds, time_unit=time_unit or "ns")

            return pl.plot_waveforms_overlay(
                ds,
                max_traces=max(1, int(max_traces or 25)),
                baseline_window_s=bl_win,
                integration_gate_s=gate_win,
                time_unit=time_unit or "ns",
            )
        except Exception as exc:
            return empty_figure(f"Could not render waveforms: {exc}")

    # ------------------------------------------------------------------
    # 4. Feature Extraction, Distributions & Interactive Cuts
    # ------------------------------------------------------------------

    @app.callback(
        Output("workspace-rev-store", "data", allow_duplicate=True),
        Output("features-status-alert", "children"),
        Input("btn-extract-features", "n_clicks"),
        State("session-id-store", "data"),
        State("workspace-rev-store", "data"),
        State("input-peak-start-ns", "value"),
        State("input-peak-end-ns", "value"),
        State("input-gate-start-ns", "value"),
        State("input-gate-end-ns", "value"),
        State("select-feat-polarity", "value"),
        State("select-int-method", "value"),
        State("input-impedance-ohm", "value"),
        State("switch-include-timing", "checked"),
        State("input-tot-threshold-v", "value"),
        prevent_initial_call=True,
    )
    def extract_features_cb(
        _n: int,
        session_id: str,
        rev_data: dict[str, Any],
        peak_start,
        peak_end,
        gate_start,
        gate_end,
        polarity: str,
        int_method: str,
        impedance,
        include_timing: bool,
        tot_threshold,
    ):
        ws = store.get_or_create(session_id)
        if len(ws.processed_runs) == 0:
            return no_update, _alert("Load at least one run first.", "yellow")
        try:
            cfg = {
                "peak_start_ns": peak_start,
                "peak_end_ns": peak_end,
                "gate_start_ns": gate_start,
                "gate_end_ns": gate_end,
                "polarity": polarity,
                "integration_method": int_method,
                "impedance_ohm": impedance,
                "include_timing": bool(include_timing),
                "tot_threshold_v": tot_threshold,
            }
            ws.extract_features(cfg)
            return _bump_rev(rev_data), _alert(
                f"Extracted features for {len(ws.features)} run(s).", "teal"
            )
        except Exception as exc:
            return no_update, _alert(str(exc), "red", title="Feature Extraction Error")

    @app.callback(
        Output("download-csv", "data"),
        Input("btn-export-features-csv", "n_clicks"),
        State("session-id-store", "data"),
        prevent_initial_call=True,
    )
    def export_features_csv_cb(_n: int, session_id: str):
        ws = store.get_or_create(session_id)
        if len(ws.features) == 0:
            return no_update
        df = ws.features.to_long_dataframe(active_only=True)
        return dcc.send_data_frame(df.to_csv, "pulselab_features.csv", index=False)

    @app.callback(
        Output("graph-histogram", "figure"),
        Input("workspace-rev-store", "data"),
        Input("dist-mode", "value"),
        Input("select-dist-run", "value"),
        Input("select-dist-metric", "value"),
        Input("multiselect-dist-metrics", "value"),
        Input("input-hist-bins", "value"),
        Input("switch-log-y", "checked"),
        Input("switch-norm-area", "checked"),
        State("session-id-store", "data"),
    )
    def render_histogram_cb(
        _rev,
        dist_mode: str,
        run_name: str | None,
        metric: str | None,
        multi_metrics: list[str] | None,
        bins: Any,
        log_y: bool,
        norm_area: bool,
        session_id: str,
    ):
        ws = store.get_or_create(session_id)
        if len(ws.features) == 0:
            return empty_figure("Extract features to inspect histograms.")

        n_bins = max(10, int(bins or 100))
        col = metric or "area_vs"
        try:
            if dist_mode == "multi_hist":
                hists = pl.compute_multi_run_histograms(ws.features, col, bins=n_bins)
                return pl.plot_multi_run_histograms(
                    hists, normalize_area=bool(norm_area), log_y=bool(log_y)
                )

            selected = run_name if run_name in ws.features else ws.features.names[0]
            feats = ws.features[selected]

            if dist_mode == "separate_hist":
                cols = [c for c in (multi_metrics or ["peak_amplitude_v", "area_vs"]) if c in feats.feature_columns]
                if not cols:
                    cols = [feats.feature_columns[0]]
                hist_map = {
                    c: pl.compute_feature_histogram(feats, c, bins=n_bins) for c in cols
                }
                return pl.plot_separate_histograms(hist_map, log_y=bool(log_y))

            hist = pl.compute_feature_histogram(feats, col, bins=n_bins)
            return pl.plot_histogram(hist, log_y=bool(log_y))
        except Exception as exc:
            return empty_figure(f"Could not render histogram: {exc}")

    @app.callback(
        Output("graph-scatter", "figure"),
        Input("workspace-rev-store", "data"),
        Input("scatter-mode", "value"),
        Input("select-dist-run", "value"),
        Input("select-scatter-x", "value"),
        Input("select-scatter-y", "value"),
        State("session-id-store", "data"),
    )
    def render_scatter_cb(
        _rev,
        scatter_mode: str,
        run_name: str | None,
        x_col: str | None,
        y_col: str | None,
        session_id: str,
    ):
        ws = store.get_or_create(session_id)
        if len(ws.features) == 0:
            return empty_figure("Extract features to inspect 2D correlations.")

        xc = x_col or "peak_amplitude_v"
        yc = y_col or "area_vs"
        try:
            if scatter_mode == "multi_scatter":
                fig = pl.plot_multi_run_scatter(ws.features, x_column=xc, y_column=yc)
            else:
                selected = run_name if run_name in ws.features else ws.features.names[0]
                mode = "density" if scatter_mode == "density" else "scatter"
                fig = pl.plot_metric_scatter(ws.features[selected], x_column=xc, y_column=yc, mode=mode)
            fig.update_layout(dragmode="select")
            return fig
        except Exception as exc:
            return empty_figure(f"Could not render scatter plot: {exc}")

    @app.callback(
        Output("input-cut-xmin", "value"),
        Output("input-cut-xmax", "value"),
        Output("input-cut-ymin", "value"),
        Output("input-cut-ymax", "value"),
        Input("graph-scatter", "selectedData"),
        prevent_initial_call=True,
    )
    def capture_box_selection_cb(selected_data: dict[str, Any] | None):
        if not selected_data or "range" not in selected_data:
            return no_update, no_update, no_update, no_update
        rng = selected_data["range"]
        xr = rng.get("x")
        yr = rng.get("y")
        if not xr or not yr:
            return no_update, no_update, no_update, no_update
        return f"{xr[0]:.5g}", f"{xr[1]:.5g}", f"{yr[0]:.5g}", f"{yr[1]:.5g}"

    @app.callback(
        Output("workspace-rev-store", "data", allow_duplicate=True),
        Output("cut-status-alert", "children"),
        Input("btn-apply-cut", "n_clicks"),
        Input("btn-reset-cut", "n_clicks"),
        State("session-id-store", "data"),
        State("workspace-rev-store", "data"),
        State("select-cut-run", "value"),
        State("select-scatter-x", "value"),
        State("select-scatter-y", "value"),
        State("input-cut-xmin", "value"),
        State("input-cut-xmax", "value"),
        State("input-cut-ymin", "value"),
        State("input-cut-ymax", "value"),
        prevent_initial_call=True,
    )
    def apply_or_reset_cut_cb(
        _n_apply,
        _n_reset,
        session_id: str,
        rev_data: dict[str, Any],
        run_name: str | None,
        x_col: str,
        y_col: str,
        xmin,
        xmax,
        ymin,
        ymax,
    ):
        ws = store.get_or_create(session_id)
        if not run_name or run_name not in ws.features:
            return no_update, _alert("Extract features and select a run first.", "yellow")

        trigger = ctx.triggered_id
        try:
            if trigger == "btn-reset-cut":
                ws.reset_selection_cut(run_name)
                return _bump_rev(rev_data), _alert(f"Reset selection mask for '{run_name}'.", "blue")

            active, total = ws.apply_selection_cut(
                run_name=run_name,
                x_column=x_col or "peak_amplitude_v",
                x_min=_parse_optional_float(xmin),
                x_max=_parse_optional_float(xmax),
                y_column=y_col,
                y_min=_parse_optional_float(ymin),
                y_max=_parse_optional_float(ymax),
            )
            return _bump_rev(rev_data), _alert(
                f"Mask applied to '{run_name}': {active} / {total} events active.", "teal"
            )
        except Exception as exc:
            return no_update, _alert(str(exc), "red", title="Cut Error")

    # ------------------------------------------------------------------
    # 5. Fitting, Single-Cell Calibration & Crystal Light Yield
    # ------------------------------------------------------------------

    @app.callback(
        Output("graph-fit", "figure"),
        Output("fit-summary-code", "children"),
        Output("fit-status-alert", "children"),
        Input("btn-run-fit", "n_clicks"),
        State("session-id-store", "data"),
        State("select-fit-run", "value"),
        State("select-fit-target", "value"),
        State("select-fit-metric", "value"),
        State("select-fit-model", "value"),
        State("input-fit-min", "value"),
        State("input-fit-max", "value"),
        State("input-fit-npeaks", "value"),
        State("input-fit-bins", "value"),
        State("textarea-custom-model", "value"),
        State("input-fit-guess", "value"),
        prevent_initial_call=True,
    )
    def run_fit_cb(
        _n: int,
        session_id: str,
        run_name: str | None,
        target: str,
        metric: str,
        model_choice: str,
        fit_min,
        fit_max,
        npeaks,
        bins,
        custom_code: str,
        guess_text: str,
    ):
        ws = store.get_or_create(session_id)
        if not run_name or run_name not in ws.processed_runs:
            return no_update, no_update, _alert("Load data and select a run first.", "yellow")
        if target == "histogram" and run_name not in ws.features:
            return no_update, no_update, _alert("Extract features before fitting a histogram.", "yellow")

        try:
            fit_res, obj = ws.run_fit(
                run_name=run_name,
                target_type=target,
                model_choice=model_choice,
                metric_column=metric or "area_vs",
                bins=max(10, int(bins or 120)),
                fit_min=_parse_optional_float(fit_min),
                fit_max=_parse_optional_float(fit_max),
                num_peaks=int(npeaks or 4),
                custom_code=custom_code or "",
                initial_guess_text=guess_text or "",
            )
            if target == "histogram":
                fig = pl.plot_histogram(
                    obj,
                    fit_result=fit_res,
                    show_gaussian_components=(model_choice == "multi_gaussian"),
                )
            else:
                fig = pl.plot_average_waveform(obj, fit_result=fit_res)
            return fig, fit_res.summary_text(), _alert("Fit converged cleanly.", "teal")
        except Exception as exc:
            return no_update, f"Fit failed: {exc}", _alert(str(exc), "red", title="Fit Error")

    @app.callback(
        Output("workspace-rev-store", "data", allow_duplicate=True),
        Output("graph-spe", "figure"),
        Output("spe-summary-code", "children"),
        Output("spe-status-alert", "children"),
        Input("btn-run-spe", "n_clicks"),
        State("session-id-store", "data"),
        State("workspace-rev-store", "data"),
        State("select-spe-run", "value"),
        State("input-calib-name", "value"),
        State("select-spe-mode", "value"),
        State("select-spe-metric", "value"),
        State("input-spe-bins", "value"),
        State("input-spe-npeaks", "value"),
        State("input-spe-centers", "value"),
        prevent_initial_call=True,
    )
    def run_spe_cb(
        _n: int,
        session_id: str,
        rev_data: dict[str, Any],
        run_name: str | None,
        calib_name: str,
        mode: str,
        metric: str,
        bins,
        npeaks,
        centers_text: str,
    ):
        ws = store.get_or_create(session_id)
        if not run_name or run_name not in ws.features:
            return no_update, no_update, no_update, _alert("Load a single-cell run and extract features first.", "yellow")
        try:
            calib, hist = ws.run_single_cell_calibration(
                run_name=run_name,
                calib_name=calib_name or f"calib_{run_name}",
                mode=mode,
                metric_column=metric or "area_vs",
                bins=max(20, int(bins or 120)),
                num_peaks=int(npeaks or 4),
                peak_centers_text=centers_text or "",
            )
            fig = (
                pl.plot_single_cell_calibration(hist, calib)
                if hist is not None
                else empty_figure("Calibration completed.")
            )
            return (
                _bump_rev(rev_data),
                fig,
                calib.summary_text(),
                _alert(f"Saved calibration '{calib_name or run_name}'.", "teal"),
            )
        except Exception as exc:
            return no_update, no_update, f"Calibration failed: {exc}", _alert(str(exc), "red", title="Calibration Error")

    @app.callback(
        Output("workspace-rev-store", "data", allow_duplicate=True),
        Output("graph-ly", "figure"),
        Output("ly-summary-code", "children"),
        Output("ly-status-alert", "children"),
        Input("btn-add-pe-col", "n_clicks"),
        Input("btn-run-ly", "n_clicks"),
        State("session-id-store", "data"),
        State("workspace-rev-store", "data"),
        State("select-ly-run", "value"),
        State("select-ly-calib", "value"),
        State("input-ly-energy-kev", "value"),
        State("input-ly-pde", "value"),
        State("input-ly-fit-min", "value"),
        State("input-ly-fit-max", "value"),
        State("switch-ly-linear-bg", "checked"),
        prevent_initial_call=True,
    )
    def run_ly_or_pe_cb(
        _n_pe,
        _n_ly,
        session_id: str,
        rev_data: dict[str, Any],
        run_name: str | None,
        calib_name: str | None,
        energy_kev,
        pde,
        fit_min,
        fit_max,
        linear_bg: bool,
    ):
        ws = store.get_or_create(session_id)
        if not run_name or run_name not in ws.features:
            return no_update, no_update, no_update, _alert("Select a crystal run with extracted features.", "yellow")
        if not calib_name or calib_name not in ws.calibrations:
            return no_update, no_update, no_update, _alert("Run and save a 1 p.e. calibration first.", "yellow")

        trigger = ctx.triggered_id
        try:
            if trigger == "btn-add-pe-col":
                ws.apply_calibration_to_run(run_name, calib_name)
                hist_pe = pl.compute_feature_histogram(ws.features[run_name], "photoelectrons", bins=120)
                return (
                    _bump_rev(rev_data),
                    pl.plot_histogram(hist_pe),
                    f"Added calibrated 'photoelectrons' column to '{run_name}' using '{calib_name}'.",
                    _alert("Added 'photoelectrons' column — now available in all histograms & scatter plots!", "teal"),
                )

            ly, hist, fit_res = ws.run_light_yield(
                run_name=run_name,
                calib_name=calib_name,
                energy_kev=float(energy_kev or 511.0),
                pde=_parse_optional_float(pde),
                fit_min=_parse_optional_float(fit_min),
                fit_max=_parse_optional_float(fit_max),
                with_linear_bg=bool(linear_bg),
            )
            fig = pl.plot_histogram(hist, fit_result=fit_res)
            return (
                _bump_rev(rev_data),
                fig,
                ly.summary_text(),
                _alert(f"Light yield computed for '{run_name}'.", "teal"),
            )
        except Exception as exc:
            return no_update, no_update, f"Light yield error: {exc}", _alert(str(exc), "red", title="Light Yield Error")

    # ------------------------------------------------------------------
    # 6. Pinning Plots, Live Code Sync, CodeRunner & Colab Export
    # ------------------------------------------------------------------

    @app.callback(
        Output("workspace-rev-store", "data", allow_duplicate=True),
        Input("btn-pin-hist", "n_clicks"),
        Input("btn-pin-scatter", "n_clicks"),
        Input("btn-clear-pinned", "n_clicks"),
        State("session-id-store", "data"),
        State("workspace-rev-store", "data"),
        State("dist-mode", "value"),
        State("select-dist-run", "value"),
        State("select-dist-metric", "value"),
        State("input-hist-bins", "value"),
        State("switch-log-y", "checked"),
        State("switch-norm-area", "checked"),
        State("scatter-mode", "value"),
        State("select-scatter-x", "value"),
        State("select-scatter-y", "value"),
        prevent_initial_call=True,
    )
    def pin_plot_cb(
        _n_h,
        _n_s,
        _n_c,
        session_id: str,
        rev_data: dict[str, Any],
        dist_mode: str,
        run_name: str | None,
        metric: str,
        bins,
        log_y: bool,
        norm_area: bool,
        scatter_mode: str,
        x_col: str,
        y_col: str,
    ):
        ws = store.get_or_create(session_id)
        trigger = ctx.triggered_id

        if trigger == "btn-clear-pinned":
            ws.pinned_sections.clear()
            return _bump_rev(rev_data)

        if trigger == "btn-pin-hist":
            col = metric or "area_vs"
            n_bins = max(10, int(bins or 100))
            idx = len(ws.pinned_sections) + 1
            if dist_mode == "multi_hist":
                section = pl.PlotSection(
                    title=f"Multi-Run {col} Histogram ({idx})",
                    description=f"Overlaid distribution of {col} across all loaded runs.",
                    steps=[
                        pl.AnalysisStep(
                            function_name="pl.compute_multi_run_histograms",
                            output_variable=f"hists_{col}_{idx}",
                            arguments={
                                "feature_collection": pl.CodeReference("features"),
                                "column_name": col,
                                "bins": n_bins,
                            },
                        ),
                        pl.AnalysisStep(
                            function_name="pl.plot_multi_run_histograms",
                            output_variable=f"fig_hist_{col}_{idx}",
                            arguments={
                                "histograms": pl.CodeReference(f"hists_{col}_{idx}"),
                                "normalize_area": bool(norm_area),
                                "log_y": bool(log_y),
                            },
                        ),
                    ],
                    figure_variable=f"fig_hist_{col}_{idx}",
                )
            else:
                rn = run_name or (ws.features.names[0] if len(ws.features) else "run")
                section = pl.PlotSection(
                    title=f"{col} Histogram — {rn}",
                    description=f"1D histogram of {col} for run {rn}.",
                    steps=[
                        pl.AnalysisStep(
                            function_name="pl.compute_feature_histogram",
                            output_variable=f"hist_{col}_{idx}",
                            arguments={
                                "features": pl.CodeReference(f"features[{rn!r}]"),
                                "column_name": col,
                                "bins": n_bins,
                            },
                        ),
                        pl.AnalysisStep(
                            function_name="pl.plot_histogram",
                            output_variable=f"fig_hist_{col}_{idx}",
                            arguments={
                                "histogram": pl.CodeReference(f"hist_{col}_{idx}"),
                                "log_y": bool(log_y),
                            },
                        ),
                    ],
                    figure_variable=f"fig_hist_{col}_{idx}",
                )
            ws.pinned_sections.append(section)
            return _bump_rev(rev_data)

        if trigger == "btn-pin-scatter":
            xc = x_col or "peak_amplitude_v"
            yc = y_col or "area_vs"
            idx = len(ws.pinned_sections) + 1
            if scatter_mode == "multi_scatter":
                section = pl.PlotSection(
                    title=f"Multi-Run {yc} vs {xc} ({idx})",
                    description=f"Cross-metric 2D comparison of {yc} vs {xc} across runs.",
                    steps=[
                        pl.AnalysisStep(
                            function_name="pl.plot_multi_run_scatter",
                            output_variable=f"fig_scatter_{idx}",
                            arguments={
                                "feature_collection": pl.CodeReference("features"),
                                "x_column": xc,
                                "y_column": yc,
                            },
                        )
                    ],
                    figure_variable=f"fig_scatter_{idx}",
                )
            else:
                rn = run_name or (ws.features.names[0] if len(ws.features) else "run")
                section = pl.PlotSection(
                    title=f"{yc} vs {xc} — {rn}",
                    description=f"2D correlation for run {rn}.",
                    steps=[
                        pl.AnalysisStep(
                            function_name="pl.plot_metric_scatter",
                            output_variable=f"fig_scatter_{idx}",
                            arguments={
                                "features": pl.CodeReference(f"features[{rn!r}]"),
                                "x_column": xc,
                                "y_column": yc,
                                "mode": "density" if scatter_mode == "density" else "scatter",
                            },
                        )
                    ],
                    figure_variable=f"fig_scatter_{idx}",
                )
            ws.pinned_sections.append(section)
            return _bump_rev(rev_data)

        return no_update

    @app.callback(
        Output("textarea-live-code", "value"),
        Input("workspace-rev-store", "data"),
        Input("btn-sync-code", "n_clicks"),
        Input("input-proj-title", "value"),
        Input("input-proj-desc", "value"),
        Input("select-exec-mode", "value"),
        Input("input-colab-data-dir", "value"),
        Input("input-github-url", "value"),
        Input("switch-auto-install", "checked"),
        Input("switch-mount-drive", "checked"),
        State("session-id-store", "data"),
    )
    def sync_live_code_cb(
        _rev,
        _n_sync,
        title: str,
        desc: str,
        exec_mode: str,
        data_dir: str,
        github_url: str,
        auto_install: bool,
        mount_drive: bool,
        session_id: str,
    ):
        ws = store.get_or_create(session_id)
        project = ws.build_analysis_project(
            title=title or "PulseLab Analysis",
            description=desc or "",
            execution_mode=exec_mode or "colab_drive",
            data_dir=data_dir or "/content/drive/MyDrive/PulseLabData",
            github_repo_url=github_url or "https://github.com/Pavarotty/PulseLab.git",
            auto_install=bool(auto_install),
            mount_drive=bool(mount_drive),
        )
        return pl.emit_python_script(project, show_figures=True)

    @app.callback(
        Output("code-runner-status", "children"),
        Output("code-runner-output", "children"),
        Output("code-runner-figures", "children"),
        Input("btn-run-code", "n_clicks"),
        State("textarea-live-code", "value"),
        State("session-id-store", "data"),
        prevent_initial_call=True,
    )
    def run_live_code_cb(_n: int, code: str, session_id: str):
        ws = store.get_or_create(session_id)
        runner = pl.CodeRunner(
            initial_namespace={
                "runs": ws.raw_runs,
                "corrected_runs": ws.processed_runs,
                "features": ws.features,
                "calibrations": ws.calibrations,
                "fits": ws.fits,
                "light_yields": ws.light_yields,
            }
        )
        outcome = runner.execute(code or "")
        if outcome.success:
            status = _alert(
                f"Executed cleanly — captured {len(outcome.figures)} Plotly figure(s).", "teal"
            )
            out_text = outcome.stdout or "(Execution succeeded with no stdout output.)"
        else:
            status = _alert("Execution raised an error. See traceback below.", "red")
            out_text = outcome.error_traceback or outcome.stderr or "Unknown error."

        fig_children = [
            dmc.Paper(
                withBorder=True,
                p="xs",
                mt="xs",
                children=[
                    dmc.Text(f"Figure: {fig_name}", size="xs", fw=600),
                    dcc.Graph(figure=fig, style={"height": "360px"}),
                ],
            )
            for fig_name, fig in outcome.figures.items()
        ]
        return status, out_text, fig_children

    @app.callback(
        Output("download-py", "data"),
        Input("btn-download-py", "n_clicks"),
        State("textarea-live-code", "value"),
        State("input-proj-title", "value"),
        prevent_initial_call=True,
    )
    def download_py_cb(_n: int, code: str, title: str):
        slug = (title or "pulselab_analysis").lower().replace(" ", "_")
        return {"content": code or "", "filename": f"{slug}.py"}

    @app.callback(
        Output("download-ipynb", "data"),
        Input("btn-download-ipynb", "n_clicks"),
        Input("btn-quick-export-ipynb", "n_clicks"),
        State("session-id-store", "data"),
        State("input-proj-title", "value"),
        State("input-proj-desc", "value"),
        State("select-exec-mode", "value"),
        State("input-colab-data-dir", "value"),
        State("input-github-url", "value"),
        State("switch-auto-install", "checked"),
        State("switch-mount-drive", "checked"),
        prevent_initial_call=True,
    )
    def download_ipynb_cb(
        _n1,
        _n2,
        session_id: str,
        title: str,
        desc: str,
        exec_mode: str,
        data_dir: str,
        github_url: str,
        auto_install: bool,
        mount_drive: bool,
    ):
        ws = store.get_or_create(session_id)
        project = ws.build_analysis_project(
            title=title or "PulseLab Analysis",
            description=desc or "",
            execution_mode=exec_mode or "colab_drive",
            data_dir=data_dir or "/content/drive/MyDrive/PulseLabData",
            github_repo_url=github_url or "https://github.com/Pavarotty/PulseLab.git",
            auto_install=bool(auto_install),
            mount_drive=bool(mount_drive),
        )
        notebook = pl.emit_colab_notebook(project)
        slug = (title or "pulselab_analysis").lower().replace(" ", "_")
        return {"content": nbformat.writes(notebook), "filename": f"{slug}_colab.ipynb"}
