"""Regression, visual-line, explicit-variable, Google Drive, Batch/Subset scope, and DOM tests for Studio v2.2."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import nbformat
import numpy as np
import pytest
from plotly.utils import PlotlyJSONEncoder

import pulselab as pl
from pulselab.io.gdrive import _resolve_backend, extract_gdrive_id
from pulselab_studio import (
    BLOCK_CATALOG,
    SessionStore,
    StudioSession,
    build_multi_tab_export,
    create_app,
    execute_tab_pipeline,
    parse_line_drag,
    parse_plot_box_selection,
)
from pulselab_studio.layout import (
    list_immediate_subfolders,
    render_center_canvas,
    render_pipeline_list,
    render_settings_inspector,
    render_top_tab_strip,
    render_variables_inspector,
)


def _write_rs_pair(directory: Path, stem: str, waveforms: np.ndarray) -> tuple[Path, Path]:
    num_acq, rec_len = waveforms.shape
    x_stop = -1.456e-07 + rec_len * 8e-10
    header_path = directory / f"{stem}.csv"
    wfm_path = directory / f"{stem}.Wfm.csv"
    header_path.write_text(
        f"Resolution:8e-10:\nRecordLength:{rec_len}:\nBaseUnit:V:\nImpedance:50:\n"
        f"XStart:-1.456e-07:\nXStop:{x_stop}:\nSource:Ch1:\nNumberOfAcquisitions:{num_acq}:\n",
        encoding="utf-8",
    )
    wfm_path.write_text("\r\n".join(f"{v:.8g}" for v in waveforms.ravel()) + "\r\n", encoding="utf-8")
    return header_path, wfm_path


def _to_json_tree(component: Any) -> Any:
    return json.loads(json.dumps(component, cls=PlotlyJSONEncoder))


def _collect_all_ids(node: Any, out: list[str]) -> None:
    if isinstance(node, dict):
        props = node.get("props")
        if isinstance(props, dict) and "id" in props and props["id"] is not None:
            raw_id = props["id"]
            out.append(json.dumps(raw_id, sort_keys=True) if isinstance(raw_id, dict) else str(raw_id))
        for v in node.values():
            _collect_all_ids(v, out)
    elif isinstance(node, list):
        for item in node:
            _collect_all_ids(item, out)


def test_waveform_overlay_title_legend_never_overlap() -> None:
    dt = 8e-10
    t = -100e-9 + np.arange(100, dtype=np.float64) * dt
    meta = pl.AcquisitionMetadata(dt, 100, 25, float(t[0]), float(t[-1] + dt))
    ds = pl.WaveformDataset("demo", t, np.zeros((25, 100), dtype=np.float32), meta)

    # 25 traces -> legend auto-hidden so it never collides with title
    fig_many = pl.plot_waveforms_overlay(ds, max_traces=25)
    assert fig_many.layout.showlegend is False

    # 5 traces -> legend shown cleanly below the x-axis (y < 0)
    fig_few = pl.plot_waveforms_overlay(ds, max_traces=5)
    assert fig_few.layout.showlegend is True
    assert float(fig_few.layout.legend.y) < 0.0


def test_no_duplicate_dom_ids_across_entire_workbench() -> None:
    """Guarantees the duplicate-ID dead-button bug can never recur."""
    app = create_app()
    session = StudioSession(session_id="dom-id-check")
    session.load_demo_multi_run_set()
    tab = session.active_tab
    for btype in BLOCK_CATALOG:
        blk = session.add_block(tab.tab_id, btype)
        if blk.has_range_picker:
            blk.show_inline_picker = True
    execute_tab_pipeline(session, tab.tab_id)

    ids: list[str] = []
    for comp in [
        app.layout,
        render_top_tab_strip(session),
        render_pipeline_list(session, tab),
        render_center_canvas(tab),
        render_settings_inspector(session, tab),
        render_variables_inspector(session, tab),
    ]:
        _collect_all_ids(_to_json_tree(comp), ids)

    assert len(ids) > 200
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    assert not duplicates, f"Duplicate Dash DOM component IDs detected: {duplicates}"


def test_removed_block_is_purged_from_variables_and_exported_code() -> None:
    session = StudioSession(session_id="remove-purge")
    session.load_demo_multi_run_set()
    tab = session.active_tab
    filt_blk = session.add_block(
        tab.tab_id,
        "smoothing_filter",
        params={"filter_type": "lowpass", "cutoff_mhz": 75.0},
        output_var="runs_lp_temp",
    )
    execute_tab_pipeline(session, tab.tab_id)

    assert "runs_lp_temp" in tab.variables
    script_before, _ = build_multi_tab_export(session, [tab.tab_id])
    assert "apply_lowpass_filter" in script_before
    assert "runs_lp_temp" in script_before

    # Remove the block -> must vanish from variables AND exported .py/.ipynb code
    session.remove_block(tab.tab_id, filt_blk.block_id)
    execute_tab_pipeline(session, tab.tab_id)
    assert "runs_lp_temp" not in tab.variables

    script_after, nb_after = build_multi_tab_export(session, [tab.tab_id])
    assert "apply_lowpass_filter" not in script_after
    assert "runs_lp_temp" not in script_after
    assert all("apply_lowpass_filter" not in c.source for c in nb_after.cells)


def test_1d_vertical_horizontal_line_drag_no_snapback_and_scoped_hybrid_lines() -> None:
    session = StudioSession(session_id="lines-test")
    session.load_demo_multi_run_set()
    tab = session.active_tab
    session.set_tab_runs(tab.tab_id, ["LYSO_50.0V"])

    bl_blk = tab.find_first_block("baseline_subtraction")
    wfm_first = tab.find_first_block("waveform_view")
    assert bl_blk is not None and wfm_first is not None

    # Add a second Waveform View LATER in the tab and a Saturation Cut with inline picker
    sat_blk = session.add_block(tab.tab_id, "saturation_cut", params={"min_v": -0.5, "max_v": 4.0, "use_max": True})
    sat_blk.show_inline_picker = True
    bl_blk.show_inline_picker = True
    wfm_later = session.add_block(tab.tab_id, "waveform_view")

    # Select bl_blk -> ONLY wfm_first (immediately adjacent) and bl_blk's inline picker get bl_blk's 2 vertical lines
    tab.selected_block_id = bl_blk.block_id
    execute_tab_pipeline(session, tab.tab_id)

    # 1. Verify 2 vertical 1D lines (not 2D rects) on bl_blk inline picker & immediately adjacent wfm_first
    bl_picker_fig = tab.block_results[bl_blk.block_id].picker_figure
    assert bl_picker_fig is not None
    assert len(bl_picker_fig.layout.shapes) == 2
    assert all(s.type == "line" and s.y0 == 0.0 and s.y1 == 1.0 for s in bl_picker_fig.layout.shapes)
    assert len(tab.block_results[wfm_first.block_id].shape_bindings) == 2
    # Later Waveform View must NOT show baseline lines!
    assert len(tab.block_results[wfm_later.block_id].shape_bindings) == 0

    # 2. Drag vertical line 0 on bl_blk picker -> figure mutates in-place (NO snap-back!), params wait for Apply
    orig_start = bl_blk.params["window_start_ns"]
    edit_x = parse_line_drag(tab, bl_blk.block_id, {"shapes[0].x0": -115.0, "shapes[0].x1": -115.0}, is_picker=True)
    assert edit_x is not None and edit_x.kind == "line_range_x"
    assert np.isclose(bl_picker_fig.layout.shapes[0].x0, -115.0)
    assert bl_blk.params["window_start_ns"] == orig_start  # unchanged until Apply

    session.stage_visual_edit(tab.tab_id, bl_blk.block_id, edit_x)
    session.apply_visual_edit(tab.tab_id, bl_blk.block_id)
    assert np.isclose(bl_blk.params["window_start_ns"], -115.0)

    # 3. Verify 2 horizontal 1D lines on saturation_cut inline picker + drag without snap-back
    sat_picker_fig = tab.block_results[sat_blk.block_id].picker_figure
    assert sat_picker_fig is not None
    assert len(sat_picker_fig.layout.shapes) == 2
    assert all(s.type == "line" and s.x0 == 0.0 and s.x1 == 1.0 for s in sat_picker_fig.layout.shapes)
    edit_y = parse_line_drag(tab, sat_blk.block_id, {"shapes[1].y0": 3.2, "shapes[1].y1": 3.2}, is_picker=True)
    assert edit_y is not None and edit_y.kind == "line_range_y"
    assert np.isclose(sat_picker_fig.layout.shapes[1].y0, 3.2)

    # 4. Verify 2D box select on scatter_view still works with explicit Apply
    scat = session.add_block(tab.tab_id, "scatter_view", params={"scatter_mode": "single_scatter", "run_name": "LYSO_50.0V"})
    execute_tab_pipeline(session, tab.tab_id)
    amps = tab.last_features["LYSO_50.0V"].column("peak_amplitude_v")
    total_before = tab.last_features["LYSO_50.0V"].num_active
    box_edit = parse_plot_box_selection(
        tab,
        scat.block_id,
        {"range": {"x": [float(np.quantile(amps, 0.25)), float(np.quantile(amps, 0.85))], "y": [1.5e-7, 2.5e-7]}},
    )
    assert box_edit is not None and box_edit.kind == "selection_2d"
    session.stage_visual_edit(tab.tab_id, scat.block_id, box_edit)
    session.apply_visual_edit(tab.tab_id, scat.block_id, target_action="cut")
    execute_tab_pipeline(session, tab.tab_id)
    assert 0 < tab.last_features["LYSO_50.0V"].num_active < total_before


def test_explicit_average_waveform_variables_table_and_cross_tab_export() -> None:
    session = StudioSession(session_id="explicit-flow")
    session.load_demo_multi_run_set()

    # Tab 1: SPE calibration + Compute Average Waveform (both pinned!)
    tab1 = session.active_tab
    session.rename_tab(tab1.tab_id, "SPE 50V")
    session.set_tab_runs(tab1.tab_id, ["SiPM_SPE_50.0V"])
    avg_blk = session.add_block(tab1.tab_id, "compute_average_waveform", output_var="avg_spe", pin_output=True)
    session.add_block(tab1.tab_id, "waveform_view", input_var="avg_spe", params={"view_mode": "average"})
    spe_blk = session.add_block(
        tab1.tab_id,
        "single_cell_calibration",
        output_var="calib_spe_50v",
        pin_output=True,
        params={"run_name": "SiPM_SPE_50.0V", "mode": "peaks_linear", "num_peaks": 4},
    )
    execute_tab_pipeline(session, tab1.tab_id)

    assert "avg_spe" in tab1.variables and tab1.variables["avg_spe"].kind == "average_waveforms"
    assert len(tab1.variables["avg_spe"].table_rows) == 1
    assert "calib_spe_50v" in session.shared_artifacts
    assert np.isclose(session.shared_artifacts["calib_spe_50v"].value.single_cell_value, 2.5e-10, rtol=0.06, atol=0.0)
    assert tab1.block_results[spe_blk.block_id].figure is not None
    assert "avg_spe" in session.shared_artifacts

    # Tab 2: LYSO Light Yield consuming calib_spe_50v from Tab 1
    tab2 = session.create_tab(title="LYSO Analysis", selected_runs=["LYSO_50.0V", "LYSO_51.0V"])
    session.add_block(tab2.tab_id, "baseline_subtraction")
    session.add_block(tab2.tab_id, "extract_features")
    ly_blk = session.add_block(
        tab2.tab_id,
        "light_yield",
        params={
            "run_name": "LYSO_50.0V",
            "calib_name": "calib_spe_50v",
            "energy_kev": 511.0,
            "pde": 0.40,
            "use_pde": True,
            "fit_min": 1.6e-7,
            "fit_max": 2.4e-7,
            "with_linear_bg": False,
        },
    )
    execute_tab_pipeline(session, tab2.tab_id)
    ly_res = tab2.block_results[ly_blk.block_id].metadata["light_yield"]
    assert np.isclose(ly_res.photoelectrons, 800.0, rtol=0.08)

    # Dependency check: Tab 2 alone fails; Tab 2 before Tab 1 fails; [Tab 1, Tab 2] passes
    val_missing = session.validate_export_selection([tab2.tab_id])
    assert not val_missing.valid and tab1.tab_id in val_missing.missing_dependencies[tab2.tab_id]

    session.move_tab(tab2.tab_id, -1)
    assert not session.validate_export_selection([tab1.tab_id, tab2.tab_id]).valid
    session.move_tab(tab2.tab_id, +1)

    val_ok = session.validate_export_selection([tab1.tab_id, tab2.tab_id])
    assert val_ok.valid
    script, nb = build_multi_tab_export(session, val_ok.ordered_tab_ids, title="Lab Notebook")
    compile(script, "<studio_v2_1_export>", "exec")
    assert "compute_multi_run_average_waveforms" in script
    assert "calib_spe_50v" in script
    nbformat.validate(nb)


def test_folder_load_custom_fit_and_dash_wsgi_smoke(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    t = -145.6e-9 + np.arange(300, dtype=np.float64) * 8e-10
    pulse = np.where(t >= 0.0, np.exp(-t / 25e-9), 0.0)
    w1 = (0.02 * pulse[np.newaxis, :] + rng.normal(0.0, 0.0005, size=(12, 300))).astype(np.float32)
    w2 = (0.04 * pulse[np.newaxis, :] + rng.normal(0.0, 0.0005, size=(12, 300))).astype(np.float32)
    _write_rs_pair(tmp_path, "run_a", w1)
    _write_rs_pair(tmp_path, "run_b", w2)

    store = SessionStore()
    session = store.get_or_create("folder-smoke")
    assert session.load_folder(tmp_path) == ["run_a", "run_b"]

    tab = session.active_tab
    avg_blk = session.add_block(tab.tab_id, "compute_average_waveform", output_var="avg_runs")
    fit_blk = session.add_block(
        tab.tab_id,
        "curve_fit",
        input_var="avg_runs",
        params={
            "run_name": "run_b",
            "model_choice": "custom",
            "fit_min": 0.0,
            "fit_max": 40.0,
            "custom_code": "def exp_decay(t, amp, tau):\n    return amp * np.exp(-t / tau)",
            "initial_guess": "amp=0.04, tau=2.5e-8",
        },
    )
    execute_tab_pipeline(session, tab.tab_id)
    assert avg_blk.output_var in tab.variables
    fit_res = tab.block_results[fit_blk.block_id].metadata["fit_result"]
    assert np.isclose(fit_res.parameters["tau"], 25e-9, rtol=0.15, atol=0.0)

    # All 15 block settings + Variables table + Dash WSGI endpoints
    app = create_app(default_data_dir=str(tmp_path))
    client = app.server.test_client()
    assert client.get("/").status_code == 200
    assert client.get("/_dash-layout").status_code == 200
    r_deps = client.get("/_dash-dependencies")
    assert r_deps.status_code == 200
    assert len(r_deps.get_json()) >= 15


def test_gdrive_url_parsing_backend_resolution_and_mocked_rclone_sync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert (
        extract_gdrive_id("https://drive.google.com/drive/folders/1AbCdEfGhIjKlMnOpQrStUvWx?usp=sharing")
        == "1AbCdEfGhIjKlMnOpQrStUvWx"
    )
    assert extract_gdrive_id("https://drive.google.com/file/d/9ZzYyXxWwVvUuTtSsRrQq/view") == "9ZzYyXxWwVvUuTtSsRrQq"
    assert extract_gdrive_id("gdrive:PulseLabData/bias_scan") is None

    assert _resolve_backend("gdrive:PulseLabData/bias_scan", "auto", None) == "rclone"
    assert _resolve_backend("https://drive.google.com/drive/folders/1AbCdEfGhIjKlMnOpQrStUvWx", "auto", None) == "gdown"
    fake_creds = tmp_path / "credentials.json"
    fake_creds.write_text("{}", encoding="utf-8")
    assert (
        _resolve_backend("https://drive.google.com/drive/folders/1AbCdEfGhIjKlMnOpQrStUvWx", "auto", fake_creds)
        == "api"
    )

    # Mock rclone copy so it writes two oscilloscope runs into the cache destination
    rng = np.random.default_rng(7)
    t = -145.6e-9 + np.arange(200, dtype=np.float64) * 8e-10
    pulse = np.where(t >= 0.0, np.exp(-t / 20e-9), 0.0)
    w1 = (0.05 * pulse[np.newaxis, :] + rng.normal(0.0, 0.001, size=(10, 200))).astype(np.float32)
    w2 = (0.10 * pulse[np.newaxis, :] + rng.normal(0.0, 0.001, size=(10, 200))).astype(np.float32)

    monkeypatch.setattr("pulselab.io.gdrive.shutil.which", lambda name: "/usr/bin/rclone" if name == "rclone" else None)

    def _fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[:2] == ["rclone", "listremotes"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="gdrive:\nlab_drive:\n", stderr="")
        if cmd[:2] == ["rclone", "copy"]:
            dest = Path(cmd[3])
            dest.mkdir(parents=True, exist_ok=True)
            _write_rs_pair(dest, "drive_run_1", w1)
            _write_rs_pair(dest, "drive_run_2", w2)
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="unexpected command")

    monkeypatch.setattr("pulselab.io.gdrive.subprocess.run", _fake_run)
    assert pl.list_rclone_remotes() == ["gdrive:", "lab_drive:"]

    cache_target = tmp_path / "gdrive_cache"
    session = StudioSession(session_id="gdrive-test")
    local_dir, loaded_names = session.sync_and_load_gdrive(
        source="gdrive:PulseLabData/bias_scan",
        cache_dir=cache_target,
        backend="auto",
    )
    assert local_dir == cache_target
    assert loaded_names == ["drive_run_1", "drive_run_2"]
    assert session.suggested_colab_data_dir == "/content/drive/MyDrive/PulseLabData/bias_scan"
    assert "drive_run_1" in session.raw_runs and "drive_run_2" in session.raw_runs


def test_batch_vs_subset_scope_execution_and_codegen() -> None:
    session = StudioSession(session_id="scope-test")
    session.load_demo_multi_run_set()
    tab = session.create_tab(title="Scope Check", starter_blocks=False)

    bl_blk = session.add_block(tab.tab_id, "baseline_subtraction", output_var="runs_bl")
    feat_blk = session.add_block(tab.tab_id, "extract_features", input_var="runs_bl", output_var="feats_sub")
    feat_blk.scope_mode = "subset"
    feat_blk.target_runs = ["LYSO_50.0V", "LYSO_52.0V"]

    avg_blk = session.add_block(tab.tab_id, "compute_average_waveform", input_var="runs_bl", output_var="avg_one")
    avg_blk.scope_mode = "subset"
    avg_blk.target_runs = ["LYSO_51.0V"]

    execute_tab_pipeline(session, tab.tab_id)

    # Batch baseline processed all 4 runs
    assert tab.resolved_scopes[bl_blk.block_id][0] == "BATCH (4 runs)"
    assert len(tab.variables["runs_bl"].value) == 4

    # Subset feature extraction processed ONLY the 2 chosen runs
    assert tab.resolved_scopes[feat_blk.block_id][0] == "SUBSET (2/4 runs)"
    assert tab.variables["feats_sub"].value.names == ["LYSO_50.0V", "LYSO_52.0V"]

    # Subset average waveform with 1 run gets explicit SINGLE RUN label
    assert tab.resolved_scopes[avg_blk.block_id][0] == "SINGLE RUN: LYSO_51.0V"
    assert list(tab.variables["avg_one"].value.keys()) == ["LYSO_51.0V"]

    # Exported Python & Colab notebook preserve explicit subset slicing
    script, nb = build_multi_tab_export(session, [tab.tab_id], title="Subset Scope Export")
    compile(script, "<studio_scope_export>", "exec")
    assert "LYSO_50.0V" in script and "LYSO_52.0V" in script and "LYSO_51.0V" in script
    assert "_sub_" in script
    nbformat.validate(nb)


def test_multi_run_inline_visual_picker_compare_all_and_specific_run() -> None:
    session = StudioSession(session_id="picker-multi-run")
    session.load_demo_multi_run_set()
    tab = session.active_tab
    bl_blk = tab.find_first_block("baseline_subtraction")
    assert bl_blk is not None
    bl_blk.show_inline_picker = True
    bl_blk.picker_run = "__COMPARE_AVG__"
    execute_tab_pipeline(session, tab.tab_id)

    # Compare All mode shows 4 run average curves + 2 vertical draggable lines
    fig_compare = tab.block_results[bl_blk.block_id].picker_figure
    assert fig_compare is not None
    assert len(fig_compare.data) == 4
    assert len(fig_compare.layout.shapes) == 2
    assert all(s.type == "line" and s.y0 == 0.0 and s.y1 == 1.0 for s in fig_compare.layout.shapes)

    # Switching inline picker to a specific run plots that run's traces + 2 vertical draggable lines
    bl_blk.picker_run = "LYSO_51.0V"
    execute_tab_pipeline(session, tab.tab_id)
    fig_single = tab.block_results[bl_blk.block_id].picker_figure
    assert fig_single is not None
    assert "LYSO_51.0V" in str(fig_single.layout.title.text)
    assert len(fig_single.data) > 4
    assert len(fig_single.layout.shapes) == 2

    # Dragging line 0 updates in-place with zero snap-back
    edit = parse_line_drag(tab, bl_blk.block_id, {"shapes[0].x0": -125.0, "shapes[0].x1": -125.0}, is_picker=True)
    assert edit is not None
    assert np.isclose(fig_single.layout.shapes[0].x0, -125.0)


def test_sliders_never_overlap_labels_and_all_15_inspectors_valid() -> None:
    """Ensure no Slider/RangeSlider sets labelAlwaysOn=True and all 15 block Settings serialize cleanly."""
    session = StudioSession(session_id="inspector-audit")
    session.load_demo_multi_run_set()
    tab = session.active_tab

    blocks = []
    for btype in BLOCK_CATALOG:
        blk = session.add_block(tab.tab_id, btype)
        blocks.append(blk)
    execute_tab_pipeline(session, tab.tab_id)

    slider_count = 0
    for blk in blocks:
        tab.selected_block_id = blk.block_id
        # Test default scope mode
        tree = _to_json_tree(render_settings_inspector(session, tab))
        bad: list[str] = []
        found_sliders: list[str] = []

        def _count_and_check(node: Any) -> None:
            if isinstance(node, dict):
                comp_type = node.get("type")
                props = node.get("props")
                if comp_type in ("Slider", "RangeSlider") and isinstance(props, dict):
                    found_sliders.append(str(props.get("id")))
                    if props.get("labelAlwaysOn") is True:
                        bad.append(str(props.get("id")))
                for v in node.values():
                    _count_and_check(v)
            elif isinstance(node, list):
                for item in node:
                    _count_and_check(item)

        _count_and_check(tree)
        slider_count += len(found_sliders)
        assert not bad, f"Sliders with labelAlwaysOn=True in {blk.block_type}: {bad}"
        ids: list[str] = []
        _collect_all_ids(tree, ids)
        assert len(ids) == len(set(ids)), f"Duplicate IDs in Settings inspector for {blk.block_type}"

        # Also test subset scope mode when supported
        if blk.supports_batch:
            blk.scope_mode = "subset"
            tree_sub = _to_json_tree(render_settings_inspector(session, tab))
            ids_sub: list[str] = []
            _collect_all_ids(tree_sub, ids_sub)
            assert len(ids_sub) == len(set(ids_sub)), f"Duplicate IDs in Subset Settings for {blk.block_type}"
            assert any("__target_runs__" in i for i in ids_sub)
            blk.scope_mode = "batch"

    assert slider_count >= 12, f"Expected >= 12 audited sliders across catalog, saw {slider_count}"

    # Prominent central Code & Export button and modal exist in root layout
    app = create_app()
    root_tree = _to_json_tree(app.layout)
    root_ids: list[str] = []
    _collect_all_ids(root_tree, root_ids)
    assert "btn-open-export-modal" in root_ids
    assert "modal-code-export" in root_ids
    assert "btn-sync-gdrive" in root_ids
    assert "btn-folder-up" in root_ids
    assert "select-subfolder" in root_ids

    # Decluttered UI checks (Screenshots 1-4):
    # 1. No intrusive yellow/orange "Single-Run operation:" alert in Settings
    wfm_blk = next(b for b in blocks if b.block_type == "waveform_view")
    tab.selected_block_id = wfm_blk.block_id
    wfm_insp_str = json.dumps(_to_json_tree(render_settings_inspector(session, tab)))
    assert "Single-Run operation:" not in wfm_insp_str

    # 2. No superfluous scope explanation paragraph in Batch Settings
    bl_blk = next(b for b in blocks if b.block_type == "baseline_subtraction")
    tab.selected_block_id = bl_blk.block_id
    bl_insp_str = json.dumps(_to_json_tree(render_settings_inspector(session, tab)))
    assert "Batch runs on every run in the input" not in bl_insp_str

    # 3. Add Block buttons use right-aligned "B" / "S" badges instead of "[Batch]" / "[Single]" in label
    root_str = json.dumps(root_tree)
    assert "[Batch]" not in root_str and "[Single]" not in root_str

    # 4. Inline picker dropdown shows clean run names without "Run overlay:" prefix
    bl_blk.show_inline_picker = True
    execute_tab_pipeline(session, tab.tab_id)
    canvas_str = json.dumps(_to_json_tree(render_center_canvas(tab)))
    assert "Run overlay:" not in canvas_str


def test_variable_rename_persists_propagates_and_never_reverts() -> None:
    session = StudioSession(session_id="rename-test")
    session.load_demo_multi_run_set()
    tab = session.active_tab
    ef_blk = tab.find_first_block("extract_features")
    hist_blk = tab.find_first_block("histogram_view")
    assert ef_blk is not None and hist_blk is not None

    execute_tab_pipeline(session, tab.tab_id)
    orig_name = ef_blk.output_var
    hist_blk.input_var = orig_name
    orig_ver = tab.variables[orig_name].version_id

    # Rename via instant rename helper -> persists, propagates to downstream input_var, keeps version_id (0 recompute!)
    assert session.rename_block_output_var(tab.tab_id, ef_blk.block_id, "area_sc")
    execute_tab_pipeline(session, tab.tab_id)

    assert ef_blk.output_var == "area_sc"
    assert hist_blk.input_var == "area_sc"
    assert "area_sc" in tab.variables and orig_name not in tab.variables
    assert tab.variables["area_sc"].version_id == orig_ver

    # Re-rendering Settings inspector still shows "area_sc" (never reverts!)
    tab.selected_block_id = ef_blk.block_id
    insp_str = json.dumps(_to_json_tree(render_settings_inspector(session, tab)))
    assert '"area_sc"' in insp_str


def test_histogram_fit_range_inserts_immediately_after_clicked_histogram_with_its_input() -> None:
    session = StudioSession(session_id="fit-placement-test")
    session.load_demo_multi_run_set()
    tab = session.create_tab(title="Two Histograms", starter_blocks=False)

    bl = session.add_block(tab.tab_id, "baseline_subtraction", output_var="runs_bl")
    ef1 = session.add_block(tab.tab_id, "extract_features", input_var="runs_bl", output_var="area_sc")
    ef1.scope_mode = "subset"
    ef1.target_runs = ["SiPM_SPE_50.0V"]
    hist1 = session.add_block(
        tab.tab_id,
        "histogram_view",
        input_var="area_sc",
        params={"dist_mode": "multi_hist", "metric": "peak_amplitude_v"},
    )
    ef2 = session.add_block(tab.tab_id, "extract_features", input_var="runs_bl", output_var="features_lyso")
    ef2.scope_mode = "subset"
    ef2.target_runs = ["LYSO_50.0V"]
    hist2 = session.add_block(
        tab.tab_id,
        "histogram_view",
        input_var="features_lyso",
        params={"dist_mode": "multi_hist", "metric": "area_vs"},
    )
    existing_bottom_fit = session.add_block(tab.tab_id, "curve_fit", input_var="features_lyso")
    execute_tab_pipeline(session, tab.tab_id)
    assert bl.output_var == "runs_bl" and hist2.input_var == "features_lyso"

    # Select range on FIRST histogram (hist1, peak_amplitude_v on SiPM_SPE_50.0V) and click Fit Range
    amps = tab.variables["area_sc"].value["SiPM_SPE_50.0V"].column("peak_amplitude_v")
    edit = parse_plot_box_selection(
        tab,
        hist1.block_id,
        {"range": {"x": [float(np.quantile(amps, 0.1)), float(np.quantile(amps, 0.9))]}},
    )
    assert edit is not None
    session.stage_visual_edit(tab.tab_id, hist1.block_id, edit)
    session.apply_visual_edit(tab.tab_id, hist1.block_id, target_action="fit_range")
    execute_tab_pipeline(session, tab.tab_id)

    # New curve_fit MUST be placed IMMEDIATELY after hist1 (NOT overwrite existing_bottom_fit at the bottom!)
    h1_idx = tab.block_index(hist1.block_id)
    inserted_fit = tab.blocks[h1_idx + 1]
    assert inserted_fit.block_type == "curve_fit"
    assert inserted_fit.block_id != existing_bottom_fit.block_id
    assert inserted_fit.input_var == "area_sc"
    assert inserted_fit.params["metric"] == "peak_amplitude_v"
    assert inserted_fit.params["run_name"] == "SiPM_SPE_50.0V"
    assert inserted_fit.last_error is None


def test_incremental_pipeline_cache_and_readonly_fuse_helpers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = StudioSession(session_id="cache-fuse-test")
    session.load_demo_multi_run_set()
    tab = session.active_tab
    bl_blk = tab.find_first_block("baseline_subtraction")
    ef_blk = tab.find_first_block("extract_features")
    hist_blk = tab.find_first_block("histogram_view")
    assert bl_blk is not None and ef_blk is not None and hist_blk is not None

    execute_tab_pipeline(session, tab.tab_id)
    bl_ver_1 = tab.variables[bl_blk.output_var].version_id
    ef_ver_1 = tab.variables[ef_blk.output_var].version_id

    # Change ONLY downstream histogram metric -> upstream baseline & features MUST hit cache (same version_id!)
    hist_blk.params["metric"] = "peak_amplitude_v"
    execute_tab_pipeline(session, tab.tab_id)
    assert tab.variables[bl_blk.output_var].version_id == bl_ver_1
    assert tab.variables[ef_blk.output_var].version_id == ef_ver_1

    # Toggle inline picker on baseline -> baseline math output MUST hit cache!
    bl_blk.show_inline_picker = True
    execute_tab_pipeline(session, tab.tab_id)
    assert tab.variables[bl_blk.output_var].version_id == bl_ver_1
    assert tab.block_results[bl_blk.block_id].picker_figure is not None

    # Subfolder navigator (non-recursive) + Colab path mapping for mounted ~/gdriveuni/...
    mount_root = tmp_path / "gdriveuni" / "Exp2026"
    (mount_root / "RunA").mkdir(parents=True)
    (mount_root / "RunB").mkdir(parents=True)
    (mount_root / ".hidden").mkdir(parents=True)
    subs = list_immediate_subfolders(mount_root)
    assert [s["label"] for s in subs] == ["RunA", "RunB"]
    assert StudioSession._detect_drive_mount_subpath(mount_root) == "Exp2026"

    # Read-only mount fallback for save_run_cache -> falls back cleanly to ~/.cache/pulselab/npz/...
    real_save = pl.save_dataset_cache
    ro_dir = tmp_path / "readonly_mount" / "cache"

    def _ro_once(ds: pl.WaveformDataset, out_path: Path) -> Path:
        if str(out_path).startswith(str(ro_dir)):
            raise OSError(30, "Read-only file system")
        return real_save(ds, tmp_path / "fallback_npz" / out_path.name)

    monkeypatch.setattr("pulselab.save_dataset_cache", _ro_once)
    saved = session.save_run_cache("LYSO_50.0V", ro_dir)
    assert saved.exists() and saved.name == "LYSO_50.0V.npz"
