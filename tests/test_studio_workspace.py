"""Comprehensive test suite for PulseLab Studio v3.1 and core I/O / selection / plotting helpers."""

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
    COMPUTE_PRESETS,
    SessionStore,
    StudioSession,
    build_multi_tab_export,
    create_app,
    execute_tab_pipeline,
    load_project_bytes,
    load_project_file,
    parse_line_drag,
    parse_metadata_from_run_name,
    parse_plot_box_selection,
    reimport_project_data,
    save_project_file,
    serialize_session_to_project_bytes,
)
from pulselab_studio.layout import (
    list_immediate_subfolders,
    render_center_canvas,
    render_loaded_data_panel,
    render_pipeline_list,
    render_settings_inspector,
    render_settings_status_bar,
    render_top_tab_strip,
    render_variables_inspector,
    sort_table_rows,
)
from pulselab_studio.pipeline import compute_settings_status


# ---------------------------------------------------------------------------
# Local synthetic test fixtures (Studio itself contains ZERO demo code!)
# ---------------------------------------------------------------------------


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


def _populate_lab_runs(session: StudioSession, seed: int = 42) -> list[str]:
    """Populate a session with 4 synthetic lab runs (1 SPE + 3 temperature/bias crystal runs)."""
    rng = np.random.default_rng(seed)
    dt = 8e-10
    n_samples = 500
    t = -145.6e-9 + np.arange(n_samples, dtype=np.float64) * dt

    tau_rise = 4.0e-9
    tau_decay = 40.0e-9
    raw_shape = np.where(t >= 0.0, np.exp(-t / tau_decay) - np.exp(-t / tau_rise), 0.0)
    unit_pulse = raw_shape / np.max(raw_shape)
    gate_mask = (t >= -10e-9) & (t <= 200e-9)
    trapezoid_fn = getattr(np, "trapezoid", None) or np.trapz
    unit_area = float(trapezoid_fn(unit_pulse[gate_mask], x=t[gate_mask]))

    added: list[str] = []

    # 1. Single-cell SPE run
    spe_counts = [(0, 150), (1, 210), (2, 150), (3, 90)]
    true_cell_area = 2.5e-10
    spe_amp_per_pe = true_cell_area / unit_area
    spe_amps = np.concatenate(
        [rng.normal(k * spe_amp_per_pe, 0.14 * spe_amp_per_pe, size=n) for k, n in spe_counts]
    )
    rng.shuffle(spe_amps)
    spe_v = (
        -0.0012
        + spe_amps[:, np.newaxis] * unit_pulse[np.newaxis, :]
        + rng.normal(0.0, 0.00025, size=(len(spe_amps), n_samples))
    ).astype(np.float32)
    spe_meta = pl.AcquisitionMetadata(dt, n_samples, len(spe_amps), float(t[0]), float(t[-1] + dt), 50.0)
    session.raw_runs.add(pl.WaveformDataset("SiPM_SPE_50.0V", t, spe_v, spe_meta), name="SiPM_SPE_50.0V")
    added.append("SiPM_SPE_50.0V")

    # 2. Three crystal runs mimicking a real T/bias scan (e.g. 50V/1000Ohm, 51V/1050Ohm, 52V/1100Ohm)
    for label, gain_factor, offset_v in [
        ("CTC_50.0V_1000Ohm", 1.00, -0.0015),
        ("CTC_51.0V_1050Ohm", 1.20, -0.0018),
        ("CTC_52.0V_1100Ohm", 1.40, -0.0020),
    ]:
        pe_photopeak = rng.normal(800.0 * gain_factor, 40.0 * gain_factor, size=360)
        pe_compton = rng.uniform(180.0 * gain_factor, 600.0 * gain_factor, size=140)
        all_pe = np.concatenate([pe_photopeak, pe_compton])
        rng.shuffle(all_pe)

        amps = (all_pe * true_cell_area) / unit_area
        voltages = (
            offset_v
            + amps[:, np.newaxis] * unit_pulse[np.newaxis, :]
            + rng.normal(0.0, 0.0015, size=(len(amps), n_samples))
        ).astype(np.float32)
        meta = pl.AcquisitionMetadata(dt, n_samples, len(amps), float(t[0]), float(t[-1] + dt), 50.0)
        session.raw_runs.add(pl.WaveformDataset(label, t, voltages, meta), name=label)
        added.append(label)

    session.raw_version += 1
    session.auto_parse_run_metadata(added)
    return added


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


# ---------------------------------------------------------------------------
# 1. Core v3 Helpers & Demo Removal / Ordering Audits
# ---------------------------------------------------------------------------


def test_core_filter_waveforms_by_window_invert_and_plot_xy_fit() -> None:
    dt = 1e-9
    t = np.arange(-50, 150, dtype=np.float64) * dt
    wfms = np.zeros((4, len(t)), dtype=np.float32)
    wfms[0, 60:90] = 0.2   # normal pulse
    wfms[1, 60:90] = 1.5   # saturated pulse
    wfms[2, 10:20] = 0.8   # pre-trigger spike
    wfms[3, 60:90] = 0.05  # tiny pulse
    meta = pl.AcquisitionMetadata(dt, len(t), 4, float(t[0]), float(t[-1] + dt))
    ds = pl.WaveformDataset("cut_core", t, wfms, meta)

    # Anti-saturation (all samples <= 1.0 V)
    m_nosat = pl.filter_waveforms_by_window(ds, max_voltage_v=1.0, rule="all", invert=False)
    assert m_nosat.tolist() == [True, False, True, True]

    # Exclude pre-trigger spikes inside [-45, -20] ns
    m_clean_pre = pl.filter_waveforms_by_window(
        ds, max_voltage_v=0.3, time_window_s=(-45e-9, -20e-9), rule="all", invert=False
    )
    assert m_clean_pre.tolist() == [True, True, False, True]

    # Trigger cut (any sample >= 0.15 V inside signal window [0, 60] ns)
    m_trig = pl.filter_waveforms_by_window(
        ds, min_voltage_v=0.15, time_window_s=(0.0, 60e-9), rule="any", invert=False
    )
    assert m_trig.tolist() == [True, True, False, False]

    # Invert=True flips condition
    m_inv = pl.filter_waveforms_by_window(
        ds, min_voltage_v=0.15, time_window_s=(0.0, 60e-9), rule="any", invert=True
    )
    assert m_inv.tolist() == [False, False, True, True]

    # plot_xy_fit with error bars and linear fit
    x = np.array([10.0, 20.0, 30.0, 40.0])
    y = 2.5 * x + 1.0
    y_err = np.array([0.5, 0.5, 0.5, 0.5])
    fit = pl.fit_function(x, y, pl.linear_model, initial_guess={"slope": 2.0, "intercept": 0.0}, sigma=y_err)
    fig = pl.plot_xy_fit(x, y, fit_result=fit, y_err=y_err, x_label="T [C]", y_label="Area")
    assert len(fig.data) == 2
    assert np.isclose(fit.parameters["slope"], 2.5, rtol=1e-4)


def test_zero_demo_references_clean_empty_start_and_processing_order() -> None:
    import pulselab_studio as studio_pkg

    assert not hasattr(studio_pkg, "build_demo_multi_run_collection")
    session = StudioSession(session_id="clean-start")
    assert not hasattr(session, "load_demo_multi_run_set")
    # Fresh tab starts cleanly empty (no demo starter pipeline!)
    assert session.active_tab.blocks == []

    # Baseline Subtraction MUST precede Invert Polarity in Processing
    proc_keys = [k for k, spec in BLOCK_CATALOG.items() if spec["category"] == "Processing"]
    assert proc_keys[0] == "baseline_subtraction"
    assert proc_keys[1] == "invert_polarity"
    assert "saturation_cut" not in BLOCK_CATALOG
    assert "visual_cut" in BLOCK_CATALOG
    assert "output_view" in BLOCK_CATALOG
    assert "section_note" in BLOCK_CATALOG
    assert BLOCK_CATALOG["curve_fit"]["label"] == "Fit Function"

    # Root layout has ZERO demo buttons and ZERO 'heavy' wording
    app = create_app()
    root_str = json.dumps(_to_json_tree(app.layout))
    assert "btn-load-demo" not in root_str
    assert "Load Demo" not in root_str
    assert "Heavy" not in root_str and "heavy" not in root_str
    assert "Apply Settings" in root_str
    assert "settings-status-indicator" in root_str
    assert "loaded-data-panel" in root_str


def test_waveform_overlay_title_legend_never_overlap() -> None:
    dt = 8e-10
    t = -100e-9 + np.arange(100, dtype=np.float64) * dt
    meta = pl.AcquisitionMetadata(dt, 100, 25, float(t[0]), float(t[-1] + dt))
    ds = pl.WaveformDataset("wfm_check", t, np.zeros((25, 100), dtype=np.float32), meta)

    fig_many = pl.plot_waveforms_overlay(ds, max_traces=25)
    assert fig_many.layout.showlegend is False
    fig_few = pl.plot_waveforms_overlay(ds, max_traces=5)
    assert fig_few.layout.showlegend is True
    assert float(fig_few.layout.legend.y) < 0.0


# ---------------------------------------------------------------------------
# 2. Run Metadata, Foolproof Settings Indicator, & Section Note Markdown Export
# ---------------------------------------------------------------------------


def test_run_metadata_auto_parse_custom_columns_and_loaded_data_menu() -> None:
    parsed = parse_metadata_from_run_name("CTC_52.9V_1001Ohm_25.5C_SC")
    assert np.isclose(parsed["voltage_v"], 52.9)
    assert np.isclose(parsed["resistance_ohm"], 1001.0)
    assert np.isclose(parsed["temperature_c"], 25.5)

    session = StudioSession(session_id="meta-test")
    _populate_lab_runs(session)
    assert "voltage_v" in session.run_metadata_columns
    assert "resistance_ohm" in session.run_metadata_columns
    assert np.isclose(session.run_metadata["CTC_51.0V_1050Ohm"]["resistance_ohm"], 1050.0)

    col = session.add_metadata_column("Temperature C")
    assert col == "temperature_c"
    session.set_run_metadata_value("CTC_50.0V_1000Ohm", col, "0.0")
    session.set_run_metadata_value("CTC_51.0V_1050Ohm", col, "12.8")
    session.set_run_metadata_value("CTC_52.0V_1100Ohm", col, "25.7")
    assert np.isclose(session.run_metadata["CTC_52.0V_1100Ohm"]["temperature_c"], 25.7)

    panel_str = json.dumps(_to_json_tree(render_loaded_data_panel(session, session.active_tab)))
    assert "CTC_50.0V_1000Ohm" in panel_str
    assert "temperature_c" in panel_str
    assert "Loaded Data" in panel_str


def test_foolproof_settings_status_indicator_and_section_note_export() -> None:
    session = StudioSession(session_id="status-note-test")
    _populate_lab_runs(session)
    tab = session.active_tab

    note = session.add_block(
        tab.tab_id,
        "section_note",
        params={"title": "Step 1: Pre-processing", "text": "Subtract baseline before feature extraction."},
    )
    bl = session.add_block(tab.tab_id, "baseline_subtraction", output_var="runs_bl")
    execute_tab_pipeline(session, tab.tab_id)

    # 1. Exact synced state when draft matches committed params
    st, col, msg = compute_settings_status(
        tab, bl, draft_controls=[("range:window_start_ns:window_end_ns", [bl.params["window_start_ns"], bl.params["window_end_ns"]])]
    )
    assert st == "synced" and col == "teal" and "applied" in msg.lower()

    # 2. Moving slider immediately marks dirty (Unapplied settings)
    st_d, col_d, _ = compute_settings_status(
        tab, bl, draft_controls=[("range:window_start_ns:window_end_ns", [-110.0, -20.0])]
    )
    assert st_d == "dirty" and col_d == "orange"

    # 3. Moving slider BACK to committed value immediately returns synced!
    st_b, col_b, _ = compute_settings_status(
        tab, bl, draft_controls=[("range:window_start_ns:window_end_ns", [bl.params["window_start_ns"], bl.params["window_end_ns"]])]
    )
    assert st_b == "synced" and col_b == "teal"

    # 4. Block error immediately marks red Error
    bl.last_error = "Test failure"
    st_e, col_e, msg_e = compute_settings_status(tab, bl)
    assert st_e == "error" and col_e == "red" and "Test failure" in msg_e
    bl.last_error = None

    # Compact status bar renders cleanly
    bar_str = json.dumps(_to_json_tree(render_settings_status_bar("synced", "teal", "All settings applied")))
    assert "All settings applied" in bar_str

    # 5. Section / Note exports as true Markdown cell in .ipynb and comment in .py
    script, nb = build_multi_tab_export(session, [tab.tab_id], title="Note Export")
    compile(script, "<note_export>", "exec")
    assert "# %% [markdown]" in script
    assert "Step 1: Pre-processing" in script
    md_cells = [c for c in nb.cells if c.cell_type == "markdown"]
    assert any("Step 1: Pre-processing" in c.source and "Subtract baseline" in c.source for c in md_cells)
    nbformat.validate(nb)
    assert note.block_id in [b.block_id for b in tab.blocks]


# ---------------------------------------------------------------------------
# 3. Unified Adaptive Visual Cut (Waveforms, Features + Synced Runs, Avg, Empty-Run Drop)
# ---------------------------------------------------------------------------


def test_unified_visual_cut_adaptive_keep_exclude_empty_drop_and_after_plot_placement() -> None:
    session = StudioSession(session_id="vcut-test")
    _populate_lab_runs(session)
    tab = session.active_tab

    bl = session.add_block(tab.tab_id, "baseline_subtraction", output_var="runs_bl")
    # 1. Waveform Visual Cut (Peak mode + V max line) with Keep Inside
    wcut = session.add_block(
        tab.tab_id,
        "visual_cut",
        input_var="runs_bl",
        output_var="runs_clean",
        params={"cut_mode": "peak", "use_y_min": False, "use_y_max": True, "y_max": 20.0, "keep_inside": True},
    )
    wcut.show_inline_picker = True
    ef = session.add_block(tab.tab_id, "extract_features", input_var="runs_clean", output_var="feats")
    hist = session.add_block(tab.tab_id, "histogram_view", input_var="feats", params={"metric": "area_vs"})
    execute_tab_pipeline(session, tab.tab_id)

    assert wcut.last_error is None
    assert tab.block_results[wcut.block_id].picker_figure is not None
    # 1 shaded zone rect + 1 enabled V max line = 2 shapes, 1 draggable binding
    assert len(tab.block_results[wcut.block_id].picker_figure.layout.shapes) == 2
    assert len(tab.block_results[wcut.block_id].picker_shape_bindings) == 1
    assert bl.output_var in tab.variables and ef.output_var in tab.variables

    # 2. Drag range on Histogram covering ONLY high-area crystal runs (so low-area SiPM_SPE_50.0V becomes EMPTY -> auto-dropped!)
    edit = parse_plot_box_selection(tab, hist.block_id, {"range": {"x": [1.5e-7, 4.0e-7]}})
    assert edit is not None
    session.stage_visual_edit(tab.tab_id, hist.block_id, edit)
    session.apply_visual_edit(tab.tab_id, hist.block_id, target_action="cut")
    execute_tab_pipeline(session, tab.tab_id)

    # Inserted Visual Cut MUST be IMMEDIATELY AFTER hist (idx + 1)!
    h_idx = tab.block_index(hist.block_id)
    fcut = tab.blocks[h_idx + 1]
    assert fcut.block_type == "visual_cut"
    assert fcut.last_error is None
    cut_fc = tab.variables[fcut.output_var].value
    # SiPM_SPE_50.0V had area ~1e-9 << 1.5e-7, so 0 events passed -> MUST be dropped!
    assert "SiPM_SPE_50.0V" not in cut_fc.names
    assert "CTC_50.0V_1000Ohm" in cut_fc.names
    assert "dropped empty" in fcut.last_operation_desc

    # Companion synced masked RunCollection (`<out>_runs`) MUST exist and also drop the empty run!
    synced_runs_name = f"{fcut.output_var}_runs"
    assert synced_runs_name in tab.variables
    assert "SiPM_SPE_50.0V" not in tab.variables[synced_runs_name].value.names

    # 3. Toggle Exclude Inside (invert=True) -> SiPM_SPE_50.0V now survives cleanly!
    fcut.params["keep_inside"] = False
    execute_tab_pipeline(session, tab.tab_id)
    assert "SiPM_SPE_50.0V" in tab.variables[fcut.output_var].value.names

    # 4. Average Waveform Visual Cut (slice_curve)
    avg = session.add_block(tab.tab_id, "compute_average_waveform", input_var=synced_runs_name, output_var="avg_cut_src")
    avg_cut = session.add_block(
        tab.tab_id,
        "visual_cut",
        input_var=avg.output_var,
        output_var="avg_sliced",
        params={"cut_mode": "slice_curve", "use_x_min": True, "use_x_max": True, "x_min": 5.0, "x_max": 120.0, "use_y_min": False, "use_y_max": False},
    )
    execute_tab_pipeline(session, tab.tab_id)
    assert avg_cut.last_error is None
    sliced_avgs = tab.variables["avg_sliced"].value
    assert len(sliced_avgs) > 0
    first_sliced = next(iter(sliced_avgs.values()))
    assert float(first_sliced.time_axis_s[0] * 1e9) >= 5.0
    assert float(first_sliced.time_axis_s[-1] * 1e9) <= 120.0

    # 5. Regression: Box Select from Waveform View (which displays only the first run) MUST cut ALL runs in batch scope!
    wf_view = session.add_block(tab.tab_id, "waveform_view", input_var="runs_bl")
    execute_tab_pipeline(session, tab.tab_id)
    wf_edit = parse_plot_box_selection(tab, wf_view.block_id, {"range": {"x": [0.0, 120.0], "y": [0.0, 1.0]}})
    assert wf_edit is not None
    session.stage_visual_edit(tab.tab_id, wf_view.block_id, wf_edit)
    session.apply_visual_edit(tab.tab_id, wf_view.block_id, target_action="cut")
    execute_tab_pipeline(session, tab.tab_id)
    wf_cut = tab.blocks[tab.block_index(wf_view.block_id) + 1]
    assert wf_cut.block_type == "visual_cut"
    assert wf_cut.last_error is None
    assert wf_cut.params.get("target_run") == "__ALL__"
    wf_cut_runs = tab.variables[wf_cut.output_var].value
    # High-amplitude crystal runs (~3-5 V peaks) must also be cut (not left at 500/500 untouched)!
    assert "CTC_50.0V_1000Ohm" not in wf_cut_runs.names or (
        wf_cut_runs["CTC_50.0V_1000Ohm"].num_active_acquisitions < wf_cut_runs["CTC_50.0V_1000Ohm"].num_acquisitions
    )
    assert "CTC_51.0V_1050Ohm" not in wf_cut_runs.names
    assert "SiPM_SPE_50.0V" in wf_cut_runs.names


# ---------------------------------------------------------------------------
# 4. Powerhouse Fit Function (Batch + Per-Run Ranges + All Models) + Output Cell -> Downstream Fit!
# ---------------------------------------------------------------------------


def test_end_to_end_temperature_scan_batch_fit_output_trend_and_downstream_linear_fit() -> None:
    """Reproduces the exact thesis workflow:
    Batch fit Area & Amplitude histograms across T-scan runs (with per-run ranges) ->
    Output Trend Plot (dual-Y with error bars vs resistance_ohm / temperature_c) ->
    Downstream Fit Function (linear fit of fitted Area mean vs Temperature)!
    """
    session = StudioSession(session_id="t-scan-workflow")
    _populate_lab_runs(session)
    tab = session.active_tab
    session.set_tab_runs(tab.tab_id, ["CTC_50.0V_1000Ohm", "CTC_51.0V_1050Ohm", "CTC_52.0V_1100Ohm"])

    # Assign temperature_c metadata per run
    session.add_metadata_column("temperature_c")
    session.set_run_metadata_value("CTC_50.0V_1000Ohm", "temperature_c", "0")
    session.set_run_metadata_value("CTC_51.0V_1050Ohm", "temperature_c", "10")
    session.set_run_metadata_value("CTC_52.0V_1100Ohm", "temperature_c", "20")

    session.add_block(tab.tab_id, "baseline_subtraction", output_var="runs_bl")
    session.add_block(tab.tab_id, "extract_features", input_var="runs_bl", output_var="feats")

    # Batch Gaussian fit on area_vs with optional per-run fit ranges!
    fit_area = session.add_block(
        tab.tab_id,
        "curve_fit",
        input_var="feats",
        output_var="fit_area",
        params={
            "features_target": "histogram",
            "metric": "area_vs",
            "model_choice": "gaussian",
            "per_run_ranges": True,
            "run_ranges": {
                "CTC_50.0V_1000Ohm": [1.6e-7, 2.4e-7],
                "CTC_51.0V_1050Ohm": [2.0e-7, 2.8e-7],
                "CTC_52.0V_1100Ohm": [2.3e-7, 3.3e-7],
            },
            "active_edit_run": "CTC_50.0V_1000Ohm",
        },
    )
    # Batch Gaussian fit on peak_amplitude_v
    fit_amp = session.add_block(
        tab.tab_id,
        "curve_fit",
        input_var="feats",
        output_var="fit_amp",
        params={
            "features_target": "histogram",
            "metric": "peak_amplitude_v",
            "model_choice": "gaussian",
            "per_run_ranges": True,
            "run_ranges": {
                "CTC_50.0V_1000Ohm": [3.5, 6.0],
                "CTC_51.0V_1050Ohm": [4.2, 7.2],
                "CTC_52.0V_1100Ohm": [5.0, 8.5],
            },
        },
    )

    # Output Cell in Trend Plot mode (dual Y: Area mean on left, Amplitude mean on right vs temperature_c!)
    out_trend = session.add_block(
        tab.tab_id,
        "output_view",
        output_var="trend_t",
        params={
            "output_mode": "trend",
            "source_vars": ["fit_area", "fit_amp"],
            "x_source": "meta:temperature_c",
            "y_series": ["fit_area::mean"],
            "dual_y": True,
            "y2_series": ["fit_amp::mean"],
            "show_error_bars": True,
        },
    )

    # Downstream Fit Function fitting linear model directly to Output Trend table (`fit_area__mean` vs `x` = temperature_c)!
    fit_trend = session.add_block(
        tab.tab_id,
        "curve_fit",
        input_var="trend_t",
        output_var="fit_area_vs_t",
        params={
            "x_column": "x",
            "y_column": "fit_area__mean",
            "model_choice": "linear",
            "use_errors": True,
        },
    )

    # Also test Output Table mode & Output Overlay mode
    out_tbl = session.add_block(
        tab.tab_id,
        "output_view",
        output_var="tbl_summary",
        params={"output_mode": "table", "source_vars": ["fit_area", "fit_amp"]},
    )
    out_ov = session.add_block(
        tab.tab_id,
        "output_view",
        output_var="ov_fits",
        params={"output_mode": "overlay", "source_vars": ["fit_area"]},
    )

    execute_tab_pipeline(session, tab.tab_id)

    assert fit_area.last_error is None
    assert fit_amp.last_error is None
    assert out_trend.last_error is None
    assert fit_trend.last_error is None
    assert out_tbl.last_error is None
    assert out_ov.last_error is None

    # Verify Batch FitCollection produced 3 monotonically increasing means (gain_factor 1.0 -> 1.2 -> 1.4)
    assert tab.variables["fit_area"].kind == "fit_collection"
    area_means = [tab.variables["fit_area"].value[rn].parameters["mean"] for rn in ["CTC_50.0V_1000Ohm", "CTC_51.0V_1050Ohm", "CTC_52.0V_1100Ohm"]]
    assert area_means[0] < area_means[1] < area_means[2]

    # Verify draggable fit-range lines on Fit Function plot work without snap-back!
    fit_fig = tab.block_results[fit_area.block_id].figure
    assert fit_fig is not None and len(fit_fig.layout.shapes) == 2
    drag_edit = parse_line_drag(tab, fit_area.block_id, {"shapes[0].x0": 1.65e-7, "shapes[0].x1": 1.65e-7}, is_picker=False)
    assert drag_edit is not None and drag_edit.kind == "fit_range_drag"
    assert drag_edit.payload["per_run_key"] == "CTC_50.0V_1000Ohm"

    # Verify Output Trend plot has 2 traces (dual-Y) with error bars & exported table
    assert tab.block_results[out_trend.block_id].figure is not None
    assert len(tab.block_results[out_trend.block_id].figure.data) == 2
    assert tab.variables["trend_t"].kind == "table"

    # Verify linear trend fit extracted positive slope (~4e-9 V*s / °C) with high R²!
    lin_res: pl.FitResult = tab.variables["fit_area_vs_t"].value
    assert lin_res.model_name == "linear"
    assert lin_res.parameters["slope"] > 0
    assert lin_res.r_squared > 0.95

    # Export full pipeline to Python & Colab notebook -> compiles and validates cleanly!
    script, nb = build_multi_tab_export(session, [tab.tab_id], title="T-Scan Analysis")
    compile(script, "<t_scan_export>", "exec")
    assert "run_metadata" in script
    assert "temperature_c" in script
    assert "pl.linear_model" in script
    nbformat.validate(nb)


def test_fit_function_2d_scatter_and_all_core_models_on_avg_waveform(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    t = -145.6e-9 + np.arange(300, dtype=np.float64) * 8e-10
    pulse = np.where(t >= 0.0, np.exp(-t / 25e-9), 0.0)
    w1 = (0.04 * pulse[np.newaxis, :] + rng.normal(0.0, 0.0005, size=(15, 300))).astype(np.float32)
    _write_rs_pair(tmp_path, "run_25ns_50V", w1)

    session = SessionStore().get_or_create("fit-models-test")
    assert session.load_folder(tmp_path) == ["run_25ns_50V"]
    tab = session.active_tab

    session.add_block(tab.tab_id, "baseline_subtraction", output_var="runs_bl")
    session.add_block(tab.tab_id, "extract_features", input_var="runs_bl", output_var="feats")
    session.add_block(tab.tab_id, "compute_average_waveform", input_var="runs_bl", output_var="avg_runs")

    # 1. 2D Scatter linear fit on extracted features (area_vs vs peak_amplitude_v)
    fit_scat = session.add_block(
        tab.tab_id,
        "curve_fit",
        input_var="feats",
        output_var="fit_scat",
        params={"features_target": "scatter", "x_column": "peak_amplitude_v", "y_column": "area_vs", "model_choice": "linear"},
    )
    # 2. Built-in exponential decay on Average Waveform
    fit_exp = session.add_block(
        tab.tab_id,
        "curve_fit",
        input_var="avg_runs",
        output_var="fit_exp",
        params={"model_choice": "exponential", "fit_min": 1.0, "fit_max": 60.0},
    )
    # 3. Custom Python function on Average Waveform
    fit_cust = session.add_block(
        tab.tab_id,
        "curve_fit",
        input_var="avg_runs",
        output_var="fit_cust",
        params={
            "model_choice": "custom",
            "fit_min": 1.0,
            "fit_max": 60.0,
            "custom_code": "def exp_decay(t, amp, tau):\n    return amp * np.exp(-t / tau)",
            "initial_guess": "amp=0.04, tau=2.5e-8",
        },
    )
    execute_tab_pipeline(session, tab.tab_id)

    assert fit_scat.last_error is None
    assert fit_exp.last_error is None
    assert fit_cust.last_error is None
    assert np.isclose(tab.variables["fit_exp"].value.parameters["tau"], 25e-9, rtol=0.15)
    assert np.isclose(tab.variables["fit_cust"].value.parameters["tau"], 25e-9, rtol=0.15)


# ---------------------------------------------------------------------------
# 5. Zero Duplicate DOM IDs, All 16 Inspectors, Rename Propagation, Caching, GDrive & WSGI
# ---------------------------------------------------------------------------


def test_no_duplicate_dom_ids_all_16_inspectors_and_dash_wsgi_smoke(tmp_path: Path) -> None:
    app = create_app(default_data_dir=str(tmp_path))
    session = StudioSession(session_id="dom-id-audit-v3")
    _populate_lab_runs(session)
    tab = session.active_tab

    blocks = []
    for btype in BLOCK_CATALOG:
        blk = session.add_block(tab.tab_id, btype)
        if blk.has_range_picker:
            blk.show_inline_picker = True
        blocks.append(blk)
    execute_tab_pipeline(session, tab.tab_id)

    # Global zero-duplicate ID audit across every rendered panel
    ids: list[str] = []
    for comp in [
        app.layout,
        render_top_tab_strip(session),
        render_loaded_data_panel(session, tab),
        render_pipeline_list(session, tab),
        render_center_canvas(tab),
        render_settings_inspector(session, tab),
        render_variables_inspector(session, tab),
    ]:
        _collect_all_ids(_to_json_tree(comp), ids)

    assert len(ids) > 220
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    assert not duplicates, f"Duplicate Dash DOM component IDs detected: {duplicates}"

    # Audit every block's Settings inspector (zero labelAlwaysOn sliders, zero duplicate IDs, dynamic Fit controls!)
    for blk in blocks:
        tab.selected_block_id = blk.block_id
        tree = _to_json_tree(render_settings_inspector(session, tab))
        bad_sliders: list[str] = []

        def _check(node: Any) -> None:
            if isinstance(node, dict):
                if node.get("type") in ("Slider", "RangeSlider") and isinstance(node.get("props"), dict):
                    if node["props"].get("labelAlwaysOn") is True:
                        bad_sliders.append(str(node["props"].get("id")))
                for v in node.values():
                    _check(v)
            elif isinstance(node, list):
                for item in node:
                    _check(item)

        _check(tree)
        assert not bad_sliders, f"Slider labelAlwaysOn=True in {blk.block_type}: {bad_sliders}"
        b_ids: list[str] = []
        _collect_all_ids(tree, b_ids)
        assert len(b_ids) == len(set(b_ids)), f"Duplicate IDs in Settings for {blk.block_type}"

    # Verify Fit Function Settings hides custom_code when model != custom!
    fit_blk = next(b for b in blocks if b.block_type == "curve_fit")
    tab.selected_block_id = fit_blk.block_id
    fit_blk.params["model_choice"] = "gaussian"
    g_insp = json.dumps(_to_json_tree(render_settings_inspector(session, tab)))
    assert "custom_code" not in g_insp
    fit_blk.params["model_choice"] = "custom"
    c_insp = json.dumps(_to_json_tree(render_settings_inspector(session, tab)))
    assert "custom_code" in c_insp

    # Dash WSGI endpoints
    client = app.server.test_client()
    assert client.get("/").status_code == 200
    assert client.get("/_dash-layout").status_code == 200
    r_deps = client.get("/_dash-dependencies")
    assert r_deps.status_code == 200
    assert len(r_deps.get_json()) >= 15


def test_removed_block_purged_rename_propagates_and_cross_tab_calibration() -> None:
    session = StudioSession(session_id="cross-tab-v3")
    _populate_lab_runs(session)

    tab1 = session.active_tab
    session.rename_tab(tab1.tab_id, "SPE 50V")
    session.set_tab_runs(tab1.tab_id, ["SiPM_SPE_50.0V"])
    session.add_block(tab1.tab_id, "baseline_subtraction", output_var="runs_bl")
    filt = session.add_block(tab1.tab_id, "smoothing_filter", input_var="runs_bl", output_var="runs_tmp_filt")
    ef1 = session.add_block(tab1.tab_id, "extract_features", input_var="runs_tmp_filt", output_var="feats_spe")
    spe = session.add_block(
        tab1.tab_id,
        "single_cell_calibration",
        input_var="feats_spe",
        output_var="calib_spe_50v",
        pin_output=True,
        params={"run_name": "SiPM_SPE_50.0V", "mode": "peaks_linear", "num_peaks": 4},
    )
    execute_tab_pipeline(session, tab1.tab_id)
    assert np.isclose(session.shared_artifacts["calib_spe_50v"].value.single_cell_value, 2.5e-10, rtol=0.06)

    # Remove smoothing filter -> purged from variables and exported code
    ef1.input_var = "runs_bl"
    session.remove_block(tab1.tab_id, filt.block_id)
    execute_tab_pipeline(session, tab1.tab_id)
    assert "runs_tmp_filt" not in tab1.variables
    script_1, _ = build_multi_tab_export(session, [tab1.tab_id])
    assert "apply_moving_average" not in script_1 and "runs_tmp_filt" not in script_1

    # Rename feats_spe -> spe_table propagates to spe.input_var and preserves version_id
    ver_before = tab1.variables["feats_spe"].version_id
    assert session.rename_block_output_var(tab1.tab_id, ef1.block_id, "spe_table")
    execute_tab_pipeline(session, tab1.tab_id)
    assert ef1.output_var == "spe_table" and spe.input_var == "spe_table"
    assert tab1.variables["spe_table"].version_id == ver_before

    # Tab 2 consumes pinned calib_spe_50v in Light Yield
    tab2 = session.create_tab(title="Crystal LY", selected_runs=["CTC_50.0V_1000Ohm"])
    session.add_block(tab2.tab_id, "baseline_subtraction")
    session.add_block(tab2.tab_id, "extract_features")
    ly = session.add_block(
        tab2.tab_id,
        "light_yield",
        params={"run_name": "CTC_50.0V_1000Ohm", "calib_name": "calib_spe_50v", "fit_min": 1.6e-7, "fit_max": 2.4e-7, "with_linear_bg": False},
    )
    execute_tab_pipeline(session, tab2.tab_id)
    assert np.isclose(tab2.block_results[ly.block_id].metadata["light_yield"].photoelectrons, 800.0, rtol=0.08)

    # Cross-tab dependency validation
    val_miss = session.validate_export_selection([tab2.tab_id])
    assert not val_miss.valid and tab1.tab_id in val_miss.missing_dependencies[tab2.tab_id]
    val_ok = session.validate_export_selection([tab1.tab_id, tab2.tab_id])
    assert val_ok.valid


def test_gdrive_and_readonly_fuse_helpers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert (
        extract_gdrive_id("https://drive.google.com/drive/folders/1AbCdEfGhIjKlMnOpQrStUvWx?usp=sharing")
        == "1AbCdEfGhIjKlMnOpQrStUvWx"
    )
    assert _resolve_backend("gdrive:PulseLabData/bias_scan", "auto", None) == "rclone"

    rng = np.random.default_rng(7)
    t = -145.6e-9 + np.arange(200, dtype=np.float64) * 8e-10
    pulse = np.where(t >= 0.0, np.exp(-t / 20e-9), 0.0)
    w1 = (0.05 * pulse[np.newaxis, :] + rng.normal(0.0, 0.001, size=(10, 200))).astype(np.float32)

    monkeypatch.setattr("pulselab.io.gdrive.shutil.which", lambda name: "/usr/bin/rclone" if name == "rclone" else None)

    def _fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[:2] == ["rclone", "listremotes"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="gdrive:\n", stderr="")
        if cmd[:2] == ["rclone", "copy"]:
            dest = Path(cmd[3])
            dest.mkdir(parents=True, exist_ok=True)
            _write_rs_pair(dest, "drive_52V_1000Ohm", w1)
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="unexpected")

    monkeypatch.setattr("pulselab.io.gdrive.subprocess.run", _fake_run)
    cache_target = tmp_path / "gdrive_cache"
    session = StudioSession(session_id="gdrive-v3")
    local_dir, loaded_names = session.sync_and_load_gdrive("gdrive:PulseLabData/T-scan", cache_dir=cache_target)
    assert local_dir == cache_target and loaded_names == ["drive_52V_1000Ohm"]
    assert session.suggested_colab_data_dir == "/content/drive/MyDrive/PulseLabData/T-scan"
    assert np.isclose(session.run_metadata["drive_52V_1000Ohm"]["resistance_ohm"], 1000.0)

    # Read-only mount detection + cache fallback
    mount_root = tmp_path / "gdriveuni" / "Exp2026"
    (mount_root / "RunA").mkdir(parents=True)
    assert [s["label"] for s in list_immediate_subfolders(mount_root)] == ["RunA"]
    assert StudioSession._detect_drive_mount_subpath(mount_root) == "Exp2026"

    real_save = pl.save_dataset_cache
    ro_dir = tmp_path / "readonly_mount" / "cache"

    def _ro_once(ds: pl.WaveformDataset, out_path: Path) -> Path:
        if str(out_path).startswith(str(ro_dir)):
            raise OSError(30, "Read-only file system")
        return real_save(ds, tmp_path / "fallback_npz" / out_path.name)

    monkeypatch.setattr("pulselab.save_dataset_cache", _ro_once)
    saved = session.save_run_cache("drive_52V_1000Ohm", ro_dir)
    assert saved.exists() and saved.name == "drive_52V_1000Ohm.npz"


# ---------------------------------------------------------------------------
# 6. Studio v3.1 Tests: Folder Layouts, Processed .npz Cache, Lab Nomenclature,
#    Visual Cut Precision/Modes/Sync/Clear-Box, & Flexible Compute Block
# ---------------------------------------------------------------------------


def test_data_folder_layouts_processed_npz_cache_and_new_lab_nomenclature(tmp_path: Path) -> None:
    # 1. New lab nomenclature from real runs.txt patterns + legacy compatibility
    p1 = parse_metadata_from_run_name("2026-12-17_CTC_PT802_50.1V_241Am_22Na_1")
    assert p1["date"] == "2026-12-17"
    assert p1["sample"] == "CTC"
    assert np.isclose(p1["resistance_ohm"], 802.0)
    assert np.isclose(p1["voltage_v"], 50.1)
    assert p1["sources"] == "241Am, 22Na"
    assert p1["run_type"] == "normal"

    p2 = parse_metadata_from_run_name("2026-12-16_CTC_PT1040_53.9V_241Am_SC")
    assert np.isclose(p2["resistance_ohm"], 1040.0)
    assert np.isclose(p2["voltage_v"], 53.9)
    assert p2["sources"] == "241Am"
    assert p2["run_type"] == "SC"

    p3 = parse_metadata_from_run_name("2026-09-28_CTC_PT1103_biasTBD_22Na")
    assert p3["date"] == "2026-09-28"
    assert p3["sample"] == "CTC"
    assert np.isclose(p3["resistance_ohm"], 1103.0)
    assert "voltage_v" not in p3
    assert p3["sources"] == "22Na"

    # Legacy naming still works identically
    p_leg = parse_metadata_from_run_name("CTC_52.9V_1001Ohm_SC")
    assert np.isclose(p_leg["voltage_v"], 52.9)
    assert np.isclose(p_leg["resistance_ohm"], 1001.0)
    assert p_leg["run_type"] == "SC"

    # 2. New lab hierarchy: waveforms/<run_name>/<run_name>.csv + .Wfm.csv
    wfms_dir = tmp_path / "waveforms"
    proc_dir = tmp_path / "processed"
    run_names = [
        "2026-12-16_CTC_PT761_49.6V_241Am",
        "2026-12-17_CTC_PT802_50.1V_241Am_22Na_1",
        "2026-12-16_CTC_PT1040_53.9V_241Am_SC",
        "2026-09-28_CTC_PT1103_biasTBD_22Na",
    ]
    rng = np.random.default_rng(123)
    for rn in run_names:
        sub = wfms_dir / rn
        sub.mkdir(parents=True)
        w = rng.normal(0.0, 0.002, size=(6, 120)).astype(np.float32)
        _write_rs_pair(sub, rn, w)

    # Auto layout discovers all 4 subfolders and gives clean run names (no <run>/<run> duplication!)
    discovered = pl.discover_run_files(wfms_dir, folder_layout="auto")
    assert len(discovered) == 4
    assert pl.discover_run_files(wfms_dir, folder_layout="flat") == []
    assert len(pl.discover_run_files(wfms_dir, folder_layout="run_subfolders")) == 4

    session = StudioSession(session_id="v31-io-test")
    session.processed_dir = str(proc_dir)
    session.prefer_processed_cache = True
    loaded = session.load_folder(wfms_dir, folder_layout="auto")
    assert sorted(loaded) == sorted(run_names)
    assert all("/" not in name for name in loaded)
    assert session.last_cache_hits == 0
    assert np.isclose(session.run_metadata["2026-12-17_CTC_PT802_50.1V_241Am_22Na_1"]["resistance_ohm"], 802.0)

    # 3. Save All .npz to processed_dir -> reload waveforms/ hits .npz cache for all 4 runs!
    saved_dir, saved_count = session.save_all_runs_cache()
    assert saved_dir == proc_dir
    assert saved_count == 4
    assert len(list(proc_dir.glob("*.npz"))) == 4

    session.clear_all_runs()
    reloaded = session.load_folder(wfms_dir, folder_layout="auto")
    assert sorted(reloaded) == sorted(run_names)
    assert session.last_cache_hits == 4
    assert all(session.raw_runs[rn].source_paths[0].suffix == ".npz" for rn in reloaded)
    # RunLoadRecord.filename ALWAYS preserves the relative raw CSV path (<run>/<run>.csv), even on .npz cache hits!
    for rn in reloaded:
        assert session.run_records[rn].filename == f"{rn}/{rn}.csv"
        assert session.run_records[rn].source_path.endswith(f"{rn}.csv")

    # Colab + Drive export NEVER leaks local Linux PROCESSED_DIR or nonexistent .npz references by default!
    colab_script, colab_nb = build_multi_tab_export(session, [session.active_tab.tab_id], execution_mode="colab_drive")
    compile(colab_script, "<v31_colab_no_npz>", "exec")
    assert "PROCESSED_DIR" not in colab_script
    assert "def _load_run" not in colab_script
    assert ".npz" not in colab_script
    assert f"{run_names[0]}/{run_names[0]}.csv" in colab_script
    nbformat.validate(colab_nb)

    # Local export (and explicit Drive processed_dir) emits PROCESSED_DIR + _load_run with raw CSV fallback!
    script, nb = build_multi_tab_export(session, [session.active_tab.tab_id], execution_mode="local")
    compile(script, "<v31_cache_export>", "exec")
    assert "PROCESSED_DIR" in script
    assert "def _load_run" in script
    assert f"{run_names[0]}/{run_names[0]}.csv" in script
    nbformat.validate(nb)

    # 4. Data tab UI checks: "Load Options" clean label, scrollable Metadata <pre>, spellCheck=False on code areas
    app = create_app(default_data_dir=str(wfms_dir))
    root_str = json.dumps(_to_json_tree(app.layout))
    assert "Load Options (Pattern / Max acq)" not in root_str
    assert '"Load Options"' in root_str
    assert '"input-processed-dir"' in root_str
    assert '"select-folder-layout"' in root_str
    assert '"overflow": "auto"' in root_str  # scrollable preview-file-metadata html.Pre
    assert '"spellCheck": false' in root_str


def test_visual_cut_v31_small_area_precision_avg_modes_picker_sync_and_clear_box() -> None:
    session = StudioSession(session_id="v31-vcut-test")
    rng = np.random.default_rng(77)
    dt = 1e-9
    n_samples = 800
    t = -100e-9 + np.arange(n_samples, dtype=np.float64) * dt
    raw_pulse = np.where(t >= 0.0, np.exp(-t / 120e-9) - np.exp(-t / 8e-9), 0.0)
    unit_pulse = raw_pulse / np.max(raw_pulse)

    # Build 4 runs reproducing the exact user screenshots:
    # - run_sc:     peak ~0.015 V, area ~2e-9 V*s  (below V=[0.045, 0.295] & below area=[1.145e-8, 6.354e-8])
    # - run_orange: peak ~0.15  V, area ~2.1e-8 V*s (INSIDE both cuts!)
    # - run_violet: peak ~0.21  V, area ~3.0e-8 V*s (INSIDE both cuts!)
    # - run_green:  peak ~0.36  V, area ~5.1e-8 V*s (ABOVE avg peak max 0.295, INSIDE area cut!)
    for name, amp in [
        ("run_sc", 0.015),
        ("run_orange", 0.15),
        ("run_violet", 0.21),
        ("run_green", 0.36),
    ]:
        amps = rng.normal(amp, 0.04 * amp, size=40)
        wfms = (amps[:, None] * unit_pulse[None, :] + rng.normal(0.0, 0.0005, size=(40, n_samples))).astype(np.float32)
        meta = pl.AcquisitionMetadata(dt, n_samples, 40, float(t[0]), float(t[-1] + dt), 50.0)
        session.raw_runs.add(pl.WaveformDataset(name, t, wfms, meta), name=name)
    session.raw_version += 1

    tab = session.active_tab
    ef = session.add_block(
        tab.tab_id,
        "extract_features",
        output_var="feats",
        params={"peak_start_ns": -10.0, "peak_end_ns": 150.0, "gate_start_ns": -10.0, "gate_end_ns": 600.0},
    )
    hist = session.add_block(tab.tab_id, "histogram_view", input_var="feats", params={"metric": "area_vs"})
    avg_blk = session.add_block(tab.tab_id, "compute_average_waveform", input_var="raw_runs", output_var="avgs")
    wview = session.add_block(tab.tab_id, "waveform_view", input_var="avgs", params={"view_mode": "multi_average"})
    execute_tab_pipeline(session, tab.tab_id)

    # 1. Verify NO Plotly 'n' SI prefix on axis ticks (exponentformat == "power")
    hist_fig = tab.block_results[hist.block_id].figure
    assert hist_fig is not None
    assert hist_fig.layout.xaxis.exponentformat == "power"
    wview_fig = tab.block_results[wview.block_id].figure
    assert wview_fig is not None
    assert wview_fig.layout.xaxis.exponentformat == "power"
    assert wview_fig.layout.yaxis.exponentformat == "power"

    # 2. Small 1e-8 V*s Histogram box select -> NEVER rounded to 0.0!
    seq_before = tab.selection_reset_seq
    h_edit = parse_plot_box_selection(tab, hist.block_id, {"range": {"x": [1.145e-8, 6.354e-8]}})
    assert h_edit is not None
    session.stage_visual_edit(tab.tab_id, hist.block_id, h_edit)
    session.apply_visual_edit(tab.tab_id, hist.block_id, target_action="cut")
    assert tab.selection_reset_seq == seq_before + 1  # forces Plotly to clear gray Box-Select rect!
    execute_tab_pipeline(session, tab.tab_id)

    h_cut = tab.blocks[tab.block_index(hist.block_id) + 1]
    assert h_cut.block_type == "visual_cut"
    assert h_cut.last_error is None
    assert np.isclose(h_cut.params["x_min"], 1.145e-8, rtol=1e-5)
    assert np.isclose(h_cut.params["x_max"], 6.354e-8, rtol=1e-5)
    out_fc = tab.variables[h_cut.output_var].value
    assert sorted(out_fc.names) == ["run_green", "run_orange", "run_violet"]
    assert "run_sc" not in out_fc.names

    # Verify Trigger (Whole Run) mode on features keeps 100% of events in triggered runs
    h_cut.params["cut_mode"] = "trigger_run"
    h_cut.params["x_min"] = 2.0e-8
    h_cut.params["x_max"] = 2.2e-8
    execute_tab_pipeline(session, tab.tab_id)
    trig_fc = tab.variables[h_cut.output_var].value
    assert "run_orange" in trig_fc.names
    assert trig_fc["run_orange"].num_active == 40  # entire run preserved!
    assert "run_sc" not in trig_fc.names

    # 3. Average Waveform box select reproducing Screenshot 5:
    #    V=[0.045, 0.295] V, T=[10, 650] ns -> default Peak mode keeps ONLY orange & violet!
    a_edit = parse_plot_box_selection(tab, wview.block_id, {"range": {"x": [10.0, 650.0], "y": [0.045, 0.295]}})
    assert a_edit is not None
    session.stage_visual_edit(tab.tab_id, wview.block_id, a_edit)
    session.apply_visual_edit(tab.tab_id, wview.block_id, target_action="cut")
    execute_tab_pipeline(session, tab.tab_id)

    a_cut = tab.blocks[tab.block_index(wview.block_id) + 1]
    assert a_cut.block_type == "visual_cut"
    assert a_cut.last_error is None
    assert a_cut.params["cut_mode"] == "peak"
    assert sorted(tab.variables[a_cut.output_var].value.keys()) == ["run_orange", "run_violet"]

    # Trigger mode on Avg Waveforms: green's decaying tail passes through [0.045, 0.295] V inside [10, 650] ns!
    a_cut.params["cut_mode"] = "trigger"
    execute_tab_pipeline(session, tab.tab_id)
    assert sorted(tab.variables[a_cut.output_var].value.keys()) == ["run_green", "run_orange", "run_violet"]

    # Crop mode on Avg Waveforms: keeps ONLY points physically inside T=[10, 650] & V=[0.045, 0.295]
    a_cut.params["cut_mode"] = "crop"
    execute_tab_pipeline(session, tab.tab_id)
    cropped_orange = tab.variables[a_cut.output_var].value["run_orange"]
    assert float(np.min(cropped_orange.mean_voltage_v)) >= 0.045
    assert float(np.max(cropped_orange.mean_voltage_v)) <= 0.295
    assert float(np.min(cropped_orange.time_axis_s) * 1e9) >= 10.0

    # 4. 1-to-1 Settings <-> Visual Picker sync: 4 switches = 4 lines, 3 = 3, 1 = 1!
    a_cut.show_inline_picker = True
    a_cut.params.update({"use_x_min": True, "use_x_max": True, "use_y_min": True, "use_y_max": True})
    execute_tab_pipeline(session, tab.tab_id)
    assert len(tab.block_results[a_cut.block_id].picker_shape_bindings) == 4
    assert len(tab.block_results[a_cut.block_id].picker_figure.layout.shapes) == 5  # 1 shaded rect + 4 lines

    a_cut.params["use_x_max"] = False
    execute_tab_pipeline(session, tab.tab_id)
    assert len(tab.block_results[a_cut.block_id].picker_shape_bindings) == 3

    a_cut.params.update({"use_x_min": False, "use_y_min": False, "use_y_max": True})
    execute_tab_pipeline(session, tab.tab_id)
    bindings_1 = tab.block_results[a_cut.block_id].picker_shape_bindings
    assert len(bindings_1) == 1
    assert bindings_1[0]["single_key"] == "y_max"

    # Single-line drag updates ONLY y_max cleanly
    sidx = bindings_1[0]["shape_index"]
    drag_single = parse_line_drag(tab, a_cut.block_id, {f"shapes[{sidx}].y0": 0.25, f"shapes[{sidx}].y1": 0.25}, is_picker=True)
    assert drag_single is not None
    session.stage_visual_edit(tab.tab_id, a_cut.block_id, drag_single)
    session.apply_visual_edit(tab.tab_id, a_cut.block_id)
    assert np.isclose(a_cut.params["y_max"], 0.25)

    # Removing Visual Cut increments selection_reset_seq so upstream plots clear any gray box
    seq_del = tab.selection_reset_seq
    session.remove_block(tab.tab_id, a_cut.block_id)
    assert tab.selection_reset_seq == seq_del + 1
    execute_tab_pipeline(session, tab.tab_id)
    assert tab.block_results[wview.block_id].figure.layout.selections == ()
    assert ef.output_var in tab.variables and avg_blk.output_var in tab.variables


def test_compute_block_pt1000_temperature_sync_ly_derived_feature_and_export() -> None:
    session = StudioSession(session_id="v31-compute-test")
    rng = np.random.default_rng(99)
    dt = 8e-10
    t = -145.6e-9 + np.arange(300, dtype=np.float64) * dt
    pulse = np.where(t >= 0.0, np.exp(-t / 35e-9) - np.exp(-t / 4e-9), 0.0)
    pulse = pulse / np.max(pulse)

    # 3 real-style PT1000 runs spanning cryogenic (-60 C), 0 C, and room temp (+26.5 C)
    runs_spec = [
        ("2026-12-16_CTC_PT761_49.6V_241Am", 0.30),
        ("2026-12-17_CTC_PT1000_52.9V_241Am", 0.20),
        ("2026-09-28_CTC_PT1103_54.0V_241Am", 0.14),
    ]
    for rn, amp in runs_spec:
        amps = rng.normal(amp, 0.03 * amp, size=30)
        wfms = (amps[:, None] * pulse[None, :] + rng.normal(0.0, 0.0005, size=(30, len(t)))).astype(np.float32)
        meta = pl.AcquisitionMetadata(dt, len(t), 30, float(t[0]), float(t[-1] + dt), 50.0)
        session.raw_runs.add(pl.WaveformDataset(rn, t, wfms, meta), name=rn)
    session.raw_version += 1
    session.auto_parse_run_metadata([r for r, _ in runs_spec])

    tab = session.active_tab
    # 1. Compute PT1000 Resistance -> Temperature (IEC 60751) with sync_to_metadata=True
    comp_temp = session.add_block(
        tab.tab_id,
        "compute_fn",
        output_var="pt1000_temps",
        params={
            "preset": "pt1000_temp",
            "source_vars": [],
            "sync_to_metadata": True,
            "code": COMPUTE_PRESETS["pt1000_temp"]["code"],
        },
    )
    session.add_block(tab.tab_id, "extract_features", output_var="feats")

    # 2. Compute derived feature column returning a FeatureCollection
    comp_feat = session.add_block(
        tab.tab_id,
        "compute_fn",
        output_var="feats_ext",
        params={
            "preset": "feature_col",
            "source_vars": ["feats"],
            "sync_to_metadata": False,
            "code": COMPUTE_PRESETS["feature_col"]["code"],
        },
    )

    # 3. Compute LY ratio from peak features + constant SC value
    comp_ly = session.add_block(
        tab.tab_id,
        "compute_fn",
        output_var="ly_calc",
        params={
            "preset": "custom",
            "source_vars": ["feats"],
            "sync_to_metadata": False,
            "code": (
                "rows = []\n"
                "sc_area = 2.5e-10\n"
                "for rn, ft in feats.items():\n"
                "    vals = ft.column('area_vs', active_only=True)\n"
                "    pe = float(np.mean(vals)) / sc_area\n"
                "    rows.append({'run_name': rn, 'photoelectrons': pe, 'ly_pe_per_mev': pe / 0.0595})\n"
                "result = pd.DataFrame(rows)\n"
            ),
        },
    )

    # 4. Downstream Output Trend Plot using newly synced meta:temperature_c!
    out_trend = session.add_block(
        tab.tab_id,
        "output_view",
        output_var="ly_vs_temp",
        params={
            "output_mode": "trend",
            "source_vars": ["ly_calc"],
            "x_source": "meta:temperature_c",
            "y_series": ["ly_calc::ly_pe_per_mev"],
        },
    )
    # 5. Downstream Fit Function (linear fit of LY vs Temperature!)
    fit_ly = session.add_block(
        tab.tab_id,
        "curve_fit",
        input_var="ly_vs_temp",
        output_var="fit_ly_t",
        params={"x_column": "x", "y_column": "ly_pe_per_mev", "model_choice": "linear"},
    )
    execute_tab_pipeline(session, tab.tab_id)

    assert comp_temp.last_error is None
    assert comp_feat.last_error is None
    assert comp_ly.last_error is None
    assert out_trend.last_error is None
    assert fit_ly.last_error is None

    # Verify exact IEC 60751 temperatures & sync back into session.run_metadata
    assert "temperature_c" in session.run_metadata_columns
    assert "temperature_k" in session.run_metadata_columns
    t_cold = session.run_metadata["2026-12-16_CTC_PT761_49.6V_241Am"]["temperature_c"]
    t_zero = session.run_metadata["2026-12-17_CTC_PT1000_52.9V_241Am"]["temperature_c"]
    t_warm = session.run_metadata["2026-09-28_CTC_PT1103_54.0V_241Am"]["temperature_c"]
    assert np.isclose(t_zero, 0.0, atol=1e-4)
    assert -61.0 < t_cold < -59.5
    assert 26.0 < t_warm < 27.0

    # Derived FeatureCollection inferred properly
    assert tab.variables["feats_ext"].kind == "features"
    assert "eff_width_s" in tab.variables["feats_ext"].value["2026-12-17_CTC_PT1000_52.9V_241Am"].feature_columns

    # Downstream linear fit of LY vs Temperature has negative slope (colder -> brighter!)
    assert tab.variables["fit_ly_t"].value.parameters["slope"] < 0
    assert tab.variables["fit_ly_t"].value.r_squared > 0.98

    # Full export with Compute blocks + metadata sync compiles & validates cleanly!
    script, nb = build_multi_tab_export(session, [tab.tab_id], title="PT1000 Compute Workflow")
    compile(script, "<v31_compute_export>", "exec")
    assert "# [Compute]" in script
    assert "pt1000_to_c" in script
    assert "run_metadata.setdefault" in script
    nbformat.validate(nb)


# ---------------------------------------------------------------------------
# 7. Studio v3.2 Tests: Scrollable Tables/Metadata, Fit p-value & X-Axis Labels,
#    Multi-Input Extract Features, Split Runs, Collapse, Placeholder, Sort, & Compute Sync
# ---------------------------------------------------------------------------


def test_v32_fit_pvalue_axis_labels_and_zero_scrollarea() -> None:
    session = StudioSession(session_id="v32-fit-scroll")
    _populate_lab_runs(session)
    tab = session.active_tab
    session.set_tab_runs(tab.tab_id, ["CTC_50.0V_1000Ohm", "CTC_51.0V_1050Ohm", "CTC_52.0V_1100Ohm"])
    session.add_metadata_column("temperature_c")
    session.set_run_metadata_value("CTC_50.0V_1000Ohm", "temperature_c", "0")
    session.set_run_metadata_value("CTC_51.0V_1050Ohm", "temperature_c", "10")
    session.set_run_metadata_value("CTC_52.0V_1100Ohm", "temperature_c", "20")

    session.add_block(tab.tab_id, "baseline_subtraction", output_var="runs_bl")
    session.add_block(tab.tab_id, "extract_features", input_var="runs_bl", output_var="feats")
    fit_hist = session.add_block(
        tab.tab_id,
        "curve_fit",
        input_var="feats",
        output_var="fit_area",
        params={"metric": "area_vs", "model_choice": "gaussian"},
    )
    out_trend = session.add_block(
        tab.tab_id,
        "output_view",
        output_var="trend_t",
        params={
            "output_mode": "trend",
            "source_vars": ["fit_area"],
            "x_source": "meta:temperature_c",
            "y_series": ["fit_area::mean"],
        },
    )
    fit_trend = session.add_block(
        tab.tab_id,
        "curve_fit",
        input_var="trend_t",
        output_var="fit_lin",
        params={"x_column": "x", "y_column": "mean", "model_choice": "linear", "use_errors": True},
    )
    execute_tab_pipeline(session, tab.tab_id)

    # 1. p-value is computed rigorously on weighted fits & replaces R² in Studio tables
    fr_lin: pl.FitResult = tab.variables["fit_lin"].value
    assert fr_lin.p_value is not None and 0.0 <= fr_lin.p_value <= 1.0
    assert "p-value =" in fr_lin.summary_text()
    assert "p-value" in tab.block_results[fit_hist.block_id].table_head
    assert "R²" not in tab.block_results[fit_hist.block_id].table_head
    assert any(row[0] == "p-value" for row in tab.block_results[fit_trend.block_id].table_rows)
    assert not any(row[0] == "R²" for row in tab.block_results[fit_trend.block_id].table_rows)

    # 2. Fit Function XY plot X-axis label is meaningful ("Temperature [°C]"), NEVER raw "x"!
    trend_fit_fig = tab.block_results[fit_trend.block_id].figure
    assert trend_fit_fig is not None
    assert trend_fit_fig.layout.xaxis.title.text == "Temperature [°C]"
    assert trend_fit_fig.layout.xaxis.title.text != "x"
    assert out_trend.last_error is None

    # 3. ZERO broken dmc.ScrollArea components anywhere across app, Data/Metadata, Canvas, or Variables!
    app = create_app()
    for comp in [
        app.layout,
        render_loaded_data_panel(session, tab),
        render_center_canvas(tab),
        render_variables_inspector(session, tab),
    ]:
        serialized = json.dumps(_to_json_tree(comp))
        assert '"type": "ScrollArea"' not in serialized


def test_v32_extract_features_multi_input_and_split_runs() -> None:
    session = StudioSession(session_id="v32-ef-split")
    rng = np.random.default_rng(55)
    dt = 8e-10
    t = -145.6e-9 + np.arange(350, dtype=np.float64) * dt
    pulse = np.where(t >= 0.0, np.exp(-t / 35e-9) - np.exp(-t / 4e-9), 0.0)
    pulse /= np.max(pulse)

    for rn, amp in [
        ("2026-12-17_CTC_PT802_50.1V_241Am", 0.25),
        ("2026-12-17_CTC_PT802_50.1V_241Am_SC", 0.02),
        ("2026-12-17_CTC_PT1003_52.9V_241Am", 0.18),
        ("2026-12-17_CTC_PT1003_52.9V_241Am_SC", 0.025),
    ]:
        wfms = (amp * pulse[None, :] + rng.normal(0.0, 0.001, size=(25, len(t)))).astype(np.float32)
        meta = pl.AcquisitionMetadata(dt, len(t), 25, float(t[0]), float(t[-1] + dt), 50.0)
        session.raw_runs.add(pl.WaveformDataset(rn, t, wfms, meta), name=rn)
    session.raw_version += 1
    session.auto_parse_run_metadata()

    tab = session.active_tab
    # 1. Split Runs: separate SC runs from normal runs with emit_excluded=True!
    split = session.add_block(
        tab.tab_id,
        "split_runs",
        output_var="sc_runs",
        params={"select_mode": "pattern", "pattern": "*_SC*", "emit_excluded": True, "excluded_var": "peak_runs"},
    )
    # 2. Average Waveforms on peak_runs -> Extract Features on AverageWaveforms!
    avg = session.add_block(tab.tab_id, "compute_average_waveform", input_var="peak_runs", output_var="peak_avgs")
    ef_avg = session.add_block(
        tab.tab_id,
        "extract_features",
        input_var="peak_avgs",
        output_var="avg_feats_tbl",
        params={"peak_start_ns": -10.0, "peak_end_ns": 80.0, "gate_start_ns": -10.0, "gate_end_ns": 150.0, "include_timing": True},
    )
    ef_avg.show_inline_picker = True
    # 3. Extract Features on runs -> Extract Features summary stats on FeatureCollection!
    ef_runs = session.add_block(tab.tab_id, "extract_features", input_var="peak_runs", output_var="peak_feats")
    ef_sum = session.add_block(tab.tab_id, "extract_features", input_var="peak_feats", output_var="feat_stats")
    # 4. Batch Fit -> Extract Features parameter table on FitCollection!
    fit_p = session.add_block(
        tab.tab_id, "curve_fit", input_var="peak_feats", output_var="peak_fits", params={"metric": "area_vs", "model_choice": "gaussian"}
    )
    ef_fit = session.add_block(tab.tab_id, "extract_features", input_var="peak_fits", output_var="fit_params_tbl")

    execute_tab_pipeline(session, tab.tab_id)

    for b in (split, avg, ef_avg, ef_runs, ef_sum, fit_p, ef_fit):
        assert b.last_error is None, f"{b.block_type} failed: {b.last_error}"

    # Verify Split Runs outputs
    assert sorted(tab.variables["sc_runs"].value.names) == [
        "2026-12-17_CTC_PT1003_52.9V_241Am_SC",
        "2026-12-17_CTC_PT802_50.1V_241Am_SC",
    ]
    assert sorted(tab.variables["peak_runs"].value.names) == [
        "2026-12-17_CTC_PT1003_52.9V_241Am",
        "2026-12-17_CTC_PT802_50.1V_241Am",
    ]

    # Verify Extract Features on AverageWaveforms produces table with SEM uncertainties + inline picker!
    assert tab.variables["avg_feats_tbl"].kind == "table"
    df_avg = tab.variables["avg_feats_tbl"].value
    for col in ("peak_amplitude_v", "peak_amplitude_v_err", "area_vs", "area_vs_err", "charge_c", "rise_time_s", "fwhm_s"):
        assert col in df_avg.columns
    assert np.isclose(df_avg.loc[df_avg["run_name"].str.contains("PT802"), "peak_amplitude_v"].iloc[0], 0.25, rtol=0.05)
    assert tab.block_results[ef_avg.block_id].picker_figure is not None
    assert len(tab.block_results[ef_avg.block_id].table_rows) == 2

    # Verify Extract Features on FeatureCollection & FitCollection produce clean tables!
    assert tab.variables["feat_stats"].kind == "table"
    assert "area_vs_mean" in tab.variables["feat_stats"].value.columns
    assert tab.variables["fit_params_tbl"].kind == "table"
    assert "p_value" in tab.variables["fit_params_tbl"].value.columns

    # Manual Split Runs mode + invert
    split_man = session.add_block(
        tab.tab_id,
        "split_runs",
        input_var="peak_feats",
        output_var="one_feat",
        params={"select_mode": "manual", "selected_names": ["2026-12-17_CTC_PT802_50.1V_241Am"], "invert": True},
    )
    execute_tab_pipeline(session, tab.tab_id)
    assert split_man.last_error is None
    assert tab.variables["one_feat"].value.names == ["2026-12-17_CTC_PT1003_52.9V_241Am"]

    # Export compiles & validates cleanly!
    script, nb = build_multi_tab_export(session, [tab.tab_id], title="Split & Multi-Input Extract")
    compile(script, "<v32_split_ef_export>", "exec")
    assert "pl.extract_average_waveform_features" in script
    assert "# [Split Runs" in script
    nbformat.validate(nb)


def test_v32_collapsible_cells_note_placeholder_and_sortable_tables() -> None:
    session = StudioSession(session_id="v32-ux-test")
    _populate_lab_runs(session)
    tab = session.active_tab

    # 1. Section / Note starts with empty text (placeholder ONLY in Settings, never pre-filled!)
    note = session.add_block(tab.tab_id, "section_note")
    assert note.params["text"] == ""
    tab.selected_block_id = note.block_id
    note_insp = json.dumps(_to_json_tree(render_settings_inspector(session, tab)))
    assert '"placeholder": "Add notes, physical assumptions, or section headers here."' in note_insp

    # 2. Collapsible cells: plots/notes collapse cleanly, picker-only cells do NOT duplicate chevron
    bl = session.add_block(tab.tab_id, "baseline_subtraction")
    wview = session.add_block(tab.tab_id, "waveform_view")
    execute_tab_pipeline(session, tab.tab_id)

    expanded_str = json.dumps(_to_json_tree(render_center_canvas(tab)), sort_keys=True)
    assert f'"block_id": "{wview.block_id}", "type": "btn-card-collapse"' in expanded_str
    assert f'"block_id": "{bl.block_id}", "type": "btn-card-collapse"' not in expanded_str
    assert '"type": "canvas-graph"' in expanded_str

    session.toggle_block_collapsed(tab.tab_id, wview.block_id)
    assert wview.collapsed is True
    collapsed_str = json.dumps(_to_json_tree(render_center_canvas(tab)), sort_keys=True)
    assert '"type": "canvas-graph"' not in collapsed_str

    # 3. Physics-aware numeric & natural sorting across ALL tables
    sample_rows = [
        ["2026-12-16_CTC_PT1001", "4.996e-08 ± 2.22e-11", "10.0"],
        ["2026-12-17_CTC_PT802", "1.200e-07 ± 5.10e-11", "-60.27"],
        ["2026-12-16_CTC_PT960", "—", "9.5"],
        ["2026-12-16_CTC_PT961", "2.100e-08 ± 1.00e-11", "—"],
    ]
    # Sort col 1 ascending: 2.1e-8 < 4.996e-8 < 1.2e-7, missing "—" sinks to bottom!
    s_asc = sort_table_rows(sample_rows, 1, sort_asc=True)
    assert [r[0] for r in s_asc] == [
        "2026-12-16_CTC_PT961",
        "2026-12-16_CTC_PT1001",
        "2026-12-17_CTC_PT802",
        "2026-12-16_CTC_PT960",
    ]
    # Sort col 1 descending: 1.2e-7 > 4.996e-8 > 2.1e-8, missing "—" STILL sinks to bottom!
    s_desc = sort_table_rows(sample_rows, 1, sort_asc=False)
    assert [r[0] for r in s_desc] == [
        "2026-12-17_CTC_PT802",
        "2026-12-16_CTC_PT1001",
        "2026-12-16_CTC_PT961",
        "2026-12-16_CTC_PT960",
    ]
    # Sort col 2 ascending: -60.27 < 9.5 < 10.0 (numeric, NOT lexicographic!)
    s_temp = sort_table_rows(sample_rows, 2, sort_asc=True)
    assert [r[2] for r in s_temp] == ["-60.27", "9.5", "10.0", "—"]

    # Sort col 0 naturally: PT960 < PT961 < PT1001
    s_nat = sort_table_rows(sample_rows, 0, sort_asc=True)
    assert [r[0] for r in s_nat] == [
        "2026-12-16_CTC_PT960",
        "2026-12-16_CTC_PT961",
        "2026-12-16_CTC_PT1001",
        "2026-12-17_CTC_PT802",
    ]


def test_v32_compute_unique_output_and_metadata_sync_edge_cases() -> None:
    session = StudioSession(session_id="v32-compute-sync")
    _populate_lab_runs(session)
    tab = session.active_tab
    orig_r = session.run_metadata["CTC_50.0V_1000Ohm"]["resistance_ohm"]

    # 1. Compute 1 creates `temperature_c` with sync ON
    c1 = session.add_block(
        tab.tab_id,
        "compute_fn",
        output_var="temps",
        params={
            "sync_to_metadata": True,
            "code": "df = meta.copy()\ndf['temperature_c'] = (df['resistance_ohm'] - 1000.0) / 3.85\nresult = df\n",
        },
    )
    execute_tab_pipeline(session, tab.tab_id)
    assert c1.last_error is None
    assert "temperature_c" in session.run_metadata_columns
    assert "temperature_c" in tab.variables["temps"].value.columns

    # 2. Reproduces Screenshot 3: rename temperature_c -> temperature_d -> temperature_e
    #    Old column names MUST vanish from BOTH output table AND run_metadata!
    c1.params["code"] = "df = meta.copy()\ndf['temperature_d'] = (df['resistance_ohm'] - 1000.0) / 3.85\nresult = df\n"
    execute_tab_pipeline(session, tab.tab_id)
    assert "temperature_d" in session.run_metadata_columns
    assert "temperature_c" not in session.run_metadata_columns
    assert "temperature_c" not in tab.variables["temps"].value.columns

    c1.params["code"] = "df = meta.copy()\ndf['temperature_e'] = (df['resistance_ohm'] - 1000.0) / 3.85\nresult = df\n"
    execute_tab_pipeline(session, tab.tab_id)
    assert "temperature_e" in session.run_metadata_columns
    assert "temperature_c" not in session.run_metadata_columns
    assert "temperature_d" not in session.run_metadata_columns
    assert "temperature_d" not in tab.variables["temps"].value.columns

    # 3. Toggle sync OFF -> removed from run_metadata, while Compute output table STILL holds temperature_e!
    c1.params["sync_to_metadata"] = False
    execute_tab_pipeline(session, tab.tab_id)
    assert "temperature_e" not in session.run_metadata_columns
    assert "temperature_e" not in session.run_metadata.get("CTC_50.0V_1000Ohm", {})
    assert "temperature_e" in tab.variables["temps"].value.columns

    # 4. Toggle sync ON again + chained Compute 2 adding temperature_k
    c1.params["sync_to_metadata"] = True
    c2 = session.add_block(
        tab.tab_id,
        "compute_fn",
        output_var="temps_k",
        params={
            "sync_to_metadata": True,
            "code": "df = meta.copy()\ndf['temperature_k'] = df['temperature_e'] + 273.15\nresult = df\n",
        },
    )
    execute_tab_pipeline(session, tab.tab_id)
    assert c2.last_error is None
    assert "temperature_e" in session.run_metadata_columns
    assert "temperature_k" in session.run_metadata_columns

    # 5. Disable Compute 2 -> removes ONLY temperature_k, preserves Compute 1's temperature_e; re-enable restores it!
    session.toggle_block(tab.tab_id, c2.block_id)
    execute_tab_pipeline(session, tab.tab_id)
    assert "temperature_e" in session.run_metadata_columns
    assert "temperature_k" not in session.run_metadata_columns

    session.toggle_block(tab.tab_id, c2.block_id)
    execute_tab_pipeline(session, tab.tab_id)
    assert "temperature_k" in session.run_metadata_columns

    # 6. Modifying an existing base column and turning sync OFF cleanly restores original base value!
    c3 = session.add_block(
        tab.tab_id,
        "compute_fn",
        output_var="r_shift",
        params={
            "sync_to_metadata": True,
            "code": "df = meta.copy()\ndf['resistance_ohm'] = df['resistance_ohm'] + 10.0\nresult = df\n",
        },
    )
    execute_tab_pipeline(session, tab.tab_id)
    assert np.isclose(session.run_metadata["CTC_50.0V_1000Ohm"]["resistance_ohm"], orig_r + 10.0)
    c3.params["sync_to_metadata"] = False
    execute_tab_pipeline(session, tab.tab_id)
    assert np.isclose(session.run_metadata["CTC_50.0V_1000Ohm"]["resistance_ohm"], orig_r)

    # 7. Rename Compute output_var replaces variable uniquely (no duplicate in variables or shared_artifacts)
    c1.pin_output = True
    execute_tab_pipeline(session, tab.tab_id)
    assert "temps" in session.shared_artifacts
    assert session.rename_block_output_var(tab.tab_id, c1.block_id, "temps_renamed")
    execute_tab_pipeline(session, tab.tab_id)
    assert "temps" not in tab.variables and "temps" not in session.shared_artifacts
    assert "temps_renamed" in tab.variables and "temps_renamed" in session.shared_artifacts

    # 8. Delete Compute blocks -> removes all synced columns cleanly
    session.remove_block(tab.tab_id, c2.block_id)
    session.remove_block(tab.tab_id, c1.block_id)
    execute_tab_pipeline(session, tab.tab_id)
    assert "temperature_e" not in session.run_metadata_columns
    assert "temperature_k" not in session.run_metadata_columns


# ---------------------------------------------------------------------------
# 8. Studio v3.3 Tests: .pulselab Project Save/Load + Previews, Per-Block Colab
#    Export, Busy Indicator, Merge Runs Block, & Crop -> Fit Rebinning Bugfix
# ---------------------------------------------------------------------------


def test_v33_pulselab_project_save_load_previews_and_reimport(tmp_path: Path) -> None:
    rng = np.random.default_rng(2026)
    dt = 8e-10
    t = -145.6e-9 + np.arange(350, dtype=np.float64) * dt
    pulse = np.where(t >= 0.0, np.exp(-t / 35e-9) - np.exp(-t / 4e-9), 0.0)
    pulse /= np.max(pulse)

    data_dir = tmp_path / "runs"
    data_dir.mkdir()
    for rn, amp in [("2026-12-17_CTC_PT802_50.1V_241Am", 0.25), ("2026-12-17_CTC_PT1000_52.0V_241Am", 0.18)]:
        wfms = (amp * pulse[None, :] + rng.normal(0.0, 0.001, size=(25, len(t)))).astype(np.float32)
        _write_rs_pair(data_dir, rn, wfms)

    session = StudioSession(session_id="proj-save-src")
    session.processed_dir = str(tmp_path / "npz_cache")
    session.load_folder(data_dir)
    session.add_metadata_column("operator_note")
    session.set_run_metadata_value("2026-12-17_CTC_PT802_50.1V_241Am", "operator_note", "cryo_ok")

    tab1 = session.active_tab
    session.rename_tab(tab1.tab_id, "Cleaning")
    session.add_block(tab1.tab_id, "section_note", params={"title": "Prep", "text": "Baseline + features."})
    session.add_block(tab1.tab_id, "baseline_subtraction", output_var="runs_bl")
    session.add_block(tab1.tab_id, "extract_features", input_var="runs_bl", output_var="feats", pin_output=True)
    hist1 = session.add_block(tab1.tab_id, "histogram_view", input_var="feats", params={"metric": "area_vs"})
    execute_tab_pipeline(session, tab1.tab_id)

    tab2 = session.create_tab(title="Fitting")
    fit2 = session.add_block(tab2.tab_id, "curve_fit", input_var="feats", output_var="fit_area", params={"metric": "area_vs", "model_choice": "gaussian"})
    execute_tab_pipeline(session, tab2.tab_id)
    assert fit2.last_error is None

    # 1. Save with previews & without previews -> compact gzipped .pulselab bytes!
    proj_path = save_project_file(session, tmp_path / "my_work.pulselab", title="Thesis Save", include_previews=True)
    assert proj_path.exists()
    bytes_with = proj_path.read_bytes()
    bytes_without = serialize_session_to_project_bytes(session, title="Thesis Save", include_previews=False)
    assert bytes_with[:2] == b"\x1f\x8b"  # gzipped
    assert len(bytes_with) < 120_000  # lightweight notebook previews!
    assert len(bytes_without) < len(bytes_with)

    # 2. Reopen into a fresh session -> structure, metadata, and previews restored intact!
    restored = StudioSession(session_id="proj-reopened")
    info = load_project_file(restored, proj_path)
    assert info["title"] == "Thesis Save"
    assert info["num_tabs"] == 2
    assert info["has_previews"] is True
    assert restored.needs_data_reimport is True
    assert len(restored.raw_runs) == 0
    assert restored.run_metadata["2026-12-17_CTC_PT802_50.1V_241Am"]["operator_note"] == "cryo_ok"

    r_tab1 = restored.tabs[restored.tab_order[0]]
    r_tab2 = restored.tabs[restored.tab_order[1]]
    assert r_tab1.title == "Cleaning" and r_tab2.title == "Fitting"
    assert r_tab1.block_results[hist1.block_id].figure is not None
    assert r_tab1.block_results[hist1.block_id].is_preview is True
    assert r_tab2.block_results[fit2.block_id].figure is not None
    assert len(r_tab2.block_results[fit2.block_id].table_rows) == 2
    assert "feats" in restored.shared_artifacts and restored.shared_artifacts["feats"].is_preview is True

    # Calling execute_tab_pipeline before re-import MUST preserve saved previews!
    execute_tab_pipeline(restored, r_tab2.tab_id)
    assert r_tab2.block_results[fit2.block_id].figure is not None

    # Canvas & Data panel MUST render clear re-import notification with zero duplicate IDs
    canvas_tree = _to_json_tree(render_center_canvas(r_tab2, session=restored))
    data_tree = _to_json_tree(render_loaded_data_panel(restored, r_tab2))
    vars_tree = _to_json_tree(render_variables_inspector(restored, r_tab2))
    assert "Re-import Original Data" in json.dumps(canvas_tree)
    assert "Saved Project Preview" in json.dumps(canvas_tree)
    assert "Re-import Original Data" in json.dumps(data_tree)
    assert "fit_area" in json.dumps(vars_tree)

    all_ids: list[str] = []
    for tree in (canvas_tree, data_tree, vars_tree):
        _collect_all_ids(tree, all_ids)
    assert len(all_ids) == len(set(all_ids)), "Duplicate IDs in restored project preview UI"

    # Exporting .ipynb / .py works immediately even before re-importing data!
    script_pre, nb_pre = build_multi_tab_export(restored, restored.tab_order, title="Pre-Reimport Export")
    compile(script_pre, "<pre_reimport_export>", "exec")
    assert "2026-12-17_CTC_PT802_50.1V_241Am" in script_pre
    nbformat.validate(nb_pre)

    # 3. One-click Re-import Original Data restores live execution & preserves manual metadata!
    ok, msg = reimport_project_data(restored)
    assert ok is True, msg
    assert restored.needs_data_reimport is False
    assert len(restored.raw_runs) == 2
    assert restored.run_metadata["2026-12-17_CTC_PT802_50.1V_241Am"]["operator_note"] == "cryo_ok"
    assert r_tab2.block_results[fit2.block_id].is_preview is False
    assert r_tab2.variables["fit_area"].is_preview is False

    # 4. Startup --project flag loads cleanly in create_app
    app_proj = create_app(default_project_path=str(proj_path))
    assert app_proj.server.test_client().get("/").status_code == 200

    # Also verify load_project_bytes works directly from raw bytes
    restored2 = StudioSession(session_id="proj-bytes")
    info2 = load_project_bytes(restored2, bytes_without, filename="blueprint.pulselab")
    assert info2["include_previews"] is False and info2["has_previews"] is False


def test_v33_per_block_colab_notebook_cells_and_busy_indicator() -> None:
    session = StudioSession(session_id="per-block-nb")
    _populate_lab_runs(session)
    tab = session.active_tab
    session.rename_tab(tab.tab_id, "Main Analysis")

    session.add_block(tab.tab_id, "section_note", params={"title": "Step 1", "text": "Prepare data."})
    session.add_block(tab.tab_id, "baseline_subtraction", output_var="runs_bl")
    disabled_blk = session.add_block(tab.tab_id, "invert_polarity", output_var="runs_inv")
    disabled_blk.enabled = False
    session.add_block(tab.tab_id, "extract_features", input_var="runs_bl", output_var="feats")
    session.add_block(tab.tab_id, "histogram_view", input_var="feats", params={"metric": "area_vs"})
    session.add_block(tab.tab_id, "curve_fit", input_var="feats", output_var="fit_a", params={"metric": "area_vs", "model_choice": "gaussian"})
    execute_tab_pipeline(session, tab.tab_id)

    script, nb = build_multi_tab_export(session, [tab.tab_id], title="Compartmentalized NB")
    compile(script, "<per_block_script>", "exec")
    nbformat.validate(nb)

    # Cells after the 5 preamble cells (title, env md, env code, data md, data code) + 1 tab md:
    # 1 tab setup code cell + 1 note markdown cell + 4 separate block code cells = 6 tab cells!
    tab_cells = nb.cells[6:]
    assert len(tab_cells) == 6
    assert tab_cells[0].cell_type == "code" and "raw_runs_main_analysis" in tab_cells[0].source
    assert tab_cells[1].cell_type == "markdown" and "Step 1" in tab_cells[1].source
    assert tab_cells[2].cell_type == "code" and "pl.subtract_baseline" in tab_cells[2].source and "extract_features" not in tab_cells[2].source
    assert tab_cells[3].cell_type == "code" and "pl.extract_features_for_runs" in tab_cells[3].source and "plot_multi_run_histograms" not in tab_cells[3].source
    assert tab_cells[4].cell_type == "code" and "pl.compute_multi_run_histograms" in tab_cells[4].source
    assert tab_cells[5].cell_type == "code" and "pl.fit_gaussian_peak" in tab_cells[5].source
    assert "invert_polarity" not in script

    # Top-left non-intrusive busy indicator & Dash callback hook
    app = create_app()
    root_str = json.dumps(_to_json_tree(app.layout))
    assert "studio-busy-indicator" in root_str
    assert "btn-open-project-modal" in root_str
    assert "_dash-update-component" in app.index_string
    assert "pl-busy-spinner" in app.index_string


def test_v33_merge_runs_block_collection_replace_npz_standalone_and_export(tmp_path: Path) -> None:
    session = StudioSession(session_id="merge-runs-test")
    session.processed_dir = str(tmp_path / "processed_npz")
    _populate_lab_runs(session)
    tab = session.active_tab

    n_50 = session.raw_runs["CTC_50.0V_1000Ohm"].num_acquisitions
    n_51 = session.raw_runs["CTC_51.0V_1050Ohm"].num_acquisitions

    # 1. Core pl.merge_datasets check
    merged_core = pl.merge_datasets(
        [session.raw_runs["CTC_50.0V_1000Ohm"], session.raw_runs["CTC_51.0V_1050Ohm"]],
        run_name="core_merged",
    )
    assert merged_core.num_acquisitions == n_50 + n_51
    assert merged_core.tags["merged_from"] == ["CTC_50.0V_1000Ohm", "CTC_51.0V_1050Ohm"]

    # 2. Studio Merge Runs: adds merged run INTO the collection alongside original runs (default replace_originals=False)
    mblk = session.add_block(
        tab.tab_id,
        "merge_runs",
        output_var="runs_m",
        params={
            "source_runs": ["CTC_50.0V_1000Ohm", "CTC_51.0V_1050Ohm"],
            "merged_run_name": "CTC_50.5V_1025Ohm_merged",
            "replace_originals": False,
            "save_npz": True,
            "emit_standalone_var": True,
            "standalone_var": "only_merged",
        },
    )
    execute_tab_pipeline(session, tab.tab_id)
    assert mblk.last_error is None

    out_col = tab.variables["runs_m"].value
    assert "CTC_50.5V_1025Ohm_merged" in out_col
    assert "CTC_50.0V_1000Ohm" in out_col and "CTC_51.0V_1050Ohm" in out_col
    assert "CTC_52.0V_1100Ohm" in out_col
    assert out_col["CTC_50.5V_1025Ohm_merged"].num_acquisitions == n_50 + n_51

    # Saved .npz cache file exists and reloads cleanly!
    npz_file = tmp_path / "processed_npz" / "CTC_50.5V_1025Ohm_merged.npz"
    assert npz_file.exists()
    reloaded_npz = pl.load_waveforms(npz_file)
    assert reloaded_npz.num_acquisitions == n_50 + n_51

    # Optional standalone variable exists as a 1-run RunCollection!
    assert "only_merged" in tab.variables
    assert tab.variables["only_merged"].value.names == ["CTC_50.5V_1025Ohm_merged"]

    # Auto-parsed metadata for merged run
    assert np.isclose(session.run_metadata["CTC_50.5V_1025Ohm_merged"]["resistance_ohm"], 1025.0)
    assert np.isclose(session.run_metadata["CTC_50.5V_1025Ohm_merged"]["voltage_v"], 50.5)

    # 3. Toggle replace_originals=True -> original source runs replaced, unrelated runs kept!
    mblk.params["replace_originals"] = True
    mblk.params["emit_standalone_var"] = False
    execute_tab_pipeline(session, tab.tab_id)
    assert mblk.last_error is None
    rep_col = tab.variables["runs_m"].value
    assert "CTC_50.5V_1025Ohm_merged" in rep_col
    assert "CTC_50.0V_1000Ohm" not in rep_col
    assert "CTC_51.0V_1050Ohm" not in rep_col
    assert "CTC_52.0V_1100Ohm" in rep_col
    assert "SiPM_SPE_50.0V" in rep_col
    assert "only_merged" not in tab.variables

    # 4. Single-run Merge Runs works cleanly as rename/duplicate (with optional standalone export)
    single_core = pl.merge_datasets([session.raw_runs["CTC_52.0V_1100Ohm"]], run_name="CTC_52.0V_copy")
    assert single_core.num_acquisitions == session.raw_runs["CTC_52.0V_1100Ohm"].num_acquisitions
    assert single_core.run_name == "CTC_52.0V_copy"

    mblk_single = session.add_block(
        tab.tab_id,
        "merge_runs",
        output_var="runs_renamed",
        params={
            "source_runs": ["CTC_52.0V_1100Ohm"],
            "merged_run_name": "CTC_52.0V_renamed",
            "replace_originals": True,
            "save_npz": False,
            "emit_standalone_var": True,
            "standalone_var": "solo_renamed",
        },
    )
    execute_tab_pipeline(session, tab.tab_id)
    assert mblk_single.last_error is None
    ren_col = tab.variables["runs_renamed"].value
    assert "CTC_52.0V_renamed" in ren_col and "CTC_52.0V_1100Ohm" not in ren_col
    assert tab.variables["solo_renamed"].value.names == ["CTC_52.0V_renamed"]

    # 5. Export compiles & validates cleanly (local emits save_dataset_cache; Colab default omits local PROCESSED_DIR)
    script_local, nb_local = build_multi_tab_export(
        session, [tab.tab_id], title="Merge Runs Export", execution_mode="local"
    )
    compile(script_local, "<merge_runs_export_local>", "exec")
    assert "pl.merge_datasets" in script_local
    assert "pl.save_dataset_cache" in script_local
    nbformat.validate(nb_local)

    script_colab, nb_colab = build_multi_tab_export(
        session, [tab.tab_id], title="Merge Runs Colab", execution_mode="colab_drive"
    )
    compile(script_colab, "<merge_runs_export_colab>", "exec")
    assert "pl.merge_datasets" in script_colab
    assert "PROCESSED_DIR" not in script_colab
    assert ".npz" not in script_colab
    nbformat.validate(nb_colab)


def test_v33_crop_time_window_to_fit_function_rebin_and_multi_gaussian_bugfix() -> None:
    """Reproduces Crop Time Window -> Waveform View -> Extract Features -> Fit Function
    with narrow multi-Gaussian peaks + rare huge outliers so 99% of raw full range is zero.
    """
    rng = np.random.default_rng(314)
    dt = 8e-10
    n_samples = 1500
    t = -200e-9 + np.arange(n_samples, dtype=np.float64) * dt

    pulse_main = np.exp(-0.5 * ((t - 20e-9) / 4e-9) ** 2)
    pulse_late = np.exp(-0.5 * ((t - 600e-9) / 20e-9) ** 2)

    # 600 events: 3 crisp narrow peaks inside [-50, 100] ns + 5 huge outliers (100x larger!) + late pulses
    n_events = 600
    amps_3peaks = np.concatenate(
        [
            rng.normal(0.015, 0.0012, size=200),
            rng.normal(0.030, 0.0012, size=200),
            rng.normal(0.045, 0.0012, size=195),
            rng.uniform(4.0, 5.0, size=5),  # rare saturated/cosmic outliers stretching raw range 100x!
        ]
    )
    rng.shuffle(amps_3peaks)
    wfms = (
        amps_3peaks[:, None] * pulse_main[None, :]
        + rng.normal(0.0, 0.0002, size=(n_events, n_samples))
    ).astype(np.float32)
    wfms[:40] += (2.5 * pulse_late[None, :]).astype(np.float32)

    meta = pl.AcquisitionMetadata(dt, n_samples, n_events, float(t[0]), float(t[-1] + dt), 50.0)
    session = StudioSession(session_id="crop-fit-bugfix")
    session.raw_runs.add(pl.WaveformDataset("narrow_peaks", t, wfms, meta), name="narrow_peaks")
    session.raw_version += 1

    tab = session.active_tab
    crop = session.add_block(tab.tab_id, "crop_time_window", output_var="runs_crop", params={"start_ns": -50.0, "end_ns": 100.0})
    wview = session.add_block(tab.tab_id, "waveform_view")
    execute_tab_pipeline(session, tab.tab_id)

    # Adding Extract Features AFTER Crop Time Window clamps its initial windows to cropped runs!
    ef = session.add_block(tab.tab_id, "extract_features", output_var="feats")
    assert ef.params["gate_end_ns"] <= 100.0

    # Fit Function with fit_min / fit_max around the 3 narrow peaks and rebin_to_fit_range=True!
    fit = session.add_block(
        tab.tab_id,
        "curve_fit",
        output_var="fit_3p",
        params={
            "metric": "area_vs",
            "bins": 180,
            "model_choice": "multi_gaussian",
            "num_peaks": 3,
            "rebin_to_fit_range": True,
            "fit_min": 0.5e-10,
            "fit_max": 5.5e-10,
        },
    )
    execute_tab_pipeline(session, tab.tab_id)

    assert crop.last_error is None
    assert wview.last_error is None
    assert ef.last_error is None
    assert fit.last_error is None, f"Narrow-peak multi-Gaussian fit failed: {fit.last_error}"

    # Verify histogram bins were focused tightly on [0.5e-10, 5.5e-10] (NOT wasted on 5e-8 outliers!)
    fig = tab.block_results[fit.block_id].figure
    assert fig is not None
    bin_x = np.asarray(fig.data[0].x, dtype=float)
    bins_in_fit = int(np.sum((bin_x >= 0.5e-10) & (bin_x <= 5.5e-10)))
    assert bins_in_fit >= 140  # >75% of the 180 bins focused inside fit_range!

    # Verify all 3 narrow peaks were accurately resolved!
    fr: pl.FitResult = tab.variables["fit_3p"].value
    means = sorted(fr.parameters[f"mean_{k}"] for k in (1, 2, 3))
    expected_unit_area = float(np.trapezoid(pulse_main[(t >= -50e-9) & (t <= 100e-9)], x=t[(t >= -50e-9) & (t <= 100e-9)]))
    assert np.isclose(means[0], 0.015 * expected_unit_area, rtol=0.08)
    assert np.isclose(means[1], 0.030 * expected_unit_area, rtol=0.08)
    assert np.isclose(means[2], 0.045 * expected_unit_area, rtol=0.08)

    # Verify changing Crop Time Window updates Fit Function's uirevision so Plotly rescales cleanly
    uirev_before = fig.layout.uirevision
    crop.params["start_ns"] = -20.0
    crop.params["end_ns"] = 80.0
    execute_tab_pipeline(session, tab.tab_id)
    assert tab.block_results[fit.block_id].figure.layout.uirevision != uirev_before

    # Export emits focused value_range and compiles cleanly
    script, nb = build_multi_tab_export(session, [tab.tab_id], title="Crop Fit Export")
    compile(script, "<crop_fit_export>", "exec")
    assert "value_range=" in script
    nbformat.validate(nb)


def test_v34_soft_dark_theme_customization_and_desktop_download_bridge(tmp_path: Path) -> None:
    import base64
    from pulselab_studio import DEFAULT_THEME_NAME, STUDIO_THEMES, apply_theme_to_figure, resolve_theme
    from pulselab_studio.app import _DesktopDownloadApi, build_arg_parser

    # 1. Default theme is soft_dark (NOT harsh #000000 AMOLED!)
    default_t = resolve_theme(user_config_path=tmp_path / "nonexistent.json")
    assert default_t["name"] == DEFAULT_THEME_NAME == "soft_dark"
    assert default_t["color_scheme"] == "dark"
    assert default_t["bg_app"].lower() != "#000000"
    assert default_t["bg_surface"].lower() != "#000000"
    assert set(STUDIO_THEMES) >= {"soft_dark", "warm_dark", "light"}

    # 2. Custom JSON theme file cleanly overrides individual tokens & syncs Mantine dark scale
    custom_path = tmp_path / "my_theme.json"
    custom_path.write_text(
        json.dumps({"base": "soft_dark", "bg_app": "#232834", "primary_color": "teal"}),
        encoding="utf-8",
    )
    custom_t = resolve_theme(custom_path)
    assert custom_t["bg_app"] == "#232834"
    assert custom_t["primary_color"] == "teal"
    assert custom_t["mantine_dark"][7] == "#232834"

    # 3. Plotly figure theming adapts cleanly between soft dark and light
    raw_fig = pl.plot_xy_fit([1.0, 2.0, 3.0], [2.0, 4.0, 6.0])
    dark_fig = apply_theme_to_figure(raw_fig, default_t)
    light_fig = apply_theme_to_figure(raw_fig, STUDIO_THEMES["light"])
    assert dark_fig is not None and dark_fig.layout.paper_bgcolor == default_t["plot_paper"]
    assert light_fig is not None and light_fig.layout.paper_bgcolor == "#ffffff"

    # 4. App layout uses dark forceColorScheme, exposes Theme switcher, Save-to-Path, and desktop download JS bridge
    app = create_app(default_theme="soft_dark")
    root_tree = _to_json_tree(app.layout)
    root_str = json.dumps(root_tree)
    assert '"forceColorScheme": "dark"' in root_str
    assert "select-studio-theme" in root_str
    assert "btn-save-project-path" in root_str
    assert "save_downloaded_file" in app.index_string
    assert build_arg_parser().parse_args(["--theme", "warm_dark"]).theme == "warm_dark"

    # 5. Desktop pywebview download bridge saves decoded bytes to chosen native dialog path
    out_file = tmp_path / "saved_from_desktop.pulselab"

    class _FakeWebview:
        SAVE_DIALOG = 20

    class _FakeWindow:
        def create_file_dialog(self, mode: int, directory: str = "", save_filename: str = "") -> tuple[str]:
            assert mode == 20 and save_filename == "my_proj.pulselab"
            return (str(out_file),)

    api = _DesktopDownloadApi(_FakeWebview, initial_dir=str(tmp_path))
    api.attach_window(_FakeWindow())
    payload = b"\x1f\x8btest-pulselab-bytes"
    res = api.save_downloaded_file("my_proj.pulselab", base64.b64encode(payload).decode("ascii"))
    assert res["saved"] is True
    assert out_file.exists() and out_file.read_bytes() == payload


def test_studio_app_and_desktop_launch_helpers(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    import builtins
    import socket

    from pulselab_studio import app as studio_app

    parser = studio_app.build_arg_parser()
    args_default = parser.parse_args([])
    assert args_default.app is False and args_default.desktop is False

    args_app = parser.parse_args(["--app", "--port", "0"])
    assert args_app.app is True and args_app.desktop is False and args_app.port == 0

    args_desk = parser.parse_args(["--desktop", "--project", "work.pulselab"])
    assert args_desk.desktop is True and args_desk.app is False and args_desk.project == "work.pulselab"

    with pytest.raises(SystemExit):
        parser.parse_args(["--app", "--desktop"])

    # Wildcard hosts resolve to loopback URL
    assert studio_app._build_server_url("0.0.0.0", 8050) == "http://127.0.0.1:8050"
    assert studio_app._resolve_port("127.0.0.1", 0) > 0

    # Busy port triggers automatic free-port fallback when allowed
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as blocker:
        blocker.bind(("127.0.0.1", 0))
        blocker.listen(1)
        busy_port = int(blocker.getsockname()[1])
        fallback_port = studio_app._resolve_port("127.0.0.1", busy_port, allow_fallback=True)
        assert fallback_port != busy_port and fallback_port > 0

    # --app uses Chromium binary when available
    launched: list[list[str]] = []
    monkeypatch.setattr(studio_app, "_find_chromium_binary", lambda: "/usr/bin/chromium")
    monkeypatch.setattr(
        studio_app.subprocess,
        "Popen",
        lambda cmd, **_kwargs: launched.append(list(cmd)),
    )
    assert studio_app._open_webapp_window("http://127.0.0.1:8050") == "app"
    assert launched == [["/usr/bin/chromium", "--app=http://127.0.0.1:8050", "--new-window"]]

    # --app falls back to default browser when no Chromium binary is found
    opened_urls: list[str] = []
    monkeypatch.setattr(studio_app, "_find_chromium_binary", lambda: None)
    monkeypatch.setattr(studio_app.webbrowser, "open", lambda url, new=1: opened_urls.append(url) or True)
    assert studio_app._open_webapp_window("http://127.0.0.1:8050") == "browser"
    assert opened_urls == ["http://127.0.0.1:8050"]

    # --desktop gives a helpful message and exits cleanly when pywebview is not installed
    monkeypatch.undo()
    real_import = builtins.__import__

    def _no_webview(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "webview":
            raise ImportError("No module named 'webview'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_webview)
    with pytest.raises(SystemExit) as exc_info:
        studio_app._run_desktop_mode(create_app(), "127.0.0.1", 0)
    assert exc_info.value.code == 1
    assert "pulselab-studio[desktop]" in capsys.readouterr().err


def test_v35_desktop_dispatch_csv_colab_npz_fix_merge_single_and_drag_ux(tmp_path: Path) -> None:
    # 1. Missing file raises FileNotFoundError (NOT "Could not auto-detect oscilloscope format")
    missing = tmp_path / "does_not_exist.csv"
    with pytest.raises(FileNotFoundError, match="Waveform file not found"):
        pl.load_waveforms(missing)
    with pytest.raises(FileNotFoundError, match="Waveform file not found"):
        pl.inspect_metadata(missing)

    # 2. Desktop download JS bridge intercepts dispatchEvent (FileSaver.js / dcc.Download), click(), and URL.createObjectURL
    app = create_app(default_data_dir=str(tmp_path))
    assert "EventTarget.prototype.dispatchEvent" in app.index_string
    assert "HTMLAnchorElement.prototype.click" in app.index_string
    assert "URL.createObjectURL" in app.index_string
    assert "save_downloaded_file" in app.index_string

    # 3. Export PROCESSED_DIR field, resizable sidebar handles, pipeline drag store, and canvas bottom padding exist
    root_str = json.dumps(_to_json_tree(app.layout))
    assert '"input-export-processed-dir"' in root_str
    assert '"pl-resize-left"' in root_str
    assert '"pl-resize-right"' in root_str
    assert '"sidebar-width-store"' in root_str
    assert '"pipeline-reorder-store"' in root_str
    assert '"paddingBottom": "45vh"' in root_str

    # 4. Pipeline drag-and-drop reordering works cleanly in StudioSession + render_pipeline_list
    session = StudioSession(session_id="v35-drag-test")
    _populate_lab_runs(session)
    tab = session.active_tab
    b1 = session.add_block(tab.tab_id, "baseline_subtraction")
    b2 = session.add_block(tab.tab_id, "invert_polarity")
    b3 = session.add_block(tab.tab_id, "merge_runs")
    execute_tab_pipeline(session, tab.tab_id)

    pipe_str = json.dumps(_to_json_tree(render_pipeline_list(session, tab)))
    assert '"pl-pipe-item"' in pipe_str
    assert '"draggable": "true"' in pipe_str
    assert f'"data-block-id": "{b1.block_id}"' in pipe_str

    assert session.reorder_block(tab.tab_id, b3.block_id, 0) is True
    assert [b.block_id for b in tab.blocks] == [b3.block_id, b1.block_id, b2.block_id]
    assert session.reorder_block(tab.tab_id, b3.block_id, 0) is False  # no-op when already at target

    # 5. Merge Runs inspector has clean wording without "2+" or "pick 2 or more"
    tab.selected_block_id = b3.block_id
    insp_str = json.dumps(_to_json_tree(render_settings_inspector(session, tab)))
    assert "pick 2 or more" not in insp_str.lower()
    assert "2+ runs" not in insp_str.lower()

    # 6. Explicit Drive PROCESSED_DIR in Colab export emits PROCESSED_DIR + _load_run
    colab_custom, _ = build_multi_tab_export(
        session,
        [tab.tab_id],
        execution_mode="colab_drive",
        processed_dir="/content/drive/MyDrive/PulseLabProcessed",
    )
    compile(colab_custom, "<colab_explicit_processed>", "exec")
    assert "PROCESSED_DIR = Path('/content/drive/MyDrive/PulseLabProcessed')" in colab_custom
    assert "def _load_run" in colab_custom


def test_v36_output_overlay_scale_match_palettes_batch_scc_ly_badges_and_drag_snap(tmp_path: Path) -> None:
    from pulselab_studio.output_builder import OUTPUT_COLOR_PALETTES, sample_palette_colors

    # 1. Header order: badge-global-runs appears BEFORE studio-busy-indicator (next to title)
    app = create_app(default_data_dir=str(tmp_path))
    layout_str = json.dumps(_to_json_tree(app.layout))
    pos_title = layout_str.find('"PulseLab Studio"')
    pos_runs = layout_str.find('"badge-global-runs"')
    pos_busy = layout_str.find('"studio-busy-indicator"')
    assert 0 < pos_title < pos_runs < pos_busy

    # 2. Pipeline drag-and-drop uses unlimited-range snapping inside #left-pipeline-dropzone + Escape cancel
    assert '"left-pipeline-dropzone"' in layout_str
    assert "findNearestPipeSnap" in app.index_string
    assert 'ev.key === "Escape"' in app.index_string

    # 3. Functional badges replace B / S everywhere in BLOCK_CATALOG, and collapsible Legend is pinned at bottom-left
    all_codes = {spec["badge_code"] for spec in BLOCK_CATALOG.values()}
    assert "B" not in all_codes and "S" not in all_codes
    assert {"SIG", "TRF", "CUT", "fx", "PLT", "OUT", "FIT", "CAL", "MD"} <= all_codes
    assert '"left-badge-legend-footer"' in layout_str
    assert '"accordion-badge-legend"' in layout_str
    assert '"left-sidebar-scroll"' in layout_str and '"right-sidebar-scroll"' in layout_str
    assert '"paddingBottom": "35vh"' in layout_str
    pos_last_block = layout_str.find('"+ Section / Note"')
    pos_legend = layout_str.find('"left-badge-legend-footer"')
    assert 0 < pos_last_block < pos_legend

    # 4. Clean Settings scope badge: SINGLE RUN / N RUNS / BATCH with NO run names in the pill
    session = StudioSession(session_id="v36-test")
    _populate_lab_runs(session)
    tab = session.active_tab
    bl = session.add_block(tab.tab_id, "baseline_subtraction", output_var="runs_bl")
    execute_tab_pipeline(session, tab.tab_id)
    assert tab.resolved_scopes[bl.block_id][0] == "BATCH"
    bl.scope_mode = "subset"
    bl.target_runs = ["CTC_50.0V_1000Ohm", "CTC_51.0V_1050Ohm"]
    execute_tab_pipeline(session, tab.tab_id)
    assert tab.resolved_scopes[bl.block_id][0] == "2 RUNS"
    bl.target_runs = ["CTC_50.0V_1000Ohm"]
    execute_tab_pipeline(session, tab.tab_id)
    assert tab.resolved_scopes[bl.block_id][0] == "SINGLE RUN"
    insp_single = json.dumps(_to_json_tree(render_settings_inspector(session, tab)))
    assert "SINGLE RUN: CTC_50.0V_1000Ohm" not in insp_single
    assert '"SINGLE RUN"' in insp_single

    # 5. Output / Overlay: exact fit-to-histogram scale matching across different bin widths & norm modes + >250 bins + axes + temperature palette
    bl.scope_mode = "batch"
    bl.target_runs = []
    ef = session.add_block(tab.tab_id, "extract_features", output_var="feats")
    fit_blk = session.add_block(
        tab.tab_id,
        "curve_fit",
        output_var="fit_pk",
        params={"metric": "area_vs", "bins": 120, "model_choice": "gaussian"},
    )
    fit_blk.scope_mode = "subset"
    fit_blk.target_runs = ["CTC_50.0V_1000Ohm"]
    out_blk = session.add_block(
        tab.tab_id,
        "output_view",
        output_var="out_ov",
        params={
            "output_mode": "overlay",
            "source_vars": ["feats", "fit_pk"],
            "overlay_metric": "area_vs",
            "overlay_bins": 40,  # 3x wider bins than the 120-bin fit!
            "overlay_norm_mode": "none",
            "overlay_match_fit_scale": True,
            "overlay_hist_style": "filled",
            "log_y": True,
            "x_min": 1.0e-7,
            "x_max": 3.5e-7,
            "color_palette": "temperature_blue_red",
            "pub_frame": True,
            "legend_pos": "top_right",
        },
    )
    # Use single run in feats for clean 1-to-1 peak comparison
    ef.scope_mode = "subset"
    ef.target_runs = ["CTC_50.0V_1000Ohm"]
    execute_tab_pipeline(session, tab.tab_id)
    assert fit_blk.last_error is None
    assert out_blk.last_error is None

    ov_fig = tab.block_results[out_blk.block_id].figure
    assert ov_fig is not None
    hist_y = np.asarray(ov_fig.data[0].y, dtype=float)
    fit_y = np.asarray(ov_fig.data[1].y, dtype=float)
    # Fit curve peak MUST closely match the re-binned histogram peak (ratio near 1.0, NOT off by 3x!)
    ratio = float(np.max(fit_y) / np.max(hist_y))
    assert 0.70 <= ratio <= 1.35, f"Expected scaled fit peak to match histogram peak, got ratio={ratio:.3f}"
    assert ov_fig.layout.yaxis.type == "log"
    assert ov_fig.layout.xaxis.mirror is True

    # Verify >250 bins (e.g. 600 bins) works cleanly with exact density integral = 1.0
    out_blk.params["overlay_bins"] = 600
    out_blk.params["overlay_norm_mode"] = "density"
    out_blk.params["log_y"] = False
    execute_tab_pipeline(session, tab.tab_id)
    assert out_blk.last_error is None
    f_600 = tab.block_results[out_blk.block_id].figure
    hx600 = np.asarray(f_600.data[0].x, dtype=float)
    hy600 = np.asarray(f_600.data[0].y, dtype=float)
    assert len(hy600) == 600
    assert np.isclose(np.sum(hy600 * (hx600[1] - hx600[0])), 1.0, rtol=1e-3)

    # Verify both density and peak=1 normalization keep histogram & fit curve tightly aligned
    for nmode in ("density", "peak"):
        out_blk.params["overlay_bins"] = 50
        out_blk.params["overlay_norm_mode"] = nmode
        execute_tab_pipeline(session, tab.tab_id)
        assert out_blk.last_error is None
        f_cur = tab.block_results[out_blk.block_id].figure
        hy = np.asarray(f_cur.data[0].y, dtype=float)
        fy = np.asarray(f_cur.data[1].y, dtype=float)
        if nmode == "peak":
            assert np.isclose(np.max(hy), 1.0, rtol=1e-4)
        assert 0.65 <= float(np.max(fy) / np.max(hy)) <= 1.35

    # Temperature palette: cold maps to blue (B > R), hot maps to red (R > B)
    assert "temperature_blue_red" in OUTPUT_COLOR_PALETTES
    t_cols = sample_palette_colors("temperature_blue_red", 2, values=[-20.0, 40.0])
    cold_r, cold_b = int(t_cols[0][1:3], 16), int(t_cols[0][5:7], 16)
    hot_r, hot_b = int(t_cols[1][1:3], 16), int(t_cols[1][5:7], 16)
    assert cold_b > cold_r and hot_r > hot_b

    # Output contextual inspector has persistent collapsible sections and hides histogram controls when no features selected
    out_blk.params["_open_sections"] = ["out-axes", "out-style"]
    tab.selected_block_id = out_blk.block_id
    out_insp_feat = json.dumps(_to_json_tree(render_settings_inspector(session, tab)))
    assert "Histogram & Scaling" in out_insp_feat
    assert "Axes, Ranges & Labels" in out_insp_feat
    assert "Colors & Style" in out_insp_feat
    assert '"out-axes", "out-style"' in out_insp_feat
    assert ov_fig.layout.height <= 376
    assert ov_fig.layout.xaxis.automargin is True
    out_blk.params["source_vars"] = ["fit_pk"]
    out_insp_nofeat = json.dumps(_to_json_tree(render_settings_inspector(session, tab)))
    assert "Histogram bins (10" not in out_insp_nofeat

    # 6. Batch Single-Cell Calibration + Batch Light Yield (WIP) with smart temperature/resistance pairing!
    batch_session = StudioSession(session_id="v36-batch-ly")
    rng = np.random.default_rng(2026)
    dt = 1e-9
    t = -40e-9 + np.arange(300, dtype=np.float64) * dt
    shape = np.exp(-0.5 * ((t - 15e-9) / 6e-9) ** 2)
    unit_area = float(np.trapezoid(shape, x=t))
    meta = pl.AcquisitionMetadata(dt, 300, 320, float(t[0]), float(t[-1] + dt), 50.0)

    for res_ohm, sc_amp, ly_pe in ((1000, 0.008, 250.0), (1050, 0.010, 210.0), (1100, 0.012, 175.0)):
        # Single-cell run with 1-cell Gaussian around sc_amp
        a_sc = rng.normal(sc_amp, sc_amp * 0.08, size=320)
        w_sc = (a_sc[:, None] * shape[None, :] + rng.normal(0, 1e-4, size=(320, 300))).astype(np.float32)
        sc_name = f"CTC_PT{res_ohm}_50.0V_SC"
        batch_session.raw_runs.add(pl.WaveformDataset(sc_name, t, w_sc, meta), name=sc_name)

        # Crystal run with photopeak at ly_pe * sc_amp
        a_cr = rng.normal(ly_pe * sc_amp, ly_pe * sc_amp * 0.05, size=320)
        w_cr = (a_cr[:, None] * shape[None, :] + rng.normal(0, 1e-4, size=(320, 300))).astype(np.float32)
        cr_name = f"CTC_PT{res_ohm}_50.0V"
        batch_session.raw_runs.add(pl.WaveformDataset(cr_name, t, w_cr, meta), name=cr_name)

    batch_session.raw_version += 1
    batch_session.auto_parse_run_metadata()

    t_cal = batch_session.active_tab
    t_cal.title = "Batch Calib"
    t_cal.selected_runs = [r for r in batch_session.raw_runs.names if r.endswith("_SC")]
    batch_session.add_block(t_cal.tab_id, "extract_features", output_var="f_sc")
    scc_blk = batch_session.add_block(
        t_cal.tab_id,
        "single_cell_calibration",
        output_var="calib_batch",
        params={"mode": "feature_mean", "metric": "area_vs"},
    )
    execute_tab_pipeline(batch_session, t_cal.tab_id)
    assert scc_blk.last_error is None
    assert t_cal.variables["calib_batch"].kind == "calibration_collection"
    assert len(t_cal.variables["calib_batch"].value) == 3
    assert t_cal.resolved_scopes[scc_blk.block_id][0] == "BATCH"
    assert "calib_batch" in batch_session.available_calibrations(t_cal.tab_id)

    t_ly = batch_session.create_tab("Batch LY", selected_runs=[r for r in batch_session.raw_runs.names if not r.endswith("_SC")])
    batch_session.add_block(t_ly.tab_id, "extract_features", output_var="f_cr")
    ly_blk = batch_session.add_block(
        t_ly.tab_id,
        "light_yield",
        output_var="ly_batch",
        params={"calib_name": "calib_batch", "energy_kev": 511.0, "with_linear_bg": False, "bins": 80},
    )
    out_ly = batch_session.add_block(
        t_ly.tab_id,
        "output_view",
        output_var="ly_trend",
        params={
            "output_mode": "trend",
            "source_vars": ["ly_batch"],
            "x_source": "meta:resistance_ohm",
            "y_series": ["ly_batch::photoelectrons"],
        },
    )
    execute_tab_pipeline(batch_session, t_ly.tab_id)
    assert ly_blk.last_error is None, f"Batch Light Yield failed: {ly_blk.last_error}"
    assert t_ly.variables["ly_batch"].kind == "light_yield_collection"
    ly_vals = t_ly.variables["ly_batch"].value
    assert len(ly_vals) == 3
    # Verify exact temperature/resistance pairing recovered the true ~250, ~210, ~175 p.e.!
    assert np.isclose(ly_vals["CTC_PT1000_50.0V"].photoelectrons, 250.0, rtol=0.06)
    assert np.isclose(ly_vals["CTC_PT1050_50.0V"].photoelectrons, 210.0, rtol=0.06)
    assert np.isclose(ly_vals["CTC_PT1100_50.0V"].photoelectrons, 175.0, rtol=0.06)
    assert out_ly.last_error is None
    assert len(t_ly.variables["ly_trend"].value) == 3

    # Export of batch SCC + batch LY compiles and validates cleanly
    script_ly, nb_ly = build_multi_tab_export(batch_session, [t_cal.tab_id, t_ly.tab_id], title="Batch LY Export")
    compile(script_ly, "<batch_ly_export>", "exec")
    nbformat.validate(nb_ly)

    # 7. Batch Single-Cell Calibration partial-failure warning: keeps good runs, warns on failed run, allows inspecting it
    warn_session = StudioSession(session_id="v36-scc-partial-warn")
    rng_w = np.random.default_rng(123)
    # 2 good multi-peak finger runs + 1 bad constant/flat run that cannot fit 2 finger peaks
    for rname in ("good_sc_1", "good_sc_2"):
        ks = rng_w.choice([0, 1, 2, 3], size=800, p=[0.25, 0.35, 0.25, 0.15])
        amps = rng_w.normal(ks * 0.015, 0.0014)
        wfms = (amps[:, None] * shape[None, :] + rng_w.normal(0, 5e-5, size=(800, 300))).astype(np.float32)
        m_w = pl.AcquisitionMetadata(dt, 300, 800, float(t[0]), float(t[-1] + dt), 50.0)
        warn_session.raw_runs.add(pl.WaveformDataset(rname, t, wfms, m_w), name=rname)
    # Bad run: single narrow spike with zero spread (cannot detect 2 distinct finger peaks!)
    bad_wfms = np.zeros((200, 300), dtype=np.float32)
    m_bad = pl.AcquisitionMetadata(dt, 300, 200, float(t[0]), float(t[-1] + dt), 50.0)
    warn_session.raw_runs.add(pl.WaveformDataset("bad_flat_sc", t, bad_wfms, m_bad), name="bad_flat_sc")
    warn_session.raw_version += 1

    tw = warn_session.active_tab
    warn_session.add_block(tw.tab_id, "extract_features", output_var="fw")
    scc_w = warn_session.add_block(
        tw.tab_id,
        "single_cell_calibration",
        output_var="calib_partial",
        params={"mode": "peaks_linear", "metric": "area_vs", "num_peaks": 3, "bins": 120},
    )
    execute_tab_pipeline(warn_session, tw.tab_id)
    assert scc_w.last_error is None  # Partial failure MUST NOT abort the whole batch!
    assert len(tw.variables["calib_partial"].value) == 2
    assert "good_sc_1" in tw.variables["calib_partial"].value and "bad_flat_sc" not in tw.variables["calib_partial"].value
    res_w = tw.block_results[scc_w.block_id]
    assert res_w.warnings and any("bad_flat_sc" in w for w in res_w.warnings)
    assert any(row[0] == "bad_flat_sc" and "FAILED" in str(row[-1]) for row in res_w.table_rows)

    # Can still inspect the failed run directly in 'Inspect Single Run' mode!
    scc_w.params["display_mode"] = "single"
    scc_w.params["inspect_run"] = "bad_flat_sc"
    execute_tab_pipeline(warn_session, tw.tab_id)
    assert scc_w.last_error is None
    assert tw.block_results[scc_w.block_id].figure is not None


# ---------------------------------------------------------------------------
# 10. Studio v3.7 Tests: Multi-Window Handling, Folder Catalog, PT1000 Converter,
#     Gaussian+Exp / Peak-Relative Fit, Relative Cut, Transparent LY,
#     Figure Studio (Paper Mode), .pulselab Persistence & Zero Duplicate DOM IDs
# ---------------------------------------------------------------------------


def test_v37_multiwindow_catalog_pt1000_analysis_figure_studio_and_zero_dup_ids(tmp_path: Path) -> None:
    from pulselab_studio.figure_studio import (
        collect_figure_data_sources,
        ensure_paper_spec,
        export_figure_studio_bytes,
        render_figure_studio_controls,
        render_figure_studio_preview,
    )
    from pulselab_studio.layout import render_catalog_modal_body
    from pulselab_studio.pipeline import collect_output_source_vars

    rng = np.random.default_rng(3700)
    data_dir = tmp_path / "hetero_runs"
    data_dir.mkdir()

    # Build 3 runs on disk:
    # - 2 crystal runs with DIFFERENT acquisition windows/dt (500 ns @ 1 ns vs 900 ns @ 2 ns),
    #   one with 10% anomalous pre-trigger pile-up baselines
    # - 1 single-cell run (_SC) with its own window
    specs = [
        ("2026-12-22_CTC_PT802_50.1V_241Am", -80e-9, 1e-9, 500, 140, 0.22, 16),
        ("2026-12-22_CTC_PT1000_52.0V_241Am", -120e-9, 2e-9, 450, 140, 0.17, 0),
        ("2026-12-22_CTC_PT802_50.1V_SC", -60e-9, 1e-9, 300, 120, 0.015, 0),
    ]
    for rname, t0, dt, n_pts, n_acq, mean_amp, n_anom in specs:
        t = t0 + np.arange(n_pts, dtype=np.float64) * dt
        wfms = np.zeros((n_acq, n_pts), dtype=np.float32)
        for i in range(n_acq):
            amp = max(0.002, float(rng.normal(mean_amp, mean_amp * 0.06)))
            shape = np.where(t >= 0.0, np.exp(-t / 40e-9) - np.exp(-t / 5e-9), 0.0)
            shape = shape / max(float(np.max(shape)), 1e-12)
            bl = 0.004 + (0.045 if i < n_anom else 0.0)
            wfms[i] = (bl + amp * shape + rng.normal(0.0, 3e-4, size=n_pts)).astype(np.float32)
        meta = pl.AcquisitionMetadata(dt, n_pts, n_acq, float(t[0]), float(t[-1] + dt), 50.0)
        pl.save_dataset_cache(pl.WaveformDataset(rname, t, wfms, meta), data_dir / f"{rname}.npz")

    # 1. Header-only Folder Catalog scan detects mismatched durations/dt & renders modal body cleanly
    session = StudioSession(session_id="v37-full")
    cat_rows = session.scan_folder_catalog(data_dir)
    assert len(cat_rows) == 3
    assert any(r["warnings"] for r in cat_rows)
    cat_ui = _to_json_tree(render_catalog_modal_body(session))
    cat_ids: list[str] = []
    _collect_all_ids(cat_ui, cat_ids)
    assert len(cat_ids) == len(set(cat_ids))

    # Exclude none and load all 3 runs
    loaded_names = session.load_folder(data_dir)
    assert len(loaded_names) == 3
    assert len(session.get_loaded_geometry_warnings()) >= 1

    # 2. Built-in editable PT1000 -> Temperature converter (IEC 60751 and Linear)
    n_conv = session.convert_pt1000_metadata()
    assert n_conv == 3
    assert "temperature_c" in session.run_metadata_columns
    assert "temperature_k" in session.run_metadata_columns
    assert np.isclose(session.run_metadata["2026-12-22_CTC_PT1000_52.0V_241Am"]["temperature_c"], 0.0, atol=0.1)
    assert session.run_metadata["2026-12-22_CTC_PT802_50.1V_241Am"]["temperature_c"] < -45.0

    # 3. Tab 1: Calibration with pooled features (Merge Runs on features!)
    tab1 = session.active_tab
    session.rename_tab(tab1.tab_id, "Calib SC")
    tab1.selected_runs = ["2026-12-22_CTC_PT802_50.1V_SC"]
    session.add_block(
        tab1.tab_id,
        "baseline_subtraction",
        output_var="sc_bl",
        params={"window_mode": "fraction", "fraction": 0.08, "method": "median"},
    )
    session.add_block(
        tab1.tab_id,
        "extract_features",
        input_var="sc_bl",
        output_var="sc_feats",
        params={"gate_mode": "full_record", "include_baseline_deviation": True},
    )
    m_feat_blk = session.add_block(
        tab1.tab_id,
        "merge_runs",
        input_var="sc_feats",
        output_var="sc_feats_pooled",
        params={
            "source_runs": ["2026-12-22_CTC_PT802_50.1V_SC"],
            "merged_run_name": "SC_global",
            "replace_originals": True,
        },
    )
    scc_blk = session.add_block(
        tab1.tab_id,
        "single_cell_calibration",
        input_var="sc_feats_pooled",
        output_var="calib_global",
        params={"mode": "feature_mean", "metric": "area_vs"},
    )
    execute_tab_pipeline(session, tab1.tab_id)
    assert m_feat_blk.last_error is None
    assert scc_blk.last_error is None
    assert tab1.variables["sc_feats_pooled"].kind == "features"
    assert tab1.variables["calib_global"].kind == "calibration"

    # 4. Tab 2: Multi-window Crystal analysis (fractional BL + anomaly warning + Resample Grid +
    #    Full-record Extract Features + Gaussian+Exp batch fit + Fit-guided Relative Cut +
    #    Peak-relative Double-Exp tail fit + Transparent Light Yield from fit_collection + Figure Studio)
    tab2 = session.create_tab(
        "Crystal Analysis",
        selected_runs=["2026-12-22_CTC_PT802_50.1V_241Am", "2026-12-22_CTC_PT1000_52.0V_241Am"],
    )
    bl_blk = session.add_block(
        tab2.tab_id,
        "baseline_subtraction",
        output_var="cr_bl",
        params={"window_mode": "fraction", "fraction": 0.08, "method": "median", "anomalous_threshold_mv": 15.0},
    )
    rs_blk = session.add_block(
        tab2.tab_id,
        "resample_grid",
        input_var="cr_bl",
        output_var="cr_std",
        params={"dt_mode": "coarsest", "range_mode": "intersection", "normalize_units": True},
    )
    ef_blk = session.add_block(
        tab2.tab_id,
        "extract_features",
        input_var="cr_std",
        output_var="cr_feats",
        params={"gate_mode": "full_record", "include_baseline_deviation": True},
    )
    fit_gexp = session.add_block(
        tab2.tab_id,
        "curve_fit",
        input_var="cr_feats",
        output_var="fit_photopeaks",
        params={"metric": "area_vs", "model_choice": "gaussian_exp", "bins": 60},
    )
    rel_cut = session.add_block(
        tab2.tab_id,
        "visual_cut",
        input_var="cr_feats",
        output_var="cr_sel",
        params={
            "relative_mode": "fit_multiplier",
            "ref_fit_var": "fit_photopeaks",
            "ref_param": "mean",
            "rel_lo": 0.7,
            "rel_hi": 1.3,
            "x_column": "area_vs",
            "sync_masked_runs": True,
        },
    )
    avg_blk = session.add_block(tab2.tab_id, "compute_average_waveform", input_var="cr_sel_runs", output_var="cr_avgs")
    fit_tail = session.add_block(
        tab2.tab_id,
        "curve_fit",
        input_var="cr_avgs",
        output_var="fit_tails",
        params={
            "model_choice": "double_exponential",
            "peak_relative_start": True,
            "peak_offset_mode": "samples",
            "peak_offset_val": 4.0,
        },
    )
    ly_blk = session.add_block(
        tab2.tab_id,
        "light_yield",
        input_var="fit_photopeaks",
        output_var="ly_direct",
        params={
            "calib_name": "calib_global",
            "fit_param": "mean",
            "energy_kev": 59.5,
            "use_pde": True,
            "pde": 0.40,
            "geometric_factor": 0.85,
            "sipm_temp_factor_const": 1.0,
            "systematic_rel_pct": 5.0,
        },
    )
    out_blk = session.add_block(
        tab2.tab_id,
        "output_view",
        output_var="paper_out",
        params={
            "output_mode": "overlay",
            "source_vars": ["cr_feats", "fit_photopeaks"],
            "paper_mode_enabled": True,
        },
    )
    execute_tab_pipeline(session, tab2.tab_id)

    for b in (bl_blk, rs_blk, ef_blk, fit_gexp, rel_cut, avg_blk, fit_tail, ly_blk, out_blk):
        assert b.last_error is None, f"Block {b.block_type} failed: {b.last_error}"

    # Verify baseline anomaly warning fired on PT802 run
    assert tab2.block_results[bl_blk.block_id].warnings
    assert "PT802" in tab2.block_results[bl_blk.block_id].warnings[0]

    # Verify Resample Grid unified both runs to identical time_axis_s
    std_rc = tab2.variables["cr_std"].value
    assert std_rc["2026-12-22_CTC_PT802_50.1V_241Am"].record_length == std_rc["2026-12-22_CTC_PT1000_52.0V_241Am"].record_length

    # Verify fit-guided relative cut produced synced waveforms & Light Yield ran directly from fit_collection
    assert "cr_sel_runs" in tab2.variables
    assert tab2.variables["ly_direct"].kind == "light_yield_collection"
    assert len(tab2.variables["ly_direct"].value) == 2

    # 5. Figure Studio (Paper Mode): multi-panel overview_zoom_2 spec, live preview, controls & PDF/PNG/SVG export
    src_vars = collect_output_source_vars(session, tab2, out_blk, tab2.variables)
    spec = ensure_paper_spec(out_blk, src_vars, session)
    spec["layout"] = "overview_zoom_2"
    out_blk.params["paper_spec"] = spec
    spec = ensure_paper_spec(out_blk, src_vars, session)
    out_blk.params["paper_spec"] = spec
    out_blk.invalidate_cache()
    execute_tab_pipeline(session, tab2.tab_id)

    res_out = tab2.block_results[out_blk.block_id]
    assert res_out.paper_preview_uri and res_out.paper_preview_uri.startswith("data:image/png;base64,")

    uri_fs, err_fs = render_figure_studio_preview(session, tab2, out_blk, src_vars, dpi=120)
    assert err_fs is None and uri_fs is not None
    pdf_bytes, pdf_name = export_figure_studio_bytes(session, tab2, out_blk, src_vars, fmt="pdf")
    assert pdf_name.endswith(".pdf") and pdf_bytes[:4] == b"%PDF"

    ds_fs = collect_figure_data_sources(session, tab2, out_blk, src_vars)
    fs_ctrl_tree = _to_json_tree(render_figure_studio_controls(session, tab2, out_blk, spec, ds_fs, ["area_vs"]))
    fs_ids: list[str] = []
    _collect_all_ids(fs_ctrl_tree, fs_ids)
    assert len(fs_ids) == len(set(fs_ids)), "Duplicate IDs in Figure Studio controls"

    # 6. .pulselab save/load preserves paper_spec, paper_preview_uri, excluded_catalog_files, pt1000_params
    session.excluded_catalog_files = ["dummy_excluded.csv"]
    proj_bytes = serialize_session_to_project_bytes(session, title="v37 Paper Project", include_previews=True)
    restored = StudioSession(session_id="v37-restored")
    load_project_bytes(restored, proj_bytes, filename="v37.pulselab")
    assert restored.excluded_catalog_files == ["dummy_excluded.csv"]
    assert restored.pt1000_params.get("mode") == "iec60751"
    r_tab2 = restored.tabs[restored.tab_order[1]]
    assert r_tab2.block_results[out_blk.block_id].paper_preview_uri is not None
    assert r_tab2.get_block(out_blk.block_id).params["paper_spec"]["layout"] == "overview_zoom_2"

    # 7. Exported multi-tab Python script & Colab notebook compile, validate, and execute cleanly in CodeRunner!
    script, nb = build_multi_tab_export(
        session,
        session.tab_order,
        title="v37 End-to-End",
        execution_mode="local",
        data_dir=str(data_dir),
    )
    compile(script, "<v37_export>", "exec")
    nbformat.validate(nb)
    assert "pl.standardize_run_grid" in script
    assert "pl.merge_features" in script
    assert "pl.filter_by_relative_reference" in script
    assert "pl.build_matplotlib_figure" in script
    assert "with_exponential_background=True" in script

    # Replace .show() calls only for headless CodeRunner verification and execute the whole script!
    headless_script = "\n".join(
        line for line in script.splitlines() if not line.strip().endswith(".show()")
    )
    outcome = pl.CodeRunner().execute(headless_script)
    assert outcome.success, f"Exported script failed in CodeRunner:\n{outcome.error_traceback}"

    # 8. Zero duplicate DOM IDs across ALL 20 block inspectors + canvas + data panel + Figure Studio modal!
    all_blk_session = StudioSession(session_id="v37-all-20-blocks")
    _populate_lab_runs(all_blk_session)
    t_all = all_blk_session.active_tab
    for btype in BLOCK_CATALOG:
        all_blk_session.add_block(t_all.tab_id, btype)
    execute_tab_pipeline(all_blk_session, t_all.tab_id)

    app_v37 = create_app()
    assert app_v37.server.test_client().get("/").status_code == 200
    root_ids: list[str] = []
    _collect_all_ids(_to_json_tree(app_v37.layout), root_ids)
    assert len(root_ids) == len(set(root_ids)), "Duplicate static IDs in root layout"

    canvas_ids: list[str] = []
    _collect_all_ids(_to_json_tree(render_center_canvas(t_all, session=all_blk_session)), canvas_ids)
    assert len(canvas_ids) == len(set(canvas_ids)), "Duplicate IDs in center canvas"

    data_ids: list[str] = []
    _collect_all_ids(_to_json_tree(render_loaded_data_panel(all_blk_session, t_all)), data_ids)
    assert len(data_ids) == len(set(data_ids)), "Duplicate IDs in Loaded Data panel"

    for blk in t_all.blocks:
        t_all.selected_block_id = blk.block_id
        insp_ids: list[str] = []
        _collect_all_ids(_to_json_tree(render_settings_inspector(all_blk_session, t_all)), insp_ids)
        assert len(insp_ids) == len(set(insp_ids)), f"Duplicate IDs in inspector for {blk.block_type}"
        overlap = set(canvas_ids) & set(insp_ids)
        assert not overlap, f"DOM ID collision between canvas and {blk.block_type} inspector: {overlap}"


def test_v38_catalog_edit_overrides_block_comments_project_path_and_microvolt_thresholds(tmp_path: Path) -> None:
    from pulselab_studio.layout import render_catalog_modal_body

    rng = np.random.default_rng(3800)
    data_dir = tmp_path / "cat_runs"
    data_dir.mkdir()

    # Create 2 normal runs (10 us and 4 us) + 1 SC run (1 us, 0.8 ns dt) — mirrors real mixed lab campaign!
    specs = [
        ("2026-12-22_CTC_PT842_50.7V_241Am", -1440e-9, 10e-9, 1000, 30),   # 10000 ns normal
        ("2026-12-21_CTC_PT924_51.8V_241Am", -432e-9, 2e-9, 2000, 30),     # 4000 ns normal
        ("2026-12-22_CTC_PT762_49.5V_SC", -363e-9, 0.8e-9, 1250, 30),      # 1000 ns SC
    ]
    for rn, t0, dt, n_pts, n_acq in specs:
        t = t0 + np.arange(n_pts, dtype=np.float64) * dt
        wfms = rng.normal(0.0, 2e-4, size=(n_acq, n_pts)).astype(np.float32)
        meta = pl.AcquisitionMetadata(dt, n_pts, n_acq, float(t[0]), float(t[-1] + dt), 50.0)
        pl.save_dataset_cache(pl.WaveformDataset(rn, t, wfms, meta), data_dir / f"{rn}.npz")

    session = StudioSession(session_id="v38-cat")
    rows = session.scan_folder_catalog(data_dir)
    assert len(rows) == 3

    # 1. Group-by-type (default ON): SC run is in its own group -> zero false warning against normal runs!
    sc_row = next(r for r in rows if r["run_type"] == "SC")
    assert sc_row["warnings"] == ""

    # 2. Catalog UI: every row has EXACTLY 12 TableTd matching 12 TableTh, run names visible, ZERO `"c": null`!
    session.catalog_override_open = True
    cat_tree = _to_json_tree(render_catalog_modal_body(session))
    cat_json = json.dumps(cat_tree)
    assert '"c": null' not in cat_json
    for rn, *_ in specs:
        assert rn in cat_json
    cat_ids: list[str] = []
    _collect_all_ids(cat_tree, cat_ids)
    assert len(cat_ids) == len(set(cat_ids))

    # 3. Allowed defaults override (expected_duration_ns="4000, 10000", expected_dt_ns="2, 10") clears all warnings!
    session.catalog_warning_rules["expected_duration_ns"] = "4000, 10000, 1000"
    session.catalog_warning_rules["expected_dt_ns"] = "0.8, 2, 10"
    session.evaluate_catalog_warnings()
    assert all(r["warnings"] == "" for r in session.folder_catalog)

    # Reset rules -> re-flag normal mismatch, then manually override status to OK
    session.catalog_warning_rules["expected_duration_ns"] = ""
    session.catalog_warning_rules["expected_dt_ns"] = ""
    session.evaluate_catalog_warnings()
    flagged = [r for r in session.folder_catalog if r["warnings"]]
    assert len(flagged) >= 1
    flagged_fn = flagged[0]["filename"]
    session.catalog_status_overrides[flagged_fn] = "ok"
    session.evaluate_catalog_warnings()
    assert next(r for r in session.folder_catalog if r["filename"] == flagged_fn)["warnings"] == ""

    # 4. Pre-load Edit Metadata mode renders cleanly & applies edits on load_folder!
    session.catalog_edit_mode = True
    sc_fn = sc_row["filename"]
    session.catalog_metadata_overrides[sc_fn] = {
        "run_name": "SC_PT762_fixed",
        "run_type": "SC",
        "resistance_ohm": 765.0,
        "voltage_v": 49.6,
    }
    edit_tree = _to_json_tree(render_catalog_modal_body(session))
    edit_ids: list[str] = []
    _collect_all_ids(edit_tree, edit_ids)
    assert len(edit_ids) == len(set(edit_ids))

    loaded = session.load_folder(data_dir)
    assert "SC_PT762_fixed" in loaded
    assert session.run_metadata["SC_PT762_fixed"]["resistance_ohm"] == 765.0
    assert session.run_metadata["SC_PT762_fixed"]["voltage_v"] == 49.6

    # 5. Per-block Comment: shown on operation & plot cards as 'Note: ...', exported at top of cell, persisted in .pulselab!
    tab = session.active_tab
    bl = session.add_block(
        tab.tab_id,
        "baseline_subtraction",
        output_var="runs_bl",
        params={"window_mode": "fraction", "fraction": 0.05, "anomaly_threshold_mv": 0.0005},
    )
    bl.comment = "Check pre-trigger stability for single-cell pulses"
    wv = session.add_block(
        tab.tab_id,
        "waveform_view",
        input_var="runs_bl",
        params={"highlight_anomalous_baseline": True, "anomaly_threshold_mv": 0.0005},
    )
    wv.comment = "Microvolt threshold test"
    note = session.add_block(tab.tab_id, "section_note", params={"title": "Header", "text": "Body"})
    execute_tab_pipeline(session, tab.tab_id)
    assert bl.last_error is None
    assert wv.last_error is None

    canvas_json = json.dumps(_to_json_tree(render_center_canvas(tab, session=session)))
    assert "Note: Check pre-trigger stability for single-cell pulses" in canvas_json
    assert "Note: Microvolt threshold test" in canvas_json

    # Section/Note must NOT show the per-block __comment__ input, while other blocks MUST
    tab.selected_block_id = note.block_id
    assert "__comment__" not in json.dumps(_to_json_tree(render_settings_inspector(session, tab)))
    tab.selected_block_id = wv.block_id
    wv_insp_json = json.dumps(_to_json_tree(render_settings_inspector(session, tab)))
    assert "__comment__" in wv_insp_json
    assert '"min": 0.5' not in wv_insp_json  # microvolt floor unlocked!

    # Exported script & notebook contain '# Note: ...' at top of the cell
    script, nb = build_multi_tab_export(session, [tab.tab_id], title="Comments Export", execution_mode="local", data_dir=str(data_dir))
    assert "# Note: Check pre-trigger stability for single-cell pulses" in script
    assert "# Note: Microvolt threshold test" in script
    assert any(cell.cell_type == "code" and cell.source.startswith("# Note: Check pre-trigger stability") for cell in nb.cells)

    # 6. Project save/load preserves comments, catalog rules/overrides, AND auto-fills local save path!
    proj_file = save_project_file(session, tmp_path / "saved_v38.pulselab", title="v38 Test")
    restored = StudioSession(session_id="v38-restored")
    load_project_file(restored, proj_file)
    assert restored.restored_project_path == str(proj_file.resolve())
    r_tab = restored.tabs[restored.tab_order[0]]
    assert r_tab.get_block(bl.block_id).comment == "Check pre-trigger stability for single-cell pulses"
    assert r_tab.get_block(wv.block_id).comment == "Microvolt threshold test"
    assert restored.catalog_status_overrides.get(flagged_fn) == "ok"

    # Startup with --project pre-fills input-project-save-path with the opened file's path
    app_p = create_app(default_project_path=str(proj_file))
    layout_json = json.dumps(_to_json_tree(app_p.layout))
    assert str(proj_file.resolve()) in layout_json


def test_v39_figure_studio_dynamic_grid_contextual_series_and_ui_polish(tmp_path: Path) -> None:
    from pulselab_studio.figure_studio import (
        add_panel_to_spec,
        apply_grid_template,
        build_figure_studio_modal,
        collect_figure_data_sources,
        ensure_paper_spec,
        move_panel_in_spec,
        remove_panel_from_spec,
        render_figure_studio_controls,
        shift_panel_row_in_spec,
    )
    from pulselab_studio.output_builder import OUTPUT_COLOR_PALETTES

    # 1. Redundant 'Temperature (Hot Red -> Cold Blue)' removed from Output palettes
    assert "temperature_red_blue" not in OUTPUT_COLOR_PALETTES

    session = StudioSession(session_id="v39-polish")
    _populate_lab_runs(session)
    tab = session.active_tab

    bl = session.add_block(tab.tab_id, "baseline_subtraction", output_var="runs_bl")
    avg = session.add_block(tab.tab_id, "compute_average_waveform", input_var="runs_bl", output_var="avgs")
    ft = session.add_block(tab.tab_id, "extract_features", input_var="runs_bl", output_var="feats")
    out = session.add_block(
        tab.tab_id,
        "output_view",
        output_var="out_fig",
        params={"source_vars": ["feats", "avgs"], "output_mode": "overlay"},
    )
    execute_tab_pipeline(session, tab.tab_id)
    assert out.last_error is None

    # 2. Comment setting has clean label 'Comment' (no parentheses) and is at the very bottom of the inspector
    tab.selected_block_id = bl.block_id
    insp_tree = _to_json_tree(render_settings_inspector(session, tab))
    insp_json = json.dumps(insp_tree)
    assert '"label": "Comment"' in insp_json
    assert "shown on card" not in insp_json
    # Verify __comment__ is the last child of the inspector Stack
    stack_children = insp_tree["props"]["children"]
    assert "__comment__" in json.dumps(stack_children[-1])

    # 3. Saved .pulselab bytes embed last_saved_path so upload-based reopen restores local save path too!
    proj_file = save_project_file(session, tmp_path / "my_run_analysis.pulselab", title="v39 Path")
    restored_from_upload = StudioSession(session_id="v39-upload")
    load_project_bytes(restored_from_upload, proj_file.read_bytes(), filename="my_run_analysis.pulselab")
    assert restored_from_upload.restored_project_path == str(proj_file.resolve())

    # 4. Clean 'Figure Studio' naming (no 'Paper Mode' / 'Paper Figure' in UI text)
    modal_json = json.dumps(_to_json_tree(build_figure_studio_modal()))
    assert "Paper Mode" not in modal_json and "Paper Figure" not in modal_json
    tab.selected_block_id = out.block_id
    out_insp_json = json.dumps(_to_json_tree(render_settings_inspector(session, tab)))
    assert "Paper Mode" not in out_insp_json and "Paper Figure" not in out_insp_json

    # 5. Dynamic GridSpec Composer: templates, add same/new row, move, shift row, delete + zero duplicate IDs
    src_vars = [tab.variables["feats"], tab.variables["avgs"]]
    spec = ensure_paper_spec(out, src_vars, session)
    assert spec["layout"] == "dynamic_grid"

    apply_grid_template(spec, "overview_zoom_2")
    assert len(spec["panels"]) == 3
    assert [p["row"] for p in spec["panels"]] == [0, 1, 1]

    new_idx = add_panel_to_spec(spec, new_row=True, clone_from=0)
    assert new_idx == 3 and len(spec["panels"]) == 4 and spec["panels"][3]["row"] == 2

    moved_idx = move_panel_in_spec(spec, 1, +1)
    assert moved_idx == 2

    shift_panel_row_in_spec(spec, 3, -1)
    assert spec["panels"][3]["row"] == 1

    rem_idx = remove_panel_from_spec(spec, 3)
    assert len(spec["panels"]) == 3 and 0 <= rem_idx < 3

    data_sources = collect_figure_data_sources(session, tab, out, src_vars)
    ctrl_tree = _to_json_tree(render_figure_studio_controls(session, tab, out, spec, data_sources, ["area_vs", "peak_amplitude_v"]))
    ctrl_ids: list[str] = []
    _collect_all_ids(ctrl_tree, ctrl_ids)
    assert len(ctrl_ids) == len(set(ctrl_ids)), "Duplicate DOM IDs in Dynamic GridSpec Figure Studio controls"
    assert "Paper Mode" not in json.dumps(ctrl_tree)

    # 6. Contextual Series tab: ±1σ wfm band hidden when only features selected, shown when waveforms selected
    spec["panels"][0]["source_vars"] = ["feats"]
    session.figure_studio_active_panel = 0
    feats_only_json = json.dumps(_to_json_tree(render_figure_studio_controls(session, tab, out, spec, data_sources, ["area_vs"])), ensure_ascii=False)
    assert "show_std_band" not in feats_only_json and "±1σ wfm band" not in feats_only_json

    spec["panels"][0]["source_vars"] = ["avgs"]
    wfm_json = json.dumps(_to_json_tree(render_figure_studio_controls(session, tab, out, spec, data_sources, ["area_vs"])), ensure_ascii=False)
    assert "show_std_band" in wfm_json and "±1σ wfm band" in wfm_json


def test_v310_versions_readonly_save_section_divider_and_update_new_fit(tmp_path: Path) -> None:
    import pytest
    from pulselab import CORE_VERSION, FIGURE_STUDIO_VERSION
    from pulselab_studio import (
        STUDIO_VERSION,
        PendingVisualEdit,
        is_directory_writable,
        resolve_writable_project_dir,
    )
    from pulselab_studio.layout import render_card_footer

    # 1. Project modal displays all 3 installed component versions cleanly
    app = create_app()
    layout_json = json.dumps(_to_json_tree(app.layout))
    assert "Installed Versions" in layout_json
    assert CORE_VERSION in layout_json
    assert STUDIO_VERSION in layout_json
    assert FIGURE_STUDIO_VERSION in layout_json

    # 2. Read-only directory detection & fallback avoids failing when loaded_folder is read-only
    ro_dir = tmp_path / "ro_mount"
    ro_dir.mkdir()
    ro_dir.chmod(0o555)
    try:
        assert is_directory_writable(ro_dir) is False
        resolved = resolve_writable_project_dir(ro_dir)
        assert resolved != ro_dir
        assert is_directory_writable(resolved) is True
    finally:
        ro_dir.chmod(0o755)

    # 3. Section / Note card stands out cleanly as a section divider (indigo left accent & SECTION badge)
    session = StudioSession(session_id="v310-ux")
    _populate_lab_runs(session)
    tab = session.active_tab
    note = session.add_block(tab.tab_id, "section_note", params={"title": "Calibration Stage", "text": "Prepare cuts."})
    bl = session.add_block(tab.tab_id, "baseline_subtraction", output_var="runs_bl")
    ft = session.add_block(tab.tab_id, "extract_features", input_var="runs_bl", output_var="feats")
    hist = session.add_block(tab.tab_id, "histogram_view", input_var="feats", params={"metric": "area_vs"})
    execute_tab_pipeline(session, tab.tab_id)

    canvas_json = json.dumps(_to_json_tree(render_center_canvas(tab, session=session)))
    assert "SECTION" in canvas_json
    assert "#6366f1" in canvas_json

    # 4. Viewer selection footer: NO 'LY Range'; shows 'Fit Range' initially, then 'Update Fit' + 'New Fit' once a fit targets it!
    edit1 = PendingVisualEdit(
        card_block_id=hist.block_id,
        kind="selection_1d",
        summary="X: [1e-9, 5e-9]",
        payload={"input_kind": "features", "x_column": "area_vs", "x_min": 1e-9, "x_max": 5e-9},
    )
    session.stage_visual_edit(tab.tab_id, hist.block_id, edit1)
    footer_before = json.dumps(_to_json_tree(render_card_footer(hist.block_id, edit1, "", tab=tab)))
    assert "LY Range" not in footer_before
    assert "Fit Range" in footer_before
    assert "Update Fit" not in footer_before
    assert "New Fit" not in footer_before

    # Apply Fit Range -> creates first downstream curve_fit pointing at hist
    session.apply_visual_edit(tab.tab_id, hist.block_id, target_action="fit_range")
    execute_tab_pipeline(session, tab.tab_id)
    fits_after_first = [b for b in tab.blocks if b.block_type == "curve_fit"]
    assert len(fits_after_first) == 1
    assert fits_after_first[0].params.get("source_plot_id") == hist.block_id

    # Stage a second selection on the same histogram -> now offers 'Update Fit' + 'New Fit' (still no 'LY Range')!
    edit2 = PendingVisualEdit(
        card_block_id=hist.block_id,
        kind="selection_1d",
        summary="X: [6e-9, 9e-9]",
        payload={"input_kind": "features", "x_column": "area_vs", "x_min": 6e-9, "x_max": 9e-9},
    )
    session.stage_visual_edit(tab.tab_id, hist.block_id, edit2)
    footer_after = json.dumps(_to_json_tree(render_card_footer(hist.block_id, edit2, "", tab=tab)))
    assert "LY Range" not in footer_after
    assert "Update Fit" in footer_after
    assert "New Fit" in footer_after

    # Clicking 'Update Fit' updates existing fit in place (still 1 fit)
    session.apply_visual_edit(tab.tab_id, hist.block_id, target_action="fit_range")
    assert len([b for b in tab.blocks if b.block_type == "curve_fit"]) == 1
    assert fits_after_first[0].params["fit_min"] == pytest.approx(6e-9)

    # Clicking 'New Fit' creates a second curve_fit right after the first without overwriting the first!
    edit3 = PendingVisualEdit(
        card_block_id=hist.block_id,
        kind="selection_1d",
        summary="X: [1e-8, 2e-8]",
        payload={"input_kind": "features", "x_column": "area_vs", "x_min": 1e-8, "x_max": 2e-8},
    )
    session.stage_visual_edit(tab.tab_id, hist.block_id, edit3)
    session.apply_visual_edit(tab.tab_id, hist.block_id, target_action="new_fit")
    fits_after_new = [b for b in tab.blocks if b.block_type == "curve_fit"]
    assert len(fits_after_new) == 2
    assert fits_after_new[0].params["fit_min"] == pytest.approx(6e-9)
    assert fits_after_new[1].params["fit_min"] == pytest.approx(1e-8)


def test_v311_pulselab_portability_across_collaborators(tmp_path: Path) -> None:
    import gzip

    # 1. Alice creates a project on her machine with max_acquisitions, a catalog exclusion,
    #    a catalog metadata override, and a manual Run Metadata edit.
    alice_data = tmp_path / "alice_data"
    alice_cache = tmp_path / "alice_cache"
    alice_data.mkdir()
    alice_cache.mkdir()

    rng = np.random.default_rng(123)
    wfm_a = rng.normal(0.0, 0.002, size=(20, 200)).astype(np.float32)
    wfm_b = rng.normal(0.0, 0.002, size=(20, 200)).astype(np.float32)
    wfm_bad = rng.normal(0.0, 0.002, size=(20, 200)).astype(np.float32)
    _write_rs_pair(alice_data, "CTC_PT800_50V_n", wfm_a)
    _write_rs_pair(alice_data, "CTC_PT800_50V_n2", wfm_b)
    _write_rs_pair(alice_data, "CTC_BAD_SKIP", wfm_bad)

    alice_session = StudioSession(session_id="alice-proj")
    alice_session.processed_dir = str(alice_cache)
    alice_session.excluded_catalog_files = ["CTC_BAD_SKIP.csv"]
    alice_session.catalog_metadata_overrides = {
        "CTC_PT800_50V_n.csv": {"voltage_v": 51.5, "run_type": "normal"},
    }
    alice_session.load_folder(alice_data, max_acquisitions=12)
    assert sorted(alice_session.raw_runs.names) == ["CTC_PT800_50V_n", "CTC_PT800_50V_n2"]
    assert alice_session.raw_runs["CTC_PT800_50V_n"].num_acquisitions == 12
    alice_session.base_run_metadata.setdefault("CTC_PT800_50V_n", {})["custom_note"] = "alice_tag"
    alice_session.base_run_metadata_columns.append("custom_note")
    alice_session.rebuild_effective_run_metadata()

    tab = alice_session.active_tab
    alice_session.add_block(tab.tab_id, "baseline_subtraction", output_var="runs_bl")
    alice_session.add_block(tab.tab_id, "extract_features", input_var="runs_bl", output_var="feats")
    execute_tab_pipeline(alice_session, tab.tab_id)

    proj_bytes = serialize_session_to_project_bytes(alice_session, title="Portable Study")
    # Simulate opening on Bob's machine where Alice's absolute paths do NOT exist
    payload = json.loads(gzip.decompress(proj_bytes).decode("utf-8"))
    payload["data_manifest"]["loaded_folder"] = "/nonexistent/alice/machine/data"
    payload["data_manifest"]["processed_dir"] = "/nonexistent/alice/machine/npz_cache"
    for rdict in payload["data_manifest"]["run_records"]:
        rdict["source_path"] = f"/nonexistent/alice/machine/data/{rdict['filename']}"
    portable_bytes = gzip.compress(json.dumps(payload).encode("utf-8"))

    # 2. Bob opens the .pulselab: his local processed_dir must NOT be overwritten by Alice's nonexistent path!
    bob_local_cache = tmp_path / "bob_default_cache"
    bob_local_cache.mkdir()
    bob_session = StudioSession(session_id="bob-proj")
    bob_session.processed_dir = str(bob_local_cache)
    load_project_bytes(bob_session, portable_bytes, filename="portable.pulselab")
    assert bob_session.processed_dir == str(bob_local_cache)
    assert bob_session.needs_data_reimport is True

    # 3. Scenario A: Bob places raw files in a DIFFERENT local folder (bob_data) and sets folder_override
    bob_data = tmp_path / "bob_local_folder"
    bob_data.mkdir()
    _write_rs_pair(bob_data, "CTC_PT800_50V_n", wfm_a)
    _write_rs_pair(bob_data, "CTC_PT800_50V_n2", wfm_b)
    _write_rs_pair(bob_data, "CTC_BAD_SKIP", wfm_bad)

    ok_a, msg_a = reimport_project_data(bob_session, folder_override=bob_data)
    assert ok_a, msg_a
    assert bob_session.needs_data_reimport is False
    assert sorted(bob_session.raw_runs.names) == ["CTC_PT800_50V_n", "CTC_PT800_50V_n2"]
    assert "CTC_BAD_SKIP" not in bob_session.raw_runs
    assert bob_session.raw_runs["CTC_PT800_50V_n"].num_acquisitions == 12
    assert bob_session.loaded_folder == str(bob_data)
    assert bob_session.run_metadata["CTC_PT800_50V_n"]["voltage_v"] == pytest.approx(51.5)
    assert bob_session.run_metadata["CTC_PT800_50V_n"]["custom_note"] == "alice_tag"
    assert "feats" in bob_session.active_tab.variables
    assert not bob_session.active_tab.variables["feats"].is_preview

    # 4. Scenario B: Bob has NO raw CSV folder at all, ONLY local .npz cache files in bob_npz_dir!
    bob_npz_dir = tmp_path / "bob_npz_only"
    bob_npz_dir.mkdir()
    pl.save_dataset_cache(alice_session.raw_runs["CTC_PT800_50V_n"], bob_npz_dir / "CTC_PT800_50V_n.npz")
    pl.save_dataset_cache(alice_session.raw_runs["CTC_PT800_50V_n2"], bob_npz_dir / "CTC_PT800_50V_n2.npz")

    bob_cache_session = StudioSession(session_id="bob-npz-only")
    bob_cache_session.processed_dir = str(bob_local_cache)
    load_project_bytes(bob_cache_session, portable_bytes, filename="portable.pulselab")
    ok_b, msg_b = reimport_project_data(
        bob_cache_session,
        folder_override="/nonexistent/bob/empty",
        processed_dir_override=bob_npz_dir,
    )
    assert ok_b, msg_b
    assert bob_cache_session.needs_data_reimport is False
    assert sorted(bob_cache_session.raw_runs.names) == ["CTC_PT800_50V_n", "CTC_PT800_50V_n2"]
    assert bob_cache_session.raw_runs["CTC_PT800_50V_n"].num_acquisitions == 12
    assert bob_cache_session.processed_dir == str(bob_npz_dir)
    assert "feats" in bob_cache_session.active_tab.variables
    assert not bob_cache_session.active_tab.variables["feats"].is_preview


def test_v311_merge_runs_autodetect_and_editable_groups() -> None:
    from pulselab_studio import detect_similar_run_groups

    # 1. Exact screenshot names + separator indices + protected physical tags
    sample_names = [
        "2026-12-21_CTC_PT924_51.8V_241Am_22Na_long_n",
        "2026-12-22_CTC_PT762_49.5V_241Am_22Na_2K_long_HT_n",
        "2026-12-22_CTC_PT762_49.5V_241Am_22Na_2K_long_HT_n2",
        "2026-12-22_CTC_PT762_49.5V_241Am_22Na_2K_long_n",
        "2026-12-22_CTC_PT762_49.5V_241Am_22Na_2K_long_n2",
        "2026-12-22_CTC_PT762_49.5V_241Am_22Na_2K_long_n3",
        # Protected physical tags that must NOT be falsely merged:
        "2026-12-22_CTC_PT842",
        "2026-12-22_CTC_PT843",
        "CTC_Ch1",
        "CTC_Ch2",
        "run_2026-12-21",
        "run_2026-12-22",
        # Underscore numeric replicates (natural sort check):
        "LYSO_50V_10",
        "LYSO_50V_2",
        "LYSO_50V_1",
    ]
    groups = detect_similar_run_groups(sample_names)
    by_out = {g["output_name"]: g["source_runs"] for g in groups}
    assert set(by_out.keys()) == {
        "2026-12-22_CTC_PT762_49.5V_241Am_22Na_2K_long_HT_n",
        "2026-12-22_CTC_PT762_49.5V_241Am_22Na_2K_long_n",
        "LYSO_50V",
    }
    assert by_out["2026-12-22_CTC_PT762_49.5V_241Am_22Na_2K_long_HT_n"] == [
        "2026-12-22_CTC_PT762_49.5V_241Am_22Na_2K_long_HT_n",
        "2026-12-22_CTC_PT762_49.5V_241Am_22Na_2K_long_HT_n2",
    ]
    assert by_out["2026-12-22_CTC_PT762_49.5V_241Am_22Na_2K_long_n"] == [
        "2026-12-22_CTC_PT762_49.5V_241Am_22Na_2K_long_n",
        "2026-12-22_CTC_PT762_49.5V_241Am_22Na_2K_long_n2",
        "2026-12-22_CTC_PT762_49.5V_241Am_22Na_2K_long_n3",
    ]
    assert by_out["LYSO_50V"] == ["LYSO_50V_1", "LYSO_50V_2", "LYSO_50V_10"]

    # 2. End-to-end execution on RunCollection & FeatureCollection with user edits + codegen
    session = StudioSession(session_id="v311-merge-groups")
    rng = np.random.default_rng(7)
    dt = 2e-9
    t = -100e-9 + np.arange(150, dtype=np.float64) * dt
    for rn, n_acq in [
        ("2026-12-21_CTC_PT924_51.8V_long_n", 15),
        ("2026-12-22_CTC_PT762_49.5V_long_HT_n", 10),
        ("2026-12-22_CTC_PT762_49.5V_long_HT_n2", 12),
        ("2026-12-22_CTC_PT762_49.5V_long_n", 14),
        ("2026-12-22_CTC_PT762_49.5V_long_n2", 16),
    ]:
        v = rng.normal(0.0, 0.002, size=(n_acq, len(t))).astype(np.float32)
        meta = pl.AcquisitionMetadata(dt, len(t), n_acq, float(t[0]), float(t[-1] + dt), 50.0)
        session.raw_runs.add(pl.WaveformDataset(rn, t, v, meta), name=rn)
    session.raw_version += 1
    session.auto_parse_run_metadata(session.raw_runs.names)

    tab = session.active_tab
    detected = detect_similar_run_groups(session.raw_runs.names)
    assert len(detected) == 2
    # User customizes the first group's output name before applying
    detected[0]["output_name"] = "CTC_PT762_HT_combined"

    mblk = session.add_block(
        tab.tab_id,
        "merge_runs",
        output_var="runs_grouped",
        params={
            "merge_mode": "groups",
            "merge_groups": detected,
            "replace_originals": True,
            "emit_standalone_var": True,
        },
    )
    tab.selected_block_id = mblk.block_id
    execute_tab_pipeline(session, tab.tab_id)

    out_runs = tab.variables["runs_grouped"].value
    assert list(out_runs.names) == [
        "2026-12-21_CTC_PT924_51.8V_long_n",
        "CTC_PT762_HT_combined",
        "2026-12-22_CTC_PT762_49.5V_long_n",
    ]
    assert out_runs["CTC_PT762_HT_combined"].num_acquisitions == 22
    assert out_runs["2026-12-22_CTC_PT762_49.5V_long_n"].num_acquisitions == 30
    assert "runs_grouped_groups" in tab.variables
    assert list(tab.variables["runs_grouped_groups"].value.names) == [
        "CTC_PT762_HT_combined",
        "2026-12-22_CTC_PT762_49.5V_long_n",
    ]
    # Derived metadata carried over for custom renamed output
    assert session.run_metadata["CTC_PT762_HT_combined"]["resistance_ohm"] == pytest.approx(762.0)

    # Inspector renders cleanly with zero duplicate DOM IDs & pending review status works
    insp_tree = _to_json_tree(render_settings_inspector(session, tab))
    insp_ids: list[str] = []
    _collect_all_ids(insp_tree, insp_ids)
    assert len(insp_ids) == len(set(insp_ids))
    assert "Auto-detect similar" in json.dumps(insp_tree)
    assert "CTC_PT762_HT_combined" in json.dumps(insp_tree)

    mblk.params["_groups_pending_review"] = True
    st_rev, col_rev, msg_rev = compute_settings_status(tab, mblk)
    assert st_rev == "dirty" and col_rev == "orange" and "Review" in msg_rev
    mblk.params["_groups_pending_review"] = False

    # Codegen emits clean multi-group merge script
    script, _ = build_multi_tab_export(session, [tab.tab_id])
    assert "_merge_group_specs" in script
    assert "CTC_PT762_HT_combined" in script
    assert "pl.merge_datasets" in script


def test_v311_bins_slider_manual_override_and_dimmed_state() -> None:
    session = StudioSession(session_id="v311-bins")
    _populate_lab_runs(session)
    tab = session.active_tab
    session.add_block(tab.tab_id, "baseline_subtraction", output_var="runs_bl")
    session.add_block(tab.tab_id, "extract_features", input_var="runs_bl", output_var="feats")

    hist = session.add_block(tab.tab_id, "histogram_view", input_var="feats", params={"metric": "area_vs"})
    fit = session.add_block(tab.tab_id, "curve_fit", input_var="feats", output_var="fit_area", params={"metric": "area_vs"})
    out = session.add_block(
        tab.tab_id,
        "output_view",
        output_var="out_ov",
        params={"output_mode": "overlay", "source_vars": ["feats", "fit_area"], "overlay_metric": "area_vs"},
    )
    execute_tab_pipeline(session, tab.tab_id)

    # 1. Defaults are 200 (1/5 of 1000) across Histogram, Fit Function, and Output Overlay
    assert hist.params["bins"] == 200
    assert fit.params["bins"] == 200
    assert out.params["overlay_bins"] == 200

    # 2. All three render a 10-1000 slider + manual NumberInput with zero duplicate IDs
    def _find_comp(node: Any, cid_type: str, cid_key: str) -> dict[str, Any] | None:
        if isinstance(node, dict):
            props = node.get("props")
            if isinstance(props, dict):
                nid = props.get("id")
                if isinstance(nid, dict) and nid.get("type") == cid_type and nid.get("key") == cid_key:
                    return props
            for v in node.values():
                hit = _find_comp(v, cid_type, cid_key)
                if hit is not None:
                    return hit
        elif isinstance(node, list):
            for v in node:
                hit = _find_comp(v, cid_type, cid_key)
                if hit is not None:
                    return hit
        return None

    for blk, key in ((hist, "bins"), (fit, "bins"), (out, "overlay_bins")):
        tab.selected_block_id = blk.block_id
        tree = _to_json_tree(render_settings_inspector(session, tab))
        ids: list[str] = []
        _collect_all_ids(tree, ids)
        assert len(ids) == len(set(ids)), f"Duplicate DOM IDs on {blk.block_type}"

        slider_props = _find_comp(tree, "bins-slider", key)
        num_props = _find_comp(tree, "param-deferred", key)
        assert slider_props is not None and num_props is not None
        assert slider_props["min"] == 10 and slider_props["max"] == 1000
        assert slider_props["value"] == 200 and num_props["value"] == 200
        assert slider_props["color"] == "blue"
        assert slider_props["style"]["opacity"] == pytest.approx(1.0)

    # 3. Manual override ABOVE 1000 visually dims/grays the slider (while keeping it enabled!) and executes cleanly
    hist.params["bins"] = 1500
    fit.params["bins"] = 1250
    out.params["overlay_bins"] = 1800
    execute_tab_pipeline(session, tab.tab_id)
    assert tab.block_results[hist.block_id].error is None
    assert tab.block_results[fit.block_id].error is None
    assert tab.block_results[out.block_id].error is None

    for blk, key, expected_val in ((hist, "bins", 1500), (fit, "bins", 1250), (out, "overlay_bins", 1800)):
        tab.selected_block_id = blk.block_id
        tree = _to_json_tree(render_settings_inspector(session, tab))
        slider_props = _find_comp(tree, "bins-slider", key)
        num_props = _find_comp(tree, "param-deferred", key)
        hint_props = _find_comp(tree, "bins-override-hint", key)
        assert slider_props is not None and num_props is not None and hint_props is not None
        assert num_props["value"] == expected_val
        assert slider_props["value"] == 1000
        assert slider_props["color"] == "gray"
        assert slider_props["style"]["opacity"] < 0.5
        assert not slider_props.get("disabled")
        assert "> 1000" in str(hint_props["children"])


def test_v312_ui_prefabs_enter_apply_empty_tab_and_figure_composer_redesign() -> None:
    from pulselab import CORE_VERSION, FIGURE_COMPOSER_VERSION
    from pulselab_studio import STUDIO_VERSION
    from pulselab_studio.figure_studio import (
        apply_grid_template,
        available_panel_runs,
        build_figure_studio_modal,
        collect_figure_data_sources,
        create_default_annotation,
        duplicate_annotation,
        ensure_paper_spec,
        move_series_in_panel,
        render_figure_studio_controls,
        reset_panel_series_style,
        update_series_override,
    )
    from pulselab_studio.ui_prefabs import (
        BINS_INPUT_STEP,
        BINS_SLIDER_STEP,
        prefab_bins_slider_input,
        snap_bins_to_slider,
    )

    # 1. UI Prefab Bins control: slider step=10, manual input step=1, snap helper works cleanly
    assert BINS_SLIDER_STEP == 10 and BINS_INPUT_STEP == 1
    assert snap_bins_to_slider(253) == 250
    assert snap_bins_to_slider(200) == 200
    b_tree = _to_json_tree(prefab_bins_slider_input("bins", 253))
    b_json = json.dumps(b_tree)
    assert '"step": 10' in b_json and '"step": 1' in b_json

    # 2. Empty tab hides btn-apply-inspector; Enter-to-Apply script present in app.index_string;
    #    Global rename to 'Figure Composer' with zero user-facing 'Figure Studio' strings!
    app = create_app()
    assert 'getElementById("btn-apply-inspector")' in app.index_string and 'ev.key !== "Enter"' in app.index_string
    layout_tree = _to_json_tree(app.layout)
    layout_json = json.dumps(layout_tree)
    assert "Figure Composer" in layout_json
    assert "Figure Studio" not in layout_json
    assert CORE_VERSION in layout_json and STUDIO_VERSION in layout_json and FIGURE_COMPOSER_VERSION in layout_json

    def _find_by_id(node: Any, target_id: str) -> dict[str, Any] | None:
        if isinstance(node, dict):
            props = node.get("props")
            if isinstance(props, dict) and props.get("id") == target_id:
                return props
            for v in node.values():
                hit = _find_by_id(v, target_id)
                if hit is not None:
                    return hit
        elif isinstance(node, list):
            for v in node:
                hit = _find_by_id(v, target_id)
                if hit is not None:
                    return hit
        return None

    apply_btn_props = _find_by_id(layout_tree, "btn-apply-inspector")
    assert apply_btn_props is not None
    assert (apply_btn_props.get("style") or {}).get("display") == "none"

    modal_json = json.dumps(_to_json_tree(build_figure_studio_modal()))
    assert "Figure Composer" in modal_json and "Figure Studio" not in modal_json

    # 3. Analysis-aware run filter (post-merge runs instead of stale raw runs),
    #    persistent panel bar outside Tabs, 1+3 Zoom template, Series Manager & inline-editable Notes!
    session = StudioSession(session_id="v312-composer")
    _populate_lab_runs(session)
    tab = session.active_tab
    session.add_block(tab.tab_id, "baseline_subtraction", output_var="runs_bl")
    session.add_block(
        tab.tab_id,
        "merge_runs",
        input_var="runs_bl",
        output_var="runs_merged",
        params={
            "merge_mode": "single",
            "source_runs": ["CTC_50.0V_1000Ohm", "CTC_51.0V_1050Ohm"],
            "merged_run_name": "CTC_combined_50_51V",
            "replace_originals": True,
        },
    )
    session.add_block(tab.tab_id, "extract_features", input_var="runs_merged", output_var="feats")
    session.add_block(
        tab.tab_id,
        "curve_fit",
        input_var="feats",
        output_var="fit_peak",
        params={"metric": "area_vs", "model_choice": "gaussian"},
    )
    out = session.add_block(
        tab.tab_id,
        "output_view",
        output_var="out_fc",
        params={"output_mode": "overlay", "source_vars": ["feats", "fit_peak"]},
    )
    execute_tab_pipeline(session, tab.tab_id)

    src_vars = [tab.variables["feats"], tab.variables["fit_peak"]]
    spec = ensure_paper_spec(out, src_vars, session)
    apply_grid_template(spec, "overview_zoom_3")
    assert len(spec["panels"]) == 4
    assert [p["row"] for p in spec["panels"]] == [0, 1, 1, 1]
    assert spec["panels"][1]["fit_data_style"] == "errorbars"
    assert spec["panels"][1]["fit_zoom_mode"] == "context"
    assert spec["panels"][1]["match_runs_to_fits"] is True

    data_sources = collect_figure_data_sources(session, tab, out, src_vars)
    # Analysis-aware run filter must reflect the merged run, NOT the replaced raw runs!
    avail_runs = available_panel_runs(spec["panels"][0], data_sources)
    assert "CTC_combined_50_51V" in avail_runs
    assert "CTC_50.0V_1000Ohm" not in avail_runs

    # Series overrides & ordering helpers
    assert update_series_override(spec["panels"][0], "hist:feats:CTC_combined_50_51V", "color", "#123456")
    assert move_series_in_panel(
        spec["panels"][0],
        ["hist:feats:CTC_combined_50_51V", "fit:fit_peak:CTC_combined_50_51V"],
        "fit:fit_peak:CTC_combined_50_51V",
        -1,
    )
    assert spec["panels"][0]["series_order"][0] == "fit:fit_peak:CTC_combined_50_51V"

    # Inline-editable Notes for all 6 annotation types + duplication
    spec["annotations"] = [
        create_default_annotation(k, panel_index=0)
        for k in ("hline", "vline", "hband", "vband", "textbox", "point_labels")
    ]
    assert duplicate_annotation(spec, 0) == 1
    assert len(spec["annotations"]) == 7

    # Render full Figure Composer controls: persistent panel bar sits OUTSIDE Tabs, ZERO dup IDs, ZERO 'Figure Studio'
    ctrl_tree = _to_json_tree(
        render_figure_studio_controls(session, tab, out, spec, data_sources, ["area_vs", "peak_amplitude_v"])
    )
    ctrl_ids: list[str] = []
    _collect_all_ids(ctrl_tree, ctrl_ids)
    assert len(ctrl_ids) == len(set(ctrl_ids)), "Duplicate DOM IDs in redesigned Figure Composer controls"
    top_children = ctrl_tree["props"]["children"]
    assert len(top_children) == 2
    assert "Active Panel:" in json.dumps(top_children[0])
    assert top_children[1]["props"]["id"] == "fs-controls-tabs"
    ctrl_json = json.dumps(ctrl_tree)
    assert "Figure Studio" not in ctrl_json
    assert "Series Colors & Legend Entries" in ctrl_json
    assert "Fit Display & Auto-Zoom" in ctrl_json
    assert "+ H-Line" in ctrl_json and "+ Text Box" in ctrl_json

    reset_panel_series_style(spec["panels"][0])
    assert spec["panels"][0]["series_order"] == [] and spec["panels"][0]["series_overrides"] == {}


def test_v38_polish_autofocus_card_fit_and_modern_header() -> None:
    """Verify Section/Note title autofocus, Figure Composer card sizing controls & layout, and redesigned header IDs."""
    # 1. Section / Note auto-focuses title input once on add and consumes the session flag
    session = StudioSession(session_id="v38-polish")
    _populate_lab_runs(session)
    tab = session.active_tab

    note1 = session.add_block(tab.tab_id, "section_note")
    assert session._autofocus_block_id == note1.block_id
    insp1 = _to_json_tree(render_settings_inspector(session, tab))
    assert f"pl-autofocus-title pl-af-{note1.block_id}" in json.dumps(insp1)
    assert session._autofocus_block_id is None

    # Second render of the same note does NOT re-emit autofocus class
    insp1_again = _to_json_tree(render_settings_inspector(session, tab))
    assert "pl-autofocus-title" not in json.dumps(insp1_again)

    # Adding a second section_note emits a distinct autofocus token
    note2 = session.add_block(tab.tab_id, "section_note")
    assert session._autofocus_block_id == note2.block_id
    insp2 = _to_json_tree(render_settings_inspector(session, tab))
    assert f"pl-autofocus-title pl-af-{note2.block_id}" in json.dumps(insp2)

    # Client-side autofocus observer & Enter-to-rename live in app.index_string
    app = create_app()
    assert "tryAutofocusSectionTitle" in app.index_string
    assert 'target.id !== "input-rename-tab"' in app.index_string

    # 2. Output block Figure Composer card display sizing options & full-width span
    session.add_block(tab.tab_id, "baseline_subtraction", output_var="runs_bl")
    session.add_block(tab.tab_id, "extract_features", input_var="runs_bl", output_var="feats")
    h1 = session.add_block(tab.tab_id, "histogram_view", input_var="feats", params={"metric": "area_vs"})
    out = session.add_block(
        tab.tab_id,
        "output_view",
        output_var="out_card",
        params={"output_mode": "overlay", "source_vars": ["feats"], "paper_mode_enabled": True},
    )
    out.params["paper_spec"] = {"layout": "single", "panels": [{"row": 0, "source_vars": ["feats"]}]}
    tab.grid_columns = 2
    execute_tab_pipeline(session, tab.tab_id)
    assert tab.block_results[out.block_id].paper_preview_uri is not None

    # Inspector exposes Figure Composer Card Display controls only when paper_mode_enabled is ON
    tab.selected_block_id = out.block_id
    out_insp_on = json.dumps(_to_json_tree(render_settings_inspector(session, tab)))
    assert "Figure Composer Card Display" in out_insp_on
    assert "paper_card_fit" in out_insp_on
    assert "paper_card_full_width" in out_insp_on

    out.params["paper_mode_enabled"] = False
    out_insp_off = json.dumps(_to_json_tree(render_settings_inspector(session, tab)))
    assert "Figure Composer Card Display" not in out_insp_off
    out.params["paper_mode_enabled"] = True

    def _find_img_style(node: Any) -> dict[str, Any] | None:
        if isinstance(node, dict):
            if node.get("type") == "Img":
                return (node.get("props") or {}).get("style")
            for v in node.values():
                hit = _find_img_style(v)
                if hit is not None:
                    return hit
        elif isinstance(node, list):
            for v in node:
                hit = _find_img_style(v)
                if hit is not None:
                    return hit
        return None

    # Fit Width (default) fills 100% card width without maxHeight clamping
    canvas_fw = _to_json_tree(render_center_canvas(tab, session=session))
    st_fw = _find_img_style(canvas_fw)
    assert st_fw is not None and st_fw.get("width") == "100%" and "maxHeight" not in st_fw

    # Fit Height & Compact apply their expected maxHeight caps cleanly (and hit compute cache!)
    prev_res = tab.block_results[out.block_id]
    out.params["paper_card_fit"] = "fit_height"
    execute_tab_pipeline(session, tab.tab_id)
    assert tab.block_results[out.block_id] is prev_res  # visual-only setting: zero Matplotlib recompute!
    st_fh = _find_img_style(_to_json_tree(render_center_canvas(tab, session=session)))
    assert st_fh is not None and st_fh.get("maxHeight") == "460px"

    out.params["paper_card_fit"] = "compact"
    st_cp = _find_img_style(_to_json_tree(render_center_canvas(tab, session=session)))
    assert st_cp is not None and st_cp.get("maxHeight") == "300px"

    # Full-width span separates the Output card from adjacent 2-col plots; turning it OFF groups them together
    out.params["paper_card_full_width"] = True
    canvas_full = _to_json_tree(render_center_canvas(tab, session=session))
    # h1 sits in its own SimpleGrid while out sits directly in the vertical Stack (not paired in 2-col grid)
    flow_children_full = canvas_full["props"]["children"]
    assert flow_children_full[-1]["type"] == "Paper"
    assert flow_children_full[-1]["props"]["id"] == {"type": "cell-card", "block_id": out.block_id}

    out.params["paper_card_full_width"] = False
    canvas_grid = _to_json_tree(render_center_canvas(tab, session=session))
    flow_children_grid = canvas_grid["props"]["children"]
    assert flow_children_grid[-1]["type"] == "SimpleGrid"
    assert len(flow_children_grid[-1]["props"]["children"]) == 2
    assert h1.block_id in json.dumps(flow_children_grid[-1]) and out.block_id in json.dumps(flow_children_grid[-1])

    # 3. Redesigned Top Header Bar preserves EVERY expected DOM ID with zero duplicates
    layout_tree = _to_json_tree(app.layout)
    all_ids: list[str] = []
    _collect_all_ids(layout_tree, all_ids)
    assert len(all_ids) == len(set(all_ids)), "Duplicate DOM IDs in redesigned Studio layout"
    id_set = set(all_ids)
    for req_id in (
        "btn-toggle-left",
        "badge-global-runs",
        "studio-busy-indicator",
        "top-tab-strip",
        "btn-new-tab",
        "btn-dup-tab",
        "btn-tab-left",
        "btn-tab-right",
        "btn-close-tab",
        "input-rename-tab",
        "btn-rename-tab",
        "seg-grid-cols",
        "select-studio-theme",
        "btn-open-project-modal",
        "btn-open-export-modal",
        "btn-toggle-right",
    ):
        assert req_id in id_set, f"Missing top header ID: {req_id}"
    tab_strip_json = json.dumps(_to_json_tree(render_top_tab_strip(session)))
    assert "pl-tab-count" in tab_strip_json and "btn-switch-tab" in tab_strip_json







