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
    parse_line_drag,
    parse_metadata_from_run_name,
    parse_plot_box_selection,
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

    # Export emits PROCESSED_DIR + _load_run helper and compiles cleanly
    script, nb = build_multi_tab_export(session, [session.active_tab.tab_id])
    compile(script, "<v31_cache_export>", "exec")
    assert "PROCESSED_DIR" in script
    assert "def _load_run" in script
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
