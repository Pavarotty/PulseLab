"""Integration and smoke tests for PulseLab Studio workspace, codegen, and Dash app."""

from __future__ import annotations

from pathlib import Path

import nbformat
import numpy as np

import pulselab as pl
from pulselab_studio import StudioWorkspace, WorkspaceStore, create_app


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


def test_studio_workspace_demo_end_to_end_calibration_and_light_yield() -> None:
    ws = StudioWorkspace(session_id="test-demo")
    loaded_names = ws.load_demo_multi_run_set()
    assert loaded_names == ["SiPM_SPE_50.0V", "LYSO_50.0V", "LYSO_51.0V", "LYSO_52.0V"]
    assert len(ws.processed_runs) == 4
    assert len(ws.features) == 4

    # Test single-cell calibration on the synthetic SiPM finger spectrum
    calib, hist = ws.run_single_cell_calibration(
        run_name="SiPM_SPE_50.0V",
        calib_name="spe_50V",
        mode="peaks_linear",
        metric_column="area_vs",
        bins=120,
        num_peaks=4,
    )
    assert hist is not None
    assert "spe_50V" in ws.calibrations
    assert np.isclose(calib.single_cell_value, 2.5e-10, rtol=0.06, atol=0.0)

    # Apply calibrated photoelectron column and compute crystal light yield at 511 keV
    ws.apply_calibration_to_run("LYSO_50.0V", "spe_50V")
    assert "photoelectrons" in ws.features["LYSO_50.0V"].feature_columns

    ly, ly_hist, ly_fit = ws.run_light_yield(
        run_name="LYSO_50.0V",
        calib_name="spe_50V",
        energy_kev=511.0,
        pde=0.40,
        fit_min=1.6e-7,
        fit_max=2.4e-7,
        with_linear_bg=False,
    )
    assert ly_hist.num_entries == 500
    assert ly_fit.r_squared > 0.75
    assert ly_fit.reduced_chi2 is not None and ly_fit.reduced_chi2 < 2.0
    # Photopeak was simulated around ~800 p.e.
    assert np.isclose(ly.photoelectrons, 800.0, rtol=0.08)
    assert ly.light_yield_pe_per_mev is not None
    assert ly.photons_per_mev is not None

    # Test 2D cut and reset mask
    amps = ws.features["LYSO_50.0V"].column("peak_amplitude_v")
    active, total = ws.apply_selection_cut(
        run_name="LYSO_50.0V",
        x_column="peak_amplitude_v",
        x_min=float(np.quantile(amps, 0.25)),
        x_max=float(np.quantile(amps, 0.85)),
        y_column="area_vs",
        y_min=1.5e-7,
        y_max=2.5e-7,
    )
    assert 0 < active < total
    ws.reset_selection_cut("LYSO_50.0V")
    assert ws.features["LYSO_50.0V"].num_active == total


def test_studio_workspace_folder_load_cache_and_custom_fit(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    t = -145.6e-9 + np.arange(300, dtype=np.float64) * 8e-10
    pulse = np.where(t >= 0.0, np.exp(-t / 25e-9), 0.0)
    w1 = (0.02 * pulse[np.newaxis, :] + rng.normal(0.0, 0.0005, size=(12, 300))).astype(np.float32)
    w2 = (0.04 * pulse[np.newaxis, :] + rng.normal(0.0, 0.0005, size=(12, 300))).astype(np.float32)
    _write_rs_pair(tmp_path, "run_a", w1)
    _write_rs_pair(tmp_path, "run_b", w2)

    ws = StudioWorkspace(session_id="test-folder")
    names = ws.load_folder(tmp_path)
    assert names == ["run_a", "run_b"]

    cache_path = ws.save_run_cache("run_a", tmp_path / "cache")
    assert cache_path.exists()

    ws.apply_preprocessing(
        {
            "invert_polarity": False,
            "subtract_baseline": True,
            "baseline_start_ns": -140.0,
            "baseline_end_ns": -80.0,
            "baseline_method": "median",
            "filter_type": "moving_average",
            "filter_param": 3,
            "align_method": "none",
        }
    )
    ws.extract_features(
        {
            "peak_start_ns": -5.0,
            "peak_end_ns": 30.0,
            "gate_start_ns": -5.0,
            "gate_end_ns": 50.0,
            "polarity": "positive",
            "integration_method": "trapezoid",
            "include_timing": False,
        }
    )

    # Custom arbitrary function fit on average waveform
    fit_res, avg = ws.run_fit(
        run_name="run_b",
        target_type="average_waveform",
        model_choice="custom",
        fit_min=0.0,
        fit_max=40.0,
        custom_code="def exp_decay(t, amp, tau):\n    return amp * np.exp(-t / tau)",
        initial_guess_text="amp=0.04, tau=2.5e-8",
    )
    assert avg.num_waveforms_averaged == 12
    assert np.isclose(fit_res.parameters["tau"], 25e-9, rtol=0.15, atol=0.0)

    # Declarative AnalysisProject -> valid .py and valid Colab .ipynb
    project = ws.build_analysis_project(title="Folder Bias Comparison")
    script = pl.emit_python_script(project)
    compile(script, "<emitted_studio_script>", "exec")
    assert "pl.subtract_baseline" in script
    assert "pl.extract_features_for_runs" in script

    notebook = pl.emit_colab_notebook(project)
    nbformat.validate(notebook)
    assert any("Pavarotty/PulseLab.git" in cell.source for cell in notebook.cells)


def test_create_studio_app_smoke_and_layout_serialization() -> None:
    store = WorkspaceStore()
    ws1 = store.get_or_create("s1")
    ws2 = store.get_or_create("s1")
    assert ws1 is ws2

    app = create_app()
    assert app.title == "PulseLab Studio"
    layout_json = app.layout.to_plotly_json()
    assert layout_json["type"] == "MantineProvider"

    # Verify Dash serves React 19.2.4 required by dash-mantine-components v3
    client = app.server.test_client()
    index_html = client.get("/").get_data(as_text=True)
    assert "react@19." in index_html
    assert "react@18." not in index_html
