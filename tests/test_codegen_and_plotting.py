"""Tests for Plotly figures, code generation, Colab notebook export, and CodeRunner."""

from __future__ import annotations

from pathlib import Path

import nbformat
import numpy as np
import pandas as pd

import pulselab as pl


def test_plotly_figures_generation() -> None:
    rng = np.random.default_rng(10)
    meta = pl.AcquisitionMetadata(
        sample_interval_s=8e-10,
        record_length=100,
        num_acquisitions=300,
        time_start_s=-20e-9,
        time_stop_s=60e-9,
        impedance_ohm=50.0,
    )
    f1 = pl.PulseFeatures(
        run_name="run_50V",
        table=pd.DataFrame(
            {
                "peak_amplitude_v": rng.normal(0.010, 0.002, 300),
                "area_vs": rng.normal(2.5e-10, 0.5e-10, 300),
            }
        ),
        metadata=meta,
    )
    f2 = pl.PulseFeatures(
        run_name="run_52V",
        table=pd.DataFrame(
            {
                "peak_amplitude_v": rng.normal(0.014, 0.002, 300),
                "area_vs": rng.normal(3.6e-10, 0.5e-10, 300),
            }
        ),
        metadata=meta,
    )

    hist_amp = pl.compute_feature_histogram(f1, "peak_amplitude_v", bins=40)
    hist_area = pl.compute_feature_histogram(f1, "area_vs", bins=40)
    fig_sep = pl.plot_separate_histograms({"Amplitude": hist_amp, "Area": hist_area})
    assert len(fig_sep.data) == 2

    fc = pl.FeatureCollection({"run_50V": f1, "run_52V": f2})
    multi_hists = pl.compute_multi_run_histograms(fc, "area_vs", bins=40)
    fig_multi = pl.plot_multi_run_histograms(multi_hists, normalize_area=True)
    assert len(fig_multi.data) == 2

    fig_scatter = pl.plot_metric_scatter(f1, x_column="peak_amplitude_v", y_column="area_vs")
    assert len(fig_scatter.data) == 1

    fig_multi_scatter = pl.plot_multi_run_scatter(fc, x_column="peak_amplitude_v", y_column="area_vs")
    assert len(fig_multi_scatter.data) == 2


def test_codegen_colab_notebook_and_runner(tmp_path: Path) -> None:
    project = pl.AnalysisProject(
        title="Na-22 Scintillation Analysis",
        description="Compare amplitude and area distributions across bias voltages.",
        environment=pl.EnvironmentConfig(
            execution_mode="colab_drive",
            data_dir="/content/drive/MyDrive/OscilloscopeRuns",
            github_repo_url="https://github.com/example/PulseLab.git",
        ),
    )

    run_spec = project.add_run("CTC 50.1V Na", "CTC_50.1V_802Ohm_Na.csv")
    assert run_spec.variable_name == "waveforms_ctc_50_1v_na"

    step_corr = project.add_shared_step(
        "pl.subtract_baseline",
        desired_output="corrected_waveforms",
        arguments={
            "dataset": pl.CodeReference(run_spec.variable_name),
            "window_start_s": -1.4e-7,
            "window_end_s": -2.0e-8,
        },
        comment="Remove DC baseline offset before feature extraction",
    )
    step_feat = project.add_shared_step(
        "pl.extract_standard_features",
        desired_output="pulse_features",
        arguments={
            "dataset": pl.CodeReference(step_corr.output_variable),
            "integration_gate_s": (-1.0e-8, 2.0e-7),
        },
    )

    plot_sec = project.add_plot_section(
        title="Area vs Amplitude Correlation",
        description="Interactive 2D scatter comparing pulse area and peak amplitude.",
        steps=[
            pl.AnalysisStep(
                function_name="pl.plot_metric_scatter",
                output_variable="fig_area_vs_amplitude_correlation",
                arguments={
                    "features": pl.CodeReference(step_feat.output_variable),
                    "x_column": "peak_amplitude_v",
                    "y_column": "area_vs",
                },
            )
        ],
    )
    assert plot_sec.slug == "area_vs_amplitude_correlation"

    script = pl.emit_python_script(project)
    assert "pl.subtract_baseline" in script
    assert "pl.plot_metric_scatter" in script
    assert "google.colab" in script

    nb_path = pl.save_colab_notebook(project, tmp_path / "analysis_colab.ipynb")
    loaded_nb = nbformat.read(nb_path, as_version=4)
    markdown_cells = [cell.source for cell in loaded_nb.cells if cell.cell_type == "markdown"]
    assert any("Area vs Amplitude Correlation" in text for text in markdown_cells)
    assert any("Environment Setup" in text for text in markdown_cells)

    # Verify CodeRunner executes custom user-edited Python cleanly and captures Plotly figures
    runner = pl.CodeRunner()
    outcome = runner.execute(
        """
import numpy as np
values = np.linspace(0, 1, 50)
hist = pl.compute_histogram(values, bins=10, variable_name="demo_area", unit="V·s", run_name="demo")
fig_demo = pl.plot_histogram(hist)
print("Histogram entries:", hist.num_entries)
"""
    )
    assert outcome.success
    assert "Histogram entries: 50" in outcome.stdout
    assert "fig_demo" in outcome.figures
