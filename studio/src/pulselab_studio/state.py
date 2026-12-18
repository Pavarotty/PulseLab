"""Server-side session workspace and declarative AnalysisProject builder for PulseLab Studio.

All waveform arrays and feature tables live in server RAM inside ``StudioWorkspace``
so large real oscilloscope files never have to be JSON-serialized into the browser.
Every scientific computation delegates directly to ``pulselab``.
"""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

import pulselab as pl


@dataclass
class RunLoadRecord:
    """Provenance record for a loaded run (used to emit reproducible code)."""

    run_name: str
    filename: str
    source_path: str
    format_name: str = "auto"
    max_acquisitions: int | None = None
    is_demo: bool = False


@dataclass
class StudioWorkspace:
    """In-memory scientific state for one PulseLab Studio browser session."""

    session_id: str
    raw_runs: pl.RunCollection = field(default_factory=pl.RunCollection)
    processed_runs: pl.RunCollection = field(default_factory=pl.RunCollection)
    features: pl.FeatureCollection = field(default_factory=pl.FeatureCollection)
    run_records: dict[str, RunLoadRecord] = field(default_factory=dict)
    loaded_folder: str | None = None

    preprocessing_cfg: dict[str, Any] = field(
        default_factory=lambda: {
            "invert_polarity": False,
            "subtract_baseline": True,
            "baseline_start_ns": -140.0,
            "baseline_end_ns": -20.0,
            "baseline_method": "median",
            "filter_type": "none",
            "filter_param": 5.0,
            "align_method": "none",
            "sat_min_v": None,
            "sat_max_v": None,
        }
    )
    feature_cfg: dict[str, Any] = field(
        default_factory=lambda: {
            "peak_start_ns": -10.0,
            "peak_end_ns": 80.0,
            "gate_start_ns": -10.0,
            "gate_end_ns": 200.0,
            "polarity": "positive",
            "integration_method": "trapezoid",
            "impedance_ohm": None,
            "include_timing": False,
            "tot_threshold_v": None,
        }
    )

    calibrations: dict[str, pl.SingleCellCalibration] = field(default_factory=dict)
    fits: dict[str, pl.FitResult] = field(default_factory=dict)
    light_yields: dict[str, pl.LightYieldResult] = field(default_factory=dict)
    pinned_sections: list[pl.PlotSection] = field(default_factory=list)
    active_cuts: dict[str, str] = field(default_factory=dict)

    # ------------------------------------------------------------------
    # Data loading & management
    # ------------------------------------------------------------------

    def load_file(
        self,
        file_path: str | Path,
        run_name: str | None = None,
        max_acquisitions: int | None = None,
    ) -> pl.WaveformDataset:
        path = Path(file_path).expanduser()
        dataset = pl.load_waveforms(path, run_name=run_name, max_acquisitions=max_acquisitions)
        self.raw_runs.add(dataset, name=dataset.run_name)
        self.processed_runs.add(dataset, name=dataset.run_name)
        self.run_records[dataset.run_name] = RunLoadRecord(
            run_name=dataset.run_name,
            filename=path.name,
            source_path=str(path),
            format_name=dataset.metadata.source_format,
            max_acquisitions=max_acquisitions,
            is_demo=False,
        )
        return dataset

    def load_folder(
        self,
        directory: str | Path,
        pattern: str = "*",
        recursive: bool = False,
        max_acquisitions: int | None = None,
    ) -> list[str]:
        root = Path(directory).expanduser()
        loaded = pl.load_folder(
            root,
            pattern=pattern,
            recursive=recursive,
            max_acquisitions=max_acquisitions,
        )
        self.loaded_folder = str(root)
        added_names: list[str] = []
        for name, ds in loaded.items():
            self.raw_runs.add(ds, name=name)
            self.processed_runs.add(ds, name=name)
            src = ds.source_paths[0] if ds.source_paths else root / f"{name}.csv"
            rel_name = (
                str(src.relative_to(root)).replace("\\", "/")
                if root in src.parents
                else src.name
            )
            self.run_records[name] = RunLoadRecord(
                run_name=name,
                filename=rel_name,
                source_path=str(src),
                format_name=ds.metadata.source_format,
                max_acquisitions=max_acquisitions,
                is_demo=False,
            )
            added_names.append(name)
        return added_names

    def load_demo_multi_run_set(self) -> list[str]:
        """Populate a realistic 4-run synthetic dataset (3 bias-scan crystal runs + 1 SiPM SPE run)."""
        demo_runs = build_demo_multi_run_collection()
        added: list[str] = []
        for name, ds in demo_runs.items():
            self.raw_runs.add(ds, name=name)
            self.processed_runs.add(ds, name=name)
            self.run_records[name] = RunLoadRecord(
                run_name=name,
                filename=f"{name}.csv",
                source_path=f"<synthetic>/{name}.csv",
                format_name="rohde_schwarz_csv",
                max_acquisitions=None,
                is_demo=True,
            )
            added.append(name)
        # Apply default baseline subtraction & extract features immediately for instant exploration
        self.apply_preprocessing(self.preprocessing_cfg)
        self.extract_features(self.feature_cfg)
        return added

    def remove_run(self, run_name: str) -> None:
        if run_name in self.raw_runs:
            self.raw_runs.remove(run_name)
        if run_name in self.processed_runs:
            self.processed_runs.remove(run_name)
        if run_name in self.features:
            self.features.remove(run_name)
        self.run_records.pop(run_name, None)
        self.active_cuts.pop(run_name, None)

    def clear_all_runs(self) -> None:
        self.raw_runs = pl.RunCollection()
        self.processed_runs = pl.RunCollection()
        self.features = pl.FeatureCollection()
        self.run_records.clear()
        self.calibrations.clear()
        self.fits.clear()
        self.light_yields.clear()
        self.pinned_sections.clear()
        self.active_cuts.clear()
        self.loaded_folder = None

    def save_run_cache(self, run_name: str, output_dir: str | Path) -> Path:
        ds = self.raw_runs[run_name]
        out_path = Path(output_dir).expanduser() / f"{run_name}.npz"
        return pl.save_dataset_cache(ds, out_path)

    # ------------------------------------------------------------------
    # Pre-processing, feature extraction & selection masks
    # ------------------------------------------------------------------

    def apply_preprocessing(self, cfg: dict[str, Any]) -> pl.RunCollection:
        self.preprocessing_cfg = dict(cfg)
        if len(self.raw_runs) == 0:
            self.processed_runs = pl.RunCollection()
            return self.processed_runs

        current = self.raw_runs
        if cfg.get("invert_polarity"):
            current = current.apply(pl.invert_polarity)

        if cfg.get("subtract_baseline", True):
            start_s = _ns_to_s(cfg.get("baseline_start_ns"))
            end_s = _ns_to_s(cfg.get("baseline_end_ns"))
            method = cfg.get("baseline_method") or "median"
            current = current.apply(
                pl.subtract_baseline,
                window_start_s=start_s,
                window_end_s=end_s,
                method=method,
            )

        filter_type = cfg.get("filter_type") or "none"
        filter_param = cfg.get("filter_param")
        if filter_type == "moving_average" and filter_param:
            current = current.apply(pl.apply_moving_average, window_samples=max(1, int(filter_param)))
        elif filter_type == "lowpass" and filter_param:
            # UI specifies cutoff in MHz for convenience
            current = current.apply(pl.apply_lowpass_filter, cutoff_hz=float(filter_param) * 1e6)
        elif filter_type == "savgol" and filter_param:
            win = int(filter_param)
            if win % 2 == 0:
                win += 1
            win = max(win, 5)
            current = current.apply(pl.apply_savgol_filter, window_samples=win, polyorder=3)

        align_method = cfg.get("align_method") or "none"
        if align_method in ("peak", "leading_edge"):
            current = current.apply(pl.align_waveforms, method=align_method)

        sat_min = _optional_float(cfg.get("sat_min_v"))
        sat_max = _optional_float(cfg.get("sat_max_v"))
        if sat_min is not None or sat_max is not None:
            masked = pl.RunCollection()
            for name, ds in current.items():
                mask = pl.filter_saturated_waveforms(ds, min_voltage_v=sat_min, max_voltage_v=sat_max)
                masked.add(ds.with_mask(mask, reason="saturation_cut"), name=name)
            current = masked

        self.processed_runs = current
        self.active_cuts.clear()
        return current

    def extract_features(self, cfg: dict[str, Any]) -> pl.FeatureCollection:
        self.feature_cfg = dict(cfg)
        if len(self.processed_runs) == 0:
            self.features = pl.FeatureCollection()
            return self.features

        bl_start = _ns_to_s(self.preprocessing_cfg.get("baseline_start_ns"))
        bl_end = _ns_to_s(self.preprocessing_cfg.get("baseline_end_ns"))
        baseline_win = (bl_start, bl_end) if (bl_start is not None or bl_end is not None) else None

        peak_start = _ns_to_s(cfg.get("peak_start_ns"))
        peak_end = _ns_to_s(cfg.get("peak_end_ns"))
        peak_win = (peak_start, peak_end) if (peak_start is not None or peak_end is not None) else None

        gate_start = _ns_to_s(cfg.get("gate_start_ns"))
        gate_end = _ns_to_s(cfg.get("gate_end_ns"))
        gate_win = (gate_start, gate_end) if (gate_start is not None or gate_end is not None) else None

        self.features = pl.extract_features_for_runs(
            self.processed_runs,
            baseline_window_s=baseline_win,
            peak_window_s=peak_win,
            integration_gate_s=gate_win,
            polarity=cfg.get("polarity") or "positive",
            integration_method=cfg.get("integration_method") or "trapezoid",
            impedance_ohm=_optional_float(cfg.get("impedance_ohm")),
            include_timing=bool(cfg.get("include_timing", False)),
            tot_threshold_v=_optional_float(cfg.get("tot_threshold_v")),
        )
        return self.features

    def apply_selection_cut(
        self,
        run_name: str,
        x_column: str,
        x_min: float | None,
        x_max: float | None,
        y_column: str | None = None,
        y_min: float | None = None,
        y_max: float | None = None,
    ) -> tuple[int, int]:
        ds = self.processed_runs[run_name]
        feats = self.features[run_name]
        if y_column and (y_min is not None or y_max is not None):
            mask = pl.filter_by_2d_box(
                feats,
                x_column=x_column,
                y_column=y_column,
                x_range=(x_min, x_max),
                y_range=(y_min, y_max),
            )
            desc = f"{x_column} in [{x_min}, {x_max}] AND {y_column} in [{y_min}, {y_max}]"
        else:
            mask = pl.filter_by_feature_range(feats, column_name=x_column, min_value=x_min, max_value=x_max)
            desc = f"{x_column} in [{x_min}, {x_max}]"

        new_ds, new_feats = pl.apply_selection_mask(ds, feats, mask, reason=f"ui_cut({desc})")
        self.processed_runs.add(new_ds, name=run_name)
        self.features.add(new_feats, name=run_name)
        self.active_cuts[run_name] = desc
        return new_feats.num_active, new_feats.num_rows

    def reset_selection_cut(self, run_name: str) -> None:
        if run_name in self.processed_runs:
            ds = self.processed_runs[run_name]
            full_mask = np.ones(ds.num_acquisitions, dtype=bool)
            self.processed_runs.add(ds.with_mask(full_mask, reason="reset_mask"), name=run_name)
        if run_name in self.features:
            feats = self.features[run_name]
            full_mask = np.ones(feats.num_rows, dtype=bool)
            self.features.add(feats.with_mask(full_mask), name=run_name)
        self.active_cuts.pop(run_name, None)

    # ------------------------------------------------------------------
    # Fitting, Single-Cell Calibration & Light Yield
    # ------------------------------------------------------------------

    def run_fit(
        self,
        run_name: str,
        target_type: str,
        model_choice: str,
        metric_column: str = "area_vs",
        bins: int = 120,
        fit_min: float | None = None,
        fit_max: float | None = None,
        num_peaks: int = 4,
        custom_code: str = "",
        initial_guess_text: str = "",
    ) -> tuple[pl.FitResult, Any]:
        fit_range = (fit_min, fit_max) if (fit_min is not None and fit_max is not None) else None

        if target_type == "histogram":
            hist = pl.compute_feature_histogram(self.features[run_name], metric_column, bins=bins)
            if model_choice == "gaussian":
                res = pl.fit_gaussian_peak(hist, fit_range=fit_range, with_linear_background=False)
            elif model_choice == "gaussian_linear":
                res = pl.fit_gaussian_peak(hist, fit_range=fit_range, with_linear_background=True)
            elif model_choice == "multi_gaussian":
                res = pl.fit_multi_gaussian_peaks(hist, num_peaks=max(2, int(num_peaks)), fit_range=fit_range)
            elif model_choice == "custom":
                fn, guess = _compile_custom_model(custom_code, initial_guess_text)
                res = pl.fit_histogram(hist, model_fn=fn, initial_guess=guess, fit_range=fit_range)
            else:
                raise ValueError(f"Model '{model_choice}' is intended for average waveforms, not histograms.")
            self.fits[f"{run_name}:{metric_column}:{model_choice}"] = res
            return res, hist

        # Average waveform fit (fit_min/fit_max entered in ns in the UI)
        avg = pl.compute_average_waveform(self.processed_runs[run_name])
        avg_range = (
            (_ns_to_s(fit_min), _ns_to_s(fit_max))
            if (fit_min is not None and fit_max is not None)
            else None
        )
        t_sub = avg.time_axis_s
        y_sub = avg.mean_voltage_v
        if avg_range is not None:
            mask = (t_sub >= avg_range[0]) & (t_sub <= avg_range[1])
            if np.any(mask):
                t_sub, y_sub = t_sub[mask], y_sub[mask]
        amp_guess = float(np.max(np.abs(y_sub))) if len(y_sub) else 0.01
        span = max(float(t_sub[-1] - t_sub[0]) if len(t_sub) > 1 else 50e-9, 5e-9)

        if model_choice == "exponential":
            guess = _parse_guess_or_default(
                initial_guess_text,
                {"amplitude": amp_guess, "tau": span * 0.25, "offset": 0.0},
            )
            res = pl.fit_average_waveform(
                avg,
                model_fn=pl.exponential_decay_model,
                initial_guess=guess,
                fit_range=avg_range,
                bounds={"amplitude": (-np.inf, np.inf), "tau": (1e-12, 1.0), "offset": (-np.inf, np.inf)},
            )
        elif model_choice == "double_exponential":
            guess = _parse_guess_or_default(
                initial_guess_text,
                {
                    "amplitude_fast": amp_guess * 0.7,
                    "tau_fast": span * 0.12,
                    "amplitude_slow": amp_guess * 0.3,
                    "tau_slow": span * 0.45,
                    "offset": 0.0,
                },
            )
            res = pl.fit_average_waveform(
                avg,
                model_fn=pl.double_exponential_decay_model,
                initial_guess=guess,
                fit_range=avg_range,
                bounds={
                    "amplitude_fast": (-np.inf, np.inf),
                    "tau_fast": (1e-12, 1.0),
                    "amplitude_slow": (-np.inf, np.inf),
                    "tau_slow": (1e-12, 1.0),
                    "offset": (-np.inf, np.inf),
                },
            )
        elif model_choice == "custom":
            fn, guess = _compile_custom_model(custom_code, initial_guess_text)
            res = pl.fit_average_waveform(avg, model_fn=fn, initial_guess=guess, fit_range=avg_range)
        else:
            raise ValueError(f"Model '{model_choice}' is intended for histograms, not average waveforms.")

        self.fits[f"{run_name}:avg_waveform:{model_choice}"] = res
        return res, avg

    def run_single_cell_calibration(
        self,
        run_name: str,
        calib_name: str,
        mode: str = "peaks_linear",
        metric_column: str = "area_vs",
        bins: int = 120,
        num_peaks: int = 4,
        peak_centers_text: str = "",
    ) -> tuple[pl.SingleCellCalibration, pl.HistogramResult | None]:
        feats = self.features[run_name]
        ds = self.processed_runs[run_name]
        hist = pl.compute_feature_histogram(feats, metric_column, bins=bins)

        if mode in ("peaks_consecutive", "peaks_linear"):
            centers = None
            if peak_centers_text and peak_centers_text.strip():
                centers = [float(tok.strip()) for tok in peak_centers_text.split(",") if tok.strip()]
            estimator = "consecutive_mean" if mode == "peaks_consecutive" else "linear_regression"
            calib = pl.calibrate_single_cell_from_peaks(
                hist,
                peak_centers=centers,
                num_peaks=None if centers else max(2, int(num_peaks)),
                estimator=estimator,
            )
        elif mode in ("feature_mean", "gaussian_fit"):
            calib = pl.calibrate_single_cell_from_area(
                features=feats,
                metric_column=metric_column,
                method=mode,
                bins=bins,
            )
        elif mode == "average_waveform_integral":
            gate_start = _ns_to_s(self.feature_cfg.get("gate_start_ns"))
            gate_end = _ns_to_s(self.feature_cfg.get("gate_end_ns"))
            calib = pl.calibrate_single_cell_from_area(
                dataset=ds,
                method="average_waveform_integral",
                integration_gate_s=(gate_start, gate_end),
                polarity=self.feature_cfg.get("polarity") or "positive",
            )
        else:
            raise ValueError(f"Unknown single-cell calibration mode '{mode}'.")

        label = calib_name.strip() or f"calib_{run_name}"
        self.calibrations[label] = calib
        return calib, hist

    def apply_calibration_to_run(self, run_name: str, calib_name: str, subtract_pedestal: bool = False) -> None:
        calib = self.calibrations[calib_name]
        updated = pl.add_photoelectron_column(
            self.features[run_name],
            calib,
            subtract_pedestal=subtract_pedestal,
        )
        self.features.add(updated, name=run_name)

    def run_light_yield(
        self,
        run_name: str,
        calib_name: str,
        energy_kev: float = 511.0,
        pde: float | None = None,
        fit_min: float | None = None,
        fit_max: float | None = None,
        with_linear_bg: bool = True,
        bins: int = 140,
    ) -> tuple[pl.LightYieldResult, pl.HistogramResult, pl.FitResult]:
        calib = self.calibrations[calib_name]
        fit_range = (fit_min, fit_max) if (fit_min is not None and fit_max is not None) else None
        ly, hist, fit_res = pl.compute_light_yield_from_photopeak(
            self.features[run_name],
            single_cell_calibration=calib,
            photopeak_fit_range=fit_range,
            energy_kev=energy_kev,
            with_linear_background=with_linear_bg,
            bins=bins,
            photon_detection_efficiency=pde if (pde is not None and pde > 0) else None,
        )
        self.light_yields[run_name] = ly
        return ly, hist, fit_res

    # ------------------------------------------------------------------
    # Declarative AnalysisProject builder (Studio -> .py & Colab .ipynb)
    # ------------------------------------------------------------------

    def build_analysis_project(
        self,
        title: str = "PulseLab Waveform Analysis",
        description: str = "Reproducible oscilloscope analysis exported from PulseLab Studio.",
        execution_mode: str = "colab_drive",
        data_dir: str = "/content/drive/MyDrive/PulseLabData",
        github_repo_url: str = "https://github.com/Pavarotty/PulseLab.git",
        auto_install: bool = True,
        mount_drive: bool = True,
    ) -> pl.AnalysisProject:
        env = pl.EnvironmentConfig(
            execution_mode="colab_drive" if execution_mode == "colab_drive" else "local",
            data_dir=data_dir,
            github_repo_url=github_repo_url,
            auto_install_on_colab=auto_install,
            mount_google_drive=mount_drive,
        )
        project = pl.AnalysisProject(title=title, description=description, environment=env)

        for name, rec in self.run_records.items():
            project.add_run(
                run_name=rec.run_name,
                filename=rec.filename,
                format_name="auto",
                max_acquisitions=rec.max_acquisitions,
            )

        current_runs_var = "runs"
        cfg = self.preprocessing_cfg
        if len(self.raw_runs) > 0:
            if cfg.get("invert_polarity"):
                step = project.add_shared_step(
                    "runs.apply",
                    desired_output="inverted_runs",
                    arguments={"transform_fn": pl.CodeReference("pl.invert_polarity")},
                    comment="Invert waveform polarity",
                )
                current_runs_var = step.output_variable

            if cfg.get("subtract_baseline", True):
                step = project.add_shared_step(
                    f"{current_runs_var}.apply",
                    desired_output="corrected_runs",
                    arguments={
                        "transform_fn": pl.CodeReference("pl.subtract_baseline"),
                        "window_start_s": _ns_to_s(cfg.get("baseline_start_ns")),
                        "window_end_s": _ns_to_s(cfg.get("baseline_end_ns")),
                        "method": cfg.get("baseline_method") or "median",
                    },
                    comment="Subtract pre-trigger DC baseline across all runs",
                )
                current_runs_var = step.output_variable

            f_type = cfg.get("filter_type") or "none"
            f_param = cfg.get("filter_param")
            if f_type == "moving_average" and f_param:
                step = project.add_shared_step(
                    f"{current_runs_var}.apply",
                    desired_output="filtered_runs",
                    arguments={
                        "transform_fn": pl.CodeReference("pl.apply_moving_average"),
                        "window_samples": max(1, int(f_param)),
                    },
                    comment="Smooth waveforms with moving average",
                )
                current_runs_var = step.output_variable
            elif f_type == "lowpass" and f_param:
                step = project.add_shared_step(
                    f"{current_runs_var}.apply",
                    desired_output="filtered_runs",
                    arguments={
                        "transform_fn": pl.CodeReference("pl.apply_lowpass_filter"),
                        "cutoff_hz": float(f_param) * 1e6,
                    },
                    comment="Apply zero-phase Butterworth low-pass filter",
                )
                current_runs_var = step.output_variable
            elif f_type == "savgol" and f_param:
                win = max(5, int(f_param) | 1)
                step = project.add_shared_step(
                    f"{current_runs_var}.apply",
                    desired_output="filtered_runs",
                    arguments={
                        "transform_fn": pl.CodeReference("pl.apply_savgol_filter"),
                        "window_samples": win,
                        "polyorder": 3,
                    },
                    comment="Apply Savitzky-Golay smoothing filter",
                )
                current_runs_var = step.output_variable

            if len(self.features) > 0:
                fcfg = self.feature_cfg
                feat_args: dict[str, Any] = {
                    "runs": pl.CodeReference(current_runs_var),
                    "baseline_window_s": (
                        _ns_to_s(cfg.get("baseline_start_ns")),
                        _ns_to_s(cfg.get("baseline_end_ns")),
                    ),
                    "peak_window_s": (
                        _ns_to_s(fcfg.get("peak_start_ns")),
                        _ns_to_s(fcfg.get("peak_end_ns")),
                    ),
                    "integration_gate_s": (
                        _ns_to_s(fcfg.get("gate_start_ns")),
                        _ns_to_s(fcfg.get("gate_end_ns")),
                    ),
                    "polarity": fcfg.get("polarity") or "positive",
                    "integration_method": fcfg.get("integration_method") or "trapezoid",
                }
                if fcfg.get("include_timing"):
                    feat_args["include_timing"] = True
                if _optional_float(fcfg.get("impedance_ohm")) is not None:
                    feat_args["impedance_ohm"] = float(fcfg["impedance_ohm"])
                project.add_shared_step(
                    "pl.extract_features_for_runs",
                    desired_output="features",
                    arguments=feat_args,
                    comment="Extract amplitudes, integrated areas, charges, and optional timing",
                )

        # Add user-pinned sections, or sensible default comparison plots if none pinned yet
        if self.pinned_sections:
            for sec in self.pinned_sections:
                project.plot_sections.append(sec)
        elif len(self.raw_runs) > 0:
            project.add_plot_section(
                title="Multi-Run Average Waveforms",
                description="Compare average pulse shapes across loaded runs.",
                steps=[
                    pl.AnalysisStep(
                        function_name="pl.compute_multi_run_average_waveforms",
                        output_variable="average_waveforms",
                        arguments={"runs": pl.CodeReference(current_runs_var)},
                    ),
                    pl.AnalysisStep(
                        function_name="pl.plot_multi_run_average_waveforms",
                        output_variable="fig_multi_run_average_waveforms",
                        arguments={"average_waveforms": pl.CodeReference("average_waveforms")},
                    ),
                ],
            )
            if len(self.features) > 0:
                project.add_plot_section(
                    title="Multi-Run Area Distribution",
                    description="Compare integrated pulse area spectra across runs.",
                    steps=[
                        pl.AnalysisStep(
                            function_name="pl.compute_multi_run_histograms",
                            output_variable="area_histograms",
                            arguments={
                                "feature_collection": pl.CodeReference("features"),
                                "column_name": "area_vs",
                                "bins": 120,
                            },
                        ),
                        pl.AnalysisStep(
                            function_name="pl.plot_multi_run_histograms",
                            output_variable="fig_multi_run_area_distribution",
                            arguments={
                                "histograms": pl.CodeReference("area_histograms"),
                                "normalize_area": True,
                            },
                        ),
                    ],
                )
                project.add_plot_section(
                    title="Area vs Amplitude Correlation",
                    description="2D scatter comparing pulse area and peak amplitude across runs.",
                    steps=[
                        pl.AnalysisStep(
                            function_name="pl.plot_multi_run_scatter",
                            output_variable="fig_area_vs_amplitude_correlation",
                            arguments={
                                "feature_collection": pl.CodeReference("features"),
                                "x_column": "peak_amplitude_v",
                                "y_column": "area_vs",
                            },
                        )
                    ],
                )

        return project


class WorkspaceStore:
    """Thread-safe in-memory registry mapping Dash session IDs to StudioWorkspace instances."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sessions: dict[str, StudioWorkspace] = {}

    def get_or_create(self, session_id: str | None) -> StudioWorkspace:
        with self._lock:
            sid = session_id or str(uuid.uuid4())
            if sid not in self._sessions:
                self._sessions[sid] = StudioWorkspace(session_id=sid)
            return self._sessions[sid]


# ----------------------------------------------------------------------
# Helper utilities & synthetic multi-run demo generator
# ----------------------------------------------------------------------


def _ns_to_s(value_ns: Any) -> float | None:
    if value_ns is None or value_ns == "":
        return None
    return float(value_ns) * 1e-9


def _optional_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    return float(val)


def _parse_guess_or_default(text: str, default: dict[str, float]) -> dict[str, float]:
    if not text or not text.strip():
        return default
    parsed: dict[str, float] = {}
    for pair in text.split(","):
        if "=" in pair:
            k, v = pair.split("=", 1)
            parsed[k.strip()] = float(v.strip())
    return parsed or default


def _compile_custom_model(code: str, guess_text: str) -> tuple[Any, dict[str, float]]:
    """Compile a user-defined Python function for arbitrary curve fitting."""
    if not code or not code.strip():
        raise ValueError("Please provide a Python function definition, e.g. 'def model(x, a, b): return a * x + b'.")
    namespace: dict[str, Any] = {"np": np}
    exec(compile(code, "<studio_custom_model>", "exec"), namespace, namespace)
    callables = [
        obj for name, obj in namespace.items() if callable(obj) and name != "np" and not name.startswith("_")
    ]
    if not callables:
        raise ValueError("No Python function found in the custom model code.")
    model_fn = callables[-1]
    guess = _parse_guess_or_default(guess_text, {})
    if not guess:
        raise ValueError("Please provide initial guesses as comma-separated 'param=value' pairs.")
    return model_fn, guess


def build_demo_multi_run_collection(seed: int = 42) -> pl.RunCollection:
    """Create a realistic 4-run synthetic dataset for testing multi-run comparison, SPE, and Light Yield.

    Contains:
    - ``SiPM_SPE_50.0V``: 600 low-light single-cell pulses with clear 0, 1, 2, 3 p.e. finger peaks.
    - ``LYSO_50.0V``, ``LYSO_51.0V``, ``LYSO_52.0V``: 500 Na-22 crystal pulses each, with gain scaling
      across bias voltage, baseline offset, electronic noise, and 511 keV photopeak + Compton background.
    """
    rng = np.random.default_rng(seed)
    dt = 8e-10  # 1.25 GS/s (matches typical Rohde & Schwarz acquisitions)
    n_samples = 500
    t = -145.6e-9 + np.arange(n_samples, dtype=np.float64) * dt

    tau_rise = 4.0e-9
    tau_decay = 40.0e-9
    raw_shape = np.where(t >= 0.0, np.exp(-t / tau_decay) - np.exp(-t / tau_rise), 0.0)
    unit_pulse = raw_shape / np.max(raw_shape)
    unit_area = float(np.trapezoid(unit_pulse[(t >= -10e-9) & (t <= 200e-9)], t[(t >= -10e-9) & (t <= 200e-9)]))

    collection = pl.RunCollection()

    # 1. SiPM single-cell finger spectrum run (1 cell ~ 2.5e-10 V*s)
    spe_counts = [(0, 150), (1, 210), (2, 150), (3, 90)]
    true_cell_area = 2.5e-10
    spe_amp_per_pe = true_cell_area / unit_area
    spe_amps = np.concatenate(
        [
            rng.normal(k * spe_amp_per_pe, 0.14 * spe_amp_per_pe, size=n)
            for k, n in spe_counts
        ]
    )
    rng.shuffle(spe_amps)
    spe_voltages = (
        -0.0012
        + spe_amps[:, np.newaxis] * unit_pulse[np.newaxis, :]
        + rng.normal(0.0, 0.00025, size=(len(spe_amps), n_samples))
    ).astype(np.float32)
    spe_meta = pl.AcquisitionMetadata(
        sample_interval_s=dt,
        record_length=n_samples,
        num_acquisitions=len(spe_amps),
        time_start_s=float(t[0]),
        time_stop_s=float(t[-1] + dt),
        impedance_ohm=50.0,
        source_format="rohde_schwarz_csv",
    )
    collection.add(pl.WaveformDataset("SiPM_SPE_50.0V", t, spe_voltages, spe_meta))

    # 2. Three crystal bias-voltage runs (gain scales cleanly with overvoltage)
    for label, gain_factor, offset_v in [
        ("LYSO_50.0V", 1.00, -0.0015),
        ("LYSO_51.0V", 1.18, -0.0018),
        ("LYSO_52.0V", 1.38, -0.0020),
    ]:
        n_photopeak = 360
        n_compton = 140
        # Photopeak centered around ~800 p.e. * gain_factor
        pe_photopeak = rng.normal(800.0 * gain_factor, 42.0 * gain_factor, size=n_photopeak)
        pe_compton = rng.uniform(180.0 * gain_factor, 650.0 * gain_factor, size=n_compton)
        all_pe = np.concatenate([pe_photopeak, pe_compton])
        rng.shuffle(all_pe)

        amps = (all_pe * true_cell_area) / unit_area
        voltages = (
            offset_v
            + amps[:, np.newaxis] * unit_pulse[np.newaxis, :]
            + rng.normal(0.0, 0.0015, size=(len(amps), n_samples))
        ).astype(np.float32)
        meta = pl.AcquisitionMetadata(
            sample_interval_s=dt,
            record_length=n_samples,
            num_acquisitions=len(amps),
            time_start_s=float(t[0]),
            time_stop_s=float(t[-1] + dt),
            impedance_ohm=50.0,
            source_format="rohde_schwarz_csv",
        )
        collection.add(pl.WaveformDataset(label, t, voltages, meta))

    return collection
