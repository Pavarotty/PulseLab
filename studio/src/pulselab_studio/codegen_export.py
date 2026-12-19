"""Ordered multi-tab Python script and Google Colab notebook (.ipynb) exporter for Studio v2.1."""

from __future__ import annotations

from typing import Any

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

from pulselab.codegen.naming import slugify_identifier
from pulselab_studio.models import AnalysisTab, StudioSession


def _ns_expr(val_ns: Any) -> str:
    if val_ns is None or val_ns == "":
        return "None"
    return repr(round(float(val_ns) * 1e-9, 13))


def _emit_setup_code(
    execution_mode: str,
    data_dir: str,
    github_repo_url: str,
    auto_install: bool,
    mount_drive: bool,
    for_notebook: bool,
) -> str:
    lines = [
        "import sys",
        "from pathlib import Path",
        "",
        'IN_COLAB = "google.colab" in sys.modules',
    ]
    if execution_mode == "colab_drive":
        if auto_install:
            if for_notebook:
                lines.extend(["if IN_COLAB:", f'    !pip install -q "git+{github_repo_url}"'])
            else:
                lines.extend(
                    [
                        "if IN_COLAB:",
                        "    import subprocess",
                        f'    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "git+{github_repo_url}"])',
                    ]
                )
        if mount_drive:
            lines.extend(
                [
                    "if IN_COLAB:",
                    "    from google.colab import drive",
                    '    drive.mount("/content/drive")',
                ]
            )
    lines.extend(
        [
            "",
            "import numpy as np",
            "import pandas as pd",
            "import pulselab as pl",
            "",
            f"DATA_DIR = Path({data_dir!r})",
        ]
    )
    return "\n".join(lines)


def _emit_data_pool_code(session: StudioSession, needed_runs: list[str]) -> str:
    if not needed_runs:
        return "# No runs loaded in the shared Data Pool yet.\nraw_runs_pool = pl.RunCollection()"

    lines = ["# Load shared Data Pool runs"]
    mapping_parts: list[str] = []
    for rn in needed_runs:
        rec = session.run_records.get(rn)
        var_name = f"wfm_{slugify_identifier(rn, default='run')}"
        filename = rec.filename if rec else f"{rn}.csv"
        kwargs = [f"DATA_DIR / {filename!r}", f"run_name={rn!r}"]
        if rec and rec.max_acquisitions is not None:
            kwargs.append(f"max_acquisitions={rec.max_acquisitions}")
        lines.append(f"{var_name} = pl.load_waveforms({', '.join(kwargs)})")
        mapping_parts.append(f"{rn!r}: {var_name}")

    lines.append("")
    lines.append("raw_runs_pool = pl.RunCollection({")
    for part in mapping_parts:
        lines.append(f"    {part},")
    lines.append("})")
    return "\n".join(lines)


def _emit_tab_code(
    session: StudioSession,
    tab: AnalysisTab,
    shared_var_map: dict[str, tuple[str, str]],
) -> str:
    """Emit explicit Input->Operation->Output code ONLY for currently present enabled blocks."""
    slug = slugify_identifier(tab.title, default=tab.tab_id)
    local_vars: dict[str, tuple[str, str]] = {}  # logical_name -> (python_var_name, kind)

    raw_py_var = f"raw_runs_{slug}"
    lines: list[str] = [f"# Analysis Tab: {tab.title}"]
    if tab.selected_runs:
        sel = ", ".join(f"{rn!r}: raw_runs_pool[{rn!r}]" for rn in tab.selected_runs if rn in session.raw_runs)
        lines.append(f"{raw_py_var} = pl.RunCollection({{{sel}}})")
    else:
        lines.append(f"{raw_py_var} = raw_runs_pool")
    local_vars["raw_runs"] = (raw_py_var, "runs")

    def _resolve_py_input(blk) -> tuple[str, str]:
        if blk.input_var:
            if blk.input_var in local_vars:
                return local_vars[blk.input_var]
            if blk.input_var in shared_var_map:
                return shared_var_map[blk.input_var]
        allowed = set(blk.input_kinds)
        for name in reversed(list(local_vars.keys())):
            py_var, kind = local_vars[name]
            if kind in allowed:
                return py_var, kind
        return raw_py_var, "runs"

    def _py_out(logical_name: str, pin: bool) -> str:
        clean = slugify_identifier(logical_name, default="var")
        return clean if pin else f"{clean}_{slug}"

    fig_idx = 0
    for blk in tab.blocks:
        if not blk.enabled:
            continue
        p = blk.params
        btype = blk.block_type
        in_py, in_kind = _resolve_py_input(blk)
        out_py = _py_out(blk.output_var, blk.pin_output) if blk.output_var else ""
        lines.append("")

        # Apply explicit subset scoping if the user restricted a batch-capable block to specific run(s)
        if blk.supports_batch and blk.scope_mode == "subset" and blk.target_runs:
            scoped_var = f"_sub_{slugify_identifier(blk.block_id, default='blk')}"
            if in_kind == "runs":
                lines.append(f"{scoped_var} = pl.RunCollection({{rn: {in_py}[rn] for rn in {blk.target_runs!r} if rn in {in_py}}})")
                in_py = scoped_var
            elif in_kind == "features":
                lines.append(f"{scoped_var} = pl.FeatureCollection({{rn: {in_py}[rn] for rn in {blk.target_runs!r} if rn in {in_py}}})")
                in_py = scoped_var
            elif in_kind == "average_waveforms":
                lines.append(f"{scoped_var} = {{rn: {in_py}[rn] for rn in {blk.target_runs!r} if rn in {in_py}}}")
                in_py = scoped_var

        if btype == "invert_polarity":
            lines.append(f"# [{blk.label}] {in_py} -> {out_py}")
            lines.append(f"{out_py} = {in_py}.apply(pl.invert_polarity)")

        elif btype == "baseline_subtraction":
            lines.append(f"# [{blk.label}] {in_py} -> {out_py}")
            lines.append(
                f"{out_py} = {in_py}.apply(\n"
                f"    pl.subtract_baseline,\n"
                f"    window_start_s={_ns_expr(p.get('window_start_ns'))},\n"
                f"    window_end_s={_ns_expr(p.get('window_end_ns'))},\n"
                f"    method={p.get('method', 'median')!r},\n"
                ")"
            )

        elif btype == "smoothing_filter":
            ftype = p.get("filter_type", "moving_average")
            lines.append(f"# [{blk.label}] {in_py} -> {out_py}")
            if ftype == "moving_average":
                lines.append(f"{out_py} = {in_py}.apply(pl.apply_moving_average, window_samples={int(p.get('window_samples') or 5)})")
            elif ftype == "lowpass":
                lines.append(f"{out_py} = {in_py}.apply(pl.apply_lowpass_filter, cutoff_hz={float(p.get('cutoff_mhz') or 80.0) * 1e6!r})")
            else:
                win = max(5, int(p.get("window_samples") or 11) | 1)
                lines.append(f"{out_py} = {in_py}.apply(pl.apply_savgol_filter, window_samples={win}, polyorder={int(p.get('polyorder') or 3)})")

        elif btype == "time_alignment":
            lines.append(f"# [{blk.label}] {in_py} -> {out_py}")
            lines.append(
                f"{out_py} = {in_py}.apply(\n"
                f"    pl.align_waveforms,\n"
                f"    method={p.get('method', 'leading_edge')!r},\n"
                f"    threshold_fraction={float(p.get('threshold_fraction') or 0.5)!r},\n"
                f"    polarity={p.get('polarity', 'positive')!r},\n"
                ")"
            )

        elif btype == "crop_time_window":
            lines.append(f"# [{blk.label}] {in_py} -> {out_py}")
            lines.append(
                f"{out_py} = {in_py}.apply(\n"
                f"    pl.crop_time_window,\n"
                f"    start_s={_ns_expr(p.get('start_ns'))},\n"
                f"    end_s={_ns_expr(p.get('end_ns'))},\n"
                ")"
            )

        elif btype == "saturation_cut":
            min_v = p.get("min_v") if p.get("use_min") else None
            max_v = p.get("max_v") if p.get("use_max") else None
            lines.extend(
                [
                    f"# [{blk.label}] {in_py} -> {out_py}",
                    f"{out_py} = pl.RunCollection({{",
                    f"    rn: ds.with_mask(pl.filter_saturated_waveforms(ds, min_voltage_v={min_v!r}, max_voltage_v={max_v!r}), reason='saturation_cut')",
                    f"    for rn, ds in {in_py}.items()",
                    "})",
                ]
            )

        elif btype == "compute_average_waveform":
            rfilter = p.get("run_filter") or "__ALL__"
            lines.append(f"# [{blk.label}] {in_py} -> {out_py}")
            if rfilter != "__ALL__":
                lines.append(f"{out_py} = {{{rfilter!r}: pl.compute_average_waveform({in_py}[{rfilter!r}])}}")
            else:
                lines.append(f"{out_py} = pl.compute_multi_run_average_waveforms({in_py})")

        elif btype == "extract_features":
            bl_blk = tab.find_first_block("baseline_subtraction")
            bl_expr = (
                f"({_ns_expr(bl_blk.params.get('window_start_ns'))}, {_ns_expr(bl_blk.params.get('window_end_ns'))})"
                if bl_blk
                else "None"
            )
            lines.append(f"# [{blk.label}] {in_py} -> {out_py}")
            lines.append(
                f"{out_py} = pl.extract_features_for_runs(\n"
                f"    {in_py},\n"
                f"    baseline_window_s={bl_expr},\n"
                f"    peak_window_s=({_ns_expr(p.get('peak_start_ns'))}, {_ns_expr(p.get('peak_end_ns'))}),\n"
                f"    integration_gate_s=({_ns_expr(p.get('gate_start_ns'))}, {_ns_expr(p.get('gate_end_ns'))}),\n"
                f"    polarity={p.get('polarity', 'positive')!r},\n"
                f"    integration_method={p.get('integration_method', 'trapezoid')!r},\n"
                f"    include_timing={bool(p.get('include_timing', False))!r},\n"
                ")"
            )

        elif btype == "visual_cut":
            mode = p.get("mode", "1d")
            xc = p.get("x_column", "area_vs")
            yc = p.get("y_column", "peak_amplitude_v")
            x_min, x_max = p.get("x_min"), p.get("x_max")
            y_min, y_max = p.get("y_min"), p.get("y_max")
            target = p.get("target_run", "__ALL__")
            lines.append(f"# [{blk.label}] {in_py} -> {out_py}")
            if x_min is not None or x_max is not None:
                lines.append(f"{out_py} = pl.FeatureCollection()")
                lines.append(f"for _rn, _ft in {in_py}.items():")
                cond = "True" if target == "__ALL__" else f"_rn == {target!r}"
                lines.append(f"    if {cond}:")
                if mode == "2d" and (y_min is not None or y_max is not None):
                    lines.append(
                        f"        _m = pl.filter_by_2d_box(_ft, {xc!r}, {yc!r}, ({x_min!r}, {x_max!r}), ({y_min!r}, {y_max!r}))"
                    )
                else:
                    lines.append(
                        f"        _m = pl.filter_by_feature_range(_ft, {xc!r}, min_value={x_min!r}, max_value={x_max!r})"
                    )
                lines.append(f"        {out_py}.add(_ft.with_mask(_m), name=_rn)")
                lines.append("    else:")
                lines.append(f"        {out_py}.add(_ft, name=_rn)")
            else:
                lines.append(f"{out_py} = {in_py}")

        elif btype == "waveform_view":
            fig_idx += 1
            fig_var = f"fig_{slug}_{fig_idx}"
            t_unit = p.get("time_unit", "ns")
            rn = p.get("run_name")
            if in_kind == "average_waveforms":
                vmode = p.get("view_mode", "multi_average")
                rn_expr = repr(rn) if rn else f"next(iter({in_py}))"
                if vmode == "average":
                    lines.append(f"{fig_var} = pl.plot_average_waveform({in_py}[{rn_expr}], show_std_band={bool(p.get('show_std_band', True))!r}, time_unit={t_unit!r})")
                else:
                    lines.append(f"{fig_var} = pl.plot_multi_run_average_waveforms({in_py}, normalize_peak={bool(p.get('normalize_peak', False))!r}, time_unit={t_unit!r})")
            else:
                vmode = p.get("view_mode", "overlay")
                rn_expr = repr(rn) if rn else f"{in_py}.names[0]"
                if vmode == "persistence":
                    lines.append(f"{fig_var} = pl.plot_persistence_map({in_py}[{rn_expr}], time_unit={t_unit!r})")
                else:
                    lines.append(f"{fig_var} = pl.plot_waveforms_overlay({in_py}[{rn_expr}], max_traces={int(p.get('max_traces') or 25)}, time_unit={t_unit!r})")
            lines.append(f"{fig_var}.show()")

        elif btype == "histogram_view":
            fig_idx += 1
            fig_var = f"fig_{slug}_{fig_idx}"
            dmode = p.get("dist_mode", "multi_hist")
            col = p.get("metric", "area_vs")
            bins = int(p.get("bins") or 100)
            log_y = bool(p.get("log_y", False))
            rn = p.get("run_name")
            rn_expr = repr(rn) if rn else f"{in_py}.names[0]"
            if dmode == "multi_hist":
                lines.append(f"hists_{slug}_{fig_idx} = pl.compute_multi_run_histograms({in_py}, {col!r}, bins={bins})")
                lines.append(f"{fig_var} = pl.plot_multi_run_histograms(hists_{slug}_{fig_idx}, normalize_area={bool(p.get('normalize_area', True))!r}, log_y={log_y!r})")
            elif dmode == "separate_hist":
                cols = p.get("metrics") or ["peak_amplitude_v", "area_vs"]
                lines.append(f"hmap_{slug}_{fig_idx} = {{c: pl.compute_feature_histogram({in_py}[{rn_expr}], c, bins={bins}) for c in {cols!r}}}")
                lines.append(f"{fig_var} = pl.plot_separate_histograms(hmap_{slug}_{fig_idx}, log_y={log_y!r})")
            else:
                lines.append(f"hist_{slug}_{fig_idx} = pl.compute_feature_histogram({in_py}[{rn_expr}], {col!r}, bins={bins})")
                lines.append(f"{fig_var} = pl.plot_histogram(hist_{slug}_{fig_idx}, log_y={log_y!r})")
            lines.append(f"{fig_var}.show()")

        elif btype == "scatter_view":
            fig_idx += 1
            fig_var = f"fig_{slug}_{fig_idx}"
            smode = p.get("scatter_mode", "multi_scatter")
            xc = p.get("x_column", "peak_amplitude_v")
            yc = p.get("y_column", "area_vs")
            rn = p.get("run_name")
            rn_expr = repr(rn) if rn else f"{in_py}.names[0]"
            if smode == "multi_scatter":
                lines.append(f"{fig_var} = pl.plot_multi_run_scatter({in_py}, x_column={xc!r}, y_column={yc!r})")
            else:
                lines.append(f"{fig_var} = pl.plot_metric_scatter({in_py}[{rn_expr}], x_column={xc!r}, y_column={yc!r}, mode={'density' if smode == 'density' else 'scatter'!r})")
            lines.append(f"{fig_var}.show()")

        elif btype == "curve_fit":
            fig_idx += 1
            fig_var = f"fig_{slug}_{fig_idx}"
            mchoice = p.get("model_choice", "gaussian")
            fmin, fmax = p.get("fit_min"), p.get("fit_max")
            fr_expr = repr((float(fmin), float(fmax))) if (fmin is not None and fmax is not None) else "None"
            rn = p.get("run_name")
            if in_kind == "features":
                rn_expr = repr(rn) if rn else f"{in_py}.names[0]"
                col = p.get("metric", "area_vs")
                bins = int(p.get("bins") or 120)
                lines.append(f"fit_hist_{fig_idx} = pl.compute_feature_histogram({in_py}[{rn_expr}], {col!r}, bins={bins})")
                if mchoice == "multi_gaussian":
                    lines.append(f"{out_py} = pl.fit_multi_gaussian_peaks(fit_hist_{fig_idx}, num_peaks={int(p.get('num_peaks') or 4)}, fit_range={fr_expr})")
                elif mchoice == "custom":
                    lines.append(str(p.get("custom_code", "")).rstrip())
                    lines.append(f"{out_py} = pl.fit_histogram(fit_hist_{fig_idx}, model_fn=custom_model, initial_guess={{{p.get('initial_guess', '')}}}, fit_range={fr_expr})")
                else:
                    lines.append(f"{out_py} = pl.fit_gaussian_peak(fit_hist_{fig_idx}, fit_range={fr_expr}, with_linear_background={(mchoice == 'gaussian_linear')!r})")
                lines.append(f"print({out_py}.summary_text())")
                lines.append(f"{fig_var} = pl.plot_histogram(fit_hist_{fig_idx}, fit_result={out_py})")
            else:
                rn_expr = repr(rn) if rn else (f"next(iter({in_py}))" if in_kind == "average_waveforms" else f"{in_py}.names[0]")
                avg_expr = f"{in_py}[{rn_expr}]" if in_kind == "average_waveforms" else f"pl.compute_average_waveform({in_py}[{rn_expr}])"
                lines.append(f"fit_avg_{fig_idx} = {avg_expr}")
                if mchoice == "double_exponential":
                    lines.append(f"{out_py} = pl.fit_average_waveform(fit_avg_{fig_idx}, model_fn=pl.double_exponential_decay_model, initial_guess={{'amplitude_fast': 0.03, 'tau_fast': 15e-9, 'amplitude_slow': 0.01, 'tau_slow': 80e-9, 'offset': 0.0}}, fit_range={fr_expr})")
                elif mchoice == "custom":
                    lines.append(str(p.get("custom_code", "")).rstrip())
                    lines.append(f"{out_py} = pl.fit_average_waveform(fit_avg_{fig_idx}, model_fn=custom_model, initial_guess={{{p.get('initial_guess', '')}}}, fit_range={fr_expr})")
                else:
                    lines.append(f"{out_py} = pl.fit_average_waveform(fit_avg_{fig_idx}, model_fn=pl.exponential_decay_model, initial_guess={{'amplitude': 0.03, 'tau': 40e-9, 'offset': 0.0}}, fit_range={fr_expr})")
                lines.append(f"print({out_py}.summary_text())")
                lines.append(f"{fig_var} = pl.plot_average_waveform(fit_avg_{fig_idx}, fit_result={out_py})")
            lines.append(f"{fig_var}.show()")

        elif btype == "single_cell_calibration":
            fig_idx += 1
            fig_var = f"fig_{slug}_{fig_idx}"
            col = p.get("metric", "area_vs")
            bins = int(p.get("bins") or 120)
            mode = p.get("mode", "peaks_linear")
            rn = p.get("run_name")
            rn_expr = repr(rn) if rn else f"{in_py}.names[0]"
            if mode == "average_waveform_integral":
                lines.append(f"{out_py} = pl.calibrate_single_cell_from_area(dataset={in_py}[{rn_expr}], method='average_waveform_integral')")
            else:
                lines.append(f"spe_hist_{fig_idx} = pl.compute_feature_histogram({in_py}[{rn_expr}], {col!r}, bins={bins})")
                if mode in ("peaks_linear", "peaks_consecutive"):
                    est = "linear_regression" if mode == "peaks_linear" else "consecutive_mean"
                    lines.append(f"{out_py} = pl.calibrate_single_cell_from_peaks(spe_hist_{fig_idx}, num_peaks={int(p.get('num_peaks') or 4)}, estimator={est!r})")
                else:
                    lines.append(f"{out_py} = pl.calibrate_single_cell_from_area(features={in_py}[{rn_expr}], metric_column={col!r}, method={mode!r})")
                lines.append(f"{fig_var} = pl.plot_single_cell_calibration(spe_hist_{fig_idx}, {out_py})")
                lines.append(f"{fig_var}.show()")
            lines.append(f"print({out_py}.summary_text())")

        elif btype == "light_yield":
            fig_idx += 1
            fig_var = f"fig_{slug}_{fig_idx}"
            cname = str(p.get("calib_name") or "").strip()
            cvar = (
                local_vars[cname][0]
                if cname in local_vars
                else shared_var_map[cname][0]
                if cname in shared_var_map
                else slugify_identifier(cname or "calib_spe", default="calib_spe")
            )
            rn = p.get("run_name")
            rn_expr = repr(rn) if rn else f"{in_py}.names[0]"
            fmin, fmax = p.get("fit_min"), p.get("fit_max")
            fr_expr = repr((float(fmin), float(fmax))) if (fmin is not None and fmax is not None) else "None"
            pde = float(p["pde"]) if (p.get("use_pde") and p.get("pde")) else None
            lines.append("# [WIP] Photoelectron conversion & crystal light yield")
            if p.get("add_pe_column", True):
                lines.append(f"{in_py}.add(pl.add_photoelectron_column({in_py}[{rn_expr}], {cvar}), name={rn_expr})")
            lines.append(
                f"{out_py}, ly_hist_{fig_idx}, ly_fit_{fig_idx} = pl.compute_light_yield_from_photopeak(\n"
                f"    {in_py}[{rn_expr}],\n"
                f"    single_cell_calibration={cvar},\n"
                f"    photopeak_fit_range={fr_expr},\n"
                f"    energy_kev={float(p.get('energy_kev') or 511.0)!r},\n"
                f"    with_linear_background={bool(p.get('with_linear_bg', True))!r},\n"
                f"    bins={int(p.get('bins') or 120)},\n"
                f"    photon_detection_efficiency={pde!r},\n"
                ")"
            )
            lines.append(f"print({out_py}.summary_text())")
            lines.append(f"{fig_var} = pl.plot_histogram(ly_hist_{fig_idx}, fit_result=ly_fit_{fig_idx})")
            lines.append(f"{fig_var}.show()")

        # Register produced variable in local + shared maps
        if blk.output_var and blk.output_kind:
            local_vars[blk.output_var] = (out_py, blk.output_kind)
            if blk.pin_output:
                shared_var_map[blk.output_var] = (out_py, blk.output_kind)

    return "\n".join(lines)


def build_multi_tab_export(
    session: StudioSession,
    selected_tab_ids: list[str],
    title: str = "PulseLab Analysis",
    description: str = "Reproducible multi-tab oscilloscope analysis exported from PulseLab Studio.",
    execution_mode: str = "colab_drive",
    data_dir: str = "/content/drive/MyDrive/PulseLabData",
    github_repo_url: str = "https://github.com/Pavarotty/PulseLab.git",
    auto_install: bool = True,
    mount_drive: bool = True,
) -> tuple[str, nbformat.NotebookNode]:
    """Generate clean standalone Python script and Colab .ipynb for chosen tabs in exact top-bar order."""
    ordered_ids = [tid for tid in session.tab_order if tid in set(selected_tab_ids)]

    needed_runs: list[str] = []
    for tid in ordered_ids:
        tab = session.tabs[tid]
        tab_runs = tab.selected_runs if tab.selected_runs else session.raw_runs.names
        for rn in tab_runs:
            if rn in session.raw_runs and rn not in needed_runs:
                needed_runs.append(rn)

    setup_py = _emit_setup_code(execution_mode, data_dir, github_repo_url, auto_install, mount_drive, for_notebook=False)
    setup_nb = _emit_setup_code(execution_mode, data_dir, github_repo_url, auto_install, mount_drive, for_notebook=True)
    data_code = _emit_data_pool_code(session, needed_runs)

    shared_var_map: dict[str, tuple[str, str]] = {}
    tab_blocks: list[tuple[str, str]] = []
    for tid in ordered_ids:
        tab = session.tabs[tid]
        tab_blocks.append((tab.title, _emit_tab_code(session, tab, shared_var_map)))

    py_sections = [
        f'"""{title}\n\n{description}\n"""',
        "# %% 1. Environment & Imports\n" + setup_py,
        "# %% 2. Load Shared Data Pool\n" + data_code,
    ]
    for idx, (tab_title, code) in enumerate(tab_blocks, start=3):
        py_sections.append(f"# %% {idx}. {tab_title}\n" + code)
    script_str = "\n\n".join(py_sections) + "\n"

    cells = [
        new_markdown_cell(
            f"# {title}\n\n{description}\n\n"
            + "**Exported analysis tabs (in order):**\n"
            + "\n".join(f"{i}. `{t}`" for i, (t, _) in enumerate(tab_blocks, start=1))
        ),
        new_markdown_cell("## 1. Environment Setup\nInstall `pulselab` automatically on Google Colab and configure `DATA_DIR`."),
        new_code_cell(setup_nb),
        new_markdown_cell("## 2. Load Shared Data Pool\nLoads all oscilloscope runs referenced by the exported analysis tabs."),
        new_code_cell(data_code),
    ]
    for idx, (tab_title, code) in enumerate(tab_blocks, start=3):
        cells.append(new_markdown_cell(f"## {idx}. {tab_title}"))
        cells.append(new_code_cell(code))

    notebook = new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
            "colab": {"name": f"{title}.ipynb", "provenance": []},
        },
    )
    return script_str, notebook
