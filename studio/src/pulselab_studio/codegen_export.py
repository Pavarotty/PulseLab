"""Ordered multi-tab Python script and Google Colab notebook (.ipynb) exporter for PulseLab Studio v3.1.

Emits:
- Shared Data Pool + optional Processed `.npz` cache auto-check + Run Metadata dictionary
- Native Markdown cells (.ipynb) & commented sections (.py) for Section / Note blocks
- Unified adaptive Visual Cut (Peak / Trigger / Stay Inside / Crop / In Region / Trigger Whole Run)
- Flexible Compute (`fx`) Python transforms with optional Run Metadata sync
- Multi-input Batch/Single Fit Function with all pulselab core models
- Output cell tables, XY trend plots (with error bars / dual-Y), and multi-variable overlays
"""

from __future__ import annotations

from typing import Any

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

from pulselab.codegen.naming import slugify_identifier
from pulselab_studio.models import AnalysisTab, StudioSession
from pulselab_studio.pipeline import pretty_axis_label, resolve_visual_cut_axes, resolve_visual_cut_mode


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
    processed_dir: str = "",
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
            "import fnmatch",
            "import math",
            "import re",
            "import numpy as np",
            "import pandas as pd",
            "import plotly.graph_objects as go",
            "from plotly.subplots import make_subplots",
            "import pulselab as pl",
            "",
            f"DATA_DIR = Path({data_dir!r})",
        ]
    )
    if processed_dir:
        lines.append(f"PROCESSED_DIR = Path({processed_dir!r})")
    return "\n".join(lines)


def _emit_data_pool_code(
    session: StudioSession,
    needed_runs: list[str],
    processed_dir: str = "",
) -> str:
    if not needed_runs:
        lines = ["# No runs loaded in the shared Data Pool yet.", "raw_runs_pool = pl.RunCollection()", "run_metadata = {}"]
        return "\n".join(lines)

    use_cache_helper = bool(processed_dir)
    lines = ["# Load shared Data Pool runs"]
    if use_cache_helper:
        lines.extend(
            [
                "def _load_run(raw_rel: str, run_name: str, max_acquisitions=None):",
                '    cached = PROCESSED_DIR / f"{run_name}.npz"',
                "    if cached.exists():",
                "        return pl.load_waveforms(cached, run_name=run_name, max_acquisitions=max_acquisitions)",
                "    return pl.load_waveforms(DATA_DIR / raw_rel, run_name=run_name, max_acquisitions=max_acquisitions)",
                "",
            ]
        )

    mapping_parts: list[str] = []
    for rn in needed_runs:
        rec = session.run_records.get(rn)
        var_name = f"wfm_{slugify_identifier(rn, default='run')}"
        filename = rec.filename if rec else f"{rn}.csv"
        if use_cache_helper:
            kwargs = [repr(filename), f"run_name={rn!r}"]
            if rec and rec.max_acquisitions is not None:
                kwargs.append(f"max_acquisitions={rec.max_acquisitions}")
            lines.append(f"{var_name} = _load_run({', '.join(kwargs)})")
        else:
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

    filtered_meta = {rn: dict(session.run_metadata.get(rn, {})) for rn in needed_runs if session.run_metadata.get(rn)}
    lines.append("")
    lines.append("# Physical run metadata (parsed from filenames or entered in Studio)")
    lines.append(f"run_metadata = {filtered_meta!r}")
    return "\n".join(lines)


def _model_fn_expr(model_choice: str, num_peaks: int, with_lin_bg: bool) -> str:
    if model_choice == "linear":
        return "pl.linear_model"
    if model_choice == "gaussian":
        return "pl.gaussian_model"
    if model_choice == "gaussian_linear":
        return "pl.gaussian_plus_linear_model"
    if model_choice == "gaussian_exp":
        return "pl.gaussian_plus_exponential_model"
    if model_choice == "multi_gaussian":
        return f"pl.make_multi_gaussian_model({num_peaks}, with_linear_background={with_lin_bg!r})[0]"
    if model_choice == "exponential":
        return "pl.exponential_decay_model"
    if model_choice == "double_exponential":
        return "pl.double_exponential_decay_model"
    return "custom_model"


def _emit_tab_chunks(
    session: StudioSession,
    tab: AnalysisTab,
    shared_var_map: dict[str, tuple[str, str]],
    has_processed_dir: bool = False,
) -> list[tuple[str, str]]:
    """Emit ordered ``("code" | "markdown", content)`` chunks for a single AnalysisTab.

    Every enabled Studio block is emitted as its own dedicated cell so exported `.ipynb`
    notebooks and `# %%`-delimited `.py` scripts stay cleanly compartmentalized:
    - Tab input setup gets an initial compact code cell
    - ``section_note`` blocks become native Markdown cells
    - Every other enabled block becomes its own independent code cell
    """
    slug = slugify_identifier(tab.title, default=tab.tab_id)
    local_vars: dict[str, tuple[str, str]] = {}  # logical_name -> (python_var_name, kind)
    chunks: list[tuple[str, str]] = []

    raw_py_var = f"raw_runs_{slug}"
    pool_runs = set(session.raw_runs.names) if len(session.raw_runs) > 0 else set(session.run_records.keys())
    setup_lines: list[str] = [f"# Analysis Tab: {tab.title}"]
    if tab.selected_runs:
        sel = ", ".join(f"{rn!r}: raw_runs_pool[{rn!r}]" for rn in tab.selected_runs if rn in pool_runs)
        setup_lines.append(f"{raw_py_var} = pl.RunCollection({{{sel}}})")
    else:
        setup_lines.append(f"{raw_py_var} = raw_runs_pool")
    chunks.append(("code", "\n".join(setup_lines)))
    local_vars["raw_runs"] = (raw_py_var, "runs")
    latest_runs_py = raw_py_var

    def _emit_code_cell(cell_lines: list[str], comment: str = "") -> None:
        prefix_lines: list[str] = []
        clean_comment = str(comment or "").strip()
        if clean_comment:
            for idx_c, cline in enumerate(clean_comment.splitlines()):
                prefix_lines.append(f"# Note: {cline}" if idx_c == 0 else f"#       {cline}")
        body = "\n".join([*prefix_lines, *cell_lines]).strip()
        if body:
            chunks.append(("code", body))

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

        # Section / Note -> Native Markdown cell (.ipynb) / section comment (.py)
        if btype == "section_note":
            ntitle = str(p.get("title") or "").strip()
            ntext = str(p.get("text") or "").strip()
            md = f"### {ntitle}\n\n{ntext}".strip() if ntitle else ntext
            chunks.append(("markdown", md or "### Note"))
            continue

        lines: list[str] = []
        out_py = _py_out(blk.output_var, blk.pin_output) if blk.output_var else ""

        # Compute block (flexible multi-input Python transform)
        if btype == "compute_fn":
            src_names = [v for v in (p.get("source_vars") or []) if v in local_vars or v in shared_var_map]
            lines.append(f"# [Compute] -> {out_py or 'result'} (sources: {src_names or ['meta']})")
            lines.append(
                f"meta = pd.DataFrame([{{'run_name': _rn, **run_metadata.get(_rn, {{}})}} for _rn in {raw_py_var}.names])"
            )
            in_dict_parts: list[str] = []
            for sv in src_names:
                sv_py, _ = local_vars.get(sv) or shared_var_map[sv]
                clean_sv = slugify_identifier(sv, default="src")
                if clean_sv != sv_py:
                    lines.append(f"{clean_sv} = {sv_py}")
                in_dict_parts.append(f"{sv!r}: {sv_py}")
            lines.append(f"inputs = {{{', '.join(in_dict_parts)}}}")
            code_body = str(p.get("code") or "result = meta").rstrip()
            lines.extend(code_body.splitlines())
            if out_py:
                lines.append(f"{out_py} = result")
            if bool(p.get("sync_to_metadata", False)):
                target_res = out_py or "result"
                lines.extend(
                    [
                        f"if isinstance({target_res}, pd.DataFrame) and 'run_name' in {target_res}.columns:",
                        f"    for _, _r in {target_res}.iterrows():",
                        "        _rn = str(_r['run_name'])",
                        "        _entry = run_metadata.setdefault(_rn, {})",
                        f"        for _c in {target_res}.columns:",
                        "            if _c != 'run_name' and not str(_c).endswith('_err') and pd.notna(_r[_c]):",
                        "                _entry[str(_c)] = _r[_c]",
                    ]
                )
            out_tab_var = tab.variables.get(blk.output_var)
            out_kind = out_tab_var.kind if out_tab_var is not None else "table"
            if blk.output_var:
                local_vars[blk.output_var] = (out_py, out_kind)
                if blk.pin_output:
                    shared_var_map[blk.output_var] = (out_py, out_kind)
                if out_kind == "runs":
                    latest_runs_py = out_py
            _emit_code_cell(lines, comment=blk.comment)
            continue

        # Output cell (consumes multiple variables)
        if btype == "output_view":
            fig_idx += 1
            fig_var = f"fig_{slug}_{fig_idx}"
            omode = p.get("output_mode") or "table"
            src_names = [v for v in (p.get("source_vars") or []) if v in local_vars or v in shared_var_map]
            if not src_names:
                for name in reversed(list(local_vars.keys())):
                    if local_vars[name][1] in ("fit_collection", "fit", "calibration", "light_yield", "table", "features"):
                        src_names = [name]
                        break
            lines.append(f"# [Output ({omode})] sources: {src_names}")
            lines.append("_out_rows = {}")
            for sv in src_names:
                sv_py, sv_kind = local_vars.get(sv) or shared_var_map[sv]
                pref = f"{sv}__" if len(src_names) > 1 else ""
                if sv_kind == "fit_collection":
                    lines.extend(
                        [
                            f"for _rn, _fr in {sv_py}.items():",
                            "    _row = _out_rows.setdefault(_rn, {'run_name': _rn, **run_metadata.get(_rn, {})})",
                            "    for _pn in _fr.parameter_names:",
                            f"        _row[{pref!r} + _pn] = _fr.parameters[_pn]",
                            f"        _row[{pref!r} + _pn + '_err'] = _fr.uncertainties[_pn]",
                            f"    _row[{pref + 'p_value'!r}] = _fr.p_value",
                            f"    _row[{pref + 'reduced_chi2'!r}] = _fr.reduced_chi2",
                        ]
                    )
                elif sv_kind == "fit":
                    lines.extend(
                        [
                            f"_row = _out_rows.setdefault({sv!r}, {{'run_name': {sv!r}, **run_metadata.get({sv!r}, {{}})}})",
                            f"for _pn in {sv_py}.parameter_names:",
                            f"    _row[{pref!r} + _pn] = {sv_py}.parameters[_pn]",
                            f"    _row[{pref!r} + _pn + '_err'] = {sv_py}.uncertainties[_pn]",
                        ]
                    )
                elif sv_kind == "calibration":
                    lines.extend(
                        [
                            f"_row = _out_rows.setdefault({sv!r}, {{'run_name': {sv!r}}})",
                            f"_row[{pref + 'single_cell_value'!r}] = {sv_py}.single_cell_value",
                            f"_row[{pref + 'single_cell_value_err'!r}] = {sv_py}.single_cell_uncertainty",
                        ]
                    )
                elif sv_kind == "calibration_collection":
                    lines.extend(
                        [
                            f"for _rn, _cal in {sv_py}.items():",
                            "    _row = _out_rows.setdefault(_rn, {'run_name': _rn, **run_metadata.get(_rn, {})})",
                            f"    _row[{pref + 'single_cell_value'!r}] = _cal.single_cell_value",
                            f"    _row[{pref + 'single_cell_value_err'!r}] = _cal.single_cell_uncertainty",
                        ]
                    )
                elif sv_kind == "light_yield":
                    lines.extend(
                        [
                            f"_row = _out_rows.setdefault({sv!r}, {{'run_name': {sv!r}}})",
                            f"_row[{pref + 'photoelectrons'!r}] = {sv_py}.photoelectrons",
                            f"_row[{pref + 'photoelectrons_err'!r}] = {sv_py}.photoelectrons_uncertainty",
                            f"_row[{pref + 'light_yield_pe_per_mev'!r}] = {sv_py}.light_yield_pe_per_mev",
                        ]
                    )
                elif sv_kind == "light_yield_collection":
                    lines.extend(
                        [
                            f"for _rn, _ly in {sv_py}.items():",
                            "    _row = _out_rows.setdefault(_rn, {'run_name': _rn, **run_metadata.get(_rn, {})})",
                            f"    _row[{pref + 'photoelectrons'!r}] = _ly.photoelectrons",
                            f"    _row[{pref + 'photoelectrons_err'!r}] = _ly.photoelectrons_uncertainty",
                            f"    _row[{pref + 'light_yield_pe_per_mev'!r}] = _ly.light_yield_pe_per_mev",
                            f"    _row[{pref + 'light_yield_pe_per_mev_err'!r}] = _ly.light_yield_uncertainty_pe_per_mev",
                        ]
                    )
                elif sv_kind == "features":
                    lines.extend(
                        [
                            f"for _rn, _ft in {sv_py}.items():",
                            "    _row = _out_rows.setdefault(_rn, {'run_name': _rn, **run_metadata.get(_rn, {})})",
                            "    for _c in _ft.feature_columns:",
                            "        _vals = _ft.column(_c, active_only=True)",
                            f"        _row[{pref!r} + _c + '_mean'] = float(np.nanmean(_vals))",
                        ]
                    )
                elif sv_kind == "table":
                    lines.extend(
                        [
                            f"for _idx, _tr in {sv_py}.iterrows():",
                            f"    _rn = str(_tr['run_name']) if 'run_name' in {sv_py}.columns else f'row_{{_idx}}'",
                            "    _row = _out_rows.setdefault(_rn, {'run_name': _rn, **run_metadata.get(_rn, {})})",
                            f"    for _c in {sv_py}.columns:",
                            "        if _c != 'run_name':",
                            f"            _row[{pref!r} + str(_c)] = _tr[_c]",
                        ]
                    )
            lines.append(f"{out_py or '_out_df'} = pd.DataFrame(list(_out_rows.values()))")
            if omode == "table":
                lines.append(f"print({out_py or '_out_df'})")
            elif omode == "trend":
                x_src = str(p.get("x_source") or "run_index")
                y_series = list(p.get("y_series") or [])
                y2_series = list(p.get("y2_series") or []) if p.get("dual_y") else []
                df_v = out_py or "_out_df"
                lines.append(f"{df_v}['run_index'] = np.arange(len({df_v}), dtype=float)")
                if x_src == "manual":
                    mx = [float(v.strip()) for v in str(p.get("manual_x") or "").split(",") if v.strip()]
                    lines.append(f"{df_v}['x'] = {mx!r}[:len({df_v})]")
                elif x_src.startswith("meta:"):
                    lines.append(f"{df_v}['x'] = {df_v}[{x_src.split(':', 1)[1]!r}]")
                elif x_src.startswith("param:"):
                    ps = x_src.split(":", 1)[1]
                    col = ps.replace("::", "__") if len(src_names) > 1 else ps.split("::", 1)[-1]
                    lines.append(f"{df_v}['x'] = {df_v}[{col!r}]")
                else:
                    lines.append(f"{df_v}['x'] = {df_v}[{x_src!r}]")
                if y2_series:
                    lines.append(f"{fig_var} = make_subplots(specs=[[{{'secondary_y': True}}]])")
                else:
                    lines.append(f"{fig_var} = go.Figure()")
                for spec in y_series:
                    col = spec.replace("::", "__") if len(src_names) > 1 else spec.split("::", 1)[-1]
                    add_arg = ", secondary_y=False" if y2_series else ""
                    lines.append(
                        f"{fig_var}.add_trace(go.Scatter(x={df_v}['x'], y={df_v}[{col!r}], "
                        f"error_y=dict(type='data', array={df_v}[{col + '_err'!r}]) if {col + '_err'!r} in {df_v}.columns else None, "
                        f"mode={p.get('plot_style', 'markers+lines')!r}, name={spec!r}){add_arg})"
                    )
                for spec in y2_series:
                    col = spec.replace("::", "__") if len(src_names) > 1 else spec.split("::", 1)[-1]
                    lines.append(
                        f"{fig_var}.add_trace(go.Scatter(x={df_v}['x'], y={df_v}[{col!r}], "
                        f"error_y=dict(type='data', array={df_v}[{col + '_err'!r}]) if {col + '_err'!r} in {df_v}.columns else None, "
                        f"mode={p.get('plot_style', 'markers+lines')!r}, name={spec!r}), secondary_y=True)"
                    )
                lines.append(f"{fig_var}.show()")
            else:
                lines.append(f"{fig_var} = go.Figure()")
                for sv in src_names:
                    sv_py, sv_kind = local_vars.get(sv) or shared_var_map[sv]
                    if sv_kind == "fit":
                        lines.append(f"{fig_var}.add_trace(go.Scatter(x={sv_py}.x_curve, y={sv_py}.y_curve, mode='lines', name={sv!r}))")
                    elif sv_kind == "fit_collection":
                        lines.append(f"for _rn, _fr in {sv_py}.items():")
                        lines.append(f"    {fig_var}.add_trace(go.Scatter(x=_fr.x_curve, y=_fr.y_curve, mode='lines', name=f'{sv}:{{_rn}}'))")
                    elif sv_kind == "average_waveforms":
                        lines.append(f"for _rn, _avg in {sv_py}.items():")
                        lines.append(f"    {fig_var}.add_trace(go.Scatter(x=_avg.time_axis_s * 1e9, y=_avg.mean_voltage_v, mode='lines', name=f'{sv}:{{_rn}}'))")
                lines.append(f"{fig_var}.show()")

            if bool(p.get("paper_mode_enabled", False)) and isinstance(p.get("paper_spec"), dict) and p["paper_spec"]:
                paper_var = f"paper_fig_{slug}_{fig_idx}"
                spec_var = f"_paper_spec_{slug}_{fig_idx}"
                src_map_var = f"_paper_sources_{slug}_{fig_idx}"
                # Collect all variables referenced in paper_spec panels + Output source_vars
                ref_vars: list[str] = list(src_names)
                for pcfg in (p["paper_spec"].get("panels") or []):
                    for sv in (pcfg.get("source_vars") or []):
                        if sv not in ref_vars and (sv in local_vars or sv in shared_var_map):
                            ref_vars.append(sv)
                if blk.output_var and blk.output_var not in ref_vars:
                    ref_vars.append(blk.output_var)
                lines.append("")
                lines.append("# Figure Composer")
                lines.append(f"{spec_var} = {p['paper_spec']!r}")
                lines.append(f"{src_map_var} = {{")
                for sv in ref_vars:
                    if sv == blk.output_var:
                        lines.append(f"    {sv!r}: {{'kind': 'table', 'value': {out_py or '_out_df'}, 'metadata': {{}}}},")
                    elif sv in local_vars or sv in shared_var_map:
                        sv_py, sv_kind = local_vars.get(sv) or shared_var_map[sv]
                        lines.append(f"    {sv!r}: {{'kind': {sv_kind!r}, 'value': {sv_py}, 'metadata': {{}}}},")
                lines.append("}")
                lines.append(
                    f"{paper_var} = pl.build_matplotlib_figure({spec_var}, {src_map_var}, run_metadata=run_metadata)"
                )
                lines.append(f"# pl.export_matplotlib_figure({paper_var}, '{paper_var}.pdf', dpi=300)")

            if blk.output_var:
                local_vars[blk.output_var] = (out_py, "table")
                if blk.pin_output:
                    shared_var_map[blk.output_var] = (out_py, "table")
            _emit_code_cell(lines, comment=blk.comment)
            continue

        in_py, in_kind = _resolve_py_input(blk)

        if blk.supports_batch and blk.scope_mode == "subset" and blk.target_runs and in_kind in ("runs", "features", "average_waveforms"):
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

        emitted_out_kind = blk.output_kind

        if btype == "baseline_subtraction":
            wmode = str(p.get("window_mode") or "time")
            clamp_ax = bool(p.get("clamp_to_axis", True))
            lines.append(f"# [{blk.label}] {in_py} -> {out_py}")
            if wmode == "fraction":
                lines.append(
                    f"{out_py} = {in_py}.apply(\n"
                    f"    pl.subtract_baseline,\n"
                    f"    window_mode='fraction',\n"
                    f"    fraction={float(p.get('fraction') or 0.05)!r},\n"
                    f"    method={p.get('method', 'median')!r},\n"
                    ")"
                )
            else:
                lines.append(
                    f"{out_py} = {in_py}.apply(\n"
                    f"    pl.subtract_baseline,\n"
                    f"    window_start_s={_ns_expr(p.get('window_start_ns'))},\n"
                    f"    window_end_s={_ns_expr(p.get('window_end_ns'))},\n"
                    f"    method={p.get('method', 'median')!r},\n"
                    f"    clamp_to_axis={clamp_ax!r},\n"
                    ")"
                )
            latest_runs_py = out_py

        elif btype == "invert_polarity":
            lines.append(f"# [{blk.label}] {in_py} -> {out_py}")
            lines.append(f"{out_py} = {in_py}.apply(pl.invert_polarity)")
            latest_runs_py = out_py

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
            latest_runs_py = out_py

        elif btype == "time_alignment":
            lines.append(f"# [{blk.label}] {in_py} -> {out_py}")
            lines.append(
                f"{out_py} = {in_py}.apply(\n"
                f"    pl.align_waveforms,\n"
                f"    method={p.get('method', 'leading_edge')!r},\n"
                f"    threshold_fraction={float(p.get('threshold_fraction') or 0.5)!r},\n"
                f"    polarity={p.get('polarity', 'positive')!r},\n"
                f"    set_zero_at_crossing={bool(p.get('set_zero_at_crossing', False))!r},\n"
                f"    subsample_interpolation={bool(p.get('subsample_interpolation', False))!r},\n"
                f"    pre_trigger_fraction={float(p.get('pre_trigger_fraction') or 0.10)!r},\n"
                ")"
            )
            latest_runs_py = out_py

        elif btype == "crop_time_window":
            lines.append(f"# [{blk.label}] {in_py} -> {out_py}")
            lines.append(
                f"{out_py} = {in_py}.apply(\n"
                f"    pl.crop_time_window,\n"
                f"    start_s={_ns_expr(p.get('start_ns'))},\n"
                f"    end_s={_ns_expr(p.get('end_ns'))},\n"
                f"    clamp_to_axis={bool(p.get('clamp_to_axis', False))!r},\n"
                ")"
            )
            latest_runs_py = out_py

        elif btype == "resample_grid":
            dt_mode = str(p.get("dt_mode") or "coarsest")
            rng_mode = str(p.get("range_mode") or "intersection")
            tdt = _ns_expr(p.get("target_dt_ns")) if (dt_mode == "explicit" and p.get("target_dt_ns") not in (None, "")) else "None"
            rs, re_ = p.get("range_start_ns"), p.get("range_end_ns")
            tr_expr = (
                f"({_ns_expr(rs)}, {_ns_expr(re_)})"
                if (rng_mode == "explicit" and (rs not in (None, "") or re_ not in (None, "")))
                else "None"
            )
            lines.append(f"# [{blk.label}] {in_py} -> {out_py}")
            lines.append(
                f"{out_py} = pl.standardize_run_grid(\n"
                f"    {in_py},\n"
                f"    dt_mode={dt_mode!r},\n"
                f"    target_dt_s={tdt},\n"
                f"    range_mode={rng_mode!r},\n"
                f"    time_range_s={tr_expr},\n"
                f"    fill_value={float(p.get('fill_value') if p.get('fill_value') is not None else 0.0)!r},\n"
                f"    normalize_units={bool(p.get('normalize_units', True))!r},\n"
                f"    scale_factor={float(p.get('scale_factor') if p.get('scale_factor') not in (None, '') else 1.0)!r},\n"
                ")"
            )
            latest_runs_py = out_py

        elif btype == "compute_average_waveform":
            rfilter = p.get("run_filter") or "__ALL__"
            lines.append(f"# [{blk.label}] {in_py} -> {out_py}")
            if rfilter != "__ALL__":
                lines.append(f"{out_py} = {{{rfilter!r}: pl.compute_average_waveform({in_py}[{rfilter!r}])}}")
            else:
                lines.append(f"{out_py} = pl.compute_multi_run_average_waveforms({in_py})")

        elif btype == "extract_features":
            gmode = str(p.get("gate_mode") or "window")
            bl_blk = tab.find_first_block("baseline_subtraction")
            bl_is_frac = bool(bl_blk and bl_blk.params.get("window_mode") == "fraction")
            bl_frac_expr = repr(float(bl_blk.params.get("fraction") or 0.05)) if bl_is_frac else "None"
            bl_expr = (
                f"({_ns_expr(bl_blk.params.get('window_start_ns'))}, {_ns_expr(bl_blk.params.get('window_end_ns'))})"
                if (bl_blk and not bl_is_frac)
                else "None"
            )
            pk_expr = "None" if gmode == "full_record" else f"({_ns_expr(p.get('peak_start_ns'))}, {_ns_expr(p.get('peak_end_ns'))})"
            gt_expr = "None" if gmode == "full_record" else f"({_ns_expr(p.get('gate_start_ns'))}, {_ns_expr(p.get('gate_end_ns'))})"
            imp_val = p.get("impedance_ohm")
            imp_expr = repr(float(imp_val)) if imp_val not in (None, "") else "None"
            lines.append(f"# [{blk.label} ({in_kind})] {in_py} -> {out_py}")
            if in_kind == "runs":
                emitted_out_kind = "features"
                lines.append(
                    f"{out_py} = pl.extract_features_for_runs(\n"
                    f"    {in_py},\n"
                    f"    baseline_window_s={bl_expr},\n"
                    f"    baseline_fraction={bl_frac_expr},\n"
                    f"    peak_window_s={pk_expr},\n"
                    f"    integration_gate_s={gt_expr},\n"
                    f"    polarity={p.get('polarity', 'positive')!r},\n"
                    f"    integration_method={p.get('integration_method', 'trapezoid')!r},\n"
                    f"    impedance_ohm={imp_expr},\n"
                    f"    include_timing={bool(p.get('include_timing', False))!r},\n"
                    f"    clamp_windows={bool(p.get('clamp_windows', True))!r},\n"
                    f"    include_baseline_deviation={bool(p.get('include_baseline_deviation', False))!r},\n"
                    ")"
                )
            elif in_kind == "average_waveforms":
                emitted_out_kind = "table"
                lines.append(
                    f"{out_py} = pl.extract_average_waveform_features(\n"
                    f"    {in_py},\n"
                    f"    baseline_window_s={bl_expr},\n"
                    f"    peak_window_s={pk_expr},\n"
                    f"    integration_gate_s={gt_expr},\n"
                    f"    polarity={p.get('polarity', 'positive')!r},\n"
                    f"    integration_method={p.get('integration_method', 'trapezoid')!r},\n"
                    f"    include_timing={bool(p.get('include_timing', False))!r},\n"
                    ")"
                )
            elif in_kind == "features":
                emitted_out_kind = "table"
                lines.extend(
                    [
                        "_ef_rows = []",
                        f"for _rn, _ft in {in_py}.items():",
                        "    _rd = {'run_name': _rn, 'num_active': _ft.num_active}",
                        "    for _c in _ft.feature_columns:",
                        "        _vals = _ft.column(_c, active_only=True)",
                        "        _vals = _vals[np.isfinite(_vals)]",
                        "        if len(_vals) > 0:",
                        "            _sd = float(np.std(_vals, ddof=1)) if len(_vals) > 1 else 0.0",
                        "            _rd[f'{_c}_mean'] = float(np.mean(_vals))",
                        "            _rd[f'{_c}_mean_err'] = _sd / math.sqrt(len(_vals)) if len(_vals) > 1 else 0.0",
                        "            _rd[f'{_c}_std'] = _sd",
                        "            _rd[f'{_c}_median'] = float(np.median(_vals))",
                        "    _ef_rows.append(_rd)",
                        f"{out_py} = pd.DataFrame(_ef_rows)",
                    ]
                )
            else:  # fit_collection | fit
                emitted_out_kind = "table"
                src_dict = in_py if in_kind == "fit_collection" else f"{{'fit': {in_py}}}"
                lines.extend(
                    [
                        "_ef_rows = []",
                        f"for _rn, _fr in {src_dict}.items():",
                        "    _rd = {'run_name': _rn}",
                        "    for _pn in _fr.parameter_names:",
                        "        _rd[_pn] = _fr.parameters[_pn]",
                        "        _rd[f'{_pn}_err'] = _fr.uncertainties[_pn]",
                        "    _rd['p_value'] = _fr.p_value",
                        "    _rd['reduced_chi2'] = _fr.reduced_chi2",
                        "    _ef_rows.append(_rd)",
                        f"{out_py} = pd.DataFrame(_ef_rows)",
                    ]
                )

        elif btype == "split_runs":
            emitted_out_kind = in_kind
            smode = str(p.get("select_mode") or "pattern")
            inv = bool(p.get("invert", False))
            lines.append(f"# [Split Runs ({smode}, invert={inv})] {in_py} -> {out_py}")
            if in_kind in ("runs", "features"):
                names_expr = f"list({in_py}.names)"
            elif in_kind in ("average_waveforms", "fit_collection"):
                names_expr = f"list({in_py}.keys())"
            else:
                names_expr = f"list({in_py}['run_name'].astype(str))"
            lines.append(f"_all_names = {names_expr}")
            if smode == "manual":
                lines.append(f"_sel_set = set({list(p.get('selected_names') or [])!r})")
                lines.append("_matched = [n for n in _all_names if n in _sel_set]")
            else:
                pats = [tok.strip() for tok in str(p.get("pattern") or "").split(",") if tok.strip()]
                use_re = bool(p.get("use_regex", False))
                cs = bool(p.get("case_sensitive", False))
                if not pats:
                    lines.append("_matched = list(_all_names)")
                elif use_re:
                    flags_expr = "0" if cs else "re.IGNORECASE"
                    lines.append(f"_matched = [n for n in _all_names if any(re.search(pat, n, flags={flags_expr}) for pat in {pats!r})]")
                elif cs:
                    lines.append(f"_matched = [n for n in _all_names if any(fnmatch.fnmatchcase(n, pat) for pat in {pats!r})]")
                else:
                    lines.append(f"_matched = [n for n in _all_names if any(fnmatch.fnmatchcase(n.lower(), pat.lower()) for pat in {pats!r})]")
            lines.append("_excluded = [n for n in _all_names if n not in set(_matched)]")
            if inv:
                lines.append("_matched, _excluded = _excluded, _matched")

            def _emit_slice_expr(names_var: str) -> str:
                if in_kind == "runs":
                    return f"pl.RunCollection({{rn: {in_py}[rn] for rn in {names_var} if rn in {in_py}}})"
                if in_kind == "features":
                    return f"pl.FeatureCollection({{rn: {in_py}[rn] for rn in {names_var} if rn in {in_py}}})"
                if in_kind in ("average_waveforms", "fit_collection"):
                    return f"{{rn: {in_py}[rn] for rn in {names_var} if rn in {in_py}}}"
                return f"{in_py}[{in_py}['run_name'].astype(str).isin(set({names_var}))].reset_index(drop=True)"

            lines.append(f"{out_py} = {_emit_slice_expr('_matched')}")
            if in_kind == "runs":
                latest_runs_py = out_py
            if bool(p.get("emit_excluded", False)):
                raw_ex = str(p.get("excluded_var") or "").strip()
                excl_logical = slugify_identifier(raw_ex, default="") if raw_ex else f"{blk.output_var}_excluded"
                excl_py = _py_out(excl_logical, blk.pin_output)
                lines.append(f"{excl_py} = {_emit_slice_expr('_excluded')}")
                local_vars[excl_logical] = (excl_py, in_kind)
                if blk.pin_output:
                    shared_var_map[excl_logical] = (excl_py, in_kind)

        elif btype == "merge_runs":
            emitted_out_kind = in_kind
            merge_mode = str(p.get("merge_mode") or "single")
            replace_orig = bool(p.get("replace_originals", False))
            save_npz = bool(p.get("save_npz", False))
            emit_standalone = bool(p.get("emit_standalone_var", False))
            if merge_mode == "groups":
                raw_groups = [g for g in (p.get("merge_groups") or []) if isinstance(g, dict) and g.get("enabled", True)]
                group_specs = [
                    (
                        str(g.get("output_name") or "").strip() or f"merged_group_{i + 1}",
                        list(g.get("source_runs") or []),
                    )
                    for i, g in enumerate(raw_groups)
                    if g.get("source_runs")
                ]
                lines.append(f"# [Merge Runs ({in_kind}, {len(group_specs)} groups)] -> {out_py}")
                if not group_specs:
                    lines.append(f"{out_py} = {in_py}  # Configure groups in Merge Runs")
                else:
                    col_cls = "pl.FeatureCollection" if in_kind == "features" else "pl.RunCollection"
                    lines.append(f"_merge_group_specs = {group_specs!r}")
                    lines.append("_merged_by_idx = {}")
                    lines.append("_src_to_gidx = {}")
                    lines.append("_name_to_gidx = {}")
                    lines.append("for _gi, (_gname, _gsrc) in enumerate(_merge_group_specs):")
                    lines.append(f"    _valid = [rn for rn in _gsrc if rn in {in_py}]")
                    lines.append("    if not _valid:")
                    lines.append("        continue")
                    if in_kind == "features":
                        lines.append(
                            f"    _merged_by_idx[_gi] = (_gname, pl.merge_features([{in_py}[rn] for rn in _valid], run_name=_gname, active_only=True))"
                        )
                    else:
                        resamp_mode = str(p.get("resample_mode") or "none")
                        rng_mode = str(p.get("range_mode") or "intersection")
                        fill_val = float(p.get("fill_value") if p.get("fill_value") is not None else 0.0)
                        lines.append(
                            f"    _merged_by_idx[_gi] = (_gname, pl.merge_datasets([{in_py}[rn] for rn in _valid], run_name=_gname, active_only=True, resample={resamp_mode!r}, range_mode={rng_mode!r}, fill_value={fill_val!r}))"
                        )
                        if save_npz and has_processed_dir:
                            lines.append(
                                "    pl.save_dataset_cache(_merged_by_idx[_gi][1], PROCESSED_DIR / (_gname.replace('/', '_') + '.npz'))"
                            )
                    lines.extend(
                        [
                            "    _name_to_gidx[_gname] = _gi",
                            "    for _sr in _valid:",
                            "        _src_to_gidx.setdefault(_sr, _gi)",
                            f"{out_py} = {col_cls}()",
                            "_inserted_g = set()",
                            f"for _rn, _item in {in_py}.items():",
                            f"    if {replace_orig!r} and _rn in _src_to_gidx:",
                            "        _gi = _src_to_gidx[_rn]",
                            "        if _gi not in _inserted_g:",
                            f"            {out_py}.add(_merged_by_idx[_gi][1], name=_merged_by_idx[_gi][0])",
                            "            _inserted_g.add(_gi)",
                            "        continue",
                            "    if _rn in _name_to_gidx:",
                            "        _gi = _name_to_gidx[_rn]",
                            "        if _gi not in _inserted_g:",
                            f"            {out_py}.add(_merged_by_idx[_gi][1], name=_merged_by_idx[_gi][0])",
                            "            _inserted_g.add(_gi)",
                            "        continue",
                            f"    {out_py}.add(_item, name=_rn)",
                            "for _gi, (_gname, _mobj) in _merged_by_idx.items():",
                            "    if _gi not in _inserted_g:",
                            f"        {out_py}.add(_mobj, name=_gname)",
                        ]
                    )
                    if emit_standalone:
                        raw_sv = str(p.get("standalone_var") or "").strip()
                        sv_logical = slugify_identifier(raw_sv, default="") if raw_sv else f"{blk.output_var}_groups"
                        if sv_logical == blk.output_var:
                            sv_logical = f"{sv_logical}_groups"
                        sv_py = _py_out(sv_logical, blk.pin_output)
                        lines.append(f"{sv_py} = {col_cls}({{_gn: _mo for _gn, _mo in _merged_by_idx.values()}})")
                        local_vars[sv_logical] = (sv_py, in_kind)
                        if blk.pin_output:
                            shared_var_map[sv_logical] = (sv_py, in_kind)
                    if in_kind != "features":
                        latest_runs_py = out_py
            else:
                src_runs = list(p.get("source_runs") or [])
                merged_name = str(p.get("merged_run_name") or "").strip() or "merged_run"
                lines.append(f"# [Merge Runs ({in_kind})] {src_runs!r} -> {merged_name!r} in {out_py}")
                if not src_runs:
                    lines.append(f"{out_py} = {in_py}  # Select runs in Merge Runs")
                elif in_kind == "features":
                    lines.extend(
                        [
                            f"_merge_src = [rn for rn in {src_runs!r} if rn in {in_py}]",
                            f"_merged_ft = pl.merge_features([{in_py}[rn] for rn in _merge_src], run_name={merged_name!r}, active_only=True)",
                            "_merge_set = set(_merge_src)",
                            f"{out_py} = pl.FeatureCollection()",
                            "_inserted = False",
                            f"for _rn, _ft in {in_py}.items():",
                            f"    if {replace_orig!r} and _rn in _merge_set:",
                            "        if not _inserted:",
                            f"            {out_py}.add(_merged_ft, name={merged_name!r})",
                            "            _inserted = True",
                            "        continue",
                            f"    if _rn == {merged_name!r}:",
                            "        continue",
                            f"    {out_py}.add(_ft, name=_rn)",
                            "if not _inserted:",
                            f"    {out_py}.add(_merged_ft, name={merged_name!r})",
                        ]
                    )
                    if emit_standalone:
                        raw_sv = str(p.get("standalone_var") or "").strip()
                        sv_logical = (
                            slugify_identifier(raw_sv, default="")
                            if raw_sv
                            else slugify_identifier(merged_name, default="merged_features")
                        )
                        if sv_logical == blk.output_var:
                            sv_logical = f"{sv_logical}_single"
                        sv_py = _py_out(sv_logical, blk.pin_output)
                        lines.append(f"{sv_py} = pl.FeatureCollection({{{merged_name!r}: _merged_ft}})")
                        local_vars[sv_logical] = (sv_py, "features")
                        if blk.pin_output:
                            shared_var_map[sv_logical] = (sv_py, "features")
                else:
                    resamp_mode = str(p.get("resample_mode") or "none")
                    rng_mode = str(p.get("range_mode") or "intersection")
                    fill_val = float(p.get("fill_value") if p.get("fill_value") is not None else 0.0)
                    lines.extend(
                        [
                            f"_merge_src = [rn for rn in {src_runs!r} if rn in {in_py}]",
                            f"_merged_ds = pl.merge_datasets([{in_py}[rn] for rn in _merge_src], run_name={merged_name!r}, active_only=True, resample={resamp_mode!r}, range_mode={rng_mode!r}, fill_value={fill_val!r})",
                            "_merge_set = set(_merge_src)",
                            f"{out_py} = pl.RunCollection()",
                            "_inserted = False",
                            f"for _rn, _ds in {in_py}.items():",
                            f"    if {replace_orig!r} and _rn in _merge_set:",
                            "        if not _inserted:",
                            f"            {out_py}.add(_merged_ds, name={merged_name!r})",
                            "            _inserted = True",
                            "        continue",
                            f"    if _rn == {merged_name!r}:",
                            "        continue",
                            f"    {out_py}.add(_ds, name=_rn)",
                            "if not _inserted:",
                            f"    {out_py}.add(_merged_ds, name={merged_name!r})",
                        ]
                    )
                    if save_npz and has_processed_dir:
                        safe_mname = merged_name.replace("/", "_")
                        lines.append(f"pl.save_dataset_cache(_merged_ds, PROCESSED_DIR / {safe_mname + '.npz'!r})")
                    if emit_standalone:
                        raw_sv = str(p.get("standalone_var") or "").strip()
                        sv_logical = (
                            slugify_identifier(raw_sv, default="")
                            if raw_sv
                            else slugify_identifier(merged_name, default="merged_run")
                        )
                        if sv_logical == blk.output_var:
                            sv_logical = f"{sv_logical}_single"
                        sv_py = _py_out(sv_logical, blk.pin_output)
                        lines.append(f"{sv_py} = pl.RunCollection({{{merged_name!r}: _merged_ds}})")
                        local_vars[sv_logical] = (sv_py, "runs")
                        if blk.pin_output:
                            shared_var_map[sv_logical] = (sv_py, "runs")
                    latest_runs_py = out_py

        elif btype == "visual_cut":
            cmode = resolve_visual_cut_mode(in_kind, p.get("cut_mode"))
            invert = not bool(p.get("keep_inside", True))
            emitted_out_kind = in_kind
            lines.append(f"# [Visual Cut ({cmode}, invert={invert})] {in_py} -> {out_py}")
            if in_kind == "runs":
                y_min = p.get("y_min") if p.get("use_y_min") else None
                y_max = p.get("y_max") if p.get("use_y_max") else None
                t_expr = (
                    f"({_ns_expr(p.get('x_min')) if p.get('use_x_min') else 'None'}, {_ns_expr(p.get('x_max')) if p.get('use_x_max') else 'None'})"
                    if (p.get("use_x_min") or p.get("use_x_max"))
                    else "None"
                )
                rule = {"peak": "peak", "trigger": "any", "stay_inside": "all"}.get(cmode, "peak")
                lines.extend(
                    [
                        f"{out_py} = pl.RunCollection()",
                        f"for _rn, _ds in {in_py}.items():",
                        f"    _m = pl.filter_waveforms_by_window(_ds, min_voltage_v={y_min!r}, max_voltage_v={y_max!r}, time_window_s={t_expr}, rule={rule!r}, invert={invert!r})",
                        f"    _new = _ds.with_mask(_m, reason='visual_cut')",
                        "    if _new.num_active_acquisitions > 0:",
                        f"        {out_py}.add(_new, name=_rn)",
                    ]
                )
                latest_runs_py = out_py
            elif in_kind == "features":
                faxes = resolve_visual_cut_axes(p.get("feature_axes"), p.get("cut_mode"))
                rel_mode = str(p.get("relative_mode") or "absolute")
                ref_fit_name = str(p.get("ref_fit_var") or "").strip()
                ref_param = str(p.get("ref_param") or "mean")
                rel_lo = p.get("rel_lo")
                rel_hi = p.get("rel_hi")
                xc, yc = p.get("x_column", "area_vs"), p.get("y_column", "peak_amplitude_v")
                x_min = p.get("x_min") if p.get("use_x_min", False) else None
                x_max = p.get("x_max") if p.get("use_x_max", False) else None
                y_min = p.get("y_min") if p.get("use_y_min", False) else None
                y_max = p.get("y_max") if p.get("use_y_max", False) else None
                sync_runs = bool(p.get("sync_masked_runs", True))
                runs_out_py = f"{out_py}_runs"
                lines.append(f"{out_py} = pl.FeatureCollection()")
                if sync_runs:
                    lines.append(f"{runs_out_py} = pl.RunCollection()")
                lines.append(f"for _rn, _ft in {in_py}.items():")
                if rel_mode in ("fit_multiplier", "fit_sigma") and ref_fit_name and (ref_fit_name in local_vars or ref_fit_name in shared_var_map):
                    rf_py, rf_kind = local_vars.get(ref_fit_name) or shared_var_map[ref_fit_name]
                    lines.append(f"    _fr_ref = {rf_py}.get(_rn) if {rf_kind == 'fit_collection'!r} else {rf_py}")
                    lines.append(f"    if _fr_ref is None or {ref_param!r} not in _fr_ref.parameters:")
                    lines.append("        continue")
                    if rel_mode == "fit_sigma":
                        lines.append(
                            f"    _raw_m = pl.filter_by_relative_reference(_ft, {xc!r}, _fr_ref.parameters[{ref_param!r}], "
                            f"sigma_value=_fr_ref.parameters['sigma'], low_sigma={float(rel_lo) if rel_lo is not None else 1.0!r}, "
                            f"high_sigma={float(rel_hi) if rel_hi is not None else 1.0!r}, invert=False)"
                        )
                    else:
                        lines.append(
                            f"    _raw_m = pl.filter_by_relative_reference(_ft, {xc!r}, _fr_ref.parameters[{ref_param!r}], "
                            f"low_factor={float(rel_lo) if rel_lo is not None else None!r}, "
                            f"high_factor={float(rel_hi) if rel_hi is not None else None!r}, invert=False)"
                        )
                elif faxes == "2d_box":
                    lines.append(f"    _raw_m = pl.filter_by_2d_box(_ft, {xc!r}, {yc!r}, ({x_min!r}, {x_max!r}), ({y_min!r}, {y_max!r}), invert=False)")
                elif faxes == "1d_y":
                    lines.append(f"    _raw_m = pl.filter_by_feature_range(_ft, {yc!r}, min_value={y_min!r}, max_value={y_max!r}, invert=False)")
                else:
                    lines.append(f"    _raw_m = pl.filter_by_feature_range(_ft, {xc!r}, min_value={x_min!r}, max_value={x_max!r}, invert=False)")
                if cmode == "trigger_run":
                    cond = "not bool(np.any(_raw_m))" if invert else "bool(np.any(_raw_m))"
                    lines.append(f"    if {cond}:")
                    lines.append(f"        {out_py}.add(_ft, name=_rn)")
                    if sync_runs:
                        lines.append(f"        if _rn in {latest_runs_py}:")
                        lines.append(f"            {runs_out_py}.add({latest_runs_py}[_rn], name=_rn)")
                else:
                    if invert:
                        lines.append("    _base = _ft.active_mask if _ft.active_mask is not None else np.ones(_ft.num_rows, dtype=bool)")
                        lines.append("    _m = _base & ~_raw_m")
                    else:
                        lines.append("    _m = _raw_m")
                    lines.append("    _new_ft = _ft.with_mask(_m)")
                    lines.append("    if _new_ft.num_active > 0:")
                    lines.append(f"        {out_py}.add(_new_ft, name=_rn)")
                    if sync_runs:
                        lines.append(f"        if _rn in {latest_runs_py}:")
                        lines.append(f"            {runs_out_py}.add({latest_runs_py}[_rn].with_mask(_m, reason='visual_cut'), name=_rn)")
                if sync_runs:
                    if blk.output_var:
                        local_vars[f"{blk.output_var}_runs"] = (runs_out_py, "runs")
                        if blk.pin_output:
                            shared_var_map[f"{blk.output_var}_runs"] = (runs_out_py, "runs")
                    latest_runs_py = runs_out_py
            else:  # average_waveforms
                y_min = p.get("y_min") if p.get("use_y_min") else None
                y_max = p.get("y_max") if p.get("use_y_max") else None
                t_lo = _ns_expr(p.get("x_min")) if p.get("use_x_min") else "None"
                t_hi = _ns_expr(p.get("x_max")) if p.get("use_x_max") else "None"
                lines.extend(
                    [
                        f"{out_py} = {{}}",
                        f"for _rn, _avg in {in_py}.items():",
                        "    _t, _v = _avg.time_axis_s, _avg.mean_voltage_v",
                        "    _tm = np.ones(len(_t), dtype=bool)",
                        f"    if {t_lo} is not None: _tm &= _t >= {t_lo}",
                        f"    if {t_hi} is not None: _tm &= _t <= {t_hi}",
                    ]
                )
                if cmode == "crop":
                    lines.extend(
                        [
                            "    _pm = _tm.copy()",
                            f"    if {y_min!r} is not None: _pm &= _v >= {y_min!r}",
                            f"    if {y_max!r} is not None: _pm &= _v <= {y_max!r}",
                            f"    if {invert!r}: _pm = ~_pm",
                            "    if int(np.sum(_pm)) > 0:",
                            f"        {out_py}[_rn] = pl.AverageWaveform(_avg.run_name, _t[_pm], _v[_pm], _avg.std_voltage_v[_pm], _avg.sem_voltage_v[_pm], _avg.num_waveforms_averaged, _avg.alignment_method, _avg.vertical_unit)",
                        ]
                    )
                else:
                    lines.append("    _vs = _v[_tm] if np.any(_tm) else _v")
                    if cmode == "peak":
                        lines.append(f"    _pk = float(np.max(_vs))")
                        lines.append(f"    _ok = ({y_min!r} is None or _pk >= {y_min!r}) and ({y_max!r} is None or _pk <= {y_max!r})")
                    elif cmode == "trigger":
                        lines.append(f"    _vm = np.ones(len(_vs), dtype=bool)")
                        lines.append(f"    if {y_min!r} is not None: _vm &= _vs >= {y_min!r}")
                        lines.append(f"    if {y_max!r} is not None: _vm &= _vs <= {y_max!r}")
                        lines.append("    _ok = bool(np.any(_vm))")
                    else:
                        lines.append(f"    _ok = ({y_min!r} is None or bool(np.min(_vs) >= {y_min!r})) and ({y_max!r} is None or bool(np.max(_vs) <= {y_max!r}))")
                    lines.append(f"    if {'not _ok' if invert else '_ok'}:")
                    lines.append(f"        {out_py}[_rn] = _avg")

        elif btype == "waveform_view":
            fig_idx += 1
            fig_var = f"fig_{slug}_{fig_idx}"
            t_unit = p.get("time_unit", "ns")
            rn = p.get("run_name")
            lines.append(f"# [{blk.label}] {in_py}")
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
            bins = int(p.get("bins") or 200)
            log_y = bool(p.get("log_y", False))
            rn = p.get("run_name")
            rn_expr = repr(rn) if rn else f"{in_py}.names[0]"
            lines.append(f"# [{blk.label} ({dmode})] {col} from {in_py}")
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
            lines.append(f"# [{blk.label} ({smode})] {yc} vs {xc} from {in_py}")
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
            num_peaks = int(p.get("num_peaks") or 4)
            with_bg = bool(p.get("with_linear_bg", False))
            use_err = bool(p.get("use_errors", True))
            mfn = _model_fn_expr(mchoice, num_peaks, with_bg)

            if mchoice == "custom":
                lines.append(str(p.get("custom_code", "")).rstrip())

            # Check whether this block produced a multi-run FitCollection
            out_tab_var = tab.variables.get(blk.output_var)
            is_batch_fit = bool(out_tab_var and out_tab_var.kind == "fit_collection")
            emitted_out_kind = "fit_collection" if is_batch_fit else "fit"

            if in_kind == "table":
                xc = p.get("x_column") or "x"
                yc = p.get("y_column") or "y"
                ec = p.get("y_err_column") or f"{yc}_err"
                in_logical = tab.resolved_inputs.get(blk.block_id, blk.input_var)
                in_var_meta = (tab.variables.get(in_logical) or session.shared_artifacts.get(in_logical))
                col_labels = in_var_meta.metadata.get("column_labels") if (in_var_meta and isinstance(in_var_meta.metadata, dict)) else None
                x_lbl = pretty_axis_label(xc, col_labels)
                y_lbl = pretty_axis_label(yc, col_labels)
                lines.extend(
                    [
                        f"# [Fit Function ({mchoice})] {y_lbl} vs {x_lbl} from {in_py}",
                        f"_x = {in_py}[{xc!r}].to_numpy(dtype=float)",
                        f"_y = {in_py}[{yc!r}].to_numpy(dtype=float)",
                        f"_sig = {in_py}[{ec!r}].to_numpy(dtype=float) if ({use_err!r} and {ec!r} in {in_py}.columns) else None",
                        f"{out_py} = pl.fit_function(_x, _y, model_fn={mfn}, initial_guess={{{p.get('initial_guess', '')}}} or [1.0, 0.0], sigma=_sig, fit_range={fr_expr})",
                        f"print({out_py}.summary_text())",
                        f"{fig_var} = pl.plot_xy_fit(_x, _y, fit_result={out_py}, y_err=_sig, x_label={x_lbl!r}, y_label={y_lbl!r})",
                        f"{fig_var}.show()",
                    ]
                )
            elif in_kind == "features" and (p.get("features_target") or "histogram") == "histogram":
                col = p.get("metric", "area_vs")
                bins = int(p.get("bins") or 200)
                rebin_fit = bool(p.get("rebin_to_fit_range", True))
                if is_batch_fit:
                    lines.append(f"# [Batch Fit Function ({mchoice})] {in_py} -> {out_py}")
                    lines.append(f"_per_run_ranges = {dict(p.get('run_ranges') or {})!r}" if p.get("per_run_ranges") else "_per_run_ranges = {}")
                    lines.append(f"{out_py} = {{}}")
                    lines.append(f"_hists_{fig_idx} = {{}}")
                    lines.append(f"for _rn, _ft in {in_py}.items():")
                    lines.append(f"    _rng = tuple(_per_run_ranges[_rn]) if _rn in _per_run_ranges else {fr_expr}")
                    if rebin_fit:
                        lines.append("    _vrng = (_rng[0] - 0.05 * (_rng[1] - _rng[0]), _rng[1] + 0.05 * (_rng[1] - _rng[0])) if _rng is not None else None")
                        lines.append(f"    _h = pl.compute_feature_histogram(_ft, {col!r}, bins={bins}, value_range=_vrng)")
                    else:
                        lines.append(f"    _h = pl.compute_feature_histogram(_ft, {col!r}, bins={bins})")
                    lines.append(f"    _hists_{fig_idx}[_rn] = _h")
                    if mchoice == "gaussian":
                        lines.append(f"    {out_py}[_rn] = pl.fit_gaussian_peak(_h, fit_range=_rng, with_linear_background=False, use_poisson_errors={use_err!r})")
                    elif mchoice == "gaussian_linear":
                        lines.append(f"    {out_py}[_rn] = pl.fit_gaussian_peak(_h, fit_range=_rng, with_linear_background=True, use_poisson_errors={use_err!r})")
                    elif mchoice == "gaussian_exp":
                        lines.append(f"    {out_py}[_rn] = pl.fit_gaussian_peak(_h, fit_range=_rng, with_exponential_background=True, use_poisson_errors={use_err!r})")
                    elif mchoice == "multi_gaussian":
                        lines.append(f"    {out_py}[_rn] = pl.fit_multi_gaussian_peaks(_h, num_peaks={num_peaks}, fit_range=_rng, with_linear_background={with_bg!r}, use_poisson_errors={use_err!r})")
                    else:
                        lines.append(f"    {out_py}[_rn] = pl.fit_histogram(_h, model_fn={mfn}, initial_guess={{{p.get('initial_guess', '')}}}, fit_range=_rng, use_poisson_errors={use_err!r})")
                    lines.append(f"{fig_var} = pl.plot_multi_run_histograms(_hists_{fig_idx}, normalize_area=False)")
                    lines.append(f"for _rn, _fr in {out_py}.items():")
                    lines.append(f"    {fig_var}.add_trace(go.Scatter(x=_fr.x_curve, y=_fr.y_curve, mode='lines', name=f'Fit {{_rn}}'))")
                    lines.append(f"{fig_var}.show()")
                else:
                    rn_expr = f"{in_py}.names[0]"
                    lines.append(f"# [Fit Function ({mchoice})] {col} from {in_py} -> {out_py}")
                    if rebin_fit and fmin is not None and fmax is not None:
                        lo_e, hi_e = sorted((float(fmin), float(fmax)))
                        pad_e = 0.05 * max(hi_e - lo_e, 1e-15)
                        vr_expr = repr((lo_e - pad_e, hi_e + pad_e))
                        lines.append(f"fit_hist_{fig_idx} = pl.compute_feature_histogram({in_py}[{rn_expr}], {col!r}, bins={bins}, value_range={vr_expr})")
                    else:
                        lines.append(f"fit_hist_{fig_idx} = pl.compute_feature_histogram({in_py}[{rn_expr}], {col!r}, bins={bins})")
                    if mchoice == "gaussian":
                        lines.append(f"{out_py} = pl.fit_gaussian_peak(fit_hist_{fig_idx}, fit_range={fr_expr}, with_linear_background=False, use_poisson_errors={use_err!r})")
                    elif mchoice == "gaussian_linear":
                        lines.append(f"{out_py} = pl.fit_gaussian_peak(fit_hist_{fig_idx}, fit_range={fr_expr}, with_linear_background=True, use_poisson_errors={use_err!r})")
                    elif mchoice == "gaussian_exp":
                        lines.append(f"{out_py} = pl.fit_gaussian_peak(fit_hist_{fig_idx}, fit_range={fr_expr}, with_exponential_background=True, use_poisson_errors={use_err!r})")
                    elif mchoice == "multi_gaussian":
                        lines.append(f"{out_py} = pl.fit_multi_gaussian_peaks(fit_hist_{fig_idx}, num_peaks={num_peaks}, fit_range={fr_expr}, with_linear_background={with_bg!r}, use_poisson_errors={use_err!r})")
                    else:
                        lines.append(f"{out_py} = pl.fit_histogram(fit_hist_{fig_idx}, model_fn={mfn}, initial_guess={{{p.get('initial_guess', '')}}}, fit_range={fr_expr}, use_poisson_errors={use_err!r})")
                    lines.append(f"print({out_py}.summary_text())")
                    lines.append(f"{fig_var} = pl.plot_histogram(fit_hist_{fig_idx}, fit_result={out_py})")
                    lines.append(f"{fig_var}.show()")
            elif in_kind == "features":
                xc = p.get("x_column") or "peak_amplitude_v"
                yc = p.get("y_column") or "area_vs"
                lines.append(f"# [Fit Function 2D Scatter ({mchoice})] {yc} vs {xc}")
                if is_batch_fit:
                    lines.append(f"{out_py} = {{rn: pl.fit_function(ft.column({xc!r}, active_only=True), ft.column({yc!r}, active_only=True), model_fn={mfn}, initial_guess=[1.0, 0.0], fit_range={fr_expr}) for rn, ft in {in_py}.items()}}")
                else:
                    lines.append(f"_ft0 = {in_py}[{in_py}.names[0]]")
                    lines.append(f"{out_py} = pl.fit_function(_ft0.column({xc!r}, active_only=True), _ft0.column({yc!r}, active_only=True), model_fn={mfn}, initial_guess=[1.0, 0.0], fit_range={fr_expr})")
                    lines.append(f"{fig_var} = pl.plot_xy_fit(_ft0.column({xc!r}, active_only=True), _ft0.column({yc!r}, active_only=True), fit_result={out_py}, x_label={xc!r}, y_label={yc!r})")
                    lines.append(f"{fig_var}.show()")
            else:
                # Average waveforms / runs
                fr_s = f"({_ns_expr(fmin)}, {_ns_expr(fmax)})" if (fmin is not None and fmax is not None) else "None"
                avg_src = in_py if in_kind == "average_waveforms" else f"pl.compute_multi_run_average_waveforms({in_py})"
                peak_rel = bool(p.get("peak_relative_start", False))
                off_mode = str(p.get("peak_offset_mode") or "samples")
                off_val = float(p.get("peak_offset_val") if p.get("peak_offset_val") not in (None, "") else 5.0)
                pk_kw = ""
                if peak_rel:
                    if off_mode == "samples":
                        pk_kw = f", start_after_peak_samples={int(round(off_val))}"
                    else:
                        pk_kw = f", start_after_peak_s={round(off_val * 1e-9, 13)!r}"
                guess_expr = (
                    "pl.estimate_double_exponential_guess(_avg.time_axis_s, _avg.mean_voltage_v)[0]"
                    if mchoice == "double_exponential"
                    else "{'amplitude': 0.03, 'tau': 40e-9, 'offset': 0.0}"
                )
                if is_batch_fit:
                    lines.append(f"_avgs_{fig_idx} = {avg_src}")
                    lines.append(
                        f"{out_py} = {{_rn: pl.fit_average_waveform(_avg, model_fn={mfn}, initial_guess={guess_expr}, fit_range={fr_s}, use_sem_errors={use_err!r}{pk_kw}) for _rn, _avg in _avgs_{fig_idx}.items()}}"
                    )
                else:
                    lines.append(f"_avgs_{fig_idx} = {avg_src}")
                    lines.append(f"_avg = next(iter(_avgs_{fig_idx}.values()))")
                    lines.append(
                        f"{out_py} = pl.fit_average_waveform(_avg, model_fn={mfn}, initial_guess={guess_expr}, fit_range={fr_s}, use_sem_errors={use_err!r}{pk_kw})"
                    )
                    lines.append(f"print({out_py}.summary_text())")
                    lines.append(f"{fig_var} = pl.plot_average_waveform(_avg, fit_result={out_py})")
                    lines.append(f"{fig_var}.show()")

        elif btype == "single_cell_calibration":
            fig_idx += 1
            fig_var = f"fig_{slug}_{fig_idx}"
            col = p.get("metric", "area_vs")
            bins = int(p.get("bins") or 200)
            mode = p.get("mode", "peaks_linear")
            out_tab_var = tab.variables.get(blk.output_var)
            is_batch_scc = out_tab_var is not None and out_tab_var.kind == "calibration_collection"
            emitted_out_kind = "calibration_collection" if is_batch_scc else "calibration"
            lines.append(f"# [{blk.label} ({mode})] {in_py} -> {out_py}")
            if is_batch_scc:
                if mode == "average_waveform_integral":
                    lines.append(
                        f"{out_py} = {{_rn: pl.calibrate_single_cell_from_area(dataset=_ds, method='average_waveform_integral') for _rn, _ds in {in_py}.items()}}"
                    )
                else:
                    lines.append(f"{out_py} = {{}}")
                    lines.append(f"for _rn, _ft in {in_py}.items():")
                    lines.append(f"    _h = pl.compute_feature_histogram(_ft, {col!r}, bins={bins})")
                    if mode in ("peaks_linear", "peaks_consecutive"):
                        est = "linear_regression" if mode == "peaks_linear" else "consecutive_mean"
                        lines.append(
                            f"    {out_py}[_rn] = pl.calibrate_single_cell_from_peaks(_h, num_peaks={int(p.get('num_peaks') or 4)}, estimator={est!r})"
                        )
                    else:
                        lines.append(
                            f"    {out_py}[_rn] = pl.calibrate_single_cell_from_area(features=_ft, metric_column={col!r}, method={mode!r}, bins={bins})"
                        )
            else:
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
            out_tab_var = tab.variables.get(blk.output_var)
            is_batch_ly = out_tab_var is not None and out_tab_var.kind == "light_yield_collection"
            emitted_out_kind = "light_yield_collection" if is_batch_ly else "light_yield"
            fmin, fmax = p.get("fit_min"), p.get("fit_max")
            fr_expr = repr((float(fmin), float(fmax))) if (fmin is not None and fmax is not None) else "None"
            pde = float(p["pde"]) if (p.get("use_pde") and p.get("pde")) else None
            energy_kev = float(p.get("energy_kev") or 511.0)
            geom_factor = float(p.get("geometric_factor") if p.get("geometric_factor") not in (None, "") else 1.0)
            tfac_col = str(p.get("sipm_temp_factor_col") or "").strip()
            tfac_const = float(p.get("sipm_temp_factor_const") if p.get("sipm_temp_factor_const") not in (None, "") else 1.0)
            syst_rel = max(0.0, float(p.get("systematic_rel_pct") if p.get("systematic_rel_pct") not in (None, "") else 0.0)) / 100.0
            with_exp_bg = bool(p.get("with_exp_bg", False))
            with_lin_bg = bool(p.get("with_linear_bg", True)) and not with_exp_bg
            tfac_expr = (
                f"float(run_metadata.get(_rn, {{}}).get({tfac_col!r}, {tfac_const!r}))"
                if tfac_col
                else repr(tfac_const)
            )
            lines.append("# [WIP] Photoelectron conversion & crystal light yield")
            if in_kind in ("fit", "fit_collection"):
                fit_param = str(p.get("fit_param") or "mean")
                if in_kind == "fit_collection":
                    lines.extend(
                        [
                            f"{out_py} = {{}}",
                            f"for _rn, _fr in {in_py}.items():",
                            f"    _cal = {cvar}.get(_rn, next(iter({cvar}.values()))) if isinstance({cvar}, dict) else {cvar}",
                            f"    {out_py}[_rn] = pl.compute_light_yield(",
                            f"        total_signal_value=float(_fr.parameters[{fit_param!r}]),",
                            f"        total_signal_uncertainty=float(_fr.uncertainties.get({fit_param!r}, 0.0)),",
                            "        single_cell_calibration=_cal,",
                            f"        energy_kev={energy_kev!r},",
                            f"        photon_detection_efficiency={pde!r},",
                            "        run_name=_rn,",
                            f"        geometric_factor={geom_factor!r},",
                            f"        sipm_temp_factor={tfac_expr},",
                            f"        systematic_rel_uncertainty={syst_rel!r},",
                            "    )",
                        ]
                    )
                else:
                    lines.extend(
                        [
                            f"_rn = {in_py}.model_name",
                            f"_cal = next(iter({cvar}.values())) if isinstance({cvar}, dict) else {cvar}",
                            f"{out_py} = pl.compute_light_yield(",
                            f"    total_signal_value=float({in_py}.parameters[{fit_param!r}]),",
                            f"    total_signal_uncertainty=float({in_py}.uncertainties.get({fit_param!r}, 0.0)),",
                            "    single_cell_calibration=_cal,",
                            f"    energy_kev={energy_kev!r},",
                            f"    photon_detection_efficiency={pde!r},",
                            f"    geometric_factor={geom_factor!r},",
                            f"    sipm_temp_factor={tfac_const!r},",
                            f"    systematic_rel_uncertainty={syst_rel!r},",
                            ")",
                            f"print({out_py}.summary_text())",
                        ]
                    )
            elif is_batch_ly:
                lines.extend(
                    [
                        f"{out_py} = {{}}",
                        f"for _rn, _ft in {in_py}.items():",
                        f"    _cal = {cvar}.get(_rn, next(iter({cvar}.values()))) if isinstance({cvar}, dict) else {cvar}",
                        f"    _ly, _ly_h, _ly_f = pl.compute_light_yield_from_photopeak(",
                        "        _ft,",
                        "        single_cell_calibration=_cal,",
                        f"        photopeak_fit_range={fr_expr},",
                        f"        energy_kev={energy_kev!r},",
                        f"        with_linear_background={with_lin_bg!r},",
                        f"        with_exponential_background={with_exp_bg!r},",
                        f"        bins={int(p.get('bins') or 200)},",
                        f"        photon_detection_efficiency={pde!r},",
                        f"        geometric_factor={geom_factor!r},",
                        f"        sipm_temp_factor={tfac_expr},",
                        f"        systematic_rel_uncertainty={syst_rel!r},",
                        "    )",
                        f"    {out_py}[_rn] = _ly",
                    ]
                )
            else:
                rn = p.get("run_name")
                rn_expr = repr(rn) if rn else f"{in_py}.names[0]"
                lines.append(f"_rn = {rn_expr}")
                if p.get("add_pe_column", True):
                    lines.append(f"{in_py}.add(pl.add_photoelectron_column({in_py}[_rn], {cvar}), name=_rn)")
                lines.append(
                    f"{out_py}, ly_hist_{fig_idx}, ly_fit_{fig_idx} = pl.compute_light_yield_from_photopeak(\n"
                    f"    {in_py}[_rn],\n"
                    f"    single_cell_calibration={cvar},\n"
                    f"    photopeak_fit_range={fr_expr},\n"
                    f"    energy_kev={energy_kev!r},\n"
                    f"    with_linear_background={with_lin_bg!r},\n"
                    f"    with_exponential_background={with_exp_bg!r},\n"
                    f"    bins={int(p.get('bins') or 200)},\n"
                    f"    photon_detection_efficiency={pde!r},\n"
                    f"    geometric_factor={geom_factor!r},\n"
                    f"    sipm_temp_factor={tfac_expr},\n"
                    f"    systematic_rel_uncertainty={syst_rel!r},\n"
                    ")"
                )
                lines.append(f"print({out_py}.summary_text())")
                lines.append(f"{fig_var} = pl.plot_histogram(ly_hist_{fig_idx}, fit_result=ly_fit_{fig_idx})")
                lines.append(f"{fig_var}.show()")

        if blk.output_var and emitted_out_kind:
            local_vars[blk.output_var] = (out_py, emitted_out_kind)
            if blk.pin_output:
                shared_var_map[blk.output_var] = (out_py, emitted_out_kind)

        _emit_code_cell(lines, comment=blk.comment)

    return chunks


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
    processed_dir: str | None = None,
) -> tuple[str, nbformat.NotebookNode]:
    """Generate clean standalone Python script and Colab .ipynb for chosen tabs in exact top-bar order."""
    ordered_ids = [tid for tid in session.tab_order if tid in set(selected_tab_ids)]
    pool_names = session.raw_runs.names if len(session.raw_runs) > 0 else list(session.run_records.keys())
    pool_set = set(pool_names)

    needed_runs: list[str] = []
    for tid in ordered_ids:
        tab = session.tabs[tid]
        tab_runs = tab.selected_runs if tab.selected_runs else pool_names
        for rn in tab_runs:
            if rn in pool_set and rn not in needed_runs:
                needed_runs.append(rn)

    # In Colab + Drive mode, NEVER leak the local Linux processed_dir unless explicitly specified.
    if processed_dir is not None:
        proc_dir = str(processed_dir).strip()
    elif execution_mode == "colab_drive":
        proc_dir = ""
    else:
        proc_dir = str(session.processed_dir or "").strip() if session.prefer_processed_cache else ""

    setup_py = _emit_setup_code(
        execution_mode, data_dir, github_repo_url, auto_install, mount_drive, for_notebook=False, processed_dir=proc_dir
    )
    setup_nb = _emit_setup_code(
        execution_mode, data_dir, github_repo_url, auto_install, mount_drive, for_notebook=True, processed_dir=proc_dir
    )
    data_code = _emit_data_pool_code(session, needed_runs, processed_dir=proc_dir)

    shared_var_map: dict[str, tuple[str, str]] = {}
    tab_chunks: list[tuple[str, list[tuple[str, str]]]] = []
    for tid in ordered_ids:
        tab = session.tabs[tid]
        tab_chunks.append((tab.title, _emit_tab_chunks(session, tab, shared_var_map, has_processed_dir=bool(proc_dir))))

    py_sections = [
        f'"""{title}\n\n{description}\n"""',
        "# %% 1. Environment & Imports\n" + setup_py,
        "# %% 2. Load Shared Data Pool\n" + data_code,
    ]
    for idx, (tab_title, chunks) in enumerate(tab_chunks, start=3):
        parts: list[str] = []
        code_idx = 0
        for ckind, content in chunks:
            if ckind == "markdown":
                comment_lines = [f"# {ln}" if ln.strip() else "#" for ln in content.splitlines()]
                parts.append("\n".join(["# %% [markdown]"] + comment_lines))
            else:
                code_idx += 1
                header = f"# %% {idx}. {tab_title}" if code_idx == 1 else f"# %% {idx}.{code_idx - 1} {tab_title}"
                parts.append(f"{header}\n{content}")
        py_sections.append("\n\n".join(parts))
    script_str = "\n\n".join(py_sections) + "\n"

    cells = [
        new_markdown_cell(
            f"# {title}\n\n{description}\n\n"
            + "**Exported analysis tabs (in order):**\n"
            + "\n".join(f"{i}. `{t}`" for i, (t, _) in enumerate(tab_chunks, start=1))
        ),
        new_markdown_cell("## 1. Environment Setup\nInstall `pulselab` automatically on Google Colab and configure `DATA_DIR`."),
        new_code_cell(setup_nb),
        new_markdown_cell("## 2. Load Shared Data Pool\nLoads all oscilloscope runs and physical run metadata referenced by the exported tabs."),
        new_code_cell(data_code),
    ]
    for idx, (tab_title, chunks) in enumerate(tab_chunks, start=3):
        cells.append(new_markdown_cell(f"## {idx}. {tab_title}"))
        for ckind, content in chunks:
            if ckind == "markdown":
                cells.append(new_markdown_cell(content))
            else:
                cells.append(new_code_cell(content))

    notebook = new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
            "colab": {"name": f"{title}.ipynb", "provenance": []},
        },
    )
    return script_str, notebook
