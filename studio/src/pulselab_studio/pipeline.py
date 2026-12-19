"""Explicit Input->Operation->Output pipeline execution engine with 1D draggable lines for Studio v2.1."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import plotly.graph_objects as go

import pulselab as pl
from pulselab_studio.models import (
    AnalysisTab,
    BlockExecutionResult,
    PendingVisualEdit,
    PipelineBlock,
    StudioSession,
    TabVariable,
)


def empty_figure(message: str, height: int = 360) -> go.Figure:
    """Return a clean placeholder Plotly figure."""
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font={"size": 13, "color": "#6c757d"},
    )
    fig.update_layout(
        template="plotly_white",
        xaxis={"visible": False},
        yaxis={"visible": False},
        height=height,
        margin={"l": 20, "r": 20, "t": 30, "b": 20},
    )
    return fig


def _ns_to_s(value_ns: Any) -> float | None:
    if value_ns is None or value_ns == "":
        return None
    return float(value_ns) * 1e-9


def _opt_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    return float(val)


def _time_scale(time_unit: str) -> float:
    return 1e9 if time_unit == "ns" else 1e6 if time_unit == "us" else 1.0


def _pick_run(collection: Any, requested: str | None) -> str:
    if requested and requested in collection:
        return requested
    return collection.names[0] if hasattr(collection, "names") else next(iter(collection.keys()))


def _parse_guess(text: str, default: dict[str, float]) -> dict[str, float]:
    if not text or not text.strip():
        return default
    parsed: dict[str, float] = {}
    for pair in text.split(","):
        if "=" in pair:
            k, v = pair.split("=", 1)
            parsed[k.strip()] = float(v.strip())
    return parsed or default


def _compile_custom_model(code: str, guess_text: str) -> tuple[Any, dict[str, float]]:
    if not code or not code.strip():
        raise ValueError("Provide a Python function, e.g. 'def model(x, a, b): return a * x + b'.")
    ns: dict[str, Any] = {"np": np}
    exec(compile(code, "<studio_custom_model>", "exec"), ns, ns)
    callables = [
        obj for name, obj in ns.items() if callable(obj) and name != "np" and not name.startswith("_")
    ]
    if not callables:
        raise ValueError("No callable function found in custom model code.")
    guess = _parse_guess(guess_text, {})
    if not guess:
        raise ValueError("Provide initial guesses as comma-separated 'param=value' pairs.")
    return callables[-1], guess


def _canonical_key(obj: Any) -> Any:
    """Convert nested params dicts/lists into a deterministic hashable cache key."""
    if isinstance(obj, dict):
        return tuple((k, _canonical_key(v)) for k, v in sorted(obj.items()))
    if isinstance(obj, (list, tuple)):
        return tuple(_canonical_key(v) for v in obj)
    if isinstance(obj, float):
        return round(obj, 12)
    return obj


def _get_fast_preview_average(session: StudioSession, ds: pl.WaveformDataset) -> pl.AverageWaveform:
    """Compute/cache a fast visual-picker average waveform (exact <= 2000 acq, uniform stride above)."""
    key = (id(ds.voltages), ds.num_active_acquisitions)
    cached = session._preview_avg_cache.get(key)
    if cached is not None:
        return cached
    act = ds.active_voltages
    n = int(act.shape[0])
    if n == 0:
        raise ValueError(f"No active waveforms available for '{ds.run_name}'.")
    stride = max(1, n // 2000)
    sample = act[::stride]
    mean_v = np.mean(sample, axis=0, dtype=np.float64)
    zeros = np.zeros_like(mean_v)
    avg = pl.AverageWaveform(
        run_name=ds.run_name,
        time_axis_s=ds.time_axis_s,
        mean_voltage_v=mean_v,
        std_voltage_v=zeros,
        sem_voltage_v=zeros,
        num_waveforms_averaged=n,
        alignment_method="preview",
        vertical_unit=ds.metadata.vertical_unit,
    )
    if len(session._preview_avg_cache) > 256:
        session._preview_avg_cache.clear()
    session._preview_avg_cache[key] = avg
    return avg


def selection_changes_hybrid_lines(tab: AnalysisTab, old_block_id: str | None, new_block_id: str | None) -> bool:
    """Return True only if changing selection adds/removes draggable lines on an adjacent Waveform View."""
    if old_block_id == new_block_id:
        return False
    affected: set[str] = set()
    for bid in (old_block_id, new_block_id):
        blk = tab.get_block(bid)
        if blk is not None and blk.has_range_picker:
            affected.add(blk.block_id)
    if not affected:
        return False
    for idx, blk in enumerate(tab.blocks):
        if blk.enabled and blk.block_type == "waveform_view":
            for prev_idx in range(idx - 1, -1, -1):
                prev = tab.blocks[prev_idx]
                if not prev.enabled:
                    continue
                if prev.has_range_picker:
                    if prev.block_id in affected:
                        return True
                    break
                if prev.produces_plot or prev.output_kind == "runs":
                    break
    return False


# ---------------------------------------------------------------------------
# Tabular Variable Summaries (for the Right 'Variables' Inspector)
# ---------------------------------------------------------------------------


def ensure_variable_table(session: StudioSession, var: TabVariable) -> TabVariable:
    """Populate tabular rows lazily for heavy variables so normal editing pays 0 ms."""
    if var.table_built:
        return var
    if var.kind == "runs":
        runs: pl.RunCollection = var.value
        var.table_head = ["Run", "Active / Total", "Samples", "Rate [GS/s]", "Mean [V]", "Peak [V]"]
        rows: list[list[Any]] = []
        for rn, ds in runs.items():
            _, _, _, _, mean_v, peak_v = session.get_dataset_stats(ds)
            rows.append(
                [
                    rn,
                    f"{ds.num_active_acquisitions} / {ds.num_acquisitions}",
                    str(ds.record_length),
                    f"{ds.metadata.sampling_rate_hz / 1e9:.3g}",
                    f"{mean_v:.4g}",
                    f"{peak_v:.4g}",
                ]
            )
        var.table_rows = rows
    elif var.kind == "features":
        fc: pl.FeatureCollection = var.value
        cols: list[str] = []
        for feat in fc.values():
            for c in feat.feature_columns:
                if c not in cols:
                    cols.append(c)
        display_cols = cols[:5]
        var.table_head = ["Run", "Active"] + [f"{c} (mean ± std)" for c in display_cols]
        rows = []
        if len(fc) > 0:
            sdf = fc.summary_table(columns=display_cols, active_only=True)
            for _, row in sdf.iterrows():
                r_vals = [str(row["run_name"]), str(int(row["num_events"]))]
                for c in display_cols:
                    m, s = row.get(f"{c}_mean"), row.get(f"{c}_std")
                    r_vals.append(f"{m:.4g} ± {s:.3g}" if (m is not None and s is not None) else "—")
                rows.append(r_vals)
        var.table_rows = rows
    var.table_built = True
    return var


def build_tab_variable(
    name: str,
    kind: str,
    value: Any,
    producer_tab_id: str,
    producer_block_id: str | None = None,
    pinned: bool = False,
    version_id: int = 0,
) -> TabVariable:
    """Wrap any PulseLab object into a TabVariable (heavy run/feature tables build lazily on demand)."""
    head: list[str] = []
    rows: list[list[Any]] = []
    summary = ""
    built = True

    if kind == "runs":
        runs: pl.RunCollection = value
        summary = f"RunCollection ({len(runs)} run(s))"
        built = False

    elif kind == "features":
        fc: pl.FeatureCollection = value
        n_cols = len(next(iter(fc.values())).feature_columns) if len(fc) > 0 else 0
        summary = f"FeatureCollection ({len(fc)} run(s), {n_cols} cols)"
        built = False

    elif kind == "average_waveforms":
        avgs: dict[str, pl.AverageWaveform] = value
        head = ["Run", "N Averaged", "Peak [V]", "Min [V]", "Mean SEM [V]"]
        for rn, avg in avgs.items():
            rows.append(
                [
                    rn,
                    str(avg.num_waveforms_averaged),
                    f"{float(np.max(avg.mean_voltage_v)):.4g}",
                    f"{float(np.min(avg.mean_voltage_v)):.4g}",
                    f"{float(np.mean(avg.sem_voltage_v)):.3g}",
                ]
            )
        summary = f"AverageWaveformMap ({len(avgs)} run(s))"

    elif kind == "fit":
        fit_res: pl.FitResult = value
        head = ["Parameter", "Value", "± Uncertainty"]
        for pname in fit_res.parameter_names:
            rows.append([pname, f"{fit_res.parameters[pname]:.6g}", f"{fit_res.uncertainties[pname]:.3g}"])
        rows.append(["R²", f"{fit_res.r_squared:.5f}", "—"])
        if fit_res.reduced_chi2 is not None:
            rows.append(["χ² / ndf", f"{fit_res.reduced_chi2:.3f}", f"({fit_res.chi2:.1f}/{fit_res.ndf})"])
        summary = f"FitResult ({fit_res.model_name}, R²={fit_res.r_squared:.4f})"

    elif kind == "calibration":
        calib: pl.SingleCellCalibration = value
        head = ["Field", "Value", "± Uncertainty"]
        rows.append(["1-Cell Value", f"{calib.single_cell_value:.6g} {calib.unit}", f"{calib.single_cell_uncertainty:.3g}"])
        rows.append(["Pedestal", f"{calib.pedestal_offset:.6g} {calib.unit}", f"{calib.pedestal_uncertainty:.3g}"])
        rows.append(["Method", calib.method, "—"])
        for idx, pos in enumerate(calib.peak_positions):
            err = calib.peak_uncertainties[idx] if idx < len(calib.peak_uncertainties) else 0.0
            rows.append([f"Peak k={idx}", f"{pos:.5g}", f"{err:.3g}"])
        summary = f"SingleCellCalibration ({calib.single_cell_value:.4g} {calib.unit})"

    elif kind == "light_yield":
        ly: pl.LightYieldResult = value
        head = ["Quantity [WIP]", "Value", "± Uncertainty"]
        rows.append(["Total Signal", f"{ly.total_signal_value:.5g} {ly.signal_unit}", f"{ly.total_signal_uncertainty:.3g}"])
        rows.append(["Photoelectrons", f"{ly.photoelectrons:.2f} p.e.", f"{ly.photoelectrons_uncertainty:.2f}"])
        if ly.light_yield_pe_per_mev is not None:
            rows.append(
                [
                    f"Light Yield (@{ly.energy_kev:.0f} keV)",
                    f"{ly.light_yield_pe_per_mev:.1f} p.e./MeV",
                    f"{ly.light_yield_uncertainty_pe_per_mev or 0.0:.1f}",
                ]
            )
        if ly.photons_per_mev is not None:
            rows.append(
                [
                    f"Intrinsic Yield (PDE={ly.photon_detection_efficiency:.2f})",
                    f"{ly.photons_per_mev:.1f} ph/MeV",
                    f"{ly.photons_per_mev_uncertainty or 0.0:.1f}",
                ]
            )
        summary = f"LightYieldResult [WIP] ({ly.photoelectrons:.1f} p.e.)"

    return TabVariable(
        name=name,
        kind=kind,
        value=value,
        producer_tab_id=producer_tab_id,
        producer_block_id=producer_block_id,
        pinned=pinned,
        version_id=version_id,
        summary=summary,
        table_head=head,
        table_rows=rows,
        table_built=built,
    )


# ---------------------------------------------------------------------------
# 1D Draggable Vertical & Horizontal Lines (Zero Overlapping 2D Rectangles!)
# ---------------------------------------------------------------------------


def get_range_spec_for_block(blk: PipelineBlock) -> dict[str, Any] | None:
    """Return axis, param keys, labels, and color for a range-based block."""
    if blk.block_type == "baseline_subtraction":
        return {
            "axis": "x",
            "start_key": "window_start_ns",
            "end_key": "window_end_ns",
            "label0": "BL start",
            "label1": "BL end",
            "color": "#2563eb",
            "kind_label": "Baseline",
        }
    if blk.block_type == "crop_time_window":
        return {
            "axis": "x",
            "start_key": "start_ns",
            "end_key": "end_ns",
            "label0": "Crop start",
            "label1": "Crop end",
            "color": "#7c3aed",
            "kind_label": "Crop",
        }
    if blk.block_type == "extract_features":
        if blk.active_range_target == "peak":
            return {
                "axis": "x",
                "start_key": "peak_start_ns",
                "end_key": "peak_end_ns",
                "label0": "Peak start",
                "label1": "Peak end",
                "color": "#d97706",
                "kind_label": "Peak Window",
            }
        return {
            "axis": "x",
            "start_key": "gate_start_ns",
            "end_key": "gate_end_ns",
            "label0": "Gate start",
            "label1": "Gate end",
            "color": "#059669",
            "kind_label": "Integration Gate",
        }
    if blk.block_type == "saturation_cut":
        return {
            "axis": "y",
            "start_key": "min_v",
            "end_key": "max_v",
            "label0": "Min V",
            "label1": "Max V",
            "color": "#dc2626",
            "kind_label": "Voltage Cut",
        }
    return None


def attach_1d_draggable_lines(
    fig: go.Figure,
    blk: PipelineBlock,
    time_unit: str = "ns",
    pending: PendingVisualEdit | None = None,
) -> list[dict[str, Any]]:
    """Attach exactly 2 draggable 1D vertical (X) or horizontal (Y) lines to ``fig``."""
    spec = get_range_spec_for_block(blk)
    if spec is None:
        return []

    axis = spec["axis"]
    s_key, e_key = spec["start_key"], spec["end_key"]
    v0 = blk.params.get(s_key)
    v1 = blk.params.get(e_key)
    is_pending = (
        pending is not None
        and pending.payload.get("target_block_id") == blk.block_id
        and pending.payload.get("start_key") == s_key
    )
    if is_pending:
        v0, v1 = pending.payload["v0"], pending.payload["v1"]
    if v0 is None or v1 is None:
        return []

    ns_to_disp = 1e-9 * _time_scale(time_unit) if axis == "x" else 1.0
    d0 = float(v0) * ns_to_disp
    d1 = float(v1) * ns_to_disp

    base_idx = len(fig.layout.shapes or ())
    bindings: list[dict[str, Any]] = []
    line_style = {"color": spec["color"], "width": 2.4 if is_pending else 2.0, "dash": "solid" if is_pending else "dash"}

    for offset, (coord, role, lbl) in enumerate([(d0, "start", spec["label0"]), (d1, "end", spec["label1"])]):
        tag = f"{lbl}*" if is_pending else lbl
        if axis == "x":
            fig.add_shape(
                type="line",
                xref="x",
                yref="paper",
                x0=coord,
                x1=coord,
                y0=0.0,
                y1=1.0,
                line=line_style,
                editable=True,
                label={"text": tag, "textposition": "start" if offset == 0 else "end", "font": {"size": 10, "color": spec["color"]}},
            )
        else:
            fig.add_shape(
                type="line",
                xref="paper",
                yref="y",
                x0=0.0,
                x1=1.0,
                y0=coord,
                y1=coord,
                line=line_style,
                editable=True,
                label={"text": tag, "textposition": "start" if offset == 0 else "end", "font": {"size": 10, "color": spec["color"]}},
            )
        bindings.append(
            {
                "shape_index": base_idx + offset,
                "target_block_id": blk.block_id,
                "axis": axis,
                "start_key": s_key,
                "end_key": e_key,
                "bound_role": role,
                "ns_to_disp": ns_to_disp,
                "kind_label": spec["kind_label"],
            }
        )
    return bindings


def _find_adjacent_selected_range_block(tab: AnalysisTab, wfm_block_idx: int) -> PipelineBlock | None:
    """Hybrid rule: return immediately preceding range block ONLY if it is currently selected."""
    for idx in range(wfm_block_idx - 1, -1, -1):
        prev = tab.blocks[idx]
        if not prev.enabled:
            continue
        if prev.has_range_picker:
            return prev if tab.selected_block_id == prev.block_id else None
        # Stop searching once we cross another plot or non-range waveform transform
        if prev.produces_plot or prev.output_kind == "runs":
            return None
    return None


# ---------------------------------------------------------------------------
# Explicit Input Variable Resolver
# ---------------------------------------------------------------------------


def _resolve_input_variable(
    session: StudioSession,
    tab: AnalysisTab,
    blk: PipelineBlock,
    available_vars: dict[str, TabVariable],
) -> TabVariable:
    allowed = set(blk.input_kinds)

    # 1. Explicit user-selected input variable (in current tab or pinned from another tab)
    if blk.input_var:
        if blk.input_var in available_vars:
            var = available_vars[blk.input_var]
            if var.kind in allowed:
                return var
            raise ValueError(
                f"Input '{blk.input_var}' has type '{var.kind}', expected one of {sorted(allowed)}."
            )
        if blk.input_var in session.shared_artifacts:
            art = session.shared_artifacts[blk.input_var]
            if art.kind in allowed:
                return art
        raise ValueError(f"Selected input variable '{blk.input_var}' is not available upstream.")

    # 2. Auto-chain from the most recent compatible variable produced upstream in this tab
    for var in reversed(list(available_vars.values())):
        if var.kind in allowed:
            return var

    raise ValueError(
        f"No upstream variable of type {sorted(allowed)} available for '{blk.label}'. "
        "Add the required upstream block first."
    )


def _lookup_calibration_var(session: StudioSession, tab: AnalysisTab, calib_name: str) -> TabVariable:
    if calib_name in tab.variables and tab.variables[calib_name].kind == "calibration":
        return tab.variables[calib_name]
    if calib_name in session.shared_artifacts and session.shared_artifacts[calib_name].kind == "calibration":
        return session.shared_artifacts[calib_name]
    raise ValueError(
        f"Calibration '{calib_name or '(none)'}' not found. Run a 'Single-Cell Calibration' block first."
    )


def _pending_sig(edit: PendingVisualEdit | None) -> Any:
    if edit is None:
        return None
    return (edit.kind, _canonical_key(edit.payload))


def _build_picker_cached(
    session: StudioSession,
    tab: AnalysisTab,
    blk: PipelineBlock,
    in_var: TabVariable,
    scoped_runs: pl.RunCollection,
    scoped_names: list[str],
) -> tuple[go.Figure | None, list[dict[str, Any]]]:
    """Build or reuse the inline range-picker figure (independent of heavy data transform cache!)."""
    if not (blk.has_range_picker and blk.show_inline_picker and in_var.kind == "runs"):
        blk.cache_picker_key = ("hidden",)
        blk.cache_picker_fig = None
        blk.cache_picker_bindings = []
        return None, []

    spec = get_range_spec_for_block(blk)
    spec_vals = (
        (spec["start_key"], blk.params.get(spec["start_key"]), spec["end_key"], blk.params.get(spec["end_key"]))
        if spec
        else None
    )
    pkey = (
        in_var.version_id,
        in_var.name,
        tuple(scoped_names),
        blk.picker_run or "__COMPARE_AVG__",
        blk.active_range_target,
        _canonical_key(spec_vals),
        _pending_sig(tab.pending_edits.get(blk.block_id)),
    )
    if blk.cache_picker_key == pkey and blk.cache_picker_fig is not None:
        return blk.cache_picker_fig, blk.cache_picker_bindings

    choice = blk.picker_run or "__COMPARE_AVG__"
    if choice == "__COMPARE_AVG__" and len(scoped_runs) > 1:
        avgs_preview = {rn: _get_fast_preview_average(session, ds) for rn, ds in scoped_runs.items()}
        picker_fig = pl.plot_multi_run_average_waveforms(
            avgs_preview,
            time_unit="ns",
            title=f"Input '{in_var.name}' — Compare All ({len(scoped_runs)} runs avg) • drag lines then Apply",
        )
    else:
        chosen_rn = choice if choice in scoped_runs else scoped_runs.names[0]
        picker_fig = pl.plot_waveforms_overlay(
            scoped_runs[chosen_rn],
            max_traces=20,
            time_unit="ns",
            show_legend=False,
            title=f"Input '{in_var.name}' ({chosen_rn}) — drag lines then Apply",
        )
    picker_bindings = attach_1d_draggable_lines(
        picker_fig,
        blk,
        time_unit="ns",
        pending=tab.pending_edits.get(blk.block_id),
    )
    picker_fig.update_layout(height=275, margin={"l": 55, "r": 20, "t": 44, "b": 60})
    blk.cache_picker_key = pkey
    blk.cache_picker_fig = picker_fig
    blk.cache_picker_bindings = picker_bindings
    return picker_fig, picker_bindings


# ---------------------------------------------------------------------------
# Main Pipeline Execution Engine
# ---------------------------------------------------------------------------


def _scope_input_value(in_var: TabVariable, blk: PipelineBlock) -> tuple[Any, str, list[str]]:
    """Slice ``in_var.value`` according to ``blk.scope_mode`` & ``blk.target_runs``."""
    val = in_var.value
    if in_var.kind == "runs":
        runs: pl.RunCollection = val
        all_names = runs.names
        if blk.supports_batch and blk.scope_mode == "subset" and blk.target_runs:
            chosen = [r for r in blk.target_runs if r in runs]
            if not chosen:
                raise ValueError(f"None of selected target runs {blk.target_runs} exist in '{in_var.name}'.")
            sub = pl.RunCollection({r: runs[r] for r in chosen})
            label = f"SINGLE RUN: {chosen[0]}" if len(chosen) == 1 else f"SUBSET ({len(chosen)}/{len(all_names)} runs)"
            return sub, label, chosen
        label = f"SINGLE RUN: {all_names[0]}" if len(all_names) == 1 else f"BATCH ({len(all_names)} runs)"
        return runs, label, all_names

    if in_var.kind == "features":
        fc: pl.FeatureCollection = val
        all_names = fc.names
        if blk.supports_batch and blk.scope_mode == "subset" and blk.target_runs:
            chosen = [r for r in blk.target_runs if r in fc]
            if not chosen:
                raise ValueError(f"None of selected target runs {blk.target_runs} exist in '{in_var.name}'.")
            sub_fc = pl.FeatureCollection({r: fc[r] for r in chosen})
            label = f"SINGLE RUN: {chosen[0]}" if len(chosen) == 1 else f"SUBSET ({len(chosen)}/{len(all_names)} runs)"
            return sub_fc, label, chosen
        label = f"SINGLE RUN: {all_names[0]}" if len(all_names) == 1 else f"BATCH ({len(all_names)} runs)"
        return fc, label, all_names

    if in_var.kind == "average_waveforms":
        avgs: dict[str, pl.AverageWaveform] = val
        all_names = list(avgs.keys())
        if blk.supports_batch and blk.scope_mode == "subset" and blk.target_runs:
            chosen = [r for r in blk.target_runs if r in avgs]
            if chosen:
                sub_avg = {r: avgs[r] for r in chosen}
                label = f"SINGLE RUN: {chosen[0]}" if len(chosen) == 1 else f"SUBSET ({len(chosen)}/{len(all_names)} runs)"
                return sub_avg, label, chosen
        label = f"SINGLE RUN: {all_names[0]}" if len(all_names) == 1 else f"BATCH ({len(all_names)} runs)"
        return avgs, label, all_names

    return val, "SINGLE", []


def execute_tab_pipeline(session: StudioSession, tab_id: str) -> None:
    """Execute enabled cells in ``tab_id`` sequentially with per-block incremental caching."""
    tab = session.tabs[tab_id]
    tab.block_results.clear()
    tab.variables.clear()
    tab.resolved_inputs.clear()
    tab.resolved_scopes.clear()

    # Clear stale artifacts previously produced by this tab (re-published below)
    session.shared_artifacts = {
        k: v for k, v in session.shared_artifacts.items() if v.producer_tab_id != tab_id
    }

    input_runs = session.resolve_tab_input_runs(tab)
    if len(input_runs) == 0:
        tab.last_processed_runs = pl.RunCollection()
        tab.last_features = pl.FeatureCollection()
        tab._cached_raw_key = None
        tab._cached_raw_var = None
        for blk in tab.blocks:
            blk.last_error = None
            blk.last_summary = "Waiting for data"
            blk.last_operation_desc = "Load runs in the Data panel to run this cell."
            if blk.produces_plot and blk.enabled:
                tab.block_results[blk.block_id] = BlockExecutionResult(
                    figure=empty_figure("Load a folder or click 'Load Demo Multi-Run Set' in the Data panel.")
                )
        return

    # Register initial raw_runs variable (cached across clicks while DataPool & tab runs unchanged)
    raw_key = (session.raw_version, tuple(tab.selected_runs))
    if tab._cached_raw_key == raw_key and tab._cached_raw_var is not None:
        raw_var = tab._cached_raw_var
    else:
        raw_var = build_tab_variable(
            "raw_runs",
            "runs",
            input_runs,
            producer_tab_id=tab_id,
            producer_block_id=None,
            version_id=session.next_var_version(),
        )
        tab._cached_raw_key = raw_key
        tab._cached_raw_var = raw_var
    tab.variables["raw_runs"] = raw_var
    if not tab.selected_var_name or tab.selected_var_name not in tab.variables:
        tab.selected_var_name = "raw_runs"

    latest_runs: pl.RunCollection = input_runs
    latest_runs_ver: int = raw_var.version_id
    latest_features: pl.FeatureCollection = pl.FeatureCollection()

    for blk_idx, blk in enumerate(tab.blocks):
        blk.last_error = None
        if not blk.enabled:
            blk.last_summary = "Disabled"
            blk.last_operation_desc = "Skipped (disabled)"
            continue

        try:
            in_var = _resolve_input_variable(session, tab, blk, tab.variables)
            tab.resolved_inputs[blk.block_id] = in_var.name
            scoped_val, scope_label, scoped_names = _scope_input_value(in_var, blk)
            tab.resolved_scopes[blk.block_id] = (scope_label, scoped_names)
            btype = blk.block_type
            p = blk.params

            # Build/reuse inline range picker independently of heavy transform compute
            picker_fig, picker_bindings = _build_picker_cached(session, tab, blk, in_var, scoped_val, scoped_names)

            # Build exact deterministic cache key for this block's computation
            extra_dep: Any = None
            if btype == "extract_features":
                bl_blk_ref = tab.find_first_block("baseline_subtraction")
                extra_dep = (
                    (bl_blk_ref.params.get("window_start_ns"), bl_blk_ref.params.get("window_end_ns"))
                    if bl_blk_ref
                    else None
                )
            elif btype == "waveform_view":
                adj_blk = _find_adjacent_selected_range_block(tab, blk_idx)
                if adj_blk is not None:
                    aspec = get_range_spec_for_block(adj_blk)
                    extra_dep = (
                        adj_blk.block_id,
                        adj_blk.active_range_target,
                        aspec["start_key"] if aspec else None,
                        adj_blk.params.get(aspec["start_key"]) if aspec else None,
                        adj_blk.params.get(aspec["end_key"]) if aspec else None,
                        _pending_sig(tab.pending_edits.get(blk.block_id) or tab.pending_edits.get(adj_blk.block_id)),
                    )
            elif btype == "single_cell_calibration":
                if (p.get("mode") or "peaks_linear") == "average_waveform_integral":
                    ef_ref = tab.find_first_block("extract_features")
                    extra_dep = (
                        latest_runs_ver,
                        (ef_ref.params.get("gate_start_ns"), ef_ref.params.get("gate_end_ns")) if ef_ref else None,
                    )
            elif btype == "light_yield":
                cname_ref = str(p.get("calib_name") or "").strip()
                cvar_ref = _lookup_calibration_var(session, tab, cname_ref)
                extra_dep = cvar_ref.version_id

            compute_key = (
                btype,
                in_var.version_id,
                blk.scope_mode,
                tuple(blk.target_runs),
                _canonical_key(p),
                extra_dep,
            )

            # ---------------- CACHE HIT (0 ms recompute!) ----------------
            if blk.cache_compute_key == compute_key and blk.cache_scope is not None:
                tab.resolved_scopes[blk.block_id] = blk.cache_scope
                blk.last_summary = blk.cache_summary
                blk.last_operation_desc = blk.cache_op_desc
                if blk.cache_output_var is not None and blk.output_var:
                    cvar: TabVariable = blk.cache_output_var
                    cvar.name = blk.output_var
                    cvar.pinned = blk.pin_output
                    tab.variables[blk.output_var] = cvar
                    if blk.pin_output:
                        session.shared_artifacts[blk.output_var] = cvar
                    if cvar.kind == "runs":
                        latest_runs = cvar.value
                        latest_runs_ver = cvar.version_id
                    elif cvar.kind == "features":
                        latest_features = cvar.value
                if blk.has_range_picker:
                    tab.block_results[blk.block_id] = BlockExecutionResult(
                        picker_figure=picker_fig, picker_shape_bindings=picker_bindings
                    )
                elif blk.cache_result is not None:
                    tab.block_results[blk.block_id] = blk.cache_result
                continue

            # ---------------- CACHE MISS: execute block ----------------
            produced_var: TabVariable | None = None

            # ---------------- Processing Blocks ----------------
            if btype == "invert_polarity":
                out_runs = scoped_val.apply(pl.invert_polarity)
                latest_runs = out_runs
                blk.last_summary = f"Inverted {len(out_runs)} run(s)"
                blk.last_operation_desc = f"[{scope_label}] Flipped voltage sign (V → -V)."
                produced_var = _store_var(session, tab, blk, "runs", out_runs)
                latest_runs_ver = produced_var.version_id if produced_var else latest_runs_ver

            elif btype == "baseline_subtraction":
                s_ns, e_ns = float(p.get("window_start_ns", -140.0)), float(p.get("window_end_ns", -20.0))
                method = p.get("method") or "median"
                # Single-pass subtraction (0 duplicate median/std passes!)
                out_runs = scoped_val.apply(
                    pl.subtract_baseline, window_start_s=_ns_to_s(s_ns), window_end_s=_ns_to_s(e_ns), method=method
                )
                offsets = [
                    float(np.mean(scoped_val[rn].voltages[:, 0] - out_runs[rn].voltages[:, 0], dtype=np.float64))
                    for rn in out_runs.names
                    if out_runs[rn].record_length > 0
                ]
                latest_runs = out_runs
                mean_off_mv = float(np.mean(offsets)) * 1e3 if offsets else 0.0
                blk.last_summary = f"{method} [{s_ns:.1f}, {e_ns:.1f}] ns"
                blk.last_operation_desc = (
                    f"[{scope_label}] Subtracted per-event {method} baseline in [{s_ns:.1f}, {e_ns:.1f}] ns "
                    f"(avg offset removed: {mean_off_mv:+.3g} mV)."
                )
                produced_var = _store_var(session, tab, blk, "runs", out_runs)
                latest_runs_ver = produced_var.version_id if produced_var else latest_runs_ver
                tab.block_results[blk.block_id] = BlockExecutionResult(
                    picker_figure=picker_fig, picker_shape_bindings=picker_bindings
                )

            elif btype == "smoothing_filter":
                ftype = p.get("filter_type") or "moving_average"
                if ftype == "moving_average":
                    win = max(1, int(p.get("window_samples") or 5))
                    out_runs = scoped_val.apply(pl.apply_moving_average, window_samples=win)
                    desc = f"Centered moving-average filter ({win} samples)."
                elif ftype == "lowpass":
                    cutoff = float(p.get("cutoff_mhz") or 80.0)
                    out_runs = scoped_val.apply(pl.apply_lowpass_filter, cutoff_hz=cutoff * 1e6)
                    desc = f"Zero-phase Butterworth low-pass filter (fc = {cutoff:.1f} MHz)."
                else:
                    win = max(5, int(p.get("window_samples") or 11) | 1)
                    poly = min(int(p.get("polyorder") or 3), win - 2)
                    out_runs = scoped_val.apply(pl.apply_savgol_filter, window_samples=win, polyorder=poly)
                    desc = f"Savitzky-Golay filter (window={win}, polyorder={poly})."
                latest_runs = out_runs
                blk.last_summary = desc
                blk.last_operation_desc = f"[{scope_label}] {desc}"
                produced_var = _store_var(session, tab, blk, "runs", out_runs)
                latest_runs_ver = produced_var.version_id if produced_var else latest_runs_ver

            elif btype == "time_alignment":
                method = p.get("method") or "leading_edge"
                frac = float(p.get("threshold_fraction") or 0.5)
                pol = p.get("polarity") or "positive"
                out_runs = scoped_val.apply(
                    pl.align_waveforms, method=method, threshold_fraction=frac, polarity=pol
                )
                latest_runs = out_runs
                blk.last_summary = f"Aligned ({method})"
                blk.last_operation_desc = f"[{scope_label}] Shifted waveforms to common {method} reference (frac={frac:.2f}, polarity={pol})."
                produced_var = _store_var(session, tab, blk, "runs", out_runs)
                latest_runs_ver = produced_var.version_id if produced_var else latest_runs_ver

            elif btype == "crop_time_window":
                s_ns, e_ns = float(p.get("start_ns", -100.0)), float(p.get("end_ns", 220.0))
                out_runs = scoped_val.apply(pl.crop_time_window, start_s=_ns_to_s(s_ns), end_s=_ns_to_s(e_ns))
                latest_runs = out_runs
                rec_len = next(iter(out_runs.values())).record_length
                blk.last_summary = f"[{s_ns:.1f}, {e_ns:.1f}] ns ({rec_len} pts)"
                blk.last_operation_desc = f"[{scope_label}] Cropped time axis to [{s_ns:.1f}, {e_ns:.1f}] ns ({rec_len} samples/waveform)."
                produced_var = _store_var(session, tab, blk, "runs", out_runs)
                latest_runs_ver = produced_var.version_id if produced_var else latest_runs_ver
                tab.block_results[blk.block_id] = BlockExecutionResult(
                    picker_figure=picker_fig, picker_shape_bindings=picker_bindings
                )

            elif btype == "saturation_cut":
                min_v = _opt_float(p.get("min_v")) if p.get("use_min") else None
                max_v = _opt_float(p.get("max_v")) if p.get("use_max") else None
                updated = pl.RunCollection()
                kept, total = 0, 0
                for rn, ds in scoped_val.items():
                    if min_v is not None or max_v is not None:
                        mask = pl.filter_saturated_waveforms(ds, min_voltage_v=min_v, max_voltage_v=max_v)
                        new_ds = ds.with_mask(mask, reason="saturation_cut")
                    else:
                        new_ds = ds
                    updated.add(new_ds, name=rn)
                    kept += new_ds.num_active_acquisitions
                    total += new_ds.num_acquisitions
                latest_runs = updated
                pct = (100.0 * kept / total) if total else 0.0
                blk.last_summary = f"Kept {kept}/{total} ({pct:.1f}%)"
                blk.last_operation_desc = (
                    f"[{scope_label}] Masked waveforms outside [{min_v if min_v is not None else '-∞'}, "
                    f"{max_v if max_v is not None else '+∞'}] V → kept {kept}/{total} ({pct:.1f}%)."
                )
                produced_var = _store_var(session, tab, blk, "runs", updated)
                latest_runs_ver = produced_var.version_id if produced_var else latest_runs_ver
                tab.block_results[blk.block_id] = BlockExecutionResult(
                    picker_figure=picker_fig, picker_shape_bindings=picker_bindings
                )

            # ---------------- Features & Transforms ----------------
            elif btype == "compute_average_waveform":
                in_runs: pl.RunCollection = scoped_val
                rfilter = p.get("run_filter") or "__ALL__"
                if rfilter != "__ALL__" and rfilter in in_runs:
                    avgs = {rfilter: pl.compute_average_waveform(in_runs[rfilter])}
                    tab.resolved_scopes[blk.block_id] = (f"SINGLE RUN: {rfilter}", [rfilter])
                else:
                    avgs = pl.compute_multi_run_average_waveforms(in_runs)
                parts = [f"{rn}: N={a.num_waveforms_averaged} (peak {np.max(a.mean_voltage_v):.3g} V)" for rn, a in avgs.items()]
                blk.last_summary = f"{len(avgs)} averaged run(s)"
                blk.last_operation_desc = f"[{tab.resolved_scopes[blk.block_id][0]}] Computed mean ± std/SEM → " + " | ".join(parts[:3])
                produced_var = _store_var(session, tab, blk, "average_waveforms", avgs)

            elif btype == "extract_features":
                ps, pe = float(p.get("peak_start_ns", -10.0)), float(p.get("peak_end_ns", 80.0))
                gs, ge = float(p.get("gate_start_ns", -10.0)), float(p.get("gate_end_ns", 200.0))
                bl_blk = tab.find_first_block("baseline_subtraction")
                bl_win = (
                    (_ns_to_s(bl_blk.params.get("window_start_ns")), _ns_to_s(bl_blk.params.get("window_end_ns")))
                    if bl_blk
                    else None
                )
                out_feats = pl.extract_features_for_runs(
                    scoped_val,
                    baseline_window_s=bl_win,
                    peak_window_s=(_ns_to_s(ps), _ns_to_s(pe)),
                    integration_gate_s=(_ns_to_s(gs), _ns_to_s(ge)),
                    polarity=p.get("polarity") or "positive",
                    integration_method=p.get("integration_method") or "trapezoid",
                    impedance_ohm=_opt_float(p.get("impedance_ohm")),
                    include_timing=bool(p.get("include_timing", False)),
                )
                latest_features = out_feats
                first_cols = next(iter(out_feats.values())).feature_columns
                blk.last_summary = f"Gate [{gs:.1f}, {ge:.1f}] ns ({len(first_cols)} cols)"
                blk.last_operation_desc = (
                    f"[{scope_label}] Extracted {', '.join(first_cols[:5])}{'…' if len(first_cols) > 5 else ''} "
                    f"using peak [{ps:.1f}, {pe:.1f}] ns and gate [{gs:.1f}, {ge:.1f}] ns."
                )
                produced_var = _store_var(session, tab, blk, "features", out_feats)
                tab.block_results[blk.block_id] = BlockExecutionResult(
                    picker_figure=picker_fig, picker_shape_bindings=picker_bindings
                )

            elif btype == "visual_cut":
                in_feats: pl.FeatureCollection = scoped_val
                x_col = p.get("x_column") or "area_vs"
                y_col = p.get("y_column") or "peak_amplitude_v"
                x_min, x_max = _opt_float(p.get("x_min")), _opt_float(p.get("x_max"))
                y_min, y_max = _opt_float(p.get("y_min")), _opt_float(p.get("y_max"))
                mode = p.get("mode") or "1d"
                target = p.get("target_run") or "__ALL__"

                out_feats = pl.FeatureCollection()
                cloned_runs: pl.RunCollection | None = None
                kept, total = 0, 0
                for rn, feat in in_feats.items():
                    apply_here = (target == "__ALL__" or target == rn) and (
                        x_min is not None or x_max is not None or y_min is not None or y_max is not None
                    )
                    if apply_here:
                        if mode == "2d" and (y_min is not None or y_max is not None):
                            mask = pl.filter_by_2d_box(
                                feat, x_column=x_col, y_column=y_col, x_range=(x_min, x_max), y_range=(y_min, y_max)
                            )
                        else:
                            mask = pl.filter_by_feature_range(feat, column_name=x_col, min_value=x_min, max_value=x_max)
                        new_feat = feat.with_mask(mask)
                        if rn in latest_runs:
                            if cloned_runs is None:
                                cloned_runs = pl.RunCollection(dict(latest_runs.items()))
                            cloned_runs.add(cloned_runs[rn].with_mask(mask, reason=f"cut_{blk.block_id}"), name=rn)
                    else:
                        new_feat = feat
                    out_feats.add(new_feat, name=rn)
                    kept += new_feat.num_active
                    total += new_feat.num_rows

                if cloned_runs is not None:
                    latest_runs = cloned_runs
                latest_features = out_feats
                pct = (100.0 * kept / total) if total else 0.0
                if x_min is None and x_max is None:
                    blk.last_summary = "No cut bounds set yet"
                    blk.last_operation_desc = f"[{scope_label}] Drag a Box/X-Select on a Histogram or 2D Scatter card, then click Apply."
                else:
                    blk.last_summary = f"{mode.upper()} cut: {kept}/{total} ({pct:.1f}%)"
                    blk.last_operation_desc = (
                        f"[{scope_label}] Applied {mode.upper()} selection on {x_col}"
                        + (f" × {y_col}" if mode == "2d" else "")
                        + f" → kept {kept}/{total} active events ({pct:.1f}%)."
                    )
                produced_var = _store_var(session, tab, blk, "features", out_feats)

            # ---------------- Plot Blocks ----------------
            elif btype == "waveform_view":
                t_unit = p.get("time_unit") or "ns"
                bindings: list[dict[str, Any]] = []
                tip = "Pure visualization of input variable."

                if in_var.kind == "average_waveforms":
                    avgs: dict[str, pl.AverageWaveform] = scoped_val
                    vmode = p.get("view_mode") or "multi_average"
                    rn = _pick_run(avgs, p.get("run_name"))
                    if vmode == "average" or len(avgs) == 1:
                        fig = pl.plot_average_waveform(
                            avgs[rn], show_std_band=bool(p.get("show_std_band", True)), time_unit=t_unit
                        )
                        blk.last_summary = f"Avg ({rn})"
                        tab.resolved_scopes[blk.block_id] = (f"SINGLE RUN: {rn}", [rn])
                    else:
                        fig = pl.plot_multi_run_average_waveforms(
                            avgs, normalize_peak=bool(p.get("normalize_peak", False)), time_unit=t_unit
                        )
                        blk.last_summary = f"Multi-Run Avg ({len(avgs)})"
                        tab.resolved_scopes[blk.block_id] = (f"BATCH ({len(avgs)} runs)", list(avgs.keys()))
                else:
                    runs_in: pl.RunCollection = scoped_val
                    vmode = p.get("view_mode") or "overlay"
                    rn = _pick_run(runs_in, p.get("run_name"))
                    ds = runs_in[rn]
                    tab.resolved_scopes[blk.block_id] = (f"SINGLE RUN: {rn}", [rn])
                    if vmode == "persistence":
                        fig = pl.plot_persistence_map(ds, time_unit=t_unit)
                        blk.last_summary = f"Persistence ({rn})"
                    else:
                        fig = pl.plot_waveforms_overlay(
                            ds,
                            max_traces=max(1, int(p.get("max_traces") or 25)),
                            time_unit=t_unit,
                            show_legend=None,
                        )
                        blk.last_summary = f"Overlay ({rn}, {min(int(p.get('max_traces') or 25), ds.num_active_acquisitions)} traces)"

                    adj_blk = _find_adjacent_selected_range_block(tab, blk_idx)
                    if adj_blk is not None and vmode != "persistence":
                        bindings = attach_1d_draggable_lines(
                            fig,
                            adj_blk,
                            time_unit=t_unit,
                            pending=tab.pending_edits.get(blk.block_id) or tab.pending_edits.get(adj_blk.block_id),
                        )
                        tip = f"Showing draggable lines for selected adjacent block '{adj_blk.label}'."

                fig.update_layout(height=380, uirevision=f"{tab_id}:{blk.block_id}")
                tab.block_results[blk.block_id] = BlockExecutionResult(
                    figure=fig,
                    summary_text=tip,
                    shape_bindings=bindings,
                    metadata={"run_name": rn, "time_unit": t_unit, "input_kind": in_var.kind},
                )

            elif btype == "histogram_view":
                in_feats = scoped_val
                dmode = p.get("dist_mode") or "multi_hist"
                col = p.get("metric") or "area_vs"
                n_bins = max(10, int(p.get("bins") or 100))
                log_y = bool(p.get("log_y", False))
                norm_area = bool(p.get("normalize_area", True))
                rn = _pick_run(in_feats, p.get("run_name"))

                if dmode == "multi_hist":
                    hists = pl.compute_multi_run_histograms(in_feats, col, bins=n_bins)
                    fig = pl.plot_multi_run_histograms(hists, normalize_area=norm_area, log_y=log_y)
                elif dmode == "separate_hist":
                    tab.resolved_scopes[blk.block_id] = (f"SINGLE RUN: {rn}", [rn])
                    feat = in_feats[rn]
                    cols = [c for c in (p.get("metrics") or ["peak_amplitude_v", "area_vs"]) if c in feat.feature_columns]
                    if not cols:
                        cols = [feat.feature_columns[0]]
                    hist_map = {c: pl.compute_feature_histogram(feat, c, bins=n_bins) for c in cols}
                    fig = pl.plot_separate_histograms(hist_map, log_y=log_y)
                else:
                    tab.resolved_scopes[blk.block_id] = (f"SINGLE RUN: {rn}", [rn])
                    hist = pl.compute_feature_histogram(in_feats[rn], col, bins=n_bins)
                    fig = pl.plot_histogram(hist, log_y=log_y)

                fig.update_layout(
                    dragmode="select",
                    height=380,
                    margin={"l": 55, "r": 20, "t": 55, "b": 48},
                    uirevision=f"{tab_id}:{blk.block_id}",
                )
                blk.last_summary = f"{dmode}: {col}"
                tab.block_results[blk.block_id] = BlockExecutionResult(
                    figure=fig,
                    summary_text="Drag horizontally (Box Select) to stage a 1D cut or fit range.",
                    metadata={"run_name": rn if dmode != "multi_hist" else "__ALL__", "x_column": col},
                )

            elif btype == "scatter_view":
                in_feats = scoped_val
                smode = p.get("scatter_mode") or "multi_scatter"
                xc = p.get("x_column") or "peak_amplitude_v"
                yc = p.get("y_column") or "area_vs"
                rn = _pick_run(in_feats, p.get("run_name"))

                if smode == "multi_scatter":
                    fig = pl.plot_multi_run_scatter(in_feats, x_column=xc, y_column=yc)
                else:
                    tab.resolved_scopes[blk.block_id] = (f"SINGLE RUN: {rn}", [rn])
                    fig = pl.plot_metric_scatter(
                        in_feats[rn], x_column=xc, y_column=yc, mode="density" if smode == "density" else "scatter"
                    )

                fig.update_layout(
                    dragmode="select",
                    height=380,
                    margin={"l": 60, "r": 20, "t": 55, "b": 48},
                    uirevision=f"{tab_id}:{blk.block_id}",
                )
                blk.last_summary = f"{yc} vs {xc}"
                tab.block_results[blk.block_id] = BlockExecutionResult(
                    figure=fig,
                    summary_text="Drag a 2D Box Select on this scatter to stage a 2D selection cut.",
                    metadata={"run_name": rn if smode != "multi_scatter" else "__ALL__", "x_column": xc, "y_column": yc},
                )

            # ---------------- Fitting & Calibration ----------------
            elif btype == "curve_fit":
                model_choice = p.get("model_choice") or "gaussian"
                fmin, fmax = _opt_float(p.get("fit_min")), _opt_float(p.get("fit_max"))
                fit_range = (fmin, fmax) if (fmin is not None and fmax is not None) else None

                if in_var.kind == "features":
                    rn = _pick_run(in_var.value, p.get("run_name"))
                    tab.resolved_scopes[blk.block_id] = (f"SINGLE RUN: {rn}", [rn])
                    col = p.get("metric") or "area_vs"
                    hist = pl.compute_feature_histogram(in_var.value[rn], col, bins=max(10, int(p.get("bins") or 120)))
                    if model_choice == "gaussian":
                        fit_res = pl.fit_gaussian_peak(hist, fit_range=fit_range, with_linear_background=False)
                    elif model_choice == "gaussian_linear":
                        fit_res = pl.fit_gaussian_peak(hist, fit_range=fit_range, with_linear_background=True)
                    elif model_choice == "multi_gaussian":
                        fit_res = pl.fit_multi_gaussian_peaks(hist, num_peaks=max(2, int(p.get("num_peaks") or 4)), fit_range=fit_range)
                    elif model_choice == "custom":
                        fn, guess = _compile_custom_model(p.get("custom_code", ""), p.get("initial_guess", ""))
                        fit_res = pl.fit_histogram(hist, model_fn=fn, initial_guess=guess, fit_range=fit_range)
                    else:
                        raise ValueError(f"Model '{model_choice}' expects an AverageWaveform or RunCollection input.")
                    fig = pl.plot_histogram(hist, fit_result=fit_res, show_gaussian_components=(model_choice == "multi_gaussian"))
                else:
                    if in_var.kind == "average_waveforms":
                        rn = _pick_run(in_var.value, p.get("run_name"))
                        avg = in_var.value[rn]
                    else:
                        rn = _pick_run(in_var.value, p.get("run_name"))
                        avg = pl.compute_average_waveform(in_var.value[rn])
                    tab.resolved_scopes[blk.block_id] = (f"SINGLE RUN: {rn}", [rn])
                    avg_range = (_ns_to_s(fmin), _ns_to_s(fmax)) if (fmin is not None and fmax is not None) else None
                    t_sub, y_sub = avg.time_axis_s, avg.mean_voltage_v
                    if avg_range is not None:
                        m = (t_sub >= avg_range[0]) & (t_sub <= avg_range[1])
                        if np.any(m):
                            t_sub, y_sub = t_sub[m], y_sub[m]
                    amp_g = float(np.max(np.abs(y_sub))) if len(y_sub) else 0.01
                    span = max(float(t_sub[-1] - t_sub[0]) if len(t_sub) > 1 else 50e-9, 5e-9)

                    if model_choice == "exponential":
                        guess = _parse_guess(p.get("initial_guess", ""), {"amplitude": amp_g, "tau": span * 0.25, "offset": 0.0})
                        fit_res = pl.fit_average_waveform(
                            avg,
                            model_fn=pl.exponential_decay_model,
                            initial_guess=guess,
                            fit_range=avg_range,
                            bounds={"amplitude": (-np.inf, np.inf), "tau": (1e-12, 1.0), "offset": (-np.inf, np.inf)},
                        )
                    elif model_choice == "double_exponential":
                        guess = _parse_guess(
                            p.get("initial_guess", ""),
                            {"amplitude_fast": amp_g * 0.7, "tau_fast": span * 0.12, "amplitude_slow": amp_g * 0.3, "tau_slow": span * 0.45, "offset": 0.0},
                        )
                        fit_res = pl.fit_average_waveform(
                            avg, model_fn=pl.double_exponential_decay_model, initial_guess=guess, fit_range=avg_range
                        )
                    elif model_choice == "custom":
                        fn, guess = _compile_custom_model(p.get("custom_code", ""), p.get("initial_guess", ""))
                        fit_res = pl.fit_average_waveform(avg, model_fn=fn, initial_guess=guess, fit_range=avg_range)
                    else:
                        raise ValueError(f"Model '{model_choice}' expects a FeatureCollection histogram input.")
                    fig = pl.plot_average_waveform(avg, fit_result=fit_res)

                fig.update_layout(height=380, margin={"l": 55, "r": 20, "t": 55, "b": 48}, uirevision=f"{tab_id}:{blk.block_id}")
                blk.last_summary = f"{model_choice} (R²={fit_res.r_squared:.4f})"
                produced_var = _store_var(session, tab, blk, "fit", fit_res)
                tab.block_results[blk.block_id] = BlockExecutionResult(
                    figure=fig, summary_text=fit_res.summary_text(), metadata={"fit_result": fit_res}
                )

            elif btype == "single_cell_calibration":
                col = p.get("metric") or "area_vs"
                n_bins = max(20, int(p.get("bins") or 120))
                mode = p.get("mode") or "peaks_linear"

                if mode == "average_waveform_integral":
                    runs_src = in_var.value if in_var.kind == "runs" else latest_runs
                    rn = _pick_run(runs_src, p.get("run_name"))
                    tab.resolved_scopes[blk.block_id] = (f"SINGLE RUN: {rn}", [rn])
                    ef = tab.find_first_block("extract_features")
                    gate = (
                        (_ns_to_s(ef.params.get("gate_start_ns")), _ns_to_s(ef.params.get("gate_end_ns")))
                        if ef
                        else None
                    )
                    calib = pl.calibrate_single_cell_from_area(
                        dataset=runs_src[rn], method="average_waveform_integral", integration_gate_s=gate
                    )
                    fig = pl.plot_average_waveform(pl.compute_average_waveform(runs_src[rn]), integration_gate_s=gate)
                else:
                    if in_var.kind != "features":
                        raise ValueError("Connect a FeatureCollection input for histogram-based Single-Cell Calibration.")
                    rn = _pick_run(in_var.value, p.get("run_name"))
                    tab.resolved_scopes[blk.block_id] = (f"SINGLE RUN: {rn}", [rn])
                    hist = pl.compute_feature_histogram(in_var.value[rn], col, bins=n_bins)
                    if mode in ("peaks_linear", "peaks_consecutive"):
                        centers_txt = str(p.get("peak_centers") or "").strip()
                        centers = [float(x.strip()) for x in centers_txt.split(",") if x.strip()] if centers_txt else None
                        est = "linear_regression" if mode == "peaks_linear" else "consecutive_mean"
                        calib = pl.calibrate_single_cell_from_peaks(
                            hist, peak_centers=centers, num_peaks=None if centers else max(2, int(p.get("num_peaks") or 4)), estimator=est
                        )
                    else:
                        calib = pl.calibrate_single_cell_from_area(
                            features=in_var.value[rn], metric_column=col, method=mode, bins=n_bins
                        )
                    fig = pl.plot_single_cell_calibration(hist, calib)

                fig.update_layout(height=380, margin={"l": 55, "r": 20, "t": 55, "b": 48}, uirevision=f"{tab_id}:{blk.block_id}")
                blk.last_summary = f"{blk.output_var}: {calib.single_cell_value:.4g} {calib.unit}"
                produced_var = _store_var(session, tab, blk, "calibration", calib)
                tab.block_results[blk.block_id] = BlockExecutionResult(
                    figure=fig, summary_text=calib.summary_text(), metadata={"calibration": calib}
                )

            elif btype == "light_yield":
                cname = str(p.get("calib_name") or "").strip()
                calib = _lookup_calibration_var(session, tab, cname).value
                in_feats = in_var.value
                rn = _pick_run(in_feats, p.get("run_name"))
                tab.resolved_scopes[blk.block_id] = (f"SINGLE RUN: {rn}", [rn])
                feat_target = in_feats[rn]
                if p.get("add_pe_column", True):
                    feat_target = pl.add_photoelectron_column(feat_target, calib)

                fmin, fmax = _opt_float(p.get("fit_min")), _opt_float(p.get("fit_max"))
                fit_range = (fmin, fmax) if (fmin is not None and fmax is not None) else None
                pde = _opt_float(p.get("pde")) if p.get("use_pde") else None

                ly, hist, fit_res = pl.compute_light_yield_from_photopeak(
                    feat_target,
                    single_cell_calibration=calib,
                    photopeak_fit_range=fit_range,
                    energy_kev=float(p.get("energy_kev") or 511.0),
                    with_linear_background=bool(p.get("with_linear_bg", True)),
                    bins=max(20, int(p.get("bins") or 120)),
                    photon_detection_efficiency=pde if (pde is not None and 0 < pde <= 1.0) else None,
                )
                fig = pl.plot_histogram(hist, fit_result=fit_res)
                fig.update_layout(height=380, margin={"l": 55, "r": 20, "t": 55, "b": 48}, uirevision=f"{tab_id}:{blk.block_id}")
                blk.last_summary = f"[WIP] {ly.photoelectrons:.1f} p.e."
                produced_var = _store_var(session, tab, blk, "light_yield", ly)
                tab.block_results[blk.block_id] = BlockExecutionResult(
                    figure=fig,
                    summary_text="[WIP — pending manual physics review]\n" + ly.summary_text(),
                    metadata={"light_yield": ly},
                )

            # Commit block cache entry on clean execution
            blk.cache_compute_key = compute_key
            blk.cache_output_var = produced_var
            blk.cache_scope = tab.resolved_scopes.get(blk.block_id)
            blk.cache_result = None if blk.has_range_picker else tab.block_results.get(blk.block_id)
            blk.cache_summary = blk.last_summary
            blk.cache_op_desc = blk.last_operation_desc

        except Exception as exc:
            blk.invalidate_cache()
            blk.last_error = str(exc)
            blk.last_summary = f"Error: {exc}"
            blk.last_operation_desc = f"Error: {exc}"
            if blk.produces_plot:
                tab.block_results[blk.block_id] = BlockExecutionResult(
                    figure=empty_figure(f"Block error: {exc}"), error=str(exc)
                )

    tab.last_processed_runs = latest_runs
    tab.last_features = latest_features


def _store_var(
    session: StudioSession,
    tab: AnalysisTab,
    blk: PipelineBlock,
    kind: str,
    value: Any,
) -> TabVariable | None:
    if not blk.output_var:
        return None
    var = build_tab_variable(
        name=blk.output_var,
        kind=kind,
        value=value,
        producer_tab_id=tab.tab_id,
        producer_block_id=blk.block_id,
        pinned=blk.pin_output,
        version_id=session.next_var_version(),
    )
    tab.variables[blk.output_var] = var
    if blk.pin_output:
        session.shared_artifacts[blk.output_var] = var
    return var


# ---------------------------------------------------------------------------
# Graphical Interaction Decoders (Zero Snap-Back via In-Place Shape Mutation!)
# ---------------------------------------------------------------------------

_LINE_KEY_RE = re.compile(r"^shapes\[(\d+)\]\.(x0|x1|y0|y1)$")


def parse_line_drag(
    tab: AnalysisTab,
    card_block_id: str,
    relayout_data: dict[str, Any] | None,
    is_picker: bool = False,
) -> PendingVisualEdit | None:
    """Decode dragged 1D vertical/horizontal line ``relayoutData`` and update cached figure in-place."""
    if not relayout_data or card_block_id not in tab.block_results:
        return None
    res = tab.block_results[card_block_id]
    bindings = res.picker_shape_bindings if is_picker else res.shape_bindings
    fig = res.picker_figure if is_picker else res.figure
    if not bindings or fig is None:
        return None

    changed: dict[int, dict[str, float]] = {}
    for key, val in relayout_data.items():
        m = _LINE_KEY_RE.match(key)
        if m and val is not None:
            changed.setdefault(int(m.group(1)), {})[m.group(2)] = float(val)
    if not changed:
        return None

    bmap = {b["shape_index"]: b for b in bindings}
    # Start from existing pending edit if present, else target block's committed params
    existing = tab.pending_edits.get(card_block_id)

    for shape_idx, coords in changed.items():
        if shape_idx not in bmap:
            continue
        b = bmap[shape_idx]
        target_blk = tab.get_block(b["target_block_id"])
        if target_blk is None:
            continue

        axis = b["axis"]
        ns_to_disp = float(b["ns_to_disp"])
        if existing and existing.payload.get("target_block_id") == target_blk.block_id and existing.payload.get("start_key") == b["start_key"]:
            cur_v0 = float(existing.payload["v0"])
            cur_v1 = float(existing.payload["v1"])
        else:
            cur_v0 = float(target_blk.params.get(b["start_key"], 0.0))
            cur_v1 = float(target_blk.params.get(b["end_key"], 0.0))

        if axis == "x":
            moved_disp = coords.get("x0", coords.get("x1"))
            if moved_disp is None:
                continue
            moved_val = moved_disp / ns_to_disp
            # Mutate cached figure shape in-place so the line NEVER snaps back on release!
            if shape_idx < len(fig.layout.shapes):
                fig.layout.shapes[shape_idx].x0 = moved_disp
                fig.layout.shapes[shape_idx].x1 = moved_disp
        else:
            moved_disp = coords.get("y0", coords.get("y1"))
            if moved_disp is None:
                continue
            moved_val = moved_disp
            if shape_idx < len(fig.layout.shapes):
                fig.layout.shapes[shape_idx].y0 = moved_disp
                fig.layout.shapes[shape_idx].y1 = moved_disp

        new_v0 = moved_val if b["bound_role"] == "start" else cur_v0
        new_v1 = moved_val if b["bound_role"] == "end" else cur_v1
        lo, hi = sorted((new_v0, new_v1))
        unit = "ns" if axis == "x" else "V"

        return PendingVisualEdit(
            card_block_id=card_block_id,
            kind="line_range_x" if axis == "x" else "line_range_y",
            summary=f"{b['kind_label']} → [{lo:.3g}, {hi:.3g}] {unit}",
            payload={
                "target_block_id": target_blk.block_id,
                "kind_label": b["kind_label"],
                "start_key": b["start_key"],
                "end_key": b["end_key"],
                "v0": lo,
                "v1": hi,
            },
        )
    return None


def parse_plot_box_selection(
    tab: AnalysisTab,
    card_block_id: str,
    selected_data: dict[str, Any] | None,
) -> PendingVisualEdit | None:
    """Decode Plotly Box/X-Select ``selectedData`` on Histogram or 2D Scatter."""
    if not selected_data or "range" not in selected_data:
        return None
    src_blk = tab.get_block(card_block_id)
    res = tab.block_results.get(card_block_id)
    if src_blk is None or res is None:
        return None

    rng = selected_data["range"]
    xr = rng.get("x")
    yr = rng.get("y")
    if not xr or len(xr) != 2:
        return None
    x0, x1 = sorted((float(xr[0]), float(xr[1])))

    if src_blk.block_type == "scatter_view" and yr and len(yr) == 2:
        y0, y1 = sorted((float(yr[0]), float(yr[1])))
        xc = res.metadata.get("x_column", "peak_amplitude_v")
        yc = res.metadata.get("y_column", "area_vs")
        return PendingVisualEdit(
            card_block_id=card_block_id,
            kind="selection_2d",
            summary=f"2D Cut: {xc} [{x0:.3g}, {x1:.3g}] & {yc} [{y0:.3g}, {y1:.3g}]",
            payload={
                "x_column": xc,
                "y_column": yc,
                "x_min": x0,
                "x_max": x1,
                "y_min": y0,
                "y_max": y1,
                "run_name": res.metadata.get("run_name", "__ALL__"),
                "default_action": "cut",
            },
        )

    if src_blk.block_type == "histogram_view":
        xc = res.metadata.get("x_column", "area_vs")
        return PendingVisualEdit(
            card_block_id=card_block_id,
            kind="selection_1d",
            summary=f"1D Range on {xc}: [{x0:.3g}, {x1:.3g}]",
            payload={
                "x_column": xc,
                "x_min": x0,
                "x_max": x1,
                "run_name": res.metadata.get("run_name", "__ALL__"),
                "default_action": "cut",
            },
        )
    return None
