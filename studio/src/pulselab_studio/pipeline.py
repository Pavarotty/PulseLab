"""Explicit Input->Operation->Output pipeline execution engine for PulseLab Studio v3.0.

Supports:
- Per-block incremental caching (0 ms recompute on cache hits)
- Unified adaptive Visual Cut (runs, features + synced masked runs, average_waveforms) with empty-run omission
- Multi-input Batch/Single Fit Function with all pulselab core models & optional per-run fit ranges
- Versatile Output cell (Numeric Table, XY Trend Plot with error bars/dual-Y, Multi-Variable Overlay)
- Section / Note separator cells
- Single-source-of-truth foolproof Settings status computation
"""

from __future__ import annotations

import fnmatch
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.signal import find_peaks

import pulselab as pl
from pulselab.analysis.histograms import DEFAULT_FEATURE_UNITS
from pulselab.codegen.naming import slugify_identifier
from pulselab_studio.models import (
    AnalysisTab,
    BlockExecutionResult,
    PendingVisualEdit,
    PipelineBlock,
    StudioSession,
    TabVariable,
)
from pulselab_studio.output_builder import (
    apply_output_plot_styling,
    render_output_overlay,
    sample_palette_colors,
)

# ---------------------------------------------------------------------------
# Basic Helpers
# ---------------------------------------------------------------------------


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
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _time_scale(time_unit: str) -> float:
    return 1e9 if time_unit == "ns" else 1e6 if time_unit == "us" else 1.0


def _pick_run(collection: Any, requested: str | None) -> str:
    if requested and requested in collection:
        return requested
    return collection.names[0] if hasattr(collection, "names") else next(iter(collection.keys()))


def _parse_guess(text: str, default: dict[str, float]) -> dict[str, float]:
    if not text or not text.strip():
        return dict(default)
    parsed = dict(default)
    for pair in text.split(","):
        if "=" in pair:
            k, v = pair.split("=", 1)
            k_s = k.strip()
            if k_s:
                parsed[k_s] = float(v.strip())
    return parsed


def _parse_bounds(text: str, default: dict[str, tuple[float, float]]) -> dict[str, tuple[float, float]]:
    parsed = dict(default)
    if not text or not text.strip():
        return parsed
    for item in text.split(","):
        if "=" not in item:
            continue
        k, rng = item.split("=", 1)
        k_s = k.strip()
        if ":" in rng:
            lo_s, hi_s = rng.split(":", 1)
            lo = -np.inf if lo_s.strip() in ("", "-inf", "-∞") else float(lo_s.strip())
            hi = np.inf if hi_s.strip() in ("", "inf", "+inf", "∞") else float(hi_s.strip())
            parsed[k_s] = (lo, hi)
    return parsed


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
        return tuple((k, _canonical_key(v)) for k, v in sorted(obj.items()) if not str(k).startswith("_"))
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


def resolve_visual_cut_mode(in_kind: str, raw_mode: str | None) -> str:
    """Resolve effective Visual Cut mode adapted to input variable kind."""
    if in_kind == "runs":
        if raw_mode in ("peak", "trigger", "stay_inside"):
            return raw_mode
        if raw_mode in ("y_range", "box_2d"):
            return "stay_inside"
        return "peak"
    if in_kind == "average_waveforms":
        if raw_mode in ("peak", "trigger", "stay_inside", "crop"):
            return raw_mode
        if raw_mode == "slice_curve":
            return "crop"
        return "peak"
    # features
    return raw_mode if raw_mode in ("in_region", "trigger_run") else "in_region"


def resolve_visual_cut_axes(raw_axes: str | None, legacy_cut_mode: str | None = None) -> str:
    """Resolve active feature cut axes: '1d_x' | '1d_y' | '2d_box'."""
    if raw_axes in ("1d_x", "1d_y", "2d_box"):
        return raw_axes
    if legacy_cut_mode in ("1d_x", "1d_y", "2d_box"):
        return legacy_cut_mode
    return "1d_x"


# ---------------------------------------------------------------------------
# Foolproof Settings Status Computer (Single Source of Truth!)
# ---------------------------------------------------------------------------


def _values_equal(a: Any, b: Any) -> bool:
    if a is None and b is None:
        return True
    if isinstance(a, str) and a.strip() == "" and b is None:
        return True
    if isinstance(b, str) and b.strip() == "" and a is None:
        return True
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        return math.isclose(float(a), float(b), rel_tol=1e-5, abs_tol=1e-12)
    try:
        fa, fb = float(a), float(b)
        if not isinstance(a, bool) and not isinstance(b, bool):
            return math.isclose(fa, fb, rel_tol=1e-5, abs_tol=1e-12)
    except (TypeError, ValueError):
        pass
    return str(a if a is not None else "") == str(b if b is not None else "")


def compute_settings_status(
    tab: AnalysisTab,
    blk: PipelineBlock | None,
    draft_controls: list[tuple[str, Any]] | None = None,
) -> tuple[str, str, str]:
    """Compute the exact, foolproof Settings indicator state ``(state, color, message)``.

    States:
    - ``("error", "red", "Error: ...")`` when ``blk.last_error`` is set.
    - ``("dirty", "orange", "Unapplied changes")`` when any control differs from committed ``blk.params``
      or when a pending visual edit targets ``blk``.
    - ``("synced", "teal", "All settings applied")`` otherwise.
    """
    if blk is None:
        return ("idle", "gray", "No block selected")

    if blk.last_error:
        short = blk.last_error if len(blk.last_error) <= 90 else blk.last_error[:87] + "…"
        return ("error", "red", f"Error: {short}")

    # Check pending visual drags targeting this block
    for cid, edit in tab.pending_edits.items():
        if cid == blk.block_id or edit.payload.get("target_block_id") == blk.block_id:
            return ("dirty", "orange", "Unapplied visual edit on plot")

    if blk.block_type == "merge_runs" and blk.params.get("_groups_pending_review"):
        return ("dirty", "orange", "Review merge groups & click Apply Settings")

    # Compare every deferred draft control against committed blk.params
    if draft_controls:
        p = blk.params
        for key, draft_val in draft_controls:
            if key.startswith("range:") and isinstance(draft_val, (list, tuple)) and len(draft_val) == 2:
                _, k0, k1 = key.split(":", 2)
                if not _values_equal(draft_val[0], p.get(k0)) or not _values_equal(draft_val[1], p.get(k1)):
                    return ("dirty", "orange", "Unapplied settings")
            elif key.startswith("per_run_fit:"):
                _, bound_role, rn = key.split(":", 2)
                rr = (p.get("run_ranges") or {}).get(rn)
                cur = rr[0] if (rr and bound_role == "min") else (rr[1] if (rr and bound_role == "max") else None)
                if not _values_equal(draft_val, cur):
                    return ("dirty", "orange", "Unapplied settings")
            elif key.startswith("mgrp_name:") or key.startswith("mgrp_runs:"):
                prefix, gid = key.split(":", 1)
                grp = next((g for g in (p.get("merge_groups") or []) if str(g.get("id")) == gid), None)
                if grp is None:
                    return ("dirty", "orange", "Unapplied settings")
                if prefix == "mgrp_name":
                    if not _values_equal(draft_val, grp.get("output_name")):
                        return ("dirty", "orange", "Unapplied settings")
                else:
                    cur_runs = list(grp.get("source_runs") or [])
                    d_runs = list(draft_val) if isinstance(draft_val, (list, tuple)) else []
                    if d_runs != cur_runs:
                        return ("dirty", "orange", "Unapplied settings")
            else:
                if not _values_equal(draft_val, p.get(key)):
                    return ("dirty", "orange", "Unapplied settings")

    return ("synced", "teal", "All settings applied")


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
                if not prev.enabled or prev.block_type == "section_note":
                    continue
                if prev.has_range_picker:
                    if prev.block_id in affected:
                        return True
                    break
                if prev.produces_plot or prev.output_kind in ("runs", "auto"):
                    break
    return False


# ---------------------------------------------------------------------------
# Tabular Variable Summaries (for the Right 'Variables' Inspector)
# ---------------------------------------------------------------------------


def ensure_variable_table(session: StudioSession, var: TabVariable) -> TabVariable:
    """Populate tabular rows lazily for heavy variables so normal editing pays 0 ms."""
    if var.table_built or var.is_preview or var.value is None:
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


_META_AXIS_LABELS: dict[str, str] = {
    "temperature_c": "Temperature [°C]",
    "temperature_k": "Temperature [K]",
    "resistance_ohm": "Resistance [Ω]",
    "voltage_v": "Bias Voltage [V]",
    "energy_kev": "Energy [keV]",
    "freq_mhz": "Frequency [MHz]",
    "run_index": "Run Index",
    "run_name": "Run",
    "photoelectrons": "Photoelectrons [p.e.]",
    "light_yield_pe_per_mev": "Light Yield [p.e./MeV]",
    "eff_width_s": "Effective Width [s]",
}


def fmt_p_value(p_val: float | None) -> str:
    """Format chi-square goodness-of-fit p-value compactly."""
    if p_val is None or not math.isfinite(p_val):
        return "—"
    if 0.0 < p_val < 1e-4:
        return f"{p_val:.2e}"
    return f"{p_val:.4f}"


def pretty_axis_label(col_name: str, column_labels: dict[str, str] | None = None) -> str:
    """Resolve a human-readable plot axis title (never raw 'x') from metadata or standard units."""
    if column_labels and col_name in column_labels and str(column_labels[col_name]).strip():
        return str(column_labels[col_name]).strip()
    if col_name in _META_AXIS_LABELS:
        return _META_AXIS_LABELS[col_name]
    if col_name in DEFAULT_FEATURE_UNITS:
        unit = DEFAULT_FEATURE_UNITS[col_name]
        base = col_name
        for suf in ("_vs", "_v", "_s", "_c"):
            if base.endswith(suf) and len(base) > len(suf):
                base = base[: -len(suf)]
                break
        pretty = base.replace("_", " ").strip().title()
        return f"{pretty} [{unit}]" if unit else pretty
    if "__" in col_name:
        parts = col_name.split("__", 1)
        return f"{parts[0]} · {parts[1].replace('_', ' ')}"
    return col_name.replace("_", " ").strip().title()


def _fit_gof_tag(fr: pl.FitResult) -> str:
    if fr.p_value is not None and math.isfinite(fr.p_value):
        return f"p={fmt_p_value(fr.p_value)}"
    if fr.reduced_chi2 is not None and math.isfinite(fr.reduced_chi2):
        return f"χ²/ndf={fr.reduced_chi2:.2f}"
    return fr.model_name


def _df_to_table_rows(df: pd.DataFrame, max_rows: int = 200) -> tuple[list[str], list[list[Any]]]:
    head = [str(c) for c in df.columns]
    rows: list[list[Any]] = []
    for _, r in df.head(max_rows).iterrows():
        rows.append(
            [
                f"{v:.5g}" if isinstance(v, (float, np.floating)) and math.isfinite(v) else ("—" if pd.isna(v) else str(v))
                for v in r.tolist()
            ]
        )
    return head, rows


def _fit_collection_table(fits: dict[str, pl.FitResult]) -> tuple[list[str], list[list[Any]]]:
    if not fits:
        return [], []
    first = next(iter(fits.values()))
    pnames = list(first.parameter_names)
    head = ["Run"] + [f"{pn} (± err)" for pn in pnames] + ["p-value", "χ²/ndf"]
    rows: list[list[Any]] = []
    for rn, fr in fits.items():
        row = [rn]
        for pn in pnames:
            val = fr.parameters.get(pn, float("nan"))
            err = fr.uncertainties.get(pn, float("nan"))
            row.append(f"{val:.5g} ± {err:.3g}" if math.isfinite(err) else f"{val:.5g}")
        row.append(fmt_p_value(fr.p_value))
        row.append(f"{fr.reduced_chi2:.3f}" if fr.reduced_chi2 is not None else "—")
        rows.append(row)
    return head, rows


def build_tab_variable(
    name: str,
    kind: str,
    value: Any,
    producer_tab_id: str,
    producer_block_id: str | None = None,
    pinned: bool = False,
    version_id: int = 0,
    metadata: dict[str, Any] | None = None,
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
                    f"{float(np.max(avg.mean_voltage_v)):.4g}" if len(avg.mean_voltage_v) else "—",
                    f"{float(np.min(avg.mean_voltage_v)):.4g}" if len(avg.mean_voltage_v) else "—",
                    f"{float(np.mean(avg.sem_voltage_v)):.3g}" if len(avg.sem_voltage_v) else "—",
                ]
            )
        summary = f"AverageWaveformMap ({len(avgs)} run(s))"

    elif kind == "fit":
        fit_res: pl.FitResult = value
        head = ["Parameter", "Value", "± Uncertainty"]
        for pname in fit_res.parameter_names:
            rows.append([pname, f"{fit_res.parameters[pname]:.6g}", f"{fit_res.uncertainties[pname]:.3g}"])
        rows.append(["p-value", fmt_p_value(fit_res.p_value), "—"])
        if fit_res.reduced_chi2 is not None:
            rows.append(["χ² / ndf", f"{fit_res.reduced_chi2:.3f}", f"({fit_res.chi2:.1f}/{fit_res.ndf})"])
        summary = f"FitResult ({fit_res.model_name}, {_fit_gof_tag(fit_res)})"

    elif kind == "fit_collection":
        fits: dict[str, pl.FitResult] = value
        head, rows = _fit_collection_table(fits)
        model_n = next(iter(fits.values())).model_name if fits else "fit"
        summary = f"FitCollection ({len(fits)} run(s), {model_n})"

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

    elif kind == "calibration_collection":
        calibs: dict[str, pl.SingleCellCalibration] = value
        head = ["Run", "1-Cell Value", "± Err", "Pedestal", "± Err", "Method"]
        unit = ""
        for rn, cal in calibs.items():
            unit = cal.unit or unit
            rows.append(
                [
                    rn,
                    f"{cal.single_cell_value:.6g}",
                    f"{cal.single_cell_uncertainty:.3g}",
                    f"{cal.pedestal_offset:.5g}",
                    f"{cal.pedestal_uncertainty:.3g}",
                    cal.method,
                ]
            )
        summary = f"SingleCellCalibrationCollection ({len(calibs)} run(s){f', {unit}' if unit else ''})"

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

    elif kind == "light_yield_collection":
        lys: dict[str, pl.LightYieldResult] = value
        head = ["Run", "Photoelectrons", "± Err", "LY [p.e./MeV]", "± Err", "Intrinsic [ph/MeV]", "± Err"]
        for rn, ly in lys.items():
            rows.append(
                [
                    rn,
                    f"{ly.photoelectrons:.2f}",
                    f"{ly.photoelectrons_uncertainty:.2f}",
                    f"{ly.light_yield_pe_per_mev:.1f}" if ly.light_yield_pe_per_mev is not None else "—",
                    f"{ly.light_yield_uncertainty_pe_per_mev or 0.0:.1f}" if ly.light_yield_pe_per_mev is not None else "—",
                    f"{ly.photons_per_mev:.1f}" if ly.photons_per_mev is not None else "—",
                    f"{ly.photons_per_mev_uncertainty or 0.0:.1f}" if ly.photons_per_mev is not None else "—",
                ]
            )
        summary = f"LightYieldCollection [WIP] ({len(lys)} run(s))"

    elif kind == "table":
        df: pd.DataFrame = value
        head = [str(c) for c in df.columns]
        for _, r in df.head(200).iterrows():
            rows.append(
                [
                    f"{v:.5g}" if isinstance(v, (float, np.floating)) and math.isfinite(v) else ("—" if pd.isna(v) else str(v))
                    for v in r.tolist()
                ]
            )
        summary = f"DataTable ({len(df)} row(s), {len(df.columns)} col(s))"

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
        metadata=dict(metadata or {}),
    )


# ---------------------------------------------------------------------------
# 1D Draggable Vertical & Horizontal Lines
# ---------------------------------------------------------------------------


def get_range_spec_for_block(blk: PipelineBlock, in_kind: str = "runs") -> dict[str, Any] | None:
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
            "unit": "ns",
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
            "unit": "ns",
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
                "unit": "ns",
            }
        return {
            "axis": "x",
            "start_key": "gate_start_ns",
            "end_key": "gate_end_ns",
            "label0": "Gate start",
            "label1": "Gate end",
            "color": "#059669",
            "kind_label": "Integration Gate",
            "unit": "ns",
        }
    if blk.block_type == "visual_cut":
        return None
    return None


def _attach_visual_cut_lines(
    fig: go.Figure,
    blk: PipelineBlock,
    in_kind: str,
    x_bounds: tuple[float, float] | None,
    y_bounds: tuple[float, float] | None,
    pending: PendingVisualEdit | None = None,
    time_unit: str = "ns",
) -> list[dict[str, Any]]:
    """Attach EXACTLY the enabled threshold lines (1, 2, 3, or 4) + translucent region shading!

    Guaranteed 1-to-1 sync with Settings switches: turning a switch off removes its line,
    turning it on shows its draggable line immediately (auto-seeded if value was None).
    """
    p = blk.params
    keep_inside = bool(p.get("keep_inside", True))
    faxes = resolve_visual_cut_axes(p.get("feature_axes"), p.get("cut_mode")) if in_kind == "features" else "2d_box"

    # Build active line descriptors: (param_key, axis_on_fig, label, color, unit, default_val, ns_to_disp)
    t_scale = 1e-9 * _time_scale(time_unit)
    x_lo_fb, x_hi_fb = x_bounds if x_bounds else (-100.0, 200.0)
    y_lo_fb, y_hi_fb = y_bounds if y_bounds else (-0.1, 0.2)
    x_span = max(x_hi_fb - x_lo_fb, 1e-15)
    y_span = max(y_hi_fb - y_lo_fb, 1e-15)

    # Check if pending drag overrides a single key or pair
    pend_overrides: dict[str, float] = {}
    if pending is not None and pending.payload.get("target_block_id") == blk.block_id:
        if pending.payload.get("single_key"):
            pend_overrides[str(pending.payload["single_key"])] = float(pending.payload["val"])
        elif pending.payload.get("start_key") and pending.payload.get("end_key"):
            pend_overrides[str(pending.payload["start_key"])] = float(pending.payload["v0"])
            pend_overrides[str(pending.payload["end_key"])] = float(pending.payload["v1"])

    specs: list[tuple[str, str, str, str, str, float, float]] = []
    if in_kind in ("runs", "average_waveforms"):
        if p.get("use_x_min"):
            specs.append(("x_min", "x", "T min", "#7c3aed", "ns", x_lo_fb + 0.15 * x_span, t_scale))
        if p.get("use_x_max"):
            specs.append(("x_max", "x", "T max", "#7c3aed", "ns", x_hi_fb - 0.15 * x_span, t_scale))
        if p.get("use_y_min"):
            specs.append(("y_min", "y", "V min", "#dc2626", "V", y_lo_fb + 0.20 * y_span, 1.0))
        if p.get("use_y_max"):
            specs.append(("y_max", "y", "V max", "#dc2626", "V", y_hi_fb - 0.15 * y_span, 1.0))
    else:
        if faxes == "1d_x":
            if p.get("use_x_min"):
                specs.append(("x_min", "x", "X min", "#ea580c", "", x_lo_fb + 0.15 * x_span, 1.0))
            if p.get("use_x_max"):
                specs.append(("x_max", "x", "X max", "#ea580c", "", x_hi_fb - 0.15 * x_span, 1.0))
        elif faxes == "1d_y":
            if p.get("use_y_min"):
                specs.append(("y_min", "x", "Y min", "#dc2626", "", x_lo_fb + 0.15 * x_span, 1.0))
            if p.get("use_y_max"):
                specs.append(("y_max", "x", "Y max", "#dc2626", "", x_hi_fb - 0.15 * x_span, 1.0))
        else:  # 2d_box
            if p.get("use_x_min"):
                specs.append(("x_min", "x", "X min", "#ea580c", "", x_lo_fb + 0.15 * x_span, 1.0))
            if p.get("use_x_max"):
                specs.append(("x_max", "x", "X max", "#ea580c", "", x_hi_fb - 0.15 * x_span, 1.0))
            if p.get("use_y_min"):
                specs.append(("y_min", "y", "Y min", "#dc2626", "", y_lo_fb + 0.15 * y_span, 1.0))
            if p.get("use_y_max"):
                specs.append(("y_max", "y", "Y max", "#dc2626", "", y_hi_fb - 0.15 * y_span, 1.0))

    if not specs:
        return []

    # Resolve coordinates (committed param -> pending override -> smart fallback seed)
    resolved: dict[str, float] = {}
    for pkey, _, _, _, _, default_v, _ in specs:
        if pkey in pend_overrides:
            resolved[pkey] = pend_overrides[pkey]
        else:
            raw = _opt_float(p.get(pkey))
            resolved[pkey] = raw if raw is not None else default_v

    # 1. Subtle non-editable shaded band showing the selected zone (layer="below" so lines drag freely!)
    shade_color = "rgba(16, 185, 129, 0.10)" if keep_inside else "rgba(239, 68, 68, 0.10)"
    x_specs = [s for s in specs if s[1] == "x"]
    y_specs = [s for s in specs if s[1] == "y"]
    if x_specs or y_specs:
        if x_specs:
            scale_x = x_specs[0][6]
            x_min_key = next((s[0] for s in x_specs if s[0].endswith("_min")), None)
            x_max_key = next((s[0] for s in x_specs if s[0].endswith("_max")), None)
            rx0 = (resolved[x_min_key] if x_min_key else x_lo_fb) * scale_x
            rx1 = (resolved[x_max_key] if x_max_key else x_hi_fb) * scale_x
            xref_s = "x"
        else:
            rx0, rx1, xref_s = 0.0, 1.0, "paper"

        if y_specs:
            y_min_key = next((s[0] for s in y_specs if s[0].endswith("_min")), None)
            y_max_key = next((s[0] for s in y_specs if s[0].endswith("_max")), None)
            ry0 = resolved[y_min_key] if y_min_key else y_lo_fb
            ry1 = resolved[y_max_key] if y_max_key else y_hi_fb
            yref_s = "y"
        else:
            ry0, ry1, yref_s = 0.0, 1.0, "paper"

        fig.add_shape(
            type="rect",
            xref=xref_s,
            yref=yref_s,
            x0=min(rx0, rx1),
            x1=max(rx0, rx1),
            y0=min(ry0, ry1),
            y1=max(ry0, ry1),
            fillcolor=shade_color,
            line={"width": 0},
            layer="below",
            editable=False,
        )

    # 2. Draggable 1D lines ONLY for enabled switches
    bindings: list[dict[str, Any]] = []
    for pkey, axis, lbl, color, unit, _, scale in specs:
        is_p = pkey in pend_overrides
        coord = resolved[pkey] * scale
        shape_idx = len(fig.layout.shapes or ())
        lstyle = {"color": color, "width": 2.4 if is_p else 2.0, "dash": "solid" if is_p else "dash"}
        tag = f"{lbl}*" if is_p else lbl
        tpos = "start" if pkey.endswith("_min") else "end"
        if axis == "x":
            fig.add_shape(
                type="line",
                xref="x",
                yref="paper",
                x0=coord,
                x1=coord,
                y0=0.0,
                y1=1.0,
                line=lstyle,
                editable=True,
                label={"text": tag, "textposition": tpos, "font": {"size": 10, "color": color}},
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
                line=lstyle,
                editable=True,
                label={"text": tag, "textposition": tpos, "font": {"size": 10, "color": color}},
            )
        bindings.append(
            {
                "shape_index": shape_idx,
                "target_block_id": blk.block_id,
                "axis": axis,
                "single_key": pkey,
                "start_key": "x_min" if pkey.startswith("x_") else "y_min",
                "end_key": "x_max" if pkey.startswith("x_") else "y_max",
                "bound_role": "start" if pkey.endswith("_min") else "end",
                "ns_to_disp": scale,
                "kind_label": lbl,
                "unit": unit,
            }
        )
    return bindings


def attach_1d_draggable_lines(
    fig: go.Figure,
    blk: PipelineBlock,
    time_unit: str = "ns",
    pending: PendingVisualEdit | None = None,
    in_kind: str = "runs",
    fallback_bounds: tuple[float, float] | None = None,
) -> list[dict[str, Any]]:
    """Attach 2 draggable 1D vertical (X) or horizontal (Y) lines to ``fig``."""
    spec = get_range_spec_for_block(blk, in_kind=in_kind)
    if spec is None:
        return []

    axis = spec["axis"]
    s_key, e_key = spec["start_key"], spec["end_key"]
    v0 = _opt_float(blk.params.get(s_key))
    v1 = _opt_float(blk.params.get(e_key))
    is_pending = (
        pending is not None
        and pending.payload.get("target_block_id") == blk.block_id
        and pending.payload.get("start_key") == s_key
    )
    if is_pending:
        v0, v1 = float(pending.payload["v0"]), float(pending.payload["v1"])
    if (v0 is None or v1 is None) and fallback_bounds is not None:
        lo_fb, hi_fb = fallback_bounds
        span = max(hi_fb - lo_fb, 1e-12)
        if v0 is None:
            v0 = lo_fb + 0.1 * span
        if v1 is None:
            v1 = hi_fb - 0.1 * span
    if v0 is None or v1 is None:
        return []

    ns_to_disp = (1e-9 * _time_scale(time_unit)) if (axis == "x" and spec.get("unit") == "ns") else 1.0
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
                "unit": spec.get("unit", ""),
            }
        )
    return bindings


def _attach_fit_range_lines(
    fig: go.Figure,
    blk: PipelineBlock,
    x_lo: float,
    x_hi: float,
    disp_scale: float = 1.0,
    unit: str = "",
    per_run_key: str = "",
    pending: PendingVisualEdit | None = None,
) -> list[dict[str, Any]]:
    """Attach 2 draggable vertical fit-range lines directly onto a Fit Function plot."""
    v0, v1 = x_lo, x_hi
    is_pending = (
        pending is not None
        and pending.kind == "fit_range_drag"
        and pending.payload.get("target_block_id") == blk.block_id
        and str(pending.payload.get("per_run_key", "")) == per_run_key
    )
    if is_pending:
        v0, v1 = float(pending.payload["v0"]), float(pending.payload["v1"])
    d0, d1 = v0 * disp_scale, v1 * disp_scale
    base_idx = len(fig.layout.shapes or ())
    color = "#2563eb" if not per_run_key else "#9333ea"
    line_style = {"color": color, "width": 2.4 if is_pending else 1.8, "dash": "solid" if is_pending else "dot"}
    prefix = f"{per_run_key[:10]} " if per_run_key else "Fit "
    bindings: list[dict[str, Any]] = []
    for offset, (coord, role, lbl) in enumerate([(d0, "start", f"{prefix}min"), (d1, "end", f"{prefix}max")]):
        tag = f"{lbl}*" if is_pending else lbl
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
            label={"text": tag, "textposition": "start" if offset == 0 else "end", "font": {"size": 10, "color": color}},
        )
        bindings.append(
            {
                "shape_index": base_idx + offset,
                "target_block_id": blk.block_id,
                "axis": "x",
                "start_key": "fit_min",
                "end_key": "fit_max",
                "bound_role": role,
                "ns_to_disp": disp_scale,
                "kind_label": f"Fit Range ({per_run_key})" if per_run_key else "Fit Range",
                "unit": unit,
                "is_fit_range": True,
                "per_run_key": per_run_key,
            }
        )
    return bindings


def _find_adjacent_selected_range_block(tab: AnalysisTab, wfm_block_idx: int) -> PipelineBlock | None:
    """Hybrid rule: return immediately preceding range block ONLY if it is currently selected."""
    for idx in range(wfm_block_idx - 1, -1, -1):
        prev = tab.blocks[idx]
        if not prev.enabled or prev.block_type == "section_note":
            continue
        if prev.has_range_picker:
            return prev if tab.selected_block_id == prev.block_id else None
        if prev.produces_plot or prev.output_kind in ("runs", "auto"):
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

    for var in reversed(list(available_vars.values())):
        if var.kind in allowed:
            return var

    raise ValueError(
        f"No upstream variable of type {sorted(allowed)} available for '{blk.label}'. "
        "Add the required upstream block first."
    )


def _lookup_calibration_var(session: StudioSession, tab: AnalysisTab, calib_name: str) -> TabVariable:
    calib_kinds = ("calibration", "calibration_collection")
    if calib_name in tab.variables and tab.variables[calib_name].kind in calib_kinds:
        return tab.variables[calib_name]
    if calib_name in session.shared_artifacts and session.shared_artifacts[calib_name].kind in calib_kinds:
        return session.shared_artifacts[calib_name]
    raise ValueError(
        f"Calibration '{calib_name or '(none)'}' not found. Run a 'Single-Cell Calibration' block first."
    )


def _strip_sc_token(run_name: str) -> str:
    tokens = [tok for tok in run_name.split("_") if tok and tok.upper() != "SC"]
    return "_".join(tokens).lower()


def _resolve_calib_for_run(
    session: StudioSession,
    calib_var: TabVariable,
    run_name: str,
) -> tuple[pl.SingleCellCalibration, str]:
    """Pair a signal run with either a single 1 p.e. calibration or the best-matching run in a batch calibration."""
    if calib_var.kind == "calibration":
        return calib_var.value, str(calib_var.metadata.get("run_name") or calib_var.name)

    calibs: dict[str, pl.SingleCellCalibration] = calib_var.value
    if not calibs:
        raise ValueError(f"Calibration collection '{calib_var.name}' is empty.")
    if run_name in calibs:
        return calibs[run_name], run_name

    # 1. Match normalized stem without _SC token
    norm_target = _strip_sc_token(run_name)
    for cname, cal in calibs.items():
        if _strip_sc_token(cname) == norm_target:
            return cal, cname

    # 2. Match by closest physical metadata (temperature / resistance / voltage)
    rmeta = session.run_metadata.get(run_name, {})
    for key in ("temperature_c", "temperature_k", "resistance_ohm", "voltage_v"):
        rval = _opt_float(rmeta.get(key))
        if rval is None:
            continue
        scored: list[tuple[float, str, pl.SingleCellCalibration]] = []
        for cname, cal in calibs.items():
            cval = _opt_float(session.run_metadata.get(cname, {}).get(key))
            if cval is not None:
                scored.append((abs(cval - rval), cname, cal))
        if scored:
            scored.sort(key=lambda item: item[0])
            return scored[0][2], scored[0][1]

    # 3. Single-entry or deterministic first-entry fallback
    first_name = next(iter(calibs))
    return calibs[first_name], first_name


def _pending_sig(edit: PendingVisualEdit | None) -> Any:
    if edit is None:
        return None
    return (edit.kind, _canonical_key(edit.payload))


# ---------------------------------------------------------------------------
# Universal Core Model Fitting Engine (ALL Core Models x ANY 1D/XY Input!)
# ---------------------------------------------------------------------------

FIT_MODEL_OPTIONS: list[dict[str, str]] = [
    {"value": "linear", "label": "Linear (slope·x + intercept)"},
    {"value": "gaussian", "label": "Gaussian peak"},
    {"value": "gaussian_linear", "label": "Gaussian + linear background"},
    {"value": "gaussian_exp", "label": "Gaussian + exponential background"},
    {"value": "multi_gaussian", "label": "Multi-Gaussian peaks"},
    {"value": "exponential", "label": "Exponential decay (A·e^(-x/τ) + offset)"},
    {"value": "double_exponential", "label": "Double exponential decay (fast + slow)"},
    {"value": "custom", "label": "Custom Python function (fit_function)"},
]


def _auto_guess_and_bounds(
    x: np.ndarray,
    y: np.ndarray,
    model_choice: str,
    num_peaks: int = 4,
    with_linear_bg: bool = False,
) -> tuple[Any, dict[str, float], dict[str, tuple[float, float]], tuple[str, ...] | None, str]:
    """Build (model_fn, p0_dict, bounds_dict, param_names, model_name) with robust physical auto-guesses."""
    order = np.argsort(x)
    xs = x[order]
    ys = y[order]
    x_min, x_max = float(xs[0]), float(xs[-1])
    span = max(x_max - x_min, 1e-15)
    dx_med = float(np.median(np.diff(xs))) if len(xs) > 1 else span / 10.0
    dx_med = max(dx_med, span / max(len(xs), 10), 1e-15)

    if model_choice == "linear":
        if len(xs) >= 2 and span > 0:
            slope_g = float((ys[-1] - ys[0]) / span)
            intercept_g = float(np.mean(ys) - slope_g * np.mean(xs))
        else:
            slope_g, intercept_g = 0.0, float(np.mean(ys)) if len(ys) else 0.0
        return (
            pl.linear_model,
            {"slope": slope_g, "intercept": intercept_g},
            {"slope": (-np.inf, np.inf), "intercept": (-np.inf, np.inf)},
            ("slope", "intercept"),
            "linear",
        )

    if model_choice == "gaussian":
        peak_idx = int(np.argmax(ys))
        amp_g = float(ys[peak_idx])
        mean_g = float(xs[peak_idx])
        w = np.maximum(ys - float(np.min(ys)), 0.0)
        if np.sum(w) > 0:
            sigma_g = max(float(np.sqrt(np.average((xs - mean_g) ** 2, weights=w))) * 0.5, dx_med)
        else:
            sigma_g = max(span / 6.0, dx_med)
        return (
            pl.gaussian_model,
            {"amplitude": amp_g if amp_g != 0 else 1.0, "mean": mean_g, "sigma": sigma_g},
            {"amplitude": (-np.inf, np.inf), "mean": (x_min, x_max), "sigma": (dx_med * 0.1, span * 2.0)},
            ("amplitude", "mean", "sigma"),
            "gaussian",
        )

    if model_choice == "gaussian_linear":
        bg_slope_g = float((ys[-1] - ys[0]) / span) if span > 0 else 0.0
        bg_int_g = float(ys[0] - bg_slope_g * xs[0])
        resid = ys - (bg_slope_g * xs + bg_int_g)
        peak_idx = int(np.argmax(resid))
        amp_g = float(max(resid[peak_idx], abs(float(np.max(ys) - np.min(ys))) * 0.25, 1e-12))
        mean_g = float(xs[peak_idx])
        sigma_g = max(span / 8.0, dx_med)
        return (
            pl.gaussian_plus_linear_model,
            {
                "amplitude": amp_g,
                "mean": mean_g,
                "sigma": sigma_g,
                "background_slope": bg_slope_g,
                "background_intercept": bg_int_g,
            },
            {
                "amplitude": (-np.inf, np.inf),
                "mean": (x_min, x_max),
                "sigma": (dx_med * 0.1, span * 2.0),
                "background_slope": (-np.inf, np.inf),
                "background_intercept": (-np.inf, np.inf),
            },
            ("amplitude", "mean", "sigma", "background_slope", "background_intercept"),
            "gaussian_plus_linear",
        )

    if model_choice == "gaussian_exp":
        y_lo = max(float(np.median(ys[: max(1, len(ys) // 6)])), 0.1)
        y_hi = max(float(np.median(ys[-max(1, len(ys) // 6) :])), 0.1)
        rate_g = float(np.clip(math.log(y_lo / y_hi) / span, -5.0 / span, 10.0 / span))
        bg_amp_g = max(float(y_lo * math.exp(float(np.clip(rate_g * xs[0], -30.0, 30.0)))), 1e-6)
        bg_est = bg_amp_g * np.exp(np.clip(-rate_g * xs, -30.0, 30.0))
        resid = ys - bg_est
        peak_idx = int(np.argmax(resid))
        amp_g = float(max(resid[peak_idx], abs(float(np.max(ys) - np.min(ys))) * 0.25, 1e-12))
        mean_g = float(xs[peak_idx])
        sigma_g = max(span / 8.0, dx_med)
        return (
            pl.gaussian_plus_exponential_model,
            {
                "amplitude": amp_g,
                "mean": mean_g,
                "sigma": sigma_g,
                "bg_amplitude": bg_amp_g,
                "bg_rate": rate_g,
            },
            {
                "amplitude": (0.0, np.inf),
                "mean": (x_min, x_max),
                "sigma": (dx_med * 0.1, span * 2.0),
                "bg_amplitude": (0.0, np.inf),
                "bg_rate": (-20.0 / span, 50.0 / span),
            },
            ("amplitude", "mean", "sigma", "bg_amplitude", "bg_rate"),
            "gaussian_plus_exponential",
        )

    if model_choice == "multi_gaussian":
        n_pk = max(2, int(num_peaks or 4))
        model_fn, param_names = pl.make_multi_gaussian_model(n_pk, with_linear_background=with_linear_bg)
        prom = max(float(np.max(ys) - np.min(ys)) * 0.05, 1e-12)
        pk_idx, props = find_peaks(ys, prominence=prom, distance=max(2, len(xs) // (n_pk * 4)))
        if len(pk_idx) >= n_pk:
            top = np.argsort(props["prominences"])[::-1][:n_pk]
            centers = sorted(float(xs[pk_idx[i]]) for i in top)
        elif len(pk_idx) > 0:
            centers = sorted(float(xs[i]) for i in pk_idx)
            # pad remaining evenly across span
            extra = np.linspace(x_min + 0.15 * span, x_max - 0.15 * span, n_pk)
            for c in extra:
                if len(centers) >= n_pk:
                    break
                centers.append(float(c))
            centers = sorted(centers[:n_pk])
        else:
            centers = [float(c) for c in np.linspace(x_min + 0.15 * span, x_max - 0.15 * span, n_pk)]

        spacing = float(np.median(np.diff(centers))) if len(centers) > 1 else span / max(n_pk, 2)
        sigma_g = max(spacing * 0.22, dx_med)
        half_s = max(spacing * 0.48, dx_med * 2.0)
        p0: dict[str, float] = {}
        bnds: dict[str, tuple[float, float]] = {}
        for k, center in enumerate(centers, start=1):
            ni = int(np.argmin(np.abs(xs - center)))
            amp_g = float(max(ys[ni], 1e-12))
            p0[f"amp_{k}"] = amp_g
            p0[f"mean_{k}"] = center
            p0[f"sigma_{k}"] = sigma_g
            bnds[f"amp_{k}"] = (0.0, np.inf)
            bnds[f"mean_{k}"] = (center - half_s, center + half_s)
            bnds[f"sigma_{k}"] = (dx_med * 0.15, max(spacing * 1.5, span))
        if with_linear_bg:
            p0["background_slope"] = 0.0
            p0["background_intercept"] = float(np.min(ys))
            bnds["background_slope"] = (-np.inf, np.inf)
            bnds["background_intercept"] = (-np.inf, np.inf)
        return model_fn, p0, bnds, param_names, model_fn.__name__

    if model_choice == "exponential":
        offset_g = float(np.median(ys[max(len(ys) - max(3, len(ys) // 6), 0) :]))
        tau_g = max(span * 0.30, dx_med)
        y_start = float(ys[0] - offset_g)
        if abs(y_start) < 1e-15:
            y_start = float(np.max(ys) - offset_g) or 1.0
        exponent = float(np.clip(xs[0] / tau_g, -50.0, 50.0))
        amp_g = float(y_start * math.exp(exponent))
        return (
            pl.exponential_decay_model,
            {"amplitude": amp_g, "tau": tau_g, "offset": offset_g},
            {"amplitude": (-np.inf, np.inf), "tau": (span * 1e-5, span * 1e4), "offset": (-np.inf, np.inf)},
            ("amplitude", "tau", "offset"),
            "exponential_decay",
        )

    if model_choice == "double_exponential":
        offset_g = float(np.median(ys[max(len(ys) - max(3, len(ys) // 6), 0) :]))
        tau_fast_g = max(span * 0.12, dx_med)
        tau_slow_g = max(span * 0.45, dx_med * 2.0)
        y_start = float(ys[0] - offset_g)
        if abs(y_start) < 1e-15:
            y_start = float(np.max(ys) - offset_g) or 1.0
        amp_f = float(0.7 * y_start * math.exp(float(np.clip(xs[0] / tau_fast_g, -50.0, 50.0))))
        amp_s = float(0.3 * y_start * math.exp(float(np.clip(xs[0] / tau_slow_g, -50.0, 50.0))))
        return (
            pl.double_exponential_decay_model,
            {
                "amplitude_fast": amp_f,
                "tau_fast": tau_fast_g,
                "amplitude_slow": amp_s,
                "tau_slow": tau_slow_g,
                "offset": offset_g,
            },
            {
                "amplitude_fast": (-np.inf, np.inf),
                "tau_fast": (span * 1e-5, span * 1e4),
                "amplitude_slow": (-np.inf, np.inf),
                "tau_slow": (span * 1e-5, span * 1e4),
                "offset": (-np.inf, np.inf),
            },
            ("amplitude_fast", "tau_fast", "amplitude_slow", "tau_slow", "offset"),
            "double_exponential_decay",
        )

    raise ValueError(f"Unsupported model choice '{model_choice}'.")


def _fit_1d_arrays(
    x: np.ndarray,
    y: np.ndarray,
    sigma: np.ndarray | None,
    p: dict[str, Any],
    fit_range: tuple[float, float] | None,
    histogram: pl.HistogramResult | None = None,
) -> pl.FitResult:
    """Fit any built-in core model or custom callable to 1D (x, y, sigma) arrays or a HistogramResult."""
    model_choice = p.get("model_choice") or "gaussian"
    auto_guess = bool(p.get("auto_guess", True))
    use_errors = bool(p.get("use_errors", True))
    guess_txt = str(p.get("initial_guess") or "")
    bounds_txt = str(p.get("bounds_text") or "")
    num_peaks = max(2, int(p.get("num_peaks") or 4))
    with_lin_bg = bool(p.get("with_linear_bg", False))

    if model_choice == "custom":
        fn, guess = _compile_custom_model(str(p.get("custom_code") or ""), guess_txt)
        bnds = _parse_bounds(bounds_txt, {})
        if histogram is not None:
            return pl.fit_histogram(
                histogram,
                model_fn=fn,
                initial_guess=guess,
                fit_range=fit_range,
                use_poisson_errors=use_errors,
                bounds=bnds if bnds else (-np.inf, np.inf),
            )
        return pl.fit_function(
            x=x,
            y=y,
            model_fn=fn,
            initial_guess=guess,
            sigma=sigma if use_errors else None,
            fit_range=fit_range,
            bounds=bnds if bnds else (-np.inf, np.inf),
        )

    # Fast dedicated wrappers for histogram Gaussian/Multi-Gaussian when no manual overrides are given
    if histogram is not None and auto_guess and not guess_txt.strip() and not bounds_txt.strip():
        if model_choice == "gaussian":
            return pl.fit_gaussian_peak(
                histogram, fit_range=fit_range, with_linear_background=False, use_poisson_errors=use_errors
            )
        if model_choice == "gaussian_linear":
            return pl.fit_gaussian_peak(
                histogram, fit_range=fit_range, with_linear_background=True, use_poisson_errors=use_errors
            )
        if model_choice == "gaussian_exp":
            return pl.fit_gaussian_peak(
                histogram, fit_range=fit_range, with_exponential_background=True, use_poisson_errors=use_errors
            )
        if model_choice == "multi_gaussian":
            return pl.fit_multi_gaussian_peaks(
                histogram,
                num_peaks=num_peaks,
                fit_range=fit_range,
                with_linear_background=with_lin_bg,
                use_poisson_errors=use_errors,
            )

    # Slice x, y to fit_range for auto-guess estimation
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    m = np.isfinite(x_arr) & np.isfinite(y_arr)
    if fit_range is not None:
        m &= (x_arr >= fit_range[0]) & (x_arr <= fit_range[1])
    if histogram is not None:
        m &= y_arr > 0
    if int(np.sum(m)) < 2:
        raise ValueError("Fit range contains too few valid points.")

    model_fn, auto_p0, auto_bnds, pnames, mname = _auto_guess_and_bounds(
        x_arr[m], y_arr[m], model_choice, num_peaks=num_peaks, with_linear_bg=with_lin_bg
    )
    if auto_guess:
        p0 = _parse_guess(guess_txt, auto_p0)
    else:
        p0 = _parse_guess(guess_txt, {})
        if not p0:
            raise ValueError("Auto initial guess is Off — enter 'param=val, ...' in Initial guess.")
    bnds = _parse_bounds(bounds_txt, auto_bnds if auto_guess else {})

    if histogram is not None:
        return pl.fit_histogram(
            histogram,
            model_fn=model_fn,
            initial_guess=p0,
            fit_range=fit_range,
            use_poisson_errors=use_errors,
            bounds=bnds if bnds else (-np.inf, np.inf),
            parameter_names=pnames,
            model_name=mname,
        )

    eff_sigma = sigma if (use_errors and sigma is not None and np.any(np.isfinite(sigma) & (sigma > 0))) else None
    if model_choice == "double_exponential" and auto_guess and bool(p.get("multi_start", True)) and not guess_txt.strip():
        candidates = [p0, *pl.estimate_double_exponential_guess(x_arr[m], y_arr[m])]
        best_res: pl.FitResult | None = None
        best_score = float("inf")
        last_exc: Exception | None = None
        for cand in candidates:
            try:
                cand_res = pl.fit_function(
                    x=x_arr,
                    y=y_arr,
                    model_fn=model_fn,
                    initial_guess=cand,
                    sigma=eff_sigma,
                    fit_range=fit_range,
                    bounds=bnds if bnds else (-np.inf, np.inf),
                    parameter_names=pnames,
                    model_name=mname,
                )
                score = cand_res.chi2 if (cand_res.chi2 is not None and math.isfinite(cand_res.chi2)) else float(np.sum(cand_res.residuals**2))
                if score < best_score:
                    best_score = score
                    best_res = cand_res
            except Exception as exc:
                last_exc = exc
        if best_res is not None:
            return best_res
        if last_exc is not None:
            raise last_exc

    return pl.fit_function(
        x=x_arr,
        y=y_arr,
        model_fn=model_fn,
        initial_guess=p0,
        sigma=eff_sigma,
        fit_range=fit_range,
        bounds=bnds if bnds else (-np.inf, np.inf),
        parameter_names=pnames,
        model_name=mname,
    )


# ---------------------------------------------------------------------------
# Adaptive Inline Visual Picker (for Baseline, Crop, Extract Features, & Visual Cut!)
# ---------------------------------------------------------------------------


def _infer_visual_cut_param_bounds(
    session: StudioSession,
    blk: PipelineBlock,
    in_var: TabVariable,
    scoped_val: Any,
) -> tuple[tuple[float, float] | None, tuple[float, float] | None]:
    """Return logical (x_bounds, y_bounds) for Visual Cut parameters (x=time_ns/x_col, y=voltage_v/y_col)."""
    if in_var.kind == "runs":
        runs_in: pl.RunCollection = scoped_val
        stats = [session.get_dataset_stats(ds) for ds in runs_in.values()]
        if stats:
            return (min(s[0] for s in stats), max(s[1] for s in stats)), (
                min(s[2] for s in stats),
                max(s[3] for s in stats),
            )
        return None, None
    if in_var.kind == "average_waveforms":
        avgs_in: dict[str, pl.AverageWaveform] = scoped_val
        all_t = [float(a.time_axis_s[0] * 1e9) for a in avgs_in.values() if len(a.time_axis_s)]
        all_t_hi = [float(a.time_axis_s[-1] * 1e9) for a in avgs_in.values() if len(a.time_axis_s)]
        all_v = [float(np.nanmin(a.mean_voltage_v)) for a in avgs_in.values() if len(a.mean_voltage_v)]
        all_v_hi = [float(np.nanmax(a.mean_voltage_v)) for a in avgs_in.values() if len(a.mean_voltage_v)]
        if all_t and all_v:
            return (min(all_t), max(all_t_hi)), (min(all_v), max(all_v_hi))
        return None, None
    if in_var.kind == "features":
        fc_in: pl.FeatureCollection = scoped_val
        xc = blk.params.get("x_column") or "area_vs"
        yc = blk.params.get("y_column") or "peak_amplitude_v"
        xb: tuple[float, float] | None = None
        yb: tuple[float, float] | None = None
        x_vals = [ft.column(xc, active_only=True) for ft in fc_in.values() if xc in ft.feature_columns and ft.num_active > 0]
        if x_vals:
            cx = np.concatenate(x_vals)
            cx = cx[np.isfinite(cx)]
            if len(cx):
                xb = (float(np.min(cx)), float(np.max(cx)))
        y_vals = [ft.column(yc, active_only=True) for ft in fc_in.values() if yc in ft.feature_columns and ft.num_active > 0]
        if y_vals:
            cy = np.concatenate(y_vals)
            cy = cy[np.isfinite(cy)]
            if len(cy):
                yb = (float(np.min(cy)), float(np.max(cy)))
        return xb, yb
    return None, None


def _build_picker_cached(
    session: StudioSession,
    tab: AnalysisTab,
    blk: PipelineBlock,
    in_var: TabVariable,
    scoped_val: Any,
    scoped_names: list[str],
) -> tuple[go.Figure | None, list[dict[str, Any]]]:
    """Build or reuse the inline range/cut picker figure independently of heavy compute cache."""
    if not (blk.has_range_picker and blk.show_inline_picker):
        blk.cache_picker_key = ("hidden",)
        blk.cache_picker_fig = None
        blk.cache_picker_bindings = []
        return None, []
    if blk.block_type == "extract_features" and in_var.kind not in ("runs", "average_waveforms"):
        blk.cache_picker_key = ("unsupported", in_var.kind)
        blk.cache_picker_fig = None
        blk.cache_picker_bindings = []
        return None, []

    spec = get_range_spec_for_block(blk, in_kind=in_var.kind)
    spec_vals = (
        (spec["start_key"], blk.params.get(spec["start_key"]), spec["end_key"], blk.params.get(spec["end_key"]))
        if spec
        else None
    )
    cut_extra = (
        (
            blk.params.get("cut_mode"),
            blk.params.get("feature_axes"),
            blk.params.get("x_column"),
            blk.params.get("y_column"),
            blk.params.get("keep_inside"),
            blk.params.get("use_x_min"),
            blk.params.get("use_x_max"),
            blk.params.get("use_y_min"),
            blk.params.get("use_y_max"),
            blk.params.get("x_min"),
            blk.params.get("x_max"),
            blk.params.get("y_min"),
            blk.params.get("y_max"),
        )
        if blk.block_type == "visual_cut"
        else None
    )
    pkey = (
        in_var.version_id,
        in_var.name,
        in_var.kind,
        tuple(scoped_names),
        blk.picker_run or "__COMPARE_AVG__",
        blk.active_range_target,
        tab.selection_reset_seq,
        _canonical_key(spec_vals),
        _canonical_key(cut_extra),
        _pending_sig(tab.pending_edits.get(blk.block_id)),
    )
    if blk.cache_picker_key == pkey and blk.cache_picker_fig is not None:
        return blk.cache_picker_fig, blk.cache_picker_bindings

    choice = blk.picker_run or "__COMPARE_AVG__"
    x_bounds: tuple[float, float] | None = None
    y_bounds: tuple[float, float] | None = None

    if in_var.kind == "runs":
        runs_in: pl.RunCollection = scoped_val
        if choice == "__COMPARE_AVG__" and len(runs_in) > 1:
            avgs_preview = {rn: _get_fast_preview_average(session, ds) for rn, ds in runs_in.items()}
            picker_fig = pl.plot_multi_run_average_waveforms(
                avgs_preview,
                time_unit="ns",
                title=f"Input '{in_var.name}' — Compare All ({len(runs_in)} runs avg)",
            )
            stats = [session.get_dataset_stats(ds) for ds in runs_in.values()]
        else:
            chosen_rn = choice if choice in runs_in else runs_in.names[0]
            picker_fig = pl.plot_waveforms_overlay(
                runs_in[chosen_rn],
                max_traces=20,
                time_unit="ns",
                show_legend=False,
                title=f"Input '{in_var.name}' ({chosen_rn})",
            )
            stats = [session.get_dataset_stats(runs_in[chosen_rn])]
        if stats:
            x_bounds = (min(s[0] for s in stats), max(s[1] for s in stats))
            y_bounds = (min(s[2] for s in stats), max(s[3] for s in stats))
        if blk.block_type == "visual_cut":
            picker_fig.update_layout(dragmode="select")

    elif in_var.kind == "average_waveforms":
        avgs_in: dict[str, pl.AverageWaveform] = scoped_val
        sub_avg = {choice: avgs_in[choice]} if (choice != "__COMPARE_AVG__" and choice in avgs_in) else avgs_in
        picker_fig = pl.plot_multi_run_average_waveforms(
            sub_avg,
            time_unit="ns",
            title=f"Input '{in_var.name}' (Average Waveforms)",
        )
        all_t = [float(a.time_axis_s[0] * 1e9) for a in sub_avg.values() if len(a.time_axis_s)]
        all_t_hi = [float(a.time_axis_s[-1] * 1e9) for a in sub_avg.values() if len(a.time_axis_s)]
        all_v = [float(np.nanmin(a.mean_voltage_v)) for a in sub_avg.values() if len(a.mean_voltage_v)]
        all_v_hi = [float(np.nanmax(a.mean_voltage_v)) for a in sub_avg.values() if len(a.mean_voltage_v)]
        if all_t and all_v:
            x_bounds = (min(all_t), max(all_t_hi))
            y_bounds = (min(all_v), max(all_v_hi))
        if blk.block_type == "visual_cut":
            picker_fig.update_layout(dragmode="select")

    elif in_var.kind == "features":
        fc_in: pl.FeatureCollection = scoped_val
        faxes = resolve_visual_cut_axes(blk.params.get("feature_axes"), blk.params.get("cut_mode"))
        xc = blk.params.get("x_column") or "area_vs"
        yc = blk.params.get("y_column") or "peak_amplitude_v"
        sub_fc = (
            pl.FeatureCollection({choice: fc_in[choice]})
            if (choice != "__COMPARE_AVG__" and choice in fc_in)
            else fc_in
        )
        if faxes == "2d_box":
            if len(sub_fc) == 1:
                rn0 = sub_fc.names[0]
                picker_fig = pl.plot_metric_scatter(sub_fc[rn0], x_column=xc, y_column=yc, max_points=6000)
            else:
                picker_fig = pl.plot_multi_run_scatter(sub_fc, x_column=xc, y_column=yc, max_points_per_run=2500)
            x_col_fb, y_col_fb = xc, yc
        else:
            hist_col = yc if faxes == "1d_y" else xc
            x_col_fb, y_col_fb = hist_col, None
            if len(sub_fc) == 1:
                rn0 = sub_fc.names[0]
                h = pl.compute_feature_histogram(sub_fc[rn0], hist_col, bins=80)
                picker_fig = pl.plot_histogram(h)
            else:
                hists = pl.compute_multi_run_histograms(sub_fc, hist_col, bins=80)
                picker_fig = pl.plot_multi_run_histograms(hists, normalize_area=True)

        x_vals = [ft.column(x_col_fb, active_only=True) for ft in sub_fc.values() if x_col_fb in ft.feature_columns and ft.num_active > 0]
        if x_vals:
            cat_x = np.concatenate(x_vals)
            cat_x = cat_x[np.isfinite(cat_x)]
            if len(cat_x):
                x_bounds = (float(np.min(cat_x)), float(np.max(cat_x)))
        if y_col_fb:
            y_vals = [ft.column(y_col_fb, active_only=True) for ft in sub_fc.values() if y_col_fb in ft.feature_columns and ft.num_active > 0]
            if y_vals:
                cat_y = np.concatenate(y_vals)
                cat_y = cat_y[np.isfinite(cat_y)]
                if len(cat_y):
                    y_bounds = (float(np.min(cat_y)), float(np.max(cat_y)))
        picker_fig.update_layout(dragmode="select")
    else:
        return None, []

    if blk.block_type == "visual_cut":
        picker_bindings = _attach_visual_cut_lines(
            picker_fig,
            blk,
            in_kind=in_var.kind,
            x_bounds=x_bounds,
            y_bounds=y_bounds,
            pending=tab.pending_edits.get(blk.block_id),
            time_unit="ns",
        )
    else:
        fb = x_bounds if (spec and spec["axis"] == "x") else y_bounds
        picker_bindings = attach_1d_draggable_lines(
            picker_fig,
            blk,
            time_unit="ns",
            pending=tab.pending_edits.get(blk.block_id),
            in_kind=in_var.kind,
            fallback_bounds=fb,
        )
    picker_fig.update_layout(
        height=280,
        margin={"l": 55, "r": 20, "t": 44, "b": 58},
        selections=[],
        uirevision=f"{tab.tab_id}:{blk.block_id}:picker:{tab.selection_reset_seq}",
    )
    blk.cache_picker_key = pkey
    blk.cache_picker_fig = picker_fig
    blk.cache_picker_bindings = picker_bindings
    return picker_fig, picker_bindings


# ---------------------------------------------------------------------------
# Output Cell Data Introspection & Builders
# ---------------------------------------------------------------------------


def collect_output_source_vars(
    session: StudioSession,
    tab: AnalysisTab,
    blk: PipelineBlock,
    available_vars: dict[str, TabVariable],
) -> list[TabVariable]:
    """Resolve the list of variables consumed by an Output cell."""
    selected = [str(v) for v in (blk.params.get("source_vars") or []) if v]
    found: list[TabVariable] = []
    seen: set[str] = set()
    for name in selected:
        var = available_vars.get(name) or session.shared_artifacts.get(name)
        if var is not None and name not in seen:
            found.append(var)
            seen.add(name)
    if found:
        return found

    if blk.input_var:
        var = available_vars.get(blk.input_var) or session.shared_artifacts.get(blk.input_var)
        if var is not None:
            return [var]

    # Auto-pick the most recent analysis result
    preferred_order = (
        "fit_collection",
        "fit",
        "light_yield_collection",
        "light_yield",
        "calibration_collection",
        "calibration",
        "table",
        "features",
        "average_waveforms",
        "runs",
    )
    for kind in preferred_order:
        for var in reversed(list(available_vars.values())):
            if var.kind == kind:
                return [var]
    return []


def extract_var_parameter_records(var: TabVariable) -> list[dict[str, Any]]:
    """Extract normalized per-row records ``{'row_key', 'run_name', 'params': {k: (val, err)}}`` from any variable."""
    if var.is_preview or var.value is None:
        return []
    records: list[dict[str, Any]] = []
    if var.kind == "fit":
        fr: pl.FitResult = var.value
        rn = str(var.metadata.get("run_name") or var.name)
        pmap: dict[str, tuple[float, float]] = {
            pn: (float(fr.parameters[pn]), float(fr.uncertainties.get(pn, np.nan))) for pn in fr.parameter_names
        }
        if fr.p_value is not None and math.isfinite(fr.p_value):
            pmap["p_value"] = (float(fr.p_value), float("nan"))
        if fr.reduced_chi2 is not None:
            pmap["reduced_chi2"] = (float(fr.reduced_chi2), float("nan"))
        records.append({"row_key": rn, "run_name": rn, "params": pmap})

    elif var.kind == "fit_collection":
        fits: dict[str, pl.FitResult] = var.value
        for rn, fr in fits.items():
            pmap = {
                pn: (float(fr.parameters[pn]), float(fr.uncertainties.get(pn, np.nan))) for pn in fr.parameter_names
            }
            if fr.p_value is not None and math.isfinite(fr.p_value):
                pmap["p_value"] = (float(fr.p_value), float("nan"))
            if fr.reduced_chi2 is not None:
                pmap["reduced_chi2"] = (float(fr.reduced_chi2), float("nan"))
            records.append({"row_key": rn, "run_name": rn, "params": pmap})

    elif var.kind == "calibration":
        c: pl.SingleCellCalibration = var.value
        rn = str(var.metadata.get("run_name") or var.name)
        records.append(
            {
                "row_key": rn,
                "run_name": rn,
                "params": {
                    "single_cell_value": (float(c.single_cell_value), float(c.single_cell_uncertainty)),
                    "pedestal_offset": (float(c.pedestal_offset), float(c.pedestal_uncertainty)),
                },
            }
        )

    elif var.kind == "calibration_collection":
        calibs: dict[str, pl.SingleCellCalibration] = var.value
        for rn, c in calibs.items():
            records.append(
                {
                    "row_key": rn,
                    "run_name": rn,
                    "params": {
                        "single_cell_value": (float(c.single_cell_value), float(c.single_cell_uncertainty)),
                        "pedestal_offset": (float(c.pedestal_offset), float(c.pedestal_uncertainty)),
                    },
                }
            )

    elif var.kind == "light_yield":
        ly: pl.LightYieldResult = var.value
        rn = ly.run_name or var.name
        pmap = {
            "total_signal": (float(ly.total_signal_value), float(ly.total_signal_uncertainty)),
            "photoelectrons": (float(ly.photoelectrons), float(ly.photoelectrons_uncertainty)),
        }
        if ly.light_yield_pe_per_mev is not None:
            pmap["light_yield_pe_per_mev"] = (
                float(ly.light_yield_pe_per_mev),
                float(ly.light_yield_uncertainty_pe_per_mev or np.nan),
            )
        if ly.photons_per_mev is not None:
            pmap["photons_per_mev"] = (
                float(ly.photons_per_mev),
                float(ly.photons_per_mev_uncertainty or np.nan),
            )
        records.append({"row_key": rn, "run_name": rn, "params": pmap})

    elif var.kind == "light_yield_collection":
        lys: dict[str, pl.LightYieldResult] = var.value
        for rn, ly in lys.items():
            pmap = {
                "total_signal": (float(ly.total_signal_value), float(ly.total_signal_uncertainty)),
                "photoelectrons": (float(ly.photoelectrons), float(ly.photoelectrons_uncertainty)),
            }
            if ly.light_yield_pe_per_mev is not None:
                pmap["light_yield_pe_per_mev"] = (
                    float(ly.light_yield_pe_per_mev),
                    float(ly.light_yield_uncertainty_pe_per_mev or np.nan),
                )
            if ly.photons_per_mev is not None:
                pmap["photons_per_mev"] = (
                    float(ly.photons_per_mev),
                    float(ly.photons_per_mev_uncertainty or np.nan),
                )
            records.append({"row_key": rn, "run_name": rn, "params": pmap})

    elif var.kind == "features":
        fc: pl.FeatureCollection = var.value
        for rn, ft in fc.items():
            pmap = {}
            for col in ft.feature_columns:
                vals = ft.column(col, active_only=True)
                vals = vals[np.isfinite(vals)]
                if len(vals) > 0:
                    mean_v = float(np.mean(vals))
                    std_v = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                    sem_v = std_v / math.sqrt(len(vals)) if len(vals) > 1 else 0.0
                    pmap[f"{col}_mean"] = (mean_v, sem_v)
                    pmap[f"{col}_std"] = (std_v, float("nan"))
            records.append({"row_key": rn, "run_name": rn, "params": pmap})

    elif var.kind == "average_waveforms":
        avgs: dict[str, pl.AverageWaveform] = var.value
        for rn, a in avgs.items():
            peak_i = int(np.argmax(a.mean_voltage_v)) if len(a.mean_voltage_v) else 0
            peak_v = float(a.mean_voltage_v[peak_i]) if len(a.mean_voltage_v) else float("nan")
            peak_err = float(a.sem_voltage_v[peak_i]) if len(a.sem_voltage_v) else float("nan")
            peak_t_ns = float(a.time_axis_s[peak_i] * 1e9) if len(a.time_axis_s) else float("nan")
            records.append(
                {
                    "row_key": rn,
                    "run_name": rn,
                    "params": {
                        "avg_peak_v": (peak_v, peak_err),
                        "avg_peak_time_ns": (peak_t_ns, float("nan")),
                    },
                }
            )

    elif var.kind == "table":
        df: pd.DataFrame = var.value
        for idx, row in df.iterrows():
            rn = str(row["run_name"]) if "run_name" in df.columns else f"row_{idx}"
            pmap = {}
            for col in df.columns:
                if col == "run_name" or col.endswith("_err"):
                    continue
                val = _opt_float(row[col])
                if val is not None:
                    err = _opt_float(row[f"{col}_err"]) if f"{col}_err" in df.columns else None
                    pmap[str(col)] = (val, float(err) if err is not None else float("nan"))
            records.append({"row_key": rn, "run_name": rn, "params": pmap})

    return records


def available_output_param_options(source_vars: list[TabVariable]) -> list[dict[str, str]]:
    """List selectable ``var_name::param_name`` series from all selected Output source variables."""
    opts: list[dict[str, str]] = []
    seen: set[str] = set()
    for var in source_vars:
        recs = extract_var_parameter_records(var)
        pkeys: list[str] = []
        for r in recs:
            for k in r["params"]:
                if k not in pkeys:
                    pkeys.append(k)
        for pk in pkeys:
            spec = f"{var.name}::{pk}"
            if spec not in seen:
                seen.add(spec)
                opts.append({"value": spec, "label": f"{var.name} · {pk}"})
    return opts


def _build_output_dataframe(
    session: StudioSession,
    source_vars: list[TabVariable],
) -> pd.DataFrame:
    """Assemble a unified per-run DataFrame joining Run Metadata + all extracted parameters & uncertainties."""
    row_order: list[str] = []
    rows_map: dict[str, dict[str, Any]] = {}

    for var in source_vars:
        recs = extract_var_parameter_records(var)
        prefix = f"{var.name}__" if len(source_vars) > 1 else ""
        for r in recs:
            rkey = r["row_key"]
            if rkey not in rows_map:
                row_order.append(rkey)
                rows_map[rkey] = {"run_name": r["run_name"]}
                meta = session.run_metadata.get(r["run_name"], {})
                for mc in session.run_metadata_columns:
                    rows_map[rkey][mc] = meta.get(mc, np.nan)
            for pk, (val, err) in r["params"].items():
                col = f"{prefix}{pk}"
                rows_map[rkey][col] = val
                if math.isfinite(err):
                    rows_map[rkey][f"{col}_err"] = err

    if not row_order:
        return pd.DataFrame()
    df = pd.DataFrame([rows_map[k] for k in row_order])
    df.insert(0, "run_index", np.arange(len(df), dtype=float))
    return df


def _execute_output_block(
    session: StudioSession,
    tab: AnalysisTab,
    blk: PipelineBlock,
    source_vars: list[TabVariable],
) -> tuple[BlockExecutionResult, pd.DataFrame | None, str, str]:
    p = blk.params
    omode = p.get("output_mode") or "table"
    if not source_vars:
        raise ValueError("Select at least one upstream or pinned variable to display in Output.")

    df_all = _build_output_dataframe(session, source_vars)
    src_names = ", ".join(v.name for v in source_vars)

    if omode == "table":
        if df_all.empty:
            raise ValueError(f"No tabular numeric values found in: {src_names}.")
        head = [str(c) for c in df_all.columns]
        rows: list[list[Any]] = []
        for _, r in df_all.head(200).iterrows():
            rows.append(
                [
                    f"{v:.5g}" if isinstance(v, (float, np.floating)) and math.isfinite(v) else ("—" if pd.isna(v) else str(v))
                    for v in r.tolist()
                ]
            )
        summary = f"Table ({len(df_all)} rows × {len(df_all.columns)} cols)"
        op_desc = f"Compiled numeric table from [{src_names}] ({len(df_all)} row(s))."
        return (
            BlockExecutionResult(
                figure=None,
                summary_text=op_desc,
                table_head=head,
                table_rows=rows,
                metadata={"output_mode": "table", "source_vars": [v.name for v in source_vars]},
            ),
            df_all,
            summary,
            op_desc,
        )

    if omode == "trend":
        if df_all.empty:
            raise ValueError(f"No numeric parameters available in [{src_names}] to plot a trend.")
        x_source = str(p.get("x_source") or "run_index")
        show_err = bool(p.get("show_error_bars", True))
        dual_y = bool(p.get("dual_y", False))
        plot_style = str(p.get("plot_style") or "markers+lines")

        # Resolve X axis
        x_label_auto = x_source
        x_vals: list[Any]
        if x_source == "manual":
            raw_x = [t.strip() for t in str(p.get("manual_x") or "").split(",") if t.strip()]
            if not raw_x:
                raise ValueError("Enter comma-separated X values in 'Manual X values' (e.g. '20, 25, 30').")
            parsed_x = [float(v) for v in raw_x]
            if len(parsed_x) < len(df_all):
                raise ValueError(f"Provided {len(parsed_x)} manual X values for {len(df_all)} row(s).")
            x_vals = parsed_x[: len(df_all)]
            x_label_auto = "X"
        elif x_source.startswith("meta:"):
            mcol = x_source.split(":", 1)[1]
            if mcol not in df_all.columns:
                raise ValueError(f"Run metadata column '{mcol}' not found. Add/parse it in the Data tab.")
            x_vals = df_all[mcol].tolist()
            x_label_auto = pretty_axis_label(mcol)
        elif x_source.startswith("param:"):
            spec = x_source.split(":", 1)[1]
            col_name = _resolve_series_col(spec, source_vars, df_all)
            x_vals = df_all[col_name].tolist()
            x_label_auto = col_name.replace("__", " · ").replace("_", " ")
        elif x_source == "run_name":
            x_vals = df_all["run_name"].tolist()
            x_label_auto = "Run"
        else:
            x_vals = df_all["run_index"].tolist()
            x_label_auto = "Run Index"

        # Resolve Y series (auto-pick first numeric non-meta parameter if empty)
        y_specs = list(p.get("y_series") or [])
        y2_specs = list(p.get("y2_series") or []) if dual_y else []
        if not y_specs:
            avail_opts = available_output_param_options(source_vars)
            if not avail_opts:
                raise ValueError("No numeric Y parameters found in selected source variable(s).")
            y_specs = [avail_opts[0]["value"]]

        fig = make_subplots(specs=[[{"secondary_y": True}]]) if (dual_y and y2_specs) else go.Figure()
        export_cols: dict[str, Any] = {"run_name": df_all["run_name"].tolist(), "x": x_vals}
        col_labels: dict[str, str] = {}

        # Sort by numeric X if possible so lines connect monotonically!
        x_num = [_opt_float(v) for v in x_vals]
        all_numeric_x = all(v is not None for v in x_num)
        sort_idx = list(np.argsort(x_num)) if all_numeric_x else list(range(len(x_vals)))
        x_sorted = [x_vals[i] for i in sort_idx]
        export_cols["x"] = x_sorted
        export_cols["run_name"] = [df_all["run_name"].iloc[i] for i in sort_idx]

        total_series = len(y_specs) + (len(y2_specs) if dual_y else 0)
        pal_colors = sample_palette_colors(str(p.get("color_palette") or "default"), max(1, total_series))
        line_w = max(0.6, min(6.0, float(p.get("line_width") or 2.0)))
        trace_op = max(0.15, min(1.0, float(p.get("trace_opacity") or 0.90)))
        color_cursor = [0]

        def _add_series(spec_list: list[str], secondary: bool) -> list[str]:
            labels: list[str] = []
            for spec in spec_list:
                col = _resolve_series_col(spec, source_vars, df_all)
                y_raw = [df_all[col].iloc[i] for i in sort_idx]
                err_col = f"{col}_err"
                err_raw = [df_all[err_col].iloc[i] for i in sort_idx] if err_col in df_all.columns else None
                pretty = spec.replace("::", " · ")
                labels.append(pretty)
                export_cols[col] = y_raw
                col_labels[col] = pretty
                if err_raw is not None:
                    export_cols[err_col] = err_raw

                col_hex = pal_colors[color_cursor[0] % len(pal_colors)]
                color_cursor[0] += 1
                trace_kw: dict[str, Any] = {
                    "x": x_sorted,
                    "y": y_raw,
                    "mode": plot_style,
                    "name": pretty,
                    "text": export_cols["run_name"],
                    "marker": {"size": 8, "color": col_hex},
                    "line": {"width": line_w, "color": col_hex},
                    "opacity": trace_op,
                }
                if show_err and err_raw is not None and any(v is not None and pd.notna(v) and float(v) > 0 for v in err_raw):
                    trace_kw["error_y"] = {
                        "type": "data",
                        "array": [float(v) if (v is not None and pd.notna(v)) else 0.0 for v in err_raw],
                        "visible": True,
                    }
                if dual_y and y2_specs:
                    fig.add_trace(go.Scatter(**trace_kw), secondary_y=secondary)
                else:
                    fig.add_trace(go.Scatter(**trace_kw))
            return labels

        y1_labels = _add_series(y_specs, secondary=False)
        y2_labels = _add_series(y2_specs, secondary=True) if (dual_y and y2_specs) else []

        x_title = str(p.get("x_label") or "").strip() or x_label_auto
        y_title = str(p.get("y_label") or "").strip() or (", ".join(y1_labels[:2]))
        y2_title = str(p.get("y2_label") or "").strip() or (", ".join(y2_labels[:2]))
        col_labels["x"] = x_title

        apply_output_plot_styling(
            fig,
            p,
            default_title=f"Trend — {y_title} vs {x_title}",
            default_x=x_title,
            default_y=y_title,
            default_y2=y2_title,
            dual_y=bool(dual_y and y2_labels),
        )

        out_df = pd.DataFrame(export_cols)
        head = [str(c) for c in out_df.columns]
        rows = [
            [
                f"{v:.5g}" if isinstance(v, (float, np.floating)) and math.isfinite(v) else ("—" if pd.isna(v) else str(v))
                for v in r.tolist()
            ]
            for _, r in out_df.head(50).iterrows()
        ]
        summary = f"Trend: {len(y1_labels) + len(y2_labels)} series vs {x_title}"
        op_desc = f"Plotted {', '.join(y1_labels + y2_labels)} vs {x_title} ({len(out_df)} points)."
        return (
            BlockExecutionResult(
                figure=fig,
                summary_text=op_desc,
                table_head=head,
                table_rows=rows,
                metadata={
                    "output_mode": "trend",
                    "source_vars": [v.name for v in source_vars],
                    "column_labels": col_labels,
                },
            ),
            out_df,
            summary,
            op_desc,
        )

    # Mode 3: Overlay multi-variable graphic comparison (delegated to modular output_builder!)
    return render_output_overlay(
        session=session,
        blk=blk,
        source_vars=source_vars,
        df_all=df_all,
        get_preview_avg=_get_fast_preview_average,
    )


def _infer_compute_result(raw_result: Any) -> tuple[str, Any]:
    """Infer PulseLab Studio variable kind from any Python object returned by a Compute cell."""
    if isinstance(raw_result, pl.RunCollection):
        return "runs", raw_result
    if isinstance(raw_result, pl.FeatureCollection):
        return "features", raw_result
    if isinstance(raw_result, pl.FitResult):
        return "fit", raw_result
    if isinstance(raw_result, pl.SingleCellCalibration):
        return "calibration", raw_result
    if isinstance(raw_result, pl.LightYieldResult):
        return "light_yield", raw_result
    if isinstance(raw_result, pd.DataFrame):
        return "table", raw_result
    if isinstance(raw_result, dict) and raw_result:
        first_v = next(iter(raw_result.values()))
        if isinstance(first_v, pl.AverageWaveform):
            return "average_waveforms", raw_result
        if isinstance(first_v, pl.FitResult):
            return "fit_collection", raw_result
        if isinstance(first_v, pl.SingleCellCalibration):
            return "calibration_collection", raw_result
        if isinstance(first_v, pl.LightYieldResult):
            return "light_yield_collection", raw_result
        if isinstance(first_v, dict):
            rows = [{"run_name": str(k), **v} for k, v in raw_result.items()]
            return "table", pd.DataFrame(rows)
        if all(isinstance(v, (int, float, np.number, str, bool)) or v is None for v in raw_result.values()):
            return "table", pd.DataFrame([raw_result])
        return "table", pd.DataFrame(raw_result)
    if isinstance(raw_result, (list, tuple, np.ndarray, pd.Series)):
        arr = list(raw_result)
        if arr and isinstance(arr[0], dict):
            return "table", pd.DataFrame(arr)
        return "table", pd.DataFrame({"value": arr})
    return "table", pd.DataFrame([{"value": raw_result}])


def _build_metadata_dataframe(
    session: StudioSession,
    tab: AnalysisTab,
    exclude_block_id: str | None = None,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Build a clean DataFrame + dict of active tab runs and Run Metadata excluding one Compute block's own overlay."""
    runs = session.resolve_tab_input_runs(tab)
    cols, meta_map = session.get_effective_metadata_excluding(
        tab.tab_id if exclude_block_id else None, exclude_block_id
    )
    rows: list[dict[str, Any]] = []
    for rn in runs.names:
        entry = dict(meta_map.get(rn, {}))
        row: dict[str, Any] = {"run_name": rn}
        for col in cols:
            row[col] = entry.get(col, np.nan)
        rows.append(row)
    return pd.DataFrame(rows), {rn: dict(v) for rn, v in meta_map.items()}


def _meta_val_equal(a: Any, b: Any) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    try:
        fa, fb = float(a), float(b)
        if math.isnan(fa) and math.isnan(fb):
            return True
        return math.isclose(fa, fb, rel_tol=1e-9, abs_tol=1e-15)
    except (TypeError, ValueError):
        return str(a) == str(b)


def _execute_compute_block(
    session: StudioSession,
    tab: AnalysisTab,
    blk: PipelineBlock,
    src_vars: list[TabVariable],
) -> tuple[str, Any, str, str, list[str], list[list[Any]]]:
    code = str(blk.params.get("code") or "").strip()
    if not code:
        raise ValueError("Write a Python expression assigning `result = ...` inside Compute.")

    # Exclude this block's own previous synced overlay so renaming/editing columns NEVER leaks stale duplicates!
    meta_df, clean_meta_map = _build_metadata_dataframe(session, tab, exclude_block_id=blk.block_id)
    base_input_cols = set(meta_df.columns)
    inputs_map = {v.name: v.value for v in src_vars}
    ns: dict[str, Any] = {
        "np": np,
        "pd": pd,
        "pl": pl,
        "math": math,
        "meta": meta_df.copy(),
        "run_metadata": {rn: dict(v) for rn, v in clean_meta_map.items()},
        "inputs": inputs_map,
    }
    for vname, vval in inputs_map.items():
        ns[vname] = vval

    exec(compile(code, "<studio_compute>", "exec"), ns, ns)

    if "result" in ns:
        raw_res = ns["result"]
    else:
        user_fns = [
            obj
            for name, obj in ns.items()
            if callable(obj) and name not in ("np", "pd", "pl", "math") and not name.startswith("_")
        ]
        if not user_fns:
            raise ValueError("Assign your output to `result = ...` (or define a callable function).")
        fn = user_fns[-1]
        raw_res = fn(inputs_map) if inputs_map else fn()

    out_kind, out_val = _infer_compute_result(raw_res)

    # Atomic per-block metadata sync overlay:
    # - ON: syncs ONLY new or changed columns (replacing any previous overlay from this block -> zero duplicates!)
    # - OFF: removes ONLY this block's overlay (restoring base metadata & other blocks' overlays cleanly!)
    synced_cols: list[str] = []
    if bool(blk.params.get("sync_to_metadata", False)) and out_kind == "table" and isinstance(out_val, pd.DataFrame):
        if "run_name" in out_val.columns:
            diff_cols: list[str] = []
            diff_map: dict[str, dict[str, Any]] = {}
            for col in out_val.columns:
                col_s = str(col)
                if col_s == "run_name" or col_s.endswith("_err"):
                    continue
                is_new_col = col_s not in base_input_cols
                col_changed = is_new_col
                col_vals: dict[str, Any] = {}
                for _, row in out_val.iterrows():
                    rn = str(row["run_name"])
                    val = row[col]
                    if rn in session.raw_runs and pd.notna(val):
                        cast_v = float(val) if isinstance(val, (int, float, np.number)) and not isinstance(val, bool) else val
                        col_vals[rn] = cast_v
                        if not is_new_col and not _meta_val_equal(clean_meta_map.get(rn, {}).get(col_s), cast_v):
                            col_changed = True
                if col_changed:
                    diff_cols.append(col_s)
                    for rn, cv in col_vals.items():
                        diff_map.setdefault(rn, {})[col_s] = cv
            session.set_compute_metadata_overlay(tab.tab_id, blk.block_id, diff_cols, diff_map)
            synced_cols = diff_cols
        else:
            session.clear_compute_metadata_overlay(tab.tab_id, blk.block_id)
    else:
        session.clear_compute_metadata_overlay(tab.tab_id, blk.block_id)

    head: list[str] = []
    rows: list[list[Any]] = []
    if out_kind == "table" and isinstance(out_val, pd.DataFrame):
        head, rows = _df_to_table_rows(out_val, max_rows=200)
        summary = f"Table ({len(out_val)} × {len(out_val.columns)})"
    else:
        summary = f"Computed {out_kind}"

    sync_note = f" | synced to Run Metadata: {', '.join(synced_cols)}" if synced_cols else ""
    in_desc = ", ".join(v.name for v in src_vars) if src_vars else "meta"
    op_desc = f"Computed `{blk.output_var}` [{out_kind}] from [{in_desc}]{sync_note}."
    return out_kind, out_val, summary, op_desc, head, rows


def _match_split_run_names(all_names: list[str], p: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Return ``(matched_names, excluded_names)`` preserving original order."""
    smode = str(p.get("select_mode") or "pattern")
    invert = bool(p.get("invert", False))
    if smode == "manual":
        chosen_set = set(str(x) for x in (p.get("selected_names") or []))
        matched = [n for n in all_names if n in chosen_set]
    else:
        raw_pat = str(p.get("pattern") or "").strip()
        patterns = [tok.strip() for tok in raw_pat.split(",") if tok.strip()]
        use_regex = bool(p.get("use_regex", False))
        case_sens = bool(p.get("case_sensitive", False))
        if not patterns:
            matched = list(all_names)
        else:
            matched = []
            for n in all_names:
                hit = False
                for pat in patterns:
                    if use_regex:
                        flags = 0 if case_sens else re.IGNORECASE
                        if re.search(pat, n, flags=flags):
                            hit = True
                            break
                    else:
                        if case_sens:
                            if fnmatch.fnmatchcase(n, pat):
                                hit = True
                                break
                        else:
                            if fnmatch.fnmatchcase(n.lower(), pat.lower()):
                                hit = True
                                break
                if hit:
                    matched.append(n)
    matched_set = set(matched)
    excluded = [n for n in all_names if n not in matched_set]
    if invert:
        return excluded, matched
    return matched, excluded


def _resolve_series_col(spec: str, source_vars: list[TabVariable], df_all: pd.DataFrame) -> str:
    if spec in df_all.columns:
        return spec
    if "::" in spec:
        vname, pname = spec.split("::", 1)
        cand = f"{vname}__{pname}" if len(source_vars) > 1 else pname
        if cand in df_all.columns:
            return cand
        if pname in df_all.columns:
            return pname
    raise ValueError(f"Parameter '{spec}' is not available in the selected Output variables.")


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
            label = "SINGLE RUN" if len(chosen) == 1 else ("BATCH" if len(chosen) == len(all_names) else f"{len(chosen)} RUNS")
            return sub, label, chosen
        label = "SINGLE RUN" if len(all_names) == 1 else "BATCH"
        return runs, label, all_names

    if in_var.kind == "features":
        fc: pl.FeatureCollection = val
        all_names = fc.names
        if blk.supports_batch and blk.scope_mode == "subset" and blk.target_runs:
            chosen = [r for r in blk.target_runs if r in fc]
            if not chosen:
                raise ValueError(f"None of selected target runs {blk.target_runs} exist in '{in_var.name}'.")
            sub_fc = pl.FeatureCollection({r: fc[r] for r in chosen})
            label = "SINGLE RUN" if len(chosen) == 1 else ("BATCH" if len(chosen) == len(all_names) else f"{len(chosen)} RUNS")
            return sub_fc, label, chosen
        label = "SINGLE RUN" if len(all_names) == 1 else "BATCH"
        return fc, label, all_names

    if in_var.kind == "average_waveforms":
        avgs: dict[str, pl.AverageWaveform] = val
        all_names = list(avgs.keys())
        if blk.supports_batch and blk.scope_mode == "subset" and blk.target_runs:
            chosen = [r for r in blk.target_runs if r in avgs]
            if chosen:
                sub_avg = {r: avgs[r] for r in chosen}
                label = "SINGLE RUN" if len(chosen) == 1 else ("BATCH" if len(chosen) == len(all_names) else f"{len(chosen)} RUNS")
                return sub_avg, label, chosen
        label = "SINGLE RUN" if len(all_names) == 1 else "BATCH"
        return avgs, label, all_names

    if in_var.kind in ("fit_collection", "calibration_collection", "light_yield_collection"):
        col_map: dict[str, Any] = val
        all_names = list(col_map.keys())
        label = "SINGLE RUN" if len(all_names) == 1 else "BATCH"
        return col_map, label, all_names

    if in_var.kind == "table":
        df: pd.DataFrame = val
        return df, "TABLE", []

    return val, "SINGLE RUN", []


def execute_tab_pipeline(session: StudioSession, tab_id: str) -> None:
    """Execute enabled cells in ``tab_id`` sequentially with per-block incremental caching."""
    tab = session.tabs[tab_id]

    input_runs = session.resolve_tab_input_runs(tab)
    if len(input_runs) == 0:
        if session.needs_data_reimport:
            # Preserve restored `.pulselab` notebook-style previews until user re-imports data!
            for blk in tab.blocks:
                if blk.block_type == "section_note":
                    blk.last_summary = str(blk.params.get("title") or "Section Note")
                    blk.last_operation_desc = str(blk.params.get("text") or "")
                    tab.resolved_scopes[blk.block_id] = ("NOTE", [])
                elif not blk.enabled:
                    blk.last_summary = "Disabled"
                    blk.last_operation_desc = "Skipped (disabled)"
                elif blk.block_id not in tab.block_results and not blk.last_summary:
                    blk.last_summary = "Re-import data to run"
                    blk.last_operation_desc = "Re-import underlying data in the Data tab to compute this cell."
            return

        tab.block_results.clear()
        tab.variables.clear()
        tab.resolved_inputs.clear()
        tab.resolved_scopes.clear()
        session.shared_artifacts = {
            k: v for k, v in session.shared_artifacts.items() if v.producer_tab_id != tab_id
        }
        tab.last_processed_runs = pl.RunCollection()
        tab.last_features = pl.FeatureCollection()
        tab._cached_raw_key = None
        tab._cached_raw_var = None
        for blk in tab.blocks:
            blk.last_error = None
            if blk.block_type == "section_note":
                blk.last_summary = str(blk.params.get("title") or "Section Note")
                blk.last_operation_desc = str(blk.params.get("text") or "")
                tab.resolved_scopes[blk.block_id] = ("NOTE", [])
            else:
                blk.last_summary = "Waiting for data"
                blk.last_operation_desc = "Load a folder or file in the Data tab to run this cell."
                if blk.produces_plot and blk.enabled:
                    tab.block_results[blk.block_id] = BlockExecutionResult(
                        figure=empty_figure("Load a folder or file in the Left 'Data' tab to begin.")
                    )
        return

    tab.block_results.clear()
    tab.variables.clear()
    tab.resolved_inputs.clear()
    tab.resolved_scopes.clear()

    session.shared_artifacts = {
        k: v for k, v in session.shared_artifacts.items() if v.producer_tab_id != tab_id
    }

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
            if blk.block_type == "compute_fn":
                session.clear_compute_metadata_overlay(tab_id, blk.block_id)
            blk.last_summary = "Disabled"
            blk.last_operation_desc = "Skipped (disabled)"
            continue

        btype = blk.block_type
        p = blk.params

        # ---------------- Section / Note Separator ----------------
        if btype == "section_note":
            tab.resolved_scopes[blk.block_id] = ("NOTE", [])
            blk.last_summary = str(p.get("title") or "Section")
            blk.last_operation_desc = str(p.get("text") or "")
            continue

        try:
            # ---------------- Compute Block (Flexible Multi-Input Python Function) ----------------
            if btype == "compute_fn":
                selected_names = [str(v) for v in (p.get("source_vars") or []) if v]
                src_vars = []
                for vname in selected_names:
                    vobj = tab.variables.get(vname) or session.shared_artifacts.get(vname)
                    if vobj is not None:
                        src_vars.append(vobj)
                tab.resolved_inputs[blk.block_id] = ", ".join(v.name for v in src_vars) if src_vars else "meta"
                tab.resolved_scopes[blk.block_id] = ("COMPUTE", [])

                excl_cols, excl_meta = session.get_effective_metadata_excluding(tab_id, blk.block_id)
                meta_sig = (tuple(excl_cols), _canonical_key(excl_meta))
                compute_key = (
                    btype,
                    tuple((v.name, v.version_id) for v in src_vars),
                    meta_sig,
                    _canonical_key(p),
                )
                wants_sync = bool(p.get("sync_to_metadata", False))
                has_overlay = (tab_id, blk.block_id) in session.compute_meta_overlays
                if blk.cache_compute_key == compute_key and blk.cache_output_var is not None and (not wants_sync or has_overlay):
                    if not wants_sync:
                        session.clear_compute_metadata_overlay(tab_id, blk.block_id)
                    blk.last_summary = blk.cache_summary
                    blk.last_operation_desc = blk.cache_op_desc
                    cvar = blk.cache_output_var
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
                    if blk.cache_result is not None:
                        tab.block_results[blk.block_id] = blk.cache_result
                    continue

                out_kind, out_val, summary, op_desc, tbl_head, tbl_rows = _execute_compute_block(session, tab, blk, src_vars)
                blk.last_summary = summary
                blk.last_operation_desc = op_desc
                produced_var = _store_var(session, tab, blk, out_kind, out_val)
                if out_kind == "runs" and produced_var is not None:
                    latest_runs = out_val
                    latest_runs_ver = produced_var.version_id
                elif out_kind == "features":
                    latest_features = out_val
                res = BlockExecutionResult(table_head=tbl_head, table_rows=tbl_rows, summary_text=op_desc)
                tab.block_results[blk.block_id] = res
                blk.cache_compute_key = compute_key
                blk.cache_output_var = produced_var
                blk.cache_scope = tab.resolved_scopes[blk.block_id]
                blk.cache_result = res
                blk.cache_summary = summary
                blk.cache_op_desc = op_desc
                continue

            # ---------------- Output Cell (consumes 1 or multiple variables) ----------------
            if btype == "output_view":
                src_vars = collect_output_source_vars(session, tab, blk, tab.variables)
                tab.resolved_inputs[blk.block_id] = ", ".join(v.name for v in src_vars) if src_vars else "auto"
                tab.resolved_scopes[blk.block_id] = (f"OUTPUT ({(p.get('output_mode') or 'table').upper()})", [])
                compute_params = {
                    k: v for k, v in p.items() if k not in ("paper_card_fit", "paper_card_full_width")
                }
                compute_key = (
                    btype,
                    tuple((v.name, v.version_id) for v in src_vars),
                    session.meta_version,
                    _canonical_key(compute_params),
                )
                if blk.cache_compute_key == compute_key and blk.cache_result is not None:
                    blk.last_summary = blk.cache_summary
                    blk.last_operation_desc = blk.cache_op_desc
                    if blk.cache_output_var is not None and blk.output_var:
                        cvar: TabVariable = blk.cache_output_var
                        cvar.name = blk.output_var
                        cvar.pinned = blk.pin_output
                        tab.variables[blk.output_var] = cvar
                        if blk.pin_output:
                            session.shared_artifacts[blk.output_var] = cvar
                    tab.block_results[blk.block_id] = blk.cache_result
                    continue

                res, out_df, summary, op_desc = _execute_output_block(session, tab, blk, src_vars)
                if bool(p.get("paper_mode_enabled", False)) and isinstance(p.get("paper_spec"), dict) and p["paper_spec"]:
                    from pulselab_studio.figure_studio import render_figure_studio_preview

                    uri, p_err = render_figure_studio_preview(session, tab, blk, src_vars, dpi=180)
                    if uri is not None:
                        res.paper_preview_uri = uri
                        summary = f"Figure Composer · {summary}"
                    elif p_err:
                        res.warnings = [*res.warnings, f"Figure Composer preview: {p_err}"]
                blk.last_summary = summary
                blk.last_operation_desc = op_desc
                produced_var = (
                    _store_var(session, tab, blk, "table", out_df, metadata=res.metadata)
                    if (out_df is not None and not out_df.empty)
                    else None
                )
                tab.block_results[blk.block_id] = res
                blk.cache_compute_key = compute_key
                blk.cache_output_var = produced_var
                blk.cache_scope = tab.resolved_scopes[blk.block_id]
                blk.cache_result = res
                blk.cache_summary = summary
                blk.cache_op_desc = op_desc
                continue

            # ---------------- Standard Input-Chained Blocks ----------------
            in_var = _resolve_input_variable(session, tab, blk, tab.variables)
            tab.resolved_inputs[blk.block_id] = in_var.name
            scoped_val, scope_label, scoped_names = _scope_input_value(in_var, blk)
            tab.resolved_scopes[blk.block_id] = (scope_label, scoped_names)

            picker_fig, picker_bindings = _build_picker_cached(session, tab, blk, in_var, scoped_val, scoped_names)

            extra_dep: Any = None
            if btype == "extract_features":
                bl_blk_ref = tab.find_first_block("baseline_subtraction")
                extra_dep = (
                    in_var.kind,
                    (
                        bl_blk_ref.params.get("window_mode", "time"),
                        bl_blk_ref.params.get("fraction", 0.05),
                        bl_blk_ref.params.get("window_start_ns"),
                        bl_blk_ref.params.get("window_end_ns"),
                    )
                    if bl_blk_ref
                    else None,
                )
            elif btype == "split_runs":
                extra_dep = (in_var.kind, blk.output_var)
            elif btype == "merge_runs":
                extra_dep = (in_var.kind, session.processed_dir if p.get("save_npz") else "", blk.output_var)
            elif btype == "visual_cut":
                ref_fit_name = str(p.get("ref_fit_var") or "").strip()
                ref_fit_obj = (tab.variables.get(ref_fit_name) or session.shared_artifacts.get(ref_fit_name)) if ref_fit_name else None
                extra_dep = (
                    latest_runs_ver if in_var.kind == "features" else 0,
                    in_var.kind,
                    ref_fit_obj.version_id if ref_fit_obj is not None else 0,
                )
            elif btype == "waveform_view":
                adj_blk = _find_adjacent_selected_range_block(tab, blk_idx)
                adj_dep: Any = None
                if adj_blk is not None:
                    aspec = get_range_spec_for_block(adj_blk, in_kind=in_var.kind)
                    adj_dep = (
                        adj_blk.block_id,
                        adj_blk.active_range_target,
                        aspec["start_key"] if aspec else None,
                        adj_blk.params.get(aspec["start_key"]) if aspec else None,
                        adj_blk.params.get(aspec["end_key"]) if aspec else None,
                        _pending_sig(tab.pending_edits.get(blk.block_id) or tab.pending_edits.get(adj_blk.block_id)),
                    )
                extra_dep = (tab.selection_reset_seq, adj_dep)
            elif btype in ("histogram_view", "scatter_view"):
                extra_dep = tab.selection_reset_seq
            elif btype == "curve_fit":
                extra_dep = (
                    in_var.kind,
                    tab.selection_reset_seq,
                    session.meta_version if in_var.kind == "fit_collection" else 0,
                    _pending_sig(tab.pending_edits.get(blk.block_id)),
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
                extra_dep = (cvar_ref.version_id, in_var.kind, session.meta_version)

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
                    cvar = blk.cache_output_var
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
                for ev in blk.cache_extra_vars:
                    ev.pinned = blk.pin_output
                    tab.variables[ev.name] = ev
                    if blk.pin_output:
                        session.shared_artifacts[ev.name] = ev
                    if ev.kind == "runs":
                        latest_runs = ev.value
                        latest_runs_ver = ev.version_id
                if blk.has_range_picker:
                    p_meta: dict[str, Any] = {"input_kind": in_var.kind}
                    if btype == "visual_cut":
                        xb_c, yb_c = _infer_visual_cut_param_bounds(session, blk, in_var, scoped_val)
                        p_meta["param_bounds"] = {"x": xb_c, "y": yb_c}
                    prev_res = blk.cache_result
                    tab.block_results[blk.block_id] = BlockExecutionResult(
                        picker_figure=picker_fig,
                        picker_shape_bindings=picker_bindings,
                        table_head=list(prev_res.table_head) if prev_res else [],
                        table_rows=list(prev_res.table_rows) if prev_res else [],
                        metadata=p_meta,
                    )
                elif blk.cache_result is not None:
                    tab.block_results[blk.block_id] = blk.cache_result
                continue

            # ---------------- CACHE MISS: execute block ----------------
            produced_var: TabVariable | None = None
            extra_vars: list[TabVariable] = []

            # ---------------- Processing Blocks ----------------
            if btype == "baseline_subtraction":
                wmode = str(p.get("window_mode") or "time")
                s_ns, e_ns = float(p.get("window_start_ns", -140.0)), float(p.get("window_end_ns", -20.0))
                frac = max(0.005, min(0.5, float(p.get("fraction") or 0.05)))
                method = p.get("method") or "median"
                clamp_ax = bool(p.get("clamp_to_axis", False))
                anom_thr_mv = float(p.get("anomaly_threshold_mv") if p.get("anomaly_threshold_mv") is not None else 5.0)

                out_runs = pl.RunCollection()
                offsets: list[float] = []
                anom_fracs: dict[str, float] = {}
                for rn, ds in scoped_val.items():
                    bl_vals, _ = pl.estimate_baseline(
                        ds,
                        window_start_s=_ns_to_s(s_ns),
                        window_end_s=_ns_to_s(e_ns),
                        method=method,
                        window_mode=wmode,  # type: ignore[arg-type]
                        fraction=frac,
                        clamp_to_axis=clamp_ax,
                    )
                    if anom_thr_mv > 0:
                        anom_mask, _ = pl.detect_anomalous_baselines(bl_vals, threshold_v=anom_thr_mv * 1e-3, polarity="positive")
                        anom_fracs[rn] = float(np.mean(anom_mask)) if len(anom_mask) else 0.0
                    sub_ds = pl.subtract_baseline(
                        ds,
                        window_start_s=_ns_to_s(s_ns),
                        window_end_s=_ns_to_s(e_ns),
                        method=method,
                        window_mode=wmode,  # type: ignore[arg-type]
                        fraction=frac,
                        clamp_to_axis=clamp_ax,
                    )
                    out_runs.add(sub_ds, name=rn)
                    if sub_ds.record_length > 0:
                        offsets.append(float(np.mean(bl_vals, dtype=np.float64)))

                latest_runs = out_runs
                mean_off_mv = float(np.mean(offsets)) * 1e3 if offsets else 0.0
                win_desc = f"first {frac * 100:.1f}% of record" if wmode == "fraction" else f"[{s_ns:.1f}, {e_ns:.1f}] ns"
                anom_note = ""
                bl_warnings: list[str] = []
                if anom_fracs:
                    avg_anom = 100.0 * float(np.mean(list(anom_fracs.values())))
                    worst_rn = max(anom_fracs, key=lambda k: anom_fracs[k])
                    worst_pct = 100.0 * anom_fracs[worst_rn]
                    anom_note = f" | anomalous BL (>{anom_thr_mv:g} mV): {avg_anom:.1f}%"
                    high_runs = [f"{k} ({v * 100:.1f}%)" for k, v in anom_fracs.items() if v > 0.05]
                    if high_runs:
                        anom_note += f" (max {worst_pct:.1f}% on {worst_rn})"
                        bl_warnings.append(
                            f"Elevated baseline pile-up (>{anom_thr_mv:g} mV above 5th pct): "
                            + ", ".join(high_runs[:4])
                            + (f" +{len(high_runs) - 4} more" if len(high_runs) > 4 else "")
                        )
                blk.last_summary = f"{method} · {win_desc}"
                blk.last_operation_desc = (
                    f"[{scope_label}] Subtracted per-event {method} baseline ({win_desc}, "
                    f"avg offset removed: {mean_off_mv:+.3g} mV{anom_note})."
                )
                produced_var = _store_var(session, tab, blk, "runs", out_runs)
                latest_runs_ver = produced_var.version_id if produced_var else latest_runs_ver
                tab.block_results[blk.block_id] = BlockExecutionResult(
                    picker_figure=picker_fig,
                    picker_shape_bindings=picker_bindings,
                    warnings=bl_warnings,
                    metadata={"input_kind": "runs", "anomalous_baseline_frac": anom_fracs},
                )

            elif btype == "invert_polarity":
                out_runs = scoped_val.apply(pl.invert_polarity)
                latest_runs = out_runs
                blk.last_summary = f"Inverted {len(out_runs)} run(s)"
                blk.last_operation_desc = f"[{scope_label}] Flipped voltage sign (V → -V)."
                produced_var = _store_var(session, tab, blk, "runs", out_runs)
                latest_runs_ver = produced_var.version_id if produced_var else latest_runs_ver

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
                set_t0 = bool(p.get("set_zero_at_crossing", False))
                sub_int = bool(p.get("subsample_interpolation", False))
                pre_frac = float(p.get("pre_trigger_fraction") or 0.10)
                out_runs = scoped_val.apply(
                    pl.align_waveforms,
                    method=method,
                    threshold_fraction=frac,
                    polarity=pol,
                    set_zero_at_crossing=set_t0,
                    subsample_interpolation=sub_int,
                    pre_trigger_fraction=pre_frac,
                )
                latest_runs = out_runs
                t0_tag = " · t=0 at crossing" if set_t0 else (" · sub-sample" if sub_int else "")
                blk.last_summary = f"Aligned ({method}{t0_tag})"
                blk.last_operation_desc = (
                    f"[{scope_label}] Shifted waveforms to common {method} reference "
                    f"(frac={frac:.2f}, polarity={pol}{t0_tag})."
                )
                produced_var = _store_var(session, tab, blk, "runs", out_runs)
                latest_runs_ver = produced_var.version_id if produced_var else latest_runs_ver

            elif btype == "crop_time_window":
                s_ns, e_ns = float(p.get("start_ns", -100.0)), float(p.get("end_ns", 220.0))
                clamp_ax = bool(p.get("clamp_to_axis", False))
                out_runs = scoped_val.apply(
                    pl.crop_time_window, start_s=_ns_to_s(s_ns), end_s=_ns_to_s(e_ns), clamp_to_axis=clamp_ax
                )
                latest_runs = out_runs
                rec_len = next(iter(out_runs.values())).record_length
                blk.last_summary = f"[{s_ns:.1f}, {e_ns:.1f}] ns ({rec_len} pts)"
                blk.last_operation_desc = (
                    f"[{scope_label}] Cropped time axis to [{s_ns:.1f}, {e_ns:.1f}] ns ({rec_len} samples/waveform"
                    + (", clamped per run" if clamp_ax else "")
                    + ")."
                )
                produced_var = _store_var(session, tab, blk, "runs", out_runs)
                latest_runs_ver = produced_var.version_id if produced_var else latest_runs_ver
                tab.block_results[blk.block_id] = BlockExecutionResult(
                    picker_figure=picker_fig, picker_shape_bindings=picker_bindings, metadata={"input_kind": "runs"}
                )

            elif btype == "resample_grid":
                dt_mode = str(p.get("dt_mode") or "coarsest")
                target_dt_ns = _opt_float(p.get("target_dt_ns"))
                range_mode = str(p.get("range_mode") or "intersection")
                r_start_ns = _opt_float(p.get("range_start_ns"))
                r_end_ns = _opt_float(p.get("range_end_ns"))
                fill_val = float(p.get("fill_value") if p.get("fill_value") is not None else 0.0)
                norm_units = bool(p.get("normalize_units", True))
                scale_fac = float(p.get("scale_factor") if p.get("scale_factor") not in (None, "") else 1.0)
                t_rng_s = (
                    (_ns_to_s(r_start_ns), _ns_to_s(r_end_ns))
                    if (range_mode == "explicit" and (r_start_ns is not None or r_end_ns is not None))
                    else None
                )
                out_runs = pl.standardize_run_grid(
                    scoped_val,
                    dt_mode=dt_mode,  # type: ignore[arg-type]
                    target_dt_s=_ns_to_s(target_dt_ns) if (dt_mode == "explicit" and target_dt_ns) else None,
                    range_mode=range_mode,  # type: ignore[arg-type]
                    time_range_s=t_rng_s,
                    fill_value=fill_val,
                    normalize_units=norm_units,
                    scale_factor=scale_fac,
                )
                latest_runs = out_runs
                sample_ds = next(iter(out_runs.values()))
                out_dt_ns = sample_ds.metadata.sample_interval_s * 1e9
                t0_ns = float(sample_ds.time_axis_s[0] * 1e9)
                t1_ns = float(sample_ds.time_axis_s[-1] * 1e9)
                scale_txt = f", scale ×{scale_fac:g}" if not math.isclose(scale_fac, 1.0) else ""
                blk.last_summary = f"dt={out_dt_ns:.3g} ns · [{t0_ns:.0f}, {t1_ns:.0f}] ns ({sample_ds.record_length} pts)"
                blk.last_operation_desc = (
                    f"[{scope_label}] Standardized {len(out_runs)} run(s) onto common grid: "
                    f"dt={out_dt_ns:.4g} ns ({dt_mode}), window=[{t0_ns:.1f}, {t1_ns:.1f}] ns ({range_mode}), "
                    f"{sample_ds.record_length} pts, fill={fill_val:g} V{scale_txt}."
                )
                produced_var = _store_var(session, tab, blk, "runs", out_runs)
                latest_runs_ver = produced_var.version_id if produced_var else latest_runs_ver

            # ---------------- Features & Transforms ----------------
            elif btype == "compute_average_waveform":
                in_runs: pl.RunCollection = scoped_val
                rfilter = p.get("run_filter") or "__ALL__"
                if rfilter != "__ALL__" and rfilter in in_runs:
                    avgs = {rfilter: pl.compute_average_waveform(in_runs[rfilter])}
                    tab.resolved_scopes[blk.block_id] = ("SINGLE RUN", [rfilter])
                else:
                    avgs = pl.compute_multi_run_average_waveforms(in_runs)
                parts = [f"{rn}: N={a.num_waveforms_averaged} (peak {np.max(a.mean_voltage_v):.3g} V)" for rn, a in avgs.items()]
                blk.last_summary = f"{len(avgs)} averaged run(s)"
                blk.last_operation_desc = f"[{tab.resolved_scopes[blk.block_id][0]}] Computed mean ± std/SEM → " + " | ".join(parts[:3])
                produced_var = _store_var(session, tab, blk, "average_waveforms", avgs)

            elif btype == "extract_features":
                gmode = str(p.get("gate_mode") or "window")
                ps, pe = float(p.get("peak_start_ns", -10.0)), float(p.get("peak_end_ns", 80.0))
                gs, ge = float(p.get("gate_start_ns", -10.0)), float(p.get("gate_end_ns", 200.0))
                clamp_win = bool(p.get("clamp_windows", True))
                inc_bl_dev = bool(p.get("include_baseline_deviation", False))
                peak_win_arg = None if gmode == "full_record" else (_ns_to_s(ps), _ns_to_s(pe))
                gate_win_arg = None if gmode == "full_record" else (_ns_to_s(gs), _ns_to_s(ge))

                bl_blk = tab.find_first_block("baseline_subtraction")
                bl_is_frac = bool(bl_blk and bl_blk.params.get("window_mode") == "fraction")
                bl_frac = float(bl_blk.params.get("fraction") or 0.05) if bl_is_frac else None
                bl_win = (
                    (_ns_to_s(bl_blk.params.get("window_start_ns")), _ns_to_s(bl_blk.params.get("window_end_ns")))
                    if (bl_blk and not bl_is_frac)
                    else None
                )
                if in_var.kind == "runs":
                    # Only pass upstream baseline_window_s if it overlaps the (possibly cropped) time axis
                    eff_bl_win = bl_win
                    if eff_bl_win is not None and len(scoped_val) > 0:
                        b0, b1 = eff_bl_win
                        for _ds_chk in scoped_val.values():
                            t_a = _ds_chk.time_axis_s
                            if len(t_a) == 0 or (b0 is not None and b0 > float(t_a[-1])) or (b1 is not None and b1 < float(t_a[0])):
                                eff_bl_win = None
                                break
                    out_feats = pl.extract_features_for_runs(
                        scoped_val,
                        baseline_window_s=eff_bl_win,
                        baseline_fraction=bl_frac,
                        peak_window_s=peak_win_arg,
                        integration_gate_s=gate_win_arg,
                        polarity=p.get("polarity") or "positive",
                        integration_method=p.get("integration_method") or "trapezoid",
                        impedance_ohm=_opt_float(p.get("impedance_ohm")),
                        include_timing=bool(p.get("include_timing", False)),
                        clamp_windows=clamp_win,
                        include_baseline_deviation=inc_bl_dev,
                    )
                    latest_features = out_feats
                    first_cols = next(iter(out_feats.values())).feature_columns
                    gate_txt = "Full Record" if gmode == "full_record" else f"[{gs:.1f}, {ge:.1f}] ns"
                    blk.last_summary = f"Gate {gate_txt} ({len(first_cols)} cols)"
                    blk.last_operation_desc = (
                        f"[{scope_label}] Extracted {', '.join(first_cols[:5])}{'…' if len(first_cols) > 5 else ''} "
                        + (
                            "across each run's full record."
                            if gmode == "full_record"
                            else f"using peak [{ps:.1f}, {pe:.1f}] ns and gate [{gs:.1f}, {ge:.1f}] ns"
                            + (" (clamped to axis)." if clamp_win else ".")
                        )
                    )
                    produced_var = _store_var(session, tab, blk, "features", out_feats)
                    tab.block_results[blk.block_id] = BlockExecutionResult(
                        picker_figure=picker_fig, picker_shape_bindings=picker_bindings, metadata={"input_kind": "runs"}
                    )
                elif in_var.kind == "average_waveforms":
                    df_avg = pl.extract_average_waveform_features(
                        scoped_val,
                        baseline_window_s=bl_win,
                        peak_window_s=peak_win_arg,
                        integration_gate_s=gate_win_arg,
                        polarity=p.get("polarity") or "positive",
                        integration_method=p.get("integration_method") or "trapezoid",
                        impedance_ohm=_opt_float(p.get("impedance_ohm")) or 50.0,
                        include_timing=bool(p.get("include_timing", False)),
                    )
                    thead, trows = _df_to_table_rows(df_avg)
                    blk.last_summary = f"Avg features table ({len(df_avg)} runs)"
                    blk.last_operation_desc = (
                        f"[{scope_label}] Extracted scalar pulse features (± SEM) from {len(df_avg)} Average Waveform(s) "
                        f"using peak [{ps:.1f}, {pe:.1f}] ns & gate [{gs:.1f}, {ge:.1f}] ns."
                    )
                    produced_var = _store_var(session, tab, blk, "table", df_avg)
                    tab.block_results[blk.block_id] = BlockExecutionResult(
                        picker_figure=picker_fig,
                        picker_shape_bindings=picker_bindings,
                        table_head=thead,
                        table_rows=trows,
                        metadata={"input_kind": "average_waveforms"},
                    )
                elif in_var.kind == "features":
                    fc_in: pl.FeatureCollection = scoped_val
                    s_rows: list[dict[str, Any]] = []
                    for rn, ft in fc_in.items():
                        row_d: dict[str, Any] = {"run_name": rn, "num_active": ft.num_active}
                        for col in ft.feature_columns:
                            vals = ft.column(col, active_only=True)
                            vals = vals[np.isfinite(vals)]
                            if len(vals) > 0:
                                m = float(np.mean(vals))
                                sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                                row_d[f"{col}_mean"] = m
                                row_d[f"{col}_mean_err"] = sd / math.sqrt(len(vals)) if len(vals) > 1 else 0.0
                                row_d[f"{col}_std"] = sd
                                row_d[f"{col}_median"] = float(np.median(vals))
                        s_rows.append(row_d)
                    df_sum = pd.DataFrame(s_rows)
                    thead, trows = _df_to_table_rows(df_sum)
                    blk.last_summary = f"Summary stats ({len(df_sum)} runs)"
                    blk.last_operation_desc = f"[{scope_label}] Extracted per-run mean ± SEM, std, and median from '{in_var.name}'."
                    produced_var = _store_var(session, tab, blk, "table", df_sum)
                    tab.block_results[blk.block_id] = BlockExecutionResult(
                        table_head=thead, table_rows=trows, metadata={"input_kind": "features"}
                    )
                elif in_var.kind in ("calibration", "calibration_collection", "light_yield", "light_yield_collection"):
                    df_ext = _build_output_dataframe(session, [in_var])
                    thead, trows = _df_to_table_rows(df_ext)
                    blk.last_summary = f"Extracted table ({len(df_ext)} row(s))"
                    blk.last_operation_desc = f"[{scope_label}] Extracted parameters (± err) from '{in_var.name}'."
                    produced_var = _store_var(session, tab, blk, "table", df_ext)
                    tab.block_results[blk.block_id] = BlockExecutionResult(
                        table_head=thead, table_rows=trows, metadata={"input_kind": in_var.kind}
                    )
                else:  # fit_collection | fit
                    fits_dict: dict[str, pl.FitResult] = (
                        scoped_val if in_var.kind == "fit_collection" else {str(in_var.metadata.get("run_name") or in_var.name): scoped_val}
                    )
                    f_rows: list[dict[str, Any]] = []
                    for rn, fr in fits_dict.items():
                        rd: dict[str, Any] = {"run_name": rn}
                        for pn in fr.parameter_names:
                            rd[pn] = float(fr.parameters[pn])
                            rd[f"{pn}_err"] = float(fr.uncertainties[pn])
                        rd["p_value"] = float(fr.p_value) if fr.p_value is not None else np.nan
                        rd["reduced_chi2"] = float(fr.reduced_chi2) if fr.reduced_chi2 is not None else np.nan
                        rd["ndf"] = int(fr.ndf)
                        f_rows.append(rd)
                    df_fits = pd.DataFrame(f_rows)
                    thead, trows = _df_to_table_rows(df_fits)
                    blk.last_summary = f"Fit params table ({len(df_fits)} row(s))"
                    blk.last_operation_desc = f"[{scope_label}] Extracted fit parameters (± err), p-value, and χ²/ndf from '{in_var.name}'."
                    produced_var = _store_var(session, tab, blk, "table", df_fits)
                    tab.block_results[blk.block_id] = BlockExecutionResult(
                        table_head=thead, table_rows=trows, metadata={"input_kind": in_var.kind}
                    )

            elif btype == "split_runs":
                if in_var.kind == "runs":
                    all_names = list(scoped_val.names)
                elif in_var.kind == "features":
                    all_names = list(scoped_val.names)
                elif in_var.kind in ("average_waveforms", "fit_collection", "calibration_collection", "light_yield_collection"):
                    all_names = list(scoped_val.keys())
                elif in_var.kind == "table":
                    df_src: pd.DataFrame = scoped_val
                    all_names = [str(v) for v in df_src["run_name"].tolist()] if "run_name" in df_src.columns else [f"row_{i}" for i in range(len(df_src))]
                else:
                    raise ValueError(f"Split Runs cannot split input of type '{in_var.kind}'.")

                matched_names, excluded_names = _match_split_run_names(all_names, p)
                if not matched_names:
                    raise ValueError("Split Runs matched 0 runs — adjust pattern, selection, or invert toggle.")

                def _slice_by_names(names_sel: list[str]) -> Any:
                    if in_var.kind == "runs":
                        return pl.RunCollection({rn: scoped_val[rn] for rn in names_sel if rn in scoped_val})
                    if in_var.kind == "features":
                        return pl.FeatureCollection({rn: scoped_val[rn] for rn in names_sel if rn in scoped_val})
                    if in_var.kind in ("average_waveforms", "fit_collection", "calibration_collection", "light_yield_collection"):
                        return {rn: scoped_val[rn] for rn in names_sel if rn in scoped_val}
                    df_in: pd.DataFrame = scoped_val
                    if "run_name" in df_in.columns:
                        return df_in[df_in["run_name"].astype(str).isin(set(names_sel))].reset_index(drop=True)
                    keep_idx = [int(n.split("_", 1)[1]) for n in names_sel if n.startswith("row_")]
                    return df_in.iloc[keep_idx].reset_index(drop=True)

                out_matched = _slice_by_names(matched_names)
                produced_var = _store_var(session, tab, blk, in_var.kind, out_matched, metadata=dict(in_var.metadata))
                if in_var.kind == "runs" and produced_var is not None:
                    latest_runs = out_matched
                    latest_runs_ver = produced_var.version_id
                elif in_var.kind == "features":
                    latest_features = out_matched

                excl_note = ""
                if bool(p.get("emit_excluded", False)):
                    raw_ex = str(p.get("excluded_var") or "").strip()
                    excl_vname = slugify_identifier(raw_ex, default="") if raw_ex else f"{blk.output_var}_excluded"
                    if excluded_names:
                        out_excl = _slice_by_names(excluded_names)
                        ev = build_tab_variable(
                            name=excl_vname,
                            kind=in_var.kind,
                            value=out_excl,
                            producer_tab_id=tab_id,
                            producer_block_id=blk.block_id,
                            pinned=blk.pin_output,
                            version_id=session.next_var_version(),
                            metadata=dict(in_var.metadata),
                        )
                        tab.variables[excl_vname] = ev
                        if blk.pin_output:
                            session.shared_artifacts[excl_vname] = ev
                        extra_vars.append(ev)
                        excl_note = f" | excluded ({len(excluded_names)}) → `{excl_vname}`"
                    else:
                        excl_note = " | 0 excluded"

                mode_tag = "Manual" if p.get("select_mode") == "manual" else f"Pattern `{p.get('pattern') or '*'}`"
                inv_tag = " (inverted)" if p.get("invert") else ""
                blk.last_summary = f"Selected {len(matched_names)}/{len(all_names)} runs"
                blk.last_operation_desc = (
                    f"{mode_tag}{inv_tag}: kept {len(matched_names)}/{len(all_names)} → `{blk.output_var}`{excl_note}."
                )
                tab.resolved_scopes[blk.block_id] = (f"SPLIT ({len(matched_names)}/{len(all_names)})", matched_names)
                tab.block_results[blk.block_id] = BlockExecutionResult(
                    metadata={"input_kind": in_var.kind, "matched_names": matched_names, "excluded_names": excluded_names}
                )

            elif btype == "merge_runs":
                in_col_m = scoped_val
                is_feat_merge = in_var.kind == "features"
                all_in_names = list(in_col_m.names)
                merge_mode = str(p.get("merge_mode") or "single")

                if merge_mode == "groups":
                    raw_groups = [g for g in (p.get("merge_groups") or []) if isinstance(g, dict)]
                    active_groups: list[tuple[str, list[str]]] = []
                    seen_out_names: set[str] = set()
                    for g_idx, g in enumerate(raw_groups):
                        if not bool(g.get("enabled", True)):
                            continue
                        g_src = [rn for rn in (g.get("source_runs") or []) if rn in in_col_m]
                        if not g_src:
                            continue
                        g_name = str(g.get("output_name") or "").strip() or f"merged_group_{g_idx + 1}"
                        if g_name in seen_out_names:
                            raise ValueError(
                                f"Duplicate output run name '{g_name}' across Merge Runs groups. "
                                "Rename one of the groups so every merged output has a unique name."
                            )
                        seen_out_names.add(g_name)
                        active_groups.append((g_name, g_src))

                    if not active_groups:
                        produced_var = _store_var(session, tab, blk, in_var.kind, in_col_m)
                        if produced_var is not None:
                            if is_feat_merge:
                                latest_features = in_col_m
                            else:
                                latest_runs = in_col_m
                                latest_runs_ver = produced_var.version_id
                        blk.last_summary = "No active merge groups"
                        blk.last_operation_desc = (
                            "Click 'Auto-detect similar runs' or '+ Add group' in Settings, "
                            "review output names and run memberships, then click Apply Settings."
                        )
                        tab.resolved_scopes[blk.block_id] = ("SINGLE RUN" if len(all_in_names) == 1 else "BATCH", all_in_names)
                        tab.block_results[blk.block_id] = BlockExecutionResult(
                            metadata={"input_kind": in_var.kind, "merge_mode": "groups", "source_runs": []}
                        )
                    else:
                        replace_orig = bool(p.get("replace_originals", False))
                        emit_standalone = bool(p.get("emit_standalone_var", False))
                        save_npz = bool(p.get("save_npz", False)) and not is_feat_merge
                        resamp_mode = str(p.get("resample_mode") or "none")
                        rng_mode = str(p.get("range_mode") or "intersection")
                        fill_val = float(p.get("fill_value") if p.get("fill_value") is not None else 0.0)

                        merged_objs: list[Any] = []
                        saved_npz_paths: list[str] = []
                        for g_name, g_src in active_groups:
                            if is_feat_merge:
                                m_obj = pl.merge_features(
                                    [in_col_m[rn] for rn in g_src],
                                    run_name=g_name,
                                    active_only=True,
                                )
                            else:
                                m_obj = pl.merge_datasets(
                                    [in_col_m[rn] for rn in g_src],
                                    run_name=g_name,
                                    active_only=True,
                                    resample=resamp_mode,
                                    range_mode=rng_mode,
                                    fill_value=fill_val,
                                )
                                if save_npz:
                                    safe_mname = g_name.replace("/", "_")
                                    primary_dir = Path(session.processed_dir).expanduser()
                                    try:
                                        saved_p = pl.save_dataset_cache(m_obj, primary_dir / f"{safe_mname}.npz")
                                    except OSError:
                                        fb_dir = Path.home() / ".cache" / "pulselab" / "npz" / "merged"
                                        saved_p = pl.save_dataset_cache(m_obj, fb_dir / f"{safe_mname}.npz")
                                    saved_npz_paths.append(str(saved_p))
                            merged_objs.append(m_obj)
                            session.ensure_derived_run_metadata(g_name, g_src)

                        src_to_gidx: dict[str, int] = {}
                        name_to_gidx: dict[str, int] = {}
                        for gi, (g_name, g_src) in enumerate(active_groups):
                            name_to_gidx[g_name] = gi
                            for rn in g_src:
                                src_to_gidx.setdefault(rn, gi)

                        out_col_g: Any = pl.FeatureCollection() if is_feat_merge else pl.RunCollection()
                        inserted_g: set[int] = set()
                        for rn, item in in_col_m.items():
                            if replace_orig and rn in src_to_gidx:
                                gi = src_to_gidx[rn]
                                if gi not in inserted_g:
                                    out_col_g.add(merged_objs[gi], name=active_groups[gi][0])
                                    inserted_g.add(gi)
                                continue
                            if rn in name_to_gidx:
                                gi = name_to_gidx[rn]
                                if gi not in inserted_g:
                                    out_col_g.add(merged_objs[gi], name=active_groups[gi][0])
                                    inserted_g.add(gi)
                                continue
                            out_col_g.add(item, name=rn)
                        for gi, (g_name, _) in enumerate(active_groups):
                            if gi not in inserted_g:
                                out_col_g.add(merged_objs[gi], name=g_name)

                        produced_var = _store_var(session, tab, blk, in_var.kind, out_col_g)
                        if produced_var is not None:
                            if is_feat_merge:
                                latest_features = out_col_g
                            else:
                                latest_runs = out_col_g
                                latest_runs_ver = produced_var.version_id

                        standalone_note = ""
                        standalone_vname = ""
                        if emit_standalone:
                            raw_sv = str(p.get("standalone_var") or "").strip()
                            standalone_vname = (
                                slugify_identifier(raw_sv, default="")
                                if raw_sv
                                else f"{blk.output_var}_groups"
                            )
                            if standalone_vname == blk.output_var:
                                standalone_vname = f"{standalone_vname}_groups"
                            solo_col_g: Any = pl.FeatureCollection() if is_feat_merge else pl.RunCollection()
                            for gi, (g_name, _) in enumerate(active_groups):
                                solo_col_g.add(merged_objs[gi], name=g_name)
                            ev = build_tab_variable(
                                name=standalone_vname,
                                kind=in_var.kind,
                                value=solo_col_g,
                                producer_tab_id=tab_id,
                                producer_block_id=blk.block_id,
                                pinned=blk.pin_output,
                                version_id=session.next_var_version(),
                            )
                            tab.variables[standalone_vname] = ev
                            if blk.pin_output:
                                session.shared_artifacts[standalone_vname] = ev
                            extra_vars.append(ev)
                            standalone_note = f" | exported var `{standalone_vname}`"

                        npz_note = f" | saved {len(saved_npz_paths)} .npz" if saved_npz_paths else ""
                        rep_txt = "replaced originals" if replace_orig else "added to collection"
                        unique_src = sorted({rn for _, gs in active_groups for rn in gs})
                        grp_preview = ", ".join(
                            f"'{gn}' ({len(gs)} runs)" for gn, gs in active_groups[:3]
                        ) + ("…" if len(active_groups) > 3 else "")
                        kind_word = "Pooled" if is_feat_merge else "Merged"
                        blk.last_summary = (
                            f"{kind_word} {len(active_groups)} group(s) ({len(unique_src)} → {len(active_groups)} runs; "
                            f"{len(out_col_g)} total)"
                        )
                        blk.last_operation_desc = (
                            f"{kind_word} {len(active_groups)} group(s): {grp_preview} ({rep_txt}; "
                            f"collection now has {len(out_col_g)} run(s)){npz_note}{standalone_note}."
                        )
                        tab.resolved_scopes[blk.block_id] = (f"{len(active_groups)} GROUPS", out_col_g.names)
                        tab.block_results[blk.block_id] = BlockExecutionResult(
                            metadata={
                                "input_kind": in_var.kind,
                                "merge_mode": "groups",
                                "merged_run_name": active_groups[0][0],
                                "source_runs": unique_src,
                                "npz_path": saved_npz_paths[0] if saved_npz_paths else "",
                                "standalone_var": standalone_vname,
                            }
                        )
                else:
                    chosen_src = [rn for rn in (p.get("source_runs") or []) if rn in in_col_m]
                    if len(chosen_src) == 0:
                        produced_var = _store_var(session, tab, blk, in_var.kind, in_col_m)
                        if produced_var is not None:
                            if is_feat_merge:
                                latest_features = in_col_m
                            else:
                                latest_runs = in_col_m
                                latest_runs_ver = produced_var.version_id
                        blk.last_summary = "No runs selected"
                        blk.last_operation_desc = "Select runs in Settings → Runs to merge, then click Apply Settings."
                        tab.resolved_scopes[blk.block_id] = ("SINGLE RUN" if len(all_in_names) == 1 else "BATCH", all_in_names)
                        tab.block_results[blk.block_id] = BlockExecutionResult(metadata={"input_kind": in_var.kind, "source_runs": []})
                    elif is_feat_merge:
                        merged_name = str(p.get("merged_run_name") or "").strip() or "merged_features"
                        replace_orig = bool(p.get("replace_originals", False))
                        emit_standalone = bool(p.get("emit_standalone_var", False))
                        merged_ft = pl.merge_features(
                            [in_col_m[rn] for rn in chosen_src],
                            run_name=merged_name,
                            active_only=True,
                        )
                        src_set = set(chosen_src)
                        out_fc_m = pl.FeatureCollection()
                        inserted_merged = False
                        for rn, ft in in_col_m.items():
                            if replace_orig and rn in src_set:
                                if not inserted_merged:
                                    out_fc_m.add(merged_ft, name=merged_name)
                                    inserted_merged = True
                                continue
                            if rn == merged_name:
                                continue
                            out_fc_m.add(ft, name=rn)
                        if not inserted_merged:
                            out_fc_m.add(merged_ft, name=merged_name)
                        session.ensure_derived_run_metadata(merged_name, chosen_src)
                        produced_var = _store_var(session, tab, blk, "features", out_fc_m)
                        latest_features = out_fc_m

                        standalone_note = ""
                        standalone_vname = ""
                        if emit_standalone:
                            raw_sv = str(p.get("standalone_var") or "").strip()
                            standalone_vname = (
                                slugify_identifier(raw_sv, default="")
                                if raw_sv
                                else slugify_identifier(merged_name, default="merged_features")
                            )
                            if standalone_vname == blk.output_var:
                                standalone_vname = f"{standalone_vname}_single"
                            solo_fc = pl.FeatureCollection({merged_name: merged_ft})
                            ev = build_tab_variable(
                                name=standalone_vname,
                                kind="features",
                                value=solo_fc,
                                producer_tab_id=tab_id,
                                producer_block_id=blk.block_id,
                                pinned=blk.pin_output,
                                version_id=session.next_var_version(),
                            )
                            tab.variables[standalone_vname] = ev
                            if blk.pin_output:
                                session.shared_artifacts[standalone_vname] = ev
                            extra_vars.append(ev)
                            standalone_note = f" | exported var `{standalone_vname}`"

                        rep_txt = "replaced originals" if replace_orig else "added to collection"
                        blk.last_summary = f"Pooled {len(chosen_src)} feature tables → '{merged_name}' ({merged_ft.num_rows:,} events)"
                        blk.last_operation_desc = (
                            f"Merged {len(chosen_src)} feature tables ({', '.join(chosen_src[:4])}{'…' if len(chosen_src) > 4 else ''}) "
                            f"→ '{merged_name}' ({merged_ft.num_rows:,} events, {rep_txt}; "
                            f"collection now has {len(out_fc_m)} run(s)){standalone_note}."
                        )
                        tab.resolved_scopes[blk.block_id] = (
                            "SINGLE RUN" if len(chosen_src) == 1 else ("BATCH" if len(chosen_src) == len(all_in_names) else f"{len(chosen_src)} RUNS"),
                            out_fc_m.names,
                        )
                        tab.block_results[blk.block_id] = BlockExecutionResult(
                            metadata={
                                "input_kind": "features",
                                "merged_run_name": merged_name,
                                "source_runs": chosen_src,
                                "standalone_var": standalone_vname,
                            }
                        )
                    else:
                        in_runs_m: pl.RunCollection = in_col_m
                        merged_name = str(p.get("merged_run_name") or "").strip() or "merged_run"
                        replace_orig = bool(p.get("replace_originals", False))
                        save_npz = bool(p.get("save_npz", False))
                        emit_standalone = bool(p.get("emit_standalone_var", False))
                        resamp_mode = str(p.get("resample_mode") or "none")
                        rng_mode = str(p.get("range_mode") or "intersection")
                        fill_val = float(p.get("fill_value") if p.get("fill_value") is not None else 0.0)

                        merged_ds = pl.merge_datasets(
                            [in_runs_m[rn] for rn in chosen_src],
                            run_name=merged_name,
                            active_only=True,
                            resample=resamp_mode,
                            range_mode=rng_mode,
                            fill_value=fill_val,
                        )
                        src_set = set(chosen_src)
                        out_runs_m = pl.RunCollection()
                        inserted_merged = False
                        for rn, ds in in_runs_m.items():
                            if replace_orig and rn in src_set:
                                if not inserted_merged:
                                    out_runs_m.add(merged_ds, name=merged_name)
                                    inserted_merged = True
                                continue
                            if rn == merged_name:
                                continue
                            out_runs_m.add(ds, name=rn)
                        if not inserted_merged:
                            out_runs_m.add(merged_ds, name=merged_name)

                        session.ensure_derived_run_metadata(merged_name, chosen_src)

                        npz_note = ""
                        saved_npz_str = ""
                        if save_npz:
                            safe_mname = merged_name.replace("/", "_")
                            primary_dir = Path(session.processed_dir).expanduser()
                            out_npz = primary_dir / f"{safe_mname}.npz"
                            try:
                                saved_p = pl.save_dataset_cache(merged_ds, out_npz)
                            except OSError:
                                fb_dir = Path.home() / ".cache" / "pulselab" / "npz" / "merged"
                                saved_p = pl.save_dataset_cache(merged_ds, fb_dir / f"{safe_mname}.npz")
                            saved_npz_str = str(saved_p)
                            npz_note = f" | saved .npz → `{saved_p.name}`"

                        produced_var = _store_var(session, tab, blk, "runs", out_runs_m)
                        if produced_var is not None:
                            latest_runs = out_runs_m
                            latest_runs_ver = produced_var.version_id

                        standalone_note = ""
                        standalone_vname = ""
                        if emit_standalone:
                            raw_sv = str(p.get("standalone_var") or "").strip()
                            standalone_vname = (
                                slugify_identifier(raw_sv, default="")
                                if raw_sv
                                else slugify_identifier(merged_name, default="merged_run")
                            )
                            if standalone_vname == blk.output_var:
                                standalone_vname = f"{standalone_vname}_single"
                            solo_col = pl.RunCollection({merged_name: merged_ds})
                            ev = build_tab_variable(
                                name=standalone_vname,
                                kind="runs",
                                value=solo_col,
                                producer_tab_id=tab_id,
                                producer_block_id=blk.block_id,
                                pinned=blk.pin_output,
                                version_id=session.next_var_version(),
                            )
                            tab.variables[standalone_vname] = ev
                            if blk.pin_output:
                                session.shared_artifacts[standalone_vname] = ev
                            extra_vars.append(ev)
                            standalone_note = f" | exported var `{standalone_vname}`"

                        rep_txt = "replaced original" if (replace_orig and len(chosen_src) == 1) else ("replaced originals" if replace_orig else "added to collection")
                        if len(chosen_src) == 1:
                            action_lbl = "Renamed" if replace_orig else "Copied"
                            blk.last_summary = f"{action_lbl} '{chosen_src[0]}' → '{merged_name}' ({merged_ds.num_acquisitions:,} acq)"
                            blk.last_operation_desc = (
                                f"{action_lbl} '{chosen_src[0]}' → '{merged_name}' ({merged_ds.num_acquisitions:,} acq, {rep_txt}; "
                                f"collection now has {len(out_runs_m)} run(s)){npz_note}{standalone_note}."
                            )
                        else:
                            blk.last_summary = f"Merged {len(chosen_src)} → '{merged_name}' ({merged_ds.num_acquisitions:,} acq)"
                            blk.last_operation_desc = (
                                f"Merged {len(chosen_src)} runs ({', '.join(chosen_src[:4])}{'…' if len(chosen_src) > 4 else ''}) "
                                f"→ '{merged_name}' ({merged_ds.num_acquisitions:,} acq, {rep_txt}; "
                                f"collection now has {len(out_runs_m)} run(s)){npz_note}{standalone_note}."
                            )
                        tab.resolved_scopes[blk.block_id] = ("SINGLE RUN" if len(chosen_src) == 1 else ("BATCH" if len(chosen_src) == len(all_in_names) else f"{len(chosen_src)} RUNS"), out_runs_m.names)
                        tab.block_results[blk.block_id] = BlockExecutionResult(
                            metadata={
                                "input_kind": "runs",
                                "merged_run_name": merged_name,
                                "source_runs": chosen_src,
                                "npz_path": saved_npz_str,
                                "standalone_var": standalone_vname,
                            }
                        )

            elif btype == "visual_cut":
                cmode = resolve_visual_cut_mode(in_var.kind, p.get("cut_mode"))
                keep_inside = bool(p.get("keep_inside", True))
                invert = not keep_inside
                action_word = "Keep" if keep_inside else "Exclude"
                dropped_runs: list[str] = []

                if in_var.kind == "runs":
                    in_runs = scoped_val
                    y_min = _opt_float(p.get("y_min")) if p.get("use_y_min") else None
                    y_max = _opt_float(p.get("y_max")) if p.get("use_y_max") else None
                    t_lo = _ns_to_s(p.get("x_min")) if p.get("use_x_min") else None
                    t_hi = _ns_to_s(p.get("x_max")) if p.get("use_x_max") else None
                    t_win = (t_lo, t_hi) if (t_lo is not None or t_hi is not None) else None
                    rule_map = {"peak": "peak", "trigger": "any", "stay_inside": "all"}
                    rule = rule_map.get(cmode, "peak")
                    out_runs = pl.RunCollection()
                    kept, total = 0, 0
                    for rn, ds in in_runs.items():
                        total += ds.num_acquisitions
                        if y_min is not None or y_max is not None:
                            mask = pl.filter_waveforms_by_window(
                                ds,
                                min_voltage_v=y_min,
                                max_voltage_v=y_max,
                                time_window_s=t_win,
                                rule=rule,  # type: ignore[arg-type]
                                invert=invert,
                            )
                            new_ds = ds.with_mask(mask, reason=f"visual_cut_{blk.block_id}")
                        else:
                            new_ds = ds
                        if new_ds.num_active_acquisitions == 0:
                            dropped_runs.append(rn)
                        else:
                            out_runs.add(new_ds, name=rn)
                            kept += new_ds.num_active_acquisitions
                    if len(out_runs) == 0:
                        raise ValueError("All runs became empty after Visual Cut — widen thresholds or switch Cut Mode / Keep-Exclude.")
                    latest_runs = out_runs
                    pct = (100.0 * kept / total) if total else 0.0
                    drop_note = f" | dropped empty: {', '.join(dropped_runs)}" if dropped_runs else ""
                    mode_lbl = {"peak": "Peak in Range", "trigger": "Trigger", "stay_inside": "Stay Inside"}[cmode]
                    blk.last_summary = f"{mode_lbl} ({action_word}): {kept}/{total} ({pct:.1f}%)"
                    blk.last_operation_desc = (
                        f"[{scope_label}] {action_word} · {mode_lbl} · V=[{y_min if y_min is not None else '-∞'}, {y_max if y_max is not None else '+∞'}] V"
                        + (f" in T=[{p.get('x_min')}, {p.get('x_max')}] ns" if t_win is not None else "")
                        + f" → kept {kept}/{total} ({pct:.1f}%) across {len(out_runs)} run(s){drop_note}."
                    )
                    produced_var = _store_var(session, tab, blk, "runs", out_runs)
                    latest_runs_ver = produced_var.version_id if produced_var else latest_runs_ver

                elif in_var.kind == "features":
                    in_feats: pl.FeatureCollection = scoped_val
                    faxes = resolve_visual_cut_axes(p.get("feature_axes"), p.get("cut_mode"))
                    rel_mode = str(p.get("relative_mode") or "absolute")
                    ref_fit_name = str(p.get("ref_fit_var") or "").strip()
                    ref_param = str(p.get("ref_param") or "mean")
                    rel_lo = _opt_float(p.get("rel_lo"))
                    rel_hi = _opt_float(p.get("rel_hi"))
                    xc = p.get("x_column") or "area_vs"
                    yc = p.get("y_column") or "peak_amplitude_v"
                    x_min = _opt_float(p.get("x_min")) if p.get("use_x_min", False) else None
                    x_max = _opt_float(p.get("x_max")) if p.get("use_x_max", False) else None
                    y_min = _opt_float(p.get("y_min")) if p.get("use_y_min", False) else None
                    y_max = _opt_float(p.get("y_max")) if p.get("use_y_max", False) else None
                    sync_runs = bool(p.get("sync_masked_runs", True))

                    ref_fit_var = (
                        (tab.variables.get(ref_fit_name) or session.shared_artifacts.get(ref_fit_name))
                        if (rel_mode in ("fit_multiplier", "fit_sigma") and ref_fit_name)
                        else None
                    )
                    if rel_mode in ("fit_multiplier", "fit_sigma") and ref_fit_var is None:
                        raise ValueError("Select a Reference Fit variable (Fit / FitCollection) for Fit-Guided Relative Cut.")

                    out_feats = pl.FeatureCollection()
                    synced_runs = pl.RunCollection() if (sync_runs and len(latest_runs) > 0) else None
                    kept, total = 0, 0
                    any_bound = False

                    for rn, feat in in_feats.items():
                        total += feat.num_rows
                        raw_in_mask: np.ndarray | None = None
                        if rel_mode in ("fit_multiplier", "fit_sigma") and ref_fit_var is not None:
                            fr_ref: pl.FitResult | None = None
                            if ref_fit_var.kind == "fit":
                                fr_ref = ref_fit_var.value
                            elif ref_fit_var.kind == "fit_collection":
                                fr_ref = ref_fit_var.value.get(rn)
                            if fr_ref is None or ref_param not in fr_ref.parameters:
                                dropped_runs.append(rn)
                                continue
                            any_bound = True
                            ref_val = float(fr_ref.parameters[ref_param])
                            if rel_mode == "fit_sigma":
                                sig_val = float(fr_ref.parameters.get("sigma", 0.0))
                                if sig_val <= 0:
                                    raise ValueError(f"Reference fit for '{rn}' has no positive 'sigma' parameter.")
                                raw_in_mask = pl.filter_by_relative_reference(
                                    feat,
                                    column_name=xc,
                                    reference_value=ref_val,
                                    sigma_value=sig_val,
                                    low_sigma=rel_lo if rel_lo is not None else 1.0,
                                    high_sigma=rel_hi if rel_hi is not None else 1.0,
                                    invert=False,
                                )
                            else:
                                raw_in_mask = pl.filter_by_relative_reference(
                                    feat,
                                    column_name=xc,
                                    reference_value=ref_val,
                                    low_factor=rel_lo,
                                    high_factor=rel_hi,
                                    invert=False,
                                )
                        elif faxes == "2d_box" and any(v is not None for v in (x_min, x_max, y_min, y_max)):
                            any_bound = True
                            raw_in_mask = pl.filter_by_2d_box(
                                feat, x_column=xc, y_column=yc, x_range=(x_min, x_max), y_range=(y_min, y_max), invert=False
                            )
                        elif faxes == "1d_y" and (y_min is not None or y_max is not None):
                            any_bound = True
                            raw_in_mask = pl.filter_by_feature_range(
                                feat, column_name=yc, min_value=y_min, max_value=y_max, invert=False
                            )
                        elif faxes == "1d_x" and (x_min is not None or x_max is not None):
                            any_bound = True
                            raw_in_mask = pl.filter_by_feature_range(
                                feat, column_name=xc, min_value=x_min, max_value=x_max, invert=False
                            )

                        if raw_in_mask is None:
                            new_feat = feat
                            final_mask = None
                        elif cmode == "trigger_run":
                            # Trigger mode: keep ENTIRE run if >= 1 event enters the selected region (or exclude entire run if invert)
                            run_triggered = bool(np.any(raw_in_mask))
                            keep_run = (not run_triggered) if invert else run_triggered
                            if not keep_run:
                                dropped_runs.append(rn)
                                continue
                            new_feat = feat
                            final_mask = None
                        else:
                            # In-Region mode: keep ONLY events physically inside (or outside if invert) the region
                            if invert:
                                base_active = feat.active_mask if feat.active_mask is not None else np.ones(feat.num_rows, dtype=bool)
                                final_mask = base_active & ~raw_in_mask
                            else:
                                final_mask = raw_in_mask
                            new_feat = feat.with_mask(final_mask)

                        if new_feat.num_active == 0:
                            dropped_runs.append(rn)
                        else:
                            out_feats.add(new_feat, name=rn)
                            kept += new_feat.num_active
                            if synced_runs is not None and rn in latest_runs:
                                synced_runs.add(
                                    latest_runs[rn].with_mask(final_mask, reason=f"visual_cut_{blk.block_id}")
                                    if final_mask is not None
                                    else latest_runs[rn],
                                    name=rn,
                                )
                    if len(out_feats) == 0:
                        raise ValueError("All runs became empty after Visual Cut — widen bounds or switch Keep/Exclude.")

                    latest_features = out_feats
                    pct = (100.0 * kept / total) if total else 0.0
                    drop_note = f" | dropped empty: {', '.join(dropped_runs)}" if dropped_runs else ""
                    mode_lbl = "Trigger (Whole Run)" if cmode == "trigger_run" else "In Region"
                    if not any_bound:
                        blk.last_summary = "No cut bounds active yet"
                        blk.last_operation_desc = (
                            f"[{scope_label}] Enable thresholds in Settings or open 'Pick Cut Visually', then click Apply."
                        )
                    else:
                        if rel_mode == "fit_multiplier":
                            rel_txt = f"[{rel_lo}, {rel_hi}] × {ref_fit_name}.{ref_param}"
                            blk.last_summary = f"Fit-Guided ({action_word}): {kept}/{total} ({pct:.1f}%)"
                            blk.last_operation_desc = (
                                f"[{scope_label}] {action_word} · Fit-Guided ({rel_txt}) on {xc} → "
                                f"kept {kept}/{total} ({pct:.1f}%) across {len(out_feats)} run(s){drop_note}."
                            )
                        elif rel_mode == "fit_sigma":
                            rel_txt = f"{ref_fit_name}.{ref_param} [-{rel_lo}σ, +{rel_hi}σ]"
                            blk.last_summary = f"Fit-Sigma ({action_word}): {kept}/{total} ({pct:.1f}%)"
                            blk.last_operation_desc = (
                                f"[{scope_label}] {action_word} · Fit-Sigma ({rel_txt}) on {xc} → "
                                f"kept {kept}/{total} ({pct:.1f}%) across {len(out_feats)} run(s){drop_note}."
                            )
                        else:
                            axes_txt = f"{xc} × {yc}" if faxes == "2d_box" else (yc if faxes == "1d_y" else xc)
                            blk.last_summary = f"{mode_lbl} ({action_word}): {kept}/{total} ({pct:.1f}%)"
                            blk.last_operation_desc = (
                                f"[{scope_label}] {action_word} · {mode_lbl} ({faxes.upper()}) on {axes_txt} → "
                                f"kept {kept}/{total} ({pct:.1f}%) across {len(out_feats)} run(s){drop_note}."
                            )
                    produced_var = _store_var(session, tab, blk, "features", out_feats)
                    if synced_runs is not None and len(synced_runs) > 0 and blk.output_var:
                        runs_vname = f"{blk.output_var}_runs"
                        ev = build_tab_variable(
                            name=runs_vname,
                            kind="runs",
                            value=synced_runs,
                            producer_tab_id=tab_id,
                            producer_block_id=blk.block_id,
                            pinned=blk.pin_output,
                            version_id=session.next_var_version(),
                        )
                        tab.variables[runs_vname] = ev
                        if blk.pin_output:
                            session.shared_artifacts[runs_vname] = ev
                        extra_vars.append(ev)
                        latest_runs = synced_runs
                        latest_runs_ver = ev.version_id

                else:  # average_waveforms
                    avgs_in: dict[str, pl.AverageWaveform] = scoped_val
                    y_min = _opt_float(p.get("y_min")) if p.get("use_y_min") else None
                    y_max = _opt_float(p.get("y_max")) if p.get("use_y_max") else None
                    t_lo = _ns_to_s(p.get("x_min")) if p.get("use_x_min") else None
                    t_hi = _ns_to_s(p.get("x_max")) if p.get("use_x_max") else None
                    out_avgs: dict[str, pl.AverageWaveform] = {}

                    for rn, avg in avgs_in.items():
                        t = avg.time_axis_s
                        v = avg.mean_voltage_v
                        if cmode == "crop":
                            pt_mask = np.ones(len(t), dtype=bool)
                            if t_lo is not None:
                                pt_mask &= t >= t_lo
                            if t_hi is not None:
                                pt_mask &= t <= t_hi
                            if y_min is not None:
                                pt_mask &= v >= y_min
                            if y_max is not None:
                                pt_mask &= v <= y_max
                            if invert:
                                pt_mask = ~pt_mask
                            if int(np.sum(pt_mask)) == 0:
                                dropped_runs.append(rn)
                            else:
                                out_avgs[rn] = pl.AverageWaveform(
                                    run_name=avg.run_name,
                                    time_axis_s=t[pt_mask],
                                    mean_voltage_v=v[pt_mask],
                                    std_voltage_v=avg.std_voltage_v[pt_mask],
                                    sem_voltage_v=avg.sem_voltage_v[pt_mask],
                                    num_waveforms_averaged=avg.num_waveforms_averaged,
                                    alignment_method=avg.alignment_method,
                                    vertical_unit=avg.vertical_unit,
                                )
                        else:
                            win_mask = np.ones(len(t), dtype=bool)
                            if t_lo is not None:
                                win_mask &= t >= t_lo
                            if t_hi is not None:
                                win_mask &= t <= t_hi
                            v_sub = v[win_mask] if np.any(win_mask) else v
                            if y_min is None and y_max is None:
                                passed = True
                            elif cmode == "peak":
                                pk = float(np.max(v_sub))
                                passed = True
                                if y_min is not None:
                                    passed &= pk >= y_min
                                if y_max is not None:
                                    passed &= pk <= y_max
                            elif cmode == "trigger":
                                ok = np.ones(len(v_sub), dtype=bool)
                                if y_min is not None:
                                    ok &= v_sub >= y_min
                                if y_max is not None:
                                    ok &= v_sub <= y_max
                                passed = bool(np.any(ok))
                            else:  # stay_inside
                                passed = True
                                if y_min is not None:
                                    passed &= bool(np.min(v_sub) >= y_min)
                                if y_max is not None:
                                    passed &= bool(np.max(v_sub) <= y_max)
                            if invert:
                                passed = not passed
                            if passed:
                                out_avgs[rn] = avg
                            else:
                                dropped_runs.append(rn)

                    if not out_avgs:
                        raise ValueError("No Average Waveforms survived Visual Cut — widen thresholds or switch Cut Mode / Keep-Exclude.")
                    drop_note = f" | dropped: {', '.join(dropped_runs)}" if dropped_runs else ""
                    mode_lbl = {"peak": "Peak in Range", "trigger": "Trigger", "stay_inside": "Stay Inside", "crop": "Crop Region"}[cmode]
                    blk.last_summary = f"Avg {mode_lbl}: {len(out_avgs)}/{len(avgs_in)} runs"
                    blk.last_operation_desc = f"[{scope_label}] {action_word} · {mode_lbl} → kept {len(out_avgs)}/{len(avgs_in)} run(s){drop_note}."
                    produced_var = _store_var(session, tab, blk, "average_waveforms", out_avgs)

                xb_vc, yb_vc = _infer_visual_cut_param_bounds(session, blk, in_var, scoped_val)
                tab.block_results[blk.block_id] = BlockExecutionResult(
                    picker_figure=picker_fig,
                    picker_shape_bindings=picker_bindings,
                    metadata={"input_kind": in_var.kind, "param_bounds": {"x": xb_vc, "y": yb_vc}},
                )

            # ---------------- Plot Blocks ----------------
            elif btype == "waveform_view":
                t_unit = p.get("time_unit") or "ns"
                bindings: list[dict[str, Any]] = []
                tip = "Drag Box Select to stage a Visual Cut, or inspect input waveforms."

                if in_var.kind == "average_waveforms":
                    avgs = scoped_val
                    vmode = p.get("view_mode") or "multi_average"
                    rn = _pick_run(avgs, p.get("run_name"))
                    if vmode == "average" or len(avgs) == 1:
                        fig = pl.plot_average_waveform(
                            avgs[rn], show_std_band=bool(p.get("show_std_band", True)), time_unit=t_unit
                        )
                        blk.last_summary = f"Avg ({rn})"
                        tab.resolved_scopes[blk.block_id] = ("SINGLE RUN", [rn])
                    else:
                        fig = pl.plot_multi_run_average_waveforms(
                            avgs, normalize_peak=bool(p.get("normalize_peak", False)), time_unit=t_unit
                        )
                        blk.last_summary = f"Multi-Run Avg ({len(avgs)})"
                        tab.resolved_scopes[blk.block_id] = ("SINGLE RUN" if len(avgs) == 1 else "BATCH", list(avgs.keys()))
                else:
                    runs_in = scoped_val
                    vmode = p.get("view_mode") or "overlay"
                    rn = _pick_run(runs_in, p.get("run_name"))
                    ds = runs_in[rn]
                    tab.resolved_scopes[blk.block_id] = ("SINGLE RUN", [rn])
                    if vmode == "persistence":
                        fig = pl.plot_persistence_map(ds, time_unit=t_unit)
                        blk.last_summary = f"Persistence ({rn})"
                    else:
                        max_tr = max(1, int(p.get("max_traces") or 25))
                        fig = pl.plot_waveforms_overlay(
                            ds,
                            max_traces=max_tr,
                            time_unit=t_unit,
                            show_legend=None,
                        )
                        anom_tag = ""
                        if bool(p.get("highlight_anomalous_baseline", False)) and ds.num_active_acquisitions > 1:
                            thr_mv = float(p.get("anomaly_threshold_mv") if p.get("anomaly_threshold_mv") not in (None, "") else 5.0)
                            if thr_mv > 0.0:
                                bl_vals, _ = pl.estimate_baseline(ds, window_mode="fraction", fraction=0.05)
                                anom_mask, _ = pl.detect_anomalous_baselines(bl_vals, threshold_v=thr_mv * 1e-3, polarity="positive")
                            else:
                                anom_mask = np.zeros(ds.num_acquisitions, dtype=bool)
                            act_idx = ds.active_indices[: len(fig.data)]
                            for tr_i, acq_i in enumerate(act_idx):
                                if acq_i < len(anom_mask) and bool(anom_mask[acq_i]):
                                    fig.data[tr_i].line.dash = "dash"
                            anom_pct = 100.0 * float(np.mean(anom_mask[ds.active_indices]))
                            anom_tag = f" · {anom_pct:.1f}% anomalous BL dashed"
                        blk.last_summary = f"Overlay ({rn}, {min(max_tr, ds.num_active_acquisitions)} traces{anom_tag})"

                    adj_blk = _find_adjacent_selected_range_block(tab, blk_idx)
                    if adj_blk is not None and vmode != "persistence":
                        bindings = attach_1d_draggable_lines(
                            fig,
                            adj_blk,
                            time_unit=t_unit,
                            pending=tab.pending_edits.get(blk.block_id) or tab.pending_edits.get(adj_blk.block_id),
                            in_kind=in_var.kind,
                        )
                        tip = f"Showing draggable lines for selected adjacent block '{adj_blk.label}'."

                fig.update_layout(
                    height=380,
                    dragmode="select" if not bindings else "zoom",
                    selections=[],
                    uirevision=f"{tab_id}:{blk.block_id}:{in_var.version_id}:{t_unit}:{tab.selection_reset_seq}",
                )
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
                n_bins = max(10, int(p.get("bins") or 200))
                log_y = bool(p.get("log_y", False))
                norm_area = bool(p.get("normalize_area", True))
                rn = _pick_run(in_feats, p.get("run_name"))

                if dmode == "multi_hist":
                    hists = pl.compute_multi_run_histograms(in_feats, col, bins=n_bins)
                    fig = pl.plot_multi_run_histograms(hists, normalize_area=norm_area, log_y=log_y)
                elif dmode == "separate_hist":
                    tab.resolved_scopes[blk.block_id] = ("SINGLE RUN", [rn])
                    feat = in_feats[rn]
                    cols = [c for c in (p.get("metrics") or ["peak_amplitude_v", "area_vs"]) if c in feat.feature_columns]
                    if not cols:
                        cols = [feat.feature_columns[0]]
                    hist_map = {c: pl.compute_feature_histogram(feat, c, bins=n_bins) for c in cols}
                    fig = pl.plot_separate_histograms(hist_map, log_y=log_y)
                else:
                    tab.resolved_scopes[blk.block_id] = ("SINGLE RUN", [rn])
                    hist = pl.compute_feature_histogram(in_feats[rn], col, bins=n_bins)
                    fig = pl.plot_histogram(hist, log_y=log_y)

                fig.update_layout(
                    dragmode="select",
                    height=380,
                    margin={"l": 55, "r": 20, "t": 55, "b": 48},
                    selections=[],
                    uirevision=f"{tab_id}:{blk.block_id}:{in_var.version_id}:{col}:{dmode}:{tab.selection_reset_seq}",
                )
                blk.last_summary = f"{dmode}: {col}"
                tab.block_results[blk.block_id] = BlockExecutionResult(
                    figure=fig,
                    summary_text="Drag horizontally (Box Select) to stage a Visual Cut or Fit Range.",
                    metadata={"run_name": rn if dmode != "multi_hist" else "__ALL__", "x_column": col, "input_kind": "features"},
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
                    tab.resolved_scopes[blk.block_id] = ("SINGLE RUN", [rn])
                    fig = pl.plot_metric_scatter(
                        in_feats[rn], x_column=xc, y_column=yc, mode="density" if smode == "density" else "scatter"
                    )

                fig.update_layout(
                    dragmode="select",
                    height=380,
                    margin={"l": 60, "r": 20, "t": 55, "b": 48},
                    selections=[],
                    uirevision=f"{tab_id}:{blk.block_id}:{in_var.version_id}:{xc}:{yc}:{tab.selection_reset_seq}",
                )
                blk.last_summary = f"{yc} vs {xc}"
                tab.block_results[blk.block_id] = BlockExecutionResult(
                    figure=fig,
                    summary_text="Drag a 2D Box Select to stage a 2D Visual Cut or Fit Range.",
                    metadata={
                        "run_name": rn if smode != "multi_scatter" else "__ALL__",
                        "x_column": xc,
                        "y_column": yc,
                        "input_kind": "features",
                    },
                )

            # ---------------- Powerhouse Fit Function (Single & Batch, All Core Models!) ----------------
            elif btype == "curve_fit":
                model_choice = p.get("model_choice") or "gaussian"
                fmin_global, fmax_global = _opt_float(p.get("fit_min")), _opt_float(p.get("fit_max"))
                per_run = bool(p.get("per_run_ranges", False))
                run_ranges: dict[str, Any] = dict(p.get("run_ranges") or {})
                display_mode = p.get("display_mode") or "overlay"
                show_comp = bool(p.get("show_components", False)) or (model_choice == "multi_gaussian")

                def _range_for_run(rn: str, is_time_ns: bool = False) -> tuple[float, float] | None:
                    lo, hi = fmin_global, fmax_global
                    if per_run and rn in run_ranges:
                        pair = run_ranges[rn]
                        if isinstance(pair, (list, tuple)) and len(pair) == 2:
                            r0, r1 = _opt_float(pair[0]), _opt_float(pair[1])
                            if r0 is not None and r1 is not None:
                                lo, hi = r0, r1
                    if lo is None or hi is None:
                        return None
                    lo, hi = sorted((lo, hi))
                    return (lo * 1e-9, hi * 1e-9) if is_time_ns else (lo, hi)

                fit_bindings: list[dict[str, Any]] = []
                fit_table_head: list[str] = []
                fit_table_rows: list[list[Any]] = []
                summary_txt = ""

                if in_var.kind in ("table", "fit_collection"):
                    # Fit XY trend series directly from Output table or upstream FitCollection!
                    if in_var.kind == "fit_collection":
                        df_src = _build_output_dataframe(session, [in_var])
                    else:
                        df_src = in_var.value
                    num_cols = [
                        c for c in df_src.columns if c != "run_name" and not str(c).endswith("_err") and pd.api.types.is_numeric_dtype(df_src[c])
                    ]
                    if len(num_cols) < 2:
                        raise ValueError(f"Input '{in_var.name}' needs at least 2 numeric columns to fit Y vs X.")
                    xc = p.get("x_column") if p.get("x_column") in num_cols else ("x" if "x" in num_cols else num_cols[0])
                    yc_candidates = [c for c in num_cols if c != xc]
                    yc = p.get("y_column") if p.get("y_column") in num_cols else yc_candidates[0]
                    ec = p.get("y_err_column") or (f"{yc}_err" if f"{yc}_err" in df_src.columns else "")
                    x_arr = df_src[xc].to_numpy(dtype=np.float64)
                    y_arr = df_src[yc].to_numpy(dtype=np.float64)
                    sig_arr = df_src[ec].to_numpy(dtype=np.float64) if (ec and ec in df_src.columns) else None
                    fr_rng = (min(fmin_global, fmax_global), max(fmin_global, fmax_global)) if (fmin_global is not None and fmax_global is not None) else None
                    col_labels = in_var.metadata.get("column_labels") if isinstance(in_var.metadata, dict) else None
                    x_lbl = pretty_axis_label(xc, col_labels)
                    y_lbl = pretty_axis_label(yc, col_labels)
                    fit_res = _fit_1d_arrays(x_arr, y_arr, sig_arr, p, fit_range=fr_rng)
                    fig = pl.plot_xy_fit(
                        x_arr, y_arr, fit_result=fit_res, y_err=sig_arr, x_label=x_lbl, y_label=y_lbl, series_name=in_var.name
                    )
                    line_lo, line_hi = fr_rng if fr_rng is not None else fit_res.fit_range
                    fit_bindings = _attach_fit_range_lines(
                        fig, blk, line_lo, line_hi, disp_scale=1.0, pending=tab.pending_edits.get(blk.block_id)
                    )
                    summary_txt = fit_res.summary_text()
                    blk.last_summary = f"{model_choice} on {y_lbl} vs {x_lbl} ({_fit_gof_tag(fit_res)})"
                    produced_var = _store_var(session, tab, blk, "fit", fit_res, metadata={"run_name": f"{yc}_vs_{xc}"})
                    fit_table_head = produced_var.table_head if produced_var else []
                    fit_table_rows = produced_var.table_rows if produced_var else []

                elif in_var.kind == "features" and (p.get("features_target") or "histogram") == "scatter":
                    fc_in: pl.FeatureCollection = scoped_val
                    xc = p.get("x_column") or "peak_amplitude_v"
                    yc = p.get("y_column") or "area_vs"
                    x_lbl = pretty_axis_label(xc)
                    y_lbl = pretty_axis_label(yc)
                    fits_map: dict[str, pl.FitResult] = {}
                    xy_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
                    for rn, ft in fc_in.items():
                        xv = ft.column(xc, active_only=True)
                        yv = ft.column(yc, active_only=True)
                        fits_map[rn] = _fit_1d_arrays(xv, yv, None, p, fit_range=_range_for_run(rn, is_time_ns=False))
                        xy_map[rn] = (xv, yv)

                    if len(fits_map) == 1:
                        rn0 = next(iter(fits_map))
                        fr0 = fits_map[rn0]
                        fig = pl.plot_xy_fit(xy_map[rn0][0], xy_map[rn0][1], fit_result=fr0, x_label=x_lbl, y_label=y_lbl, series_name=rn0)
                        edit_rn = rn0 if per_run else ""
                        rng0 = _range_for_run(rn0) or fr0.fit_range
                        fit_bindings = _attach_fit_range_lines(fig, blk, rng0[0], rng0[1], per_run_key=edit_rn, pending=tab.pending_edits.get(blk.block_id))
                        summary_txt = fr0.summary_text()
                        produced_var = _store_var(session, tab, blk, "fit", fr0, metadata={"run_name": rn0})
                        fit_table_head, fit_table_rows = (produced_var.table_head, produced_var.table_rows) if produced_var else ([], [])
                        blk.last_summary = f"{model_choice} ({rn0}, {_fit_gof_tag(fr0)})"
                    else:
                        insp = p.get("inspect_run") if p.get("inspect_run") in fits_map else next(iter(fits_map))
                        if display_mode == "single":
                            fig = pl.plot_xy_fit(xy_map[insp][0], xy_map[insp][1], fit_result=fits_map[insp], x_label=x_lbl, y_label=y_lbl, series_name=insp)
                        else:
                            fig = pl.plot_multi_run_scatter(fc_in, x_column=xc, y_column=yc)
                            for rn, fr in fits_map.items():
                                fig.add_trace(go.Scatter(x=fr.x_curve, y=fr.y_curve, mode="lines", name=f"Fit {rn}", line={"width": 2.4}))
                        edit_rn = (p.get("active_edit_run") if p.get("active_edit_run") in fits_map else insp) if per_run else ""
                        rng_e = _range_for_run(edit_rn or insp) or fits_map[edit_rn or insp].fit_range
                        fit_bindings = _attach_fit_range_lines(fig, blk, rng_e[0], rng_e[1], per_run_key=edit_rn, pending=tab.pending_edits.get(blk.block_id))
                        produced_var = _store_var(session, tab, blk, "fit_collection", fits_map, metadata={"x_column": xc, "y_column": yc})
                        fit_table_head, fit_table_rows = _fit_collection_table(fits_map)
                        blk.last_summary = f"Batch {model_choice} ({len(fits_map)} runs)"

                elif in_var.kind == "features":
                    # 1D Histogram Fit (Single Run or Batch!)
                    fc_in = scoped_val
                    col = p.get("metric") or "area_vs"
                    n_bins = max(10, int(p.get("bins") or 200))
                    rebin_to_fit = bool(p.get("rebin_to_fit_range", True))
                    hists_map: dict[str, pl.HistogramResult] = {}
                    fits_map = {}
                    for rn in fc_in.names:
                        fr_run = _range_for_run(rn, is_time_ns=False)
                        val_range: tuple[float, float] | None = None
                        if rebin_to_fit and fr_run is not None:
                            lo_f, hi_f = fr_run
                            span_f = max(hi_f - lo_f, 1e-15)
                            pad_f = 0.05 * span_f
                            raw_col = fc_in[rn].column(col, active_only=True)
                            fin_col = raw_col[np.isfinite(raw_col)]
                            if len(fin_col) > 0:
                                d_lo, d_hi = float(np.min(fin_col)), float(np.max(fin_col))
                                val_range = (
                                    min(lo_f, max(d_lo, lo_f - pad_f)),
                                    max(hi_f, min(d_hi, hi_f + pad_f)),
                                )
                            else:
                                val_range = (lo_f - pad_f, hi_f + pad_f)
                        h = pl.compute_feature_histogram(fc_in[rn], col, bins=n_bins, value_range=val_range)
                        hists_map[rn] = h
                        fits_map[rn] = _fit_1d_arrays(
                            h.bin_centers, h.counts, h.uncertainties, p, fit_range=fr_run, histogram=h
                        )

                    if len(fits_map) == 1:
                        rn0 = next(iter(fits_map))
                        fr0 = fits_map[rn0]
                        h0 = hists_map[rn0]
                        bw0 = float(h0.bin_edges[1] - h0.bin_edges[0]) if len(h0.bin_edges) >= 2 else 1.0
                        fig = pl.plot_histogram(h0, fit_result=fr0, show_gaussian_components=show_comp)
                        if bool(p.get("show_background", True)):
                            bg_y0 = pl.evaluate_fit_background(fr0)
                            if bg_y0 is not None:
                                fig.add_trace(
                                    go.Scatter(
                                        x=fr0.x_curve,
                                        y=bg_y0,
                                        mode="lines",
                                        name="Background",
                                        line={"width": 1.8, "dash": "dot", "color": "#64748b"},
                                    )
                                )
                        edit_rn = rn0 if per_run else ""
                        rng0 = _range_for_run(rn0) or fr0.fit_range
                        fit_bindings = _attach_fit_range_lines(fig, blk, rng0[0], rng0[1], per_run_key=edit_rn, pending=tab.pending_edits.get(blk.block_id))
                        sig0 = pl.compute_peak_significance(fr0)
                        summary_txt = fr0.summary_text() + (f"\n  peak significance = {sig0:.1f} sigma" if sig0 is not None else "")
                        produced_var = _store_var(
                            session,
                            tab,
                            blk,
                            "fit",
                            fr0,
                            metadata={
                                "run_name": rn0,
                                "metric": col,
                                "source_type": "histogram",
                                "hist_bin_width": bw0,
                                "hist_total_counts": float(np.sum(h0.counts)),
                                "hist_max_count": float(np.max(h0.counts)) if len(h0.counts) else 0.0,
                                "peak_significance_sigma": sig0,
                            },
                        )
                        fit_table_head, fit_table_rows = (produced_var.table_head, produced_var.table_rows) if produced_var else ([], [])
                        sig_tag = f", {sig0:.1f}σ" if sig0 is not None else ""
                        blk.last_summary = f"{model_choice} ({rn0}, {_fit_gof_tag(fr0)}{sig_tag})"
                    else:
                        insp = p.get("inspect_run") if p.get("inspect_run") in fits_map else next(iter(fits_map))
                        if display_mode == "single":
                            fig = pl.plot_histogram(hists_map[insp], fit_result=fits_map[insp], show_gaussian_components=show_comp)
                            if bool(p.get("show_background", True)):
                                bg_yi = pl.evaluate_fit_background(fits_map[insp])
                                if bg_yi is not None:
                                    fig.add_trace(
                                        go.Scatter(
                                            x=fits_map[insp].x_curve,
                                            y=bg_yi,
                                            mode="lines",
                                            name="Background",
                                            line={"width": 1.8, "dash": "dot", "color": "#64748b"},
                                        )
                                    )
                        else:
                            fig = pl.plot_multi_run_histograms(hists_map, normalize_area=False)
                            for rn, fr in fits_map.items():
                                fig.add_trace(
                                    go.Scatter(x=fr.x_curve, y=fr.y_curve, mode="lines", name=f"Fit {rn} ({_fit_gof_tag(fr)})", line={"width": 2.4, "dash": "dash"})
                                )
                        edit_rn = (p.get("active_edit_run") if p.get("active_edit_run") in fits_map else insp) if per_run else ""
                        rng_e = _range_for_run(edit_rn or insp) or fits_map[edit_rn or insp].fit_range
                        fit_bindings = _attach_fit_range_lines(fig, blk, rng_e[0], rng_e[1], per_run_key=edit_rn, pending=tab.pending_edits.get(blk.block_id))
                        hist_info = {
                            rn_h: {
                                "bin_width": float(hh.bin_edges[1] - hh.bin_edges[0]) if len(hh.bin_edges) >= 2 else 1.0,
                                "total_counts": float(np.sum(hh.counts)),
                                "max_count": float(np.max(hh.counts)) if len(hh.counts) else 0.0,
                            }
                            for rn_h, hh in hists_map.items()
                        }
                        produced_var = _store_var(
                            session,
                            tab,
                            blk,
                            "fit_collection",
                            fits_map,
                            metadata={"metric": col, "source_type": "histogram", "hist_info": hist_info},
                        )
                        fit_table_head, fit_table_rows = _fit_collection_table(fits_map)
                        blk.last_summary = f"Batch {model_choice} ({len(fits_map)} runs)"

                else:
                    # Average Waveform Fit (Single Run or Batch!)
                    if in_var.kind == "average_waveforms":
                        avgs_map: dict[str, pl.AverageWaveform] = scoped_val
                    else:
                        avgs_map = pl.compute_multi_run_average_waveforms(scoped_val)
                    fits_map = {}
                    peak_rel = bool(p.get("peak_relative_start", False))
                    off_mode = str(p.get("peak_offset_mode") or "samples")
                    off_val = float(p.get("peak_offset_val") if p.get("peak_offset_val") not in (None, "") else 5.0)
                    for rn, avg in avgs_map.items():
                        sem = avg.sem_voltage_v if np.any(avg.sem_voltage_v > 0) else None
                        eff_rng = _range_for_run(rn, is_time_ns=True)
                        if peak_rel and len(avg.time_axis_s) > 2:
                            pk_idx = int(np.argmax(avg.mean_voltage_v))
                            if off_mode == "samples":
                                st_idx = min(len(avg.time_axis_s) - 2, max(0, pk_idx + int(round(off_val))))
                                t_start_s = float(avg.time_axis_s[st_idx])
                            else:
                                t_start_s = float(avg.time_axis_s[pk_idx]) + off_val * 1e-9
                            t_end_s = eff_rng[1] if (eff_rng is not None and eff_rng[1] > t_start_s) else float(avg.time_axis_s[-1])
                            eff_rng = (t_start_s, t_end_s)
                        fits_map[rn] = _fit_1d_arrays(
                            avg.time_axis_s, avg.mean_voltage_v, sem, p, fit_range=eff_rng
                        )

                    if len(fits_map) == 1:
                        rn0 = next(iter(fits_map))
                        fr0 = fits_map[rn0]
                        fig = pl.plot_average_waveform(avgs_map[rn0], fit_result=fr0, time_unit="ns")
                        edit_rn = rn0 if per_run else ""
                        rng_s = _range_for_run(rn0, is_time_ns=True) or fr0.fit_range
                        fit_bindings = _attach_fit_range_lines(
                            fig, blk, rng_s[0] * 1e9, rng_s[1] * 1e9, disp_scale=1.0, unit="ns", per_run_key=edit_rn, pending=tab.pending_edits.get(blk.block_id)
                        )
                        summary_txt = fr0.summary_text()
                        produced_var = _store_var(
                            session, tab, blk, "fit", fr0, metadata={"run_name": rn0, "source_type": "average_waveform"}
                        )
                        fit_table_head, fit_table_rows = (produced_var.table_head, produced_var.table_rows) if produced_var else ([], [])
                        blk.last_summary = f"{model_choice} ({rn0}, {_fit_gof_tag(fr0)})"
                    else:
                        insp = p.get("inspect_run") if p.get("inspect_run") in fits_map else next(iter(fits_map))
                        if display_mode == "single":
                            fig = pl.plot_average_waveform(avgs_map[insp], fit_result=fits_map[insp], time_unit="ns")
                        else:
                            fig = pl.plot_multi_run_average_waveforms(avgs_map, time_unit="ns")
                            for rn, fr in fits_map.items():
                                fig.add_trace(
                                    go.Scatter(x=fr.x_curve * 1e9, y=fr.y_curve, mode="lines", name=f"Fit {rn}", line={"width": 2.4, "dash": "dash"})
                                )
                        edit_rn = (p.get("active_edit_run") if p.get("active_edit_run") in fits_map else insp) if per_run else ""
                        rng_s = _range_for_run(edit_rn or insp, is_time_ns=True) or fits_map[edit_rn or insp].fit_range
                        fit_bindings = _attach_fit_range_lines(
                            fig, blk, rng_s[0] * 1e9, rng_s[1] * 1e9, disp_scale=1.0, unit="ns", per_run_key=edit_rn, pending=tab.pending_edits.get(blk.block_id)
                        )
                        produced_var = _store_var(
                            session, tab, blk, "fit_collection", fits_map, metadata={"source_type": "average_waveform"}
                        )
                        fit_table_head, fit_table_rows = _fit_collection_table(fits_map)
                        blk.last_summary = f"Batch {model_choice} ({len(fits_map)} runs)"

                fig.update_layout(
                    height=380,
                    margin={"l": 55, "r": 20, "t": 55, "b": 65},
                    selections=[],
                    uirevision=(
                        f"{tab_id}:{blk.block_id}:{in_var.version_id}:{p.get('metric')}:{p.get('rebin_to_fit_range', True)}:"
                        f"{fmin_global}:{fmax_global}:{tab.selection_reset_seq}"
                    ),
                )
                tab.block_results[blk.block_id] = BlockExecutionResult(
                    figure=fig,
                    summary_text=summary_txt,
                    table_head=fit_table_head,
                    table_rows=fit_table_rows,
                    shape_bindings=fit_bindings,
                    metadata={"input_kind": in_var.kind},
                )

            elif btype == "single_cell_calibration":
                col = p.get("metric") or "area_vs"
                n_bins = max(10, int(p.get("bins") or 200))
                mode = p.get("mode") or "peaks_linear"
                disp_mode = p.get("display_mode") or "overlay"
                legacy_rn = str(p.get("run_name") or "").strip()

                calibs_map: dict[str, pl.SingleCellCalibration] = {}
                hists_scc: dict[str, pl.HistogramResult] = {}
                avgs_scc: dict[str, pl.AverageWaveform] = {}
                failed_scc: dict[str, str] = {}
                scc_warnings: list[str] = []
                gate_scc = None

                def _check_scc_quality(rn_chk: str, cal_chk: pl.SingleCellCalibration) -> str | None:
                    val_c = float(cal_chk.single_cell_value)
                    err_c = float(cal_chk.single_cell_uncertainty)
                    if not math.isfinite(val_c) or val_c <= 0:
                        return "non-positive 1-cell value"
                    if math.isfinite(err_c) and abs(err_c / val_c) > 0.25:
                        return f"high uncertainty ({100.0 * abs(err_c / val_c):.0f}%)"
                    fr_c = cal_chk.fit_result
                    if fr_c is not None:
                        if fr_c.p_value is not None and math.isfinite(fr_c.p_value) and fr_c.p_value < 1e-3:
                            return f"low fit p-value ({fmt_p_value(fr_c.p_value)})"
                        if fr_c.reduced_chi2 is not None and math.isfinite(fr_c.reduced_chi2) and fr_c.reduced_chi2 > 10.0:
                            return f"high χ²/ndf ({fr_c.reduced_chi2:.1f})"
                    return None

                if mode == "average_waveform_integral":
                    runs_src = scoped_val if in_var.kind == "runs" else latest_runs
                    target_names = [legacy_rn] if (legacy_rn and legacy_rn in runs_src and blk.scope_mode != "subset") else list(runs_src.names)
                    if not target_names:
                        raise ValueError("No runs available for Single-Cell Calibration.")
                    ef = tab.find_first_block("extract_features")
                    gate_scc = (
                        (_ns_to_s(ef.params.get("gate_start_ns")), _ns_to_s(ef.params.get("gate_end_ns")))
                        if ef
                        else None
                    )
                    for rn in target_names:
                        avgs_scc[rn] = pl.compute_average_waveform(runs_src[rn])
                        try:
                            calibs_map[rn] = pl.calibrate_single_cell_from_area(
                                dataset=runs_src[rn], method="average_waveform_integral", integration_gate_s=gate_scc
                            )
                        except Exception as run_exc:
                            if len(target_names) == 1:
                                raise
                            failed_scc[rn] = str(run_exc)
                    all_count = len(in_var.value.names) if in_var.kind == "runs" else len(latest_runs.names)
                    sc_lbl = "SINGLE RUN" if len(target_names) == 1 else ("BATCH" if len(target_names) == all_count else f"{len(target_names)} RUNS")
                    tab.resolved_scopes[blk.block_id] = (sc_lbl, target_names)
                else:
                    if in_var.kind != "features":
                        raise ValueError("Connect a FeatureCollection input for histogram-based Single-Cell Calibration.")
                    fc_scc: pl.FeatureCollection = scoped_val
                    target_names = [legacy_rn] if (legacy_rn and legacy_rn in fc_scc and blk.scope_mode != "subset") else list(fc_scc.names)
                    if not target_names:
                        raise ValueError("No feature runs available for Single-Cell Calibration.")
                    centers_txt = str(p.get("peak_centers") or "").strip()
                    centers = [float(x.strip()) for x in centers_txt.split(",") if x.strip()] if centers_txt else None
                    est = "linear_regression" if mode == "peaks_linear" else "consecutive_mean"
                    for rn in target_names:
                        hist = pl.compute_feature_histogram(fc_scc[rn], col, bins=n_bins)
                        hists_scc[rn] = hist
                        try:
                            if mode in ("peaks_linear", "peaks_consecutive"):
                                calibs_map[rn] = pl.calibrate_single_cell_from_peaks(
                                    hist,
                                    peak_centers=centers,
                                    num_peaks=None if centers else max(2, int(p.get("num_peaks") or 4)),
                                    estimator=est,
                                )
                            else:
                                calibs_map[rn] = pl.calibrate_single_cell_from_area(
                                    features=fc_scc[rn], metric_column=col, method=mode, bins=n_bins
                                )
                        except Exception as run_exc:
                            if len(target_names) == 1:
                                raise
                            failed_scc[rn] = str(run_exc)
                    all_count = len(in_var.value.names)
                    sc_lbl = "SINGLE RUN" if len(target_names) == 1 else ("BATCH" if len(target_names) == all_count else f"{len(target_names)} RUNS")
                    tab.resolved_scopes[blk.block_id] = (sc_lbl, target_names)

                if not calibs_map:
                    first_err = next(iter(failed_scc.values()), "Calibration failed for all runs.")
                    raise ValueError(f"All {len(target_names)} runs failed calibration. First error: {first_err}")

                # Lightweight quality & partial-failure warnings (never aborting good runs in a batch!)
                if failed_scc:
                    fail_list = ", ".join(f"{rn} ({msg})" for rn, msg in list(failed_scc.items())[:5])
                    more = f" +{len(failed_scc) - 5} more" if len(failed_scc) > 5 else ""
                    scc_warnings.append(
                        f"Fit failed on {len(failed_scc)}/{len(target_names)} run(s) — inspect via 'Inspect Single Run': {fail_list}{more}"
                    )
                low_conf = []
                for rn_c, cal_c in calibs_map.items():
                    q_note = _check_scc_quality(rn_c, cal_c)
                    if q_note:
                        low_conf.append(f"{rn_c} ({q_note})")
                if low_conf:
                    more_q = f" +{len(low_conf) - 5} more" if len(low_conf) > 5 else ""
                    scc_warnings.append(
                        f"Low-confidence fit on {len(low_conf)} run(s): {', '.join(low_conf[:5])}{more_q}"
                    )

                if len(target_names) == 1:
                    rn0 = next(iter(calibs_map))
                    calib0 = calibs_map[rn0]
                    fig = (
                        pl.plot_average_waveform(avgs_scc[rn0], integration_gate_s=gate_scc)
                        if mode == "average_waveform_integral"
                        else pl.plot_single_cell_calibration(hists_scc[rn0], calib0)
                    )
                    fig.update_layout(height=380, margin={"l": 55, "r": 20, "t": 55, "b": 48}, uirevision=f"{tab_id}:{blk.block_id}")
                    blk.last_summary = f"{blk.output_var}: {calib0.single_cell_value:.4g} {calib0.unit}"
                    produced_var = _store_var(session, tab, blk, "calibration", calib0, metadata={"run_name": rn0})
                    tab.block_results[blk.block_id] = BlockExecutionResult(
                        figure=fig,
                        summary_text=calib0.summary_text(),
                        warnings=scc_warnings,
                        metadata={"calibration": calib0},
                    )
                else:
                    insp = p.get("inspect_run") if p.get("inspect_run") in target_names else target_names[0]
                    if disp_mode == "single":
                        if insp in calibs_map:
                            fig = (
                                pl.plot_average_waveform(avgs_scc[insp], integration_gate_s=gate_scc)
                                if mode == "average_waveform_integral"
                                else pl.plot_single_cell_calibration(hists_scc[insp], calibs_map[insp])
                            )
                        else:
                            # Allow inspecting failed runs directly by showing their raw histogram / average waveform!
                            if mode == "average_waveform_integral" and insp in avgs_scc:
                                fig = pl.plot_average_waveform(avgs_scc[insp], integration_gate_s=gate_scc)
                            elif insp in hists_scc:
                                fig = pl.plot_histogram(hists_scc[insp])
                            else:
                                fig = empty_figure(f"Calibration failed for '{insp}'")
                            fig.update_layout(title=f"{insp} — Calibration failed: {failed_scc.get(insp, '')}")
                    else:
                        first_unit = next(iter(calibs_map.values())).unit
                        rns = list(calibs_map.keys())
                        vals = [calibs_map[r].single_cell_value for r in rns]
                        errs = [calibs_map[r].single_cell_uncertainty for r in rns]
                        fig = go.Figure(
                            go.Scatter(
                                x=rns,
                                y=vals,
                                error_y={"type": "data", "array": errs, "visible": True},
                                mode="markers+lines",
                                marker={"size": 8},
                                line={"width": 2.0},
                                name=f"1 p.e. [{first_unit}]",
                            )
                        )
                        fig.update_layout(
                            title=f"Batch Single-Cell Calibration ({len(calibs_map)}/{len(target_names)} runs)",
                            xaxis_title="Run",
                            yaxis_title=f"1-Cell Value [{first_unit}]",
                            yaxis={"exponentformat": "power"},
                            template="plotly_white",
                        )
                    fig.update_layout(height=372, margin={"l": 60, "r": 20, "t": 50, "b": 64}, uirevision=f"{tab_id}:{blk.block_id}")
                    produced_var = _store_var(session, tab, blk, "calibration_collection", calibs_map)
                    thead_scc = ["Run", "1-Cell Value", "± Err", "Pedestal", "± Err", "Status"]
                    trows_scc: list[list[Any]] = []
                    for rn_t in target_names:
                        if rn_t in calibs_map:
                            cal_t = calibs_map[rn_t]
                            q_note = _check_scc_quality(rn_t, cal_t)
                            trows_scc.append(
                                [
                                    rn_t,
                                    f"{cal_t.single_cell_value:.6g}",
                                    f"{cal_t.single_cell_uncertainty:.3g}",
                                    f"{cal_t.pedestal_offset:.5g}",
                                    f"{cal_t.pedestal_uncertainty:.3g}",
                                    f"⚠ {q_note}" if q_note else "OK",
                                ]
                            )
                        else:
                            trows_scc.append([rn_t, "—", "—", "—", "—", f"FAILED: {failed_scc[rn_t][:48]}"])
                    warn_tag = f" · ⚠ {len(failed_scc)} failed" if failed_scc else (f" · ⚠ {len(low_conf)} low-conf" if low_conf else "")
                    blk.last_summary = f"Batch 1 p.e. ({len(calibs_map)}/{len(target_names)} runs{warn_tag})"
                    tab.block_results[blk.block_id] = BlockExecutionResult(
                        figure=fig,
                        summary_text=f"Calibrated {len(calibs_map)}/{len(target_names)} runs ({mode}).",
                        warnings=scc_warnings,
                        table_head=thead_scc,
                        table_rows=trows_scc,
                        metadata={"calibration_count": len(calibs_map), "failed_runs": failed_scc},
                    )

            elif btype == "light_yield":
                cname = str(p.get("calib_name") or "").strip()
                calib_var = _lookup_calibration_var(session, tab, cname)
                legacy_rn = str(p.get("run_name") or "").strip()
                pde = _opt_float(p.get("pde")) if p.get("use_pde") else None
                pde_val = pde if (pde is not None and 0 < pde <= 1.0) else None
                energy_kev = float(p.get("energy_kev") or 511.0)
                geom_factor = max(1e-6, float(p.get("geometric_factor") if p.get("geometric_factor") not in (None, "") else 1.0))
                tfac_col = str(p.get("sipm_temp_factor_col") or "").strip()
                tfac_const = max(1e-6, float(p.get("sipm_temp_factor_const") if p.get("sipm_temp_factor_const") not in (None, "") else 1.0))
                syst_rel = max(0.0, float(p.get("systematic_rel_pct") if p.get("systematic_rel_pct") not in (None, "") else 0.0)) / 100.0
                disp_mode = p.get("display_mode") or "overlay"

                def _resolve_sipm_tfac(rn_key: str) -> float:
                    if tfac_col:
                        raw_t = _opt_float(session.run_metadata.get(rn_key, {}).get(tfac_col))
                        if raw_t is not None and raw_t > 0:
                            return float(raw_t)
                    return tfac_const

                ly_map: dict[str, pl.LightYieldResult] = {}
                hists_ly: dict[str, pl.HistogramResult] = {}
                fits_ly: dict[str, pl.FitResult] = {}
                calib_pairs: dict[str, str] = {}

                if in_var.kind in ("fit", "fit_collection"):
                    # Direct calculation from already-fitted peaks (zero hidden re-fit!)
                    fit_param = str(p.get("fit_param") or "mean")
                    if in_var.kind == "fit":
                        rn_single = str(in_var.metadata.get("run_name") or in_var.name)
                        fit_pairs = [(rn_single, in_var.value)]
                    else:
                        fit_pairs = list(scoped_val.items())
                    if not fit_pairs:
                        raise ValueError("No fitted peaks available for Light Yield (WIP).")
                    for rn, fr_in in fit_pairs:
                        if fit_param not in fr_in.parameters:
                            raise ValueError(f"Fit for '{rn}' has no parameter '{fit_param}'.")
                        calib_rn, calib_src = _resolve_calib_for_run(session, calib_var, rn)
                        calib_pairs[rn] = calib_src
                        ly_map[rn] = pl.compute_light_yield(
                            total_signal_value=float(fr_in.parameters[fit_param]),
                            total_signal_uncertainty=float(fr_in.uncertainties.get(fit_param, 0.0)),
                            single_cell_calibration=calib_rn,
                            energy_kev=energy_kev,
                            photon_detection_efficiency=pde_val,
                            run_name=rn,
                            geometric_factor=geom_factor,
                            sipm_temp_factor=_resolve_sipm_tfac(rn),
                            systematic_rel_uncertainty=syst_rel,
                        )
                        fits_ly[rn] = fr_in
                    target_names = [rn for rn, _ in fit_pairs]
                    all_count = len(target_names)
                    sc_lbl = "SINGLE RUN" if len(target_names) == 1 else "BATCH"
                    tab.resolved_scopes[blk.block_id] = (sc_lbl, target_names)
                else:
                    in_feats: pl.FeatureCollection = scoped_val
                    target_names = [legacy_rn] if (legacy_rn and legacy_rn in in_feats and blk.scope_mode != "subset") else list(in_feats.names)
                    if not target_names:
                        raise ValueError("No feature runs available for Light Yield (WIP).")

                    fmin, fmax = _opt_float(p.get("fit_min")), _opt_float(p.get("fit_max"))
                    fit_range = (fmin, fmax) if (fmin is not None and fmax is not None) else None
                    with_bg = bool(p.get("with_linear_bg", True))
                    with_exp_bg = bool(p.get("with_exp_bg", False))
                    n_bins = max(10, int(p.get("bins") or 200))

                    for rn in target_names:
                        calib_rn, calib_src = _resolve_calib_for_run(session, calib_var, rn)
                        calib_pairs[rn] = calib_src
                        feat_target = in_feats[rn]
                        if p.get("add_pe_column", True):
                            feat_target = pl.add_photoelectron_column(feat_target, calib_rn)
                        ly_rn, hist_rn, fit_rn = pl.compute_light_yield_from_photopeak(
                            feat_target,
                            single_cell_calibration=calib_rn,
                            photopeak_fit_range=fit_range,
                            energy_kev=energy_kev,
                            with_linear_background=with_bg and not with_exp_bg,
                            with_exponential_background=with_exp_bg,
                            bins=n_bins,
                            photon_detection_efficiency=pde_val,
                            geometric_factor=geom_factor,
                            sipm_temp_factor=_resolve_sipm_tfac(rn),
                            systematic_rel_uncertainty=syst_rel,
                        )
                        ly_map[rn] = ly_rn
                        hists_ly[rn] = hist_rn
                        fits_ly[rn] = fit_rn

                    all_count = len(in_var.value.names)
                    sc_lbl = "SINGLE RUN" if len(target_names) == 1 else ("BATCH" if len(target_names) == all_count else f"{len(target_names)} RUNS")
                    tab.resolved_scopes[blk.block_id] = (sc_lbl, target_names)

                if len(ly_map) == 1:
                    rn0 = next(iter(ly_map))
                    ly0 = ly_map[rn0]
                    if rn0 in hists_ly:
                        fig = pl.plot_histogram(hists_ly[rn0], fit_result=fits_ly[rn0])
                    else:
                        fr0 = fits_ly[rn0]
                        fig = go.Figure(go.Scatter(x=fr0.x_curve, y=fr0.y_curve, mode="lines", name=f"Fit {rn0}"))
                        fig.update_layout(title=f"Light Yield — {rn0} ({ly0.photoelectrons:.1f} p.e.)", template="plotly_white")
                    fig.update_layout(height=380, margin={"l": 55, "r": 20, "t": 55, "b": 48}, uirevision=f"{tab_id}:{blk.block_id}")
                    blk.last_summary = f"[WIP] {ly0.photoelectrons:.1f} p.e." + (f" ({ly0.photons_per_mev:.0f} ph/MeV)" if ly0.photons_per_mev else "")
                    produced_var = _store_var(session, tab, blk, "light_yield", ly0, metadata={"run_name": rn0, "calib_source": calib_pairs[rn0]})
                    tab.block_results[blk.block_id] = BlockExecutionResult(
                        figure=fig,
                        summary_text="[WIP — pending SiPM non-linearity curve]\n" + ly0.summary_text(),
                        metadata={"light_yield": ly0},
                    )
                else:
                    insp = p.get("inspect_run") if p.get("inspect_run") in ly_map else next(iter(ly_map))
                    if hists_ly:
                        if disp_mode == "single":
                            fig = pl.plot_histogram(hists_ly[insp], fit_result=fits_ly[insp])
                        else:
                            fig = pl.plot_multi_run_histograms(hists_ly, normalize_area=False)
                            for rn, fr in fits_ly.items():
                                fig.add_trace(
                                    go.Scatter(
                                        x=fr.x_curve,
                                        y=fr.y_curve,
                                        mode="lines",
                                        name=f"Fit {rn} ({ly_map[rn].photoelectrons:.0f} p.e.)",
                                        line={"width": 2.2, "dash": "dash"},
                                    )
                                )
                    else:
                        rns_ly = list(ly_map.keys())
                        y_ly = [ly_map[r].photons_per_mev if ly_map[r].photons_per_mev is not None else (ly_map[r].light_yield_pe_per_mev or ly_map[r].photoelectrons) for r in rns_ly]
                        ye_ly = [ly_map[r].photons_per_mev_uncertainty if ly_map[r].photons_per_mev is not None else (ly_map[r].light_yield_uncertainty_pe_per_mev or ly_map[r].photoelectrons_uncertainty) for r in rns_ly]
                        y_lbl_ly = "Intrinsic Yield [ph/MeV]" if any(ly_map[r].photons_per_mev is not None for r in rns_ly) else "Light Yield [p.e./MeV]"
                        fig = go.Figure(
                            go.Scatter(
                                x=rns_ly,
                                y=y_ly,
                                error_y={"type": "data", "array": ye_ly, "visible": True},
                                mode="markers+lines",
                                marker={"size": 8},
                                name=y_lbl_ly,
                            )
                        )
                        fig.update_layout(title=f"Batch Light Yield ({len(ly_map)} runs)", xaxis_title="Run", yaxis_title=y_lbl_ly, template="plotly_white")
                    fig.update_layout(height=380, margin={"l": 55, "r": 20, "t": 55, "b": 60}, uirevision=f"{tab_id}:{blk.block_id}")
                    produced_var = _store_var(session, tab, blk, "light_yield_collection", ly_map, metadata={"calib_pairs": calib_pairs})
                    thead_ly, trows_ly = (produced_var.table_head, produced_var.table_rows) if produced_var else ([], [])
                    blk.last_summary = f"[WIP] Batch LY ({len(ly_map)} runs)"
                    tab.block_results[blk.block_id] = BlockExecutionResult(
                        figure=fig,
                        summary_text=f"[WIP — pending SiPM non-linearity curve] Computed Light Yield across {len(ly_map)} runs.",
                        table_head=thead_ly,
                        table_rows=trows_ly,
                        metadata={"light_yield_count": len(ly_map), "calib_pairs": calib_pairs},
                    )

            # Commit block cache entry on clean execution
            blk.cache_compute_key = compute_key
            blk.cache_output_var = produced_var
            blk.cache_extra_vars = extra_vars
            blk.cache_scope = tab.resolved_scopes.get(blk.block_id)
            cur_res = tab.block_results.get(blk.block_id)
            blk.cache_result = (
                BlockExecutionResult(table_head=list(cur_res.table_head), table_rows=list(cur_res.table_rows), metadata=dict(cur_res.metadata))
                if (blk.has_range_picker and cur_res is not None)
                else cur_res
            )
            blk.cache_summary = blk.last_summary
            blk.cache_op_desc = blk.last_operation_desc

        except Exception as exc:
            if btype == "compute_fn":
                session.clear_compute_metadata_overlay(tab_id, blk.block_id)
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
    metadata: dict[str, Any] | None = None,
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
        metadata=metadata,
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
        per_run_key = str(b.get("per_run_key") or "")

        if (
            existing
            and existing.payload.get("target_block_id") == target_blk.block_id
            and existing.payload.get("start_key") == b["start_key"]
            and str(existing.payload.get("per_run_key") or "") == per_run_key
        ):
            cur_v0 = float(existing.payload["v0"])
            cur_v1 = float(existing.payload["v1"])
        else:
            # Fall back to the other shape's current display coordinate when params are None!
            s0 = _opt_float(target_blk.params.get(b["start_key"]))
            s1 = _opt_float(target_blk.params.get(b["end_key"]))
            if per_run_key:
                rr = (target_blk.params.get("run_ranges") or {}).get(per_run_key)
                if isinstance(rr, (list, tuple)) and len(rr) == 2:
                    s0, s1 = _opt_float(rr[0]), _opt_float(rr[1])
            other_coords = [
                float(fig.layout.shapes[ob["shape_index"]].x0 if axis == "x" else fig.layout.shapes[ob["shape_index"]].y0) / ns_to_disp
                for ob in bindings
                if ob["start_key"] == b["start_key"] and ob["shape_index"] < len(fig.layout.shapes)
            ]
            cur_v0 = s0 if s0 is not None else (min(other_coords) if other_coords else 0.0)
            cur_v1 = s1 if s1 is not None else (max(other_coords) if other_coords else 0.0)

        if axis == "x":
            moved_disp = coords.get("x0", coords.get("x1"))
            if moved_disp is None:
                continue
            moved_val = moved_disp / ns_to_disp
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

        unit = str(b.get("unit") or ("ns" if axis == "x" and b.get("ns_to_disp", 1.0) != 1.0 else ""))

        # Single-line threshold binding (used by 1-to-1 Visual Cut picker: supports 1, 2, 3, or 4 independent lines!)
        if b.get("single_key"):
            skey = str(b["single_key"])
            sibling = next(
                (
                    ob
                    for ob in bindings
                    if ob["shape_index"] != shape_idx
                    and ob["start_key"] == b["start_key"]
                    and ob["end_key"] == b["end_key"]
                ),
                None,
            )
            if sibling is None:
                return PendingVisualEdit(
                    card_block_id=card_block_id,
                    kind="line_range_x" if axis == "x" else "line_range_y",
                    summary=f"{b['kind_label']} → {moved_val:.4g}{(' ' + unit) if unit else ''}",
                    payload={
                        "target_block_id": target_blk.block_id,
                        "kind_label": b["kind_label"],
                        "single_key": skey,
                        "val": moved_val,
                        "unit": unit,
                    },
                )
            # Both min & max lines for this axis are enabled -> preserve partner line coordinate cleanly!
            sib_idx = sibling["shape_index"]
            sib_disp = (
                float(fig.layout.shapes[sib_idx].x0)
                if axis == "x"
                else float(fig.layout.shapes[sib_idx].y0)
            )
            sib_val = sib_disp / float(sibling["ns_to_disp"])
            lo, hi = sorted((moved_val, sib_val))
            return PendingVisualEdit(
                card_block_id=card_block_id,
                kind="line_range_x" if axis == "x" else "line_range_y",
                summary=f"{b['start_key'].split('_')[0].upper()} Cut → [{lo:.4g}, {hi:.4g}]{(' ' + unit) if unit else ''}",
                payload={
                    "target_block_id": target_blk.block_id,
                    "kind_label": b["kind_label"],
                    "start_key": b["start_key"],
                    "end_key": b["end_key"],
                    "v0": lo,
                    "v1": hi,
                    "unit": unit,
                },
            )

        new_v0 = moved_val if b["bound_role"] == "start" else cur_v0
        new_v1 = moved_val if b["bound_role"] == "end" else cur_v1
        lo, hi = sorted((new_v0, new_v1))
        edit_kind = "fit_range_drag" if b.get("is_fit_range") else ("line_range_x" if axis == "x" else "line_range_y")

        return PendingVisualEdit(
            card_block_id=card_block_id,
            kind=edit_kind,
            summary=f"{b['kind_label']} → [{lo:.4g}, {hi:.4g}]{(' ' + unit) if unit else ''}",
            payload={
                "target_block_id": target_blk.block_id,
                "kind_label": b["kind_label"],
                "start_key": b["start_key"],
                "end_key": b["end_key"],
                "v0": lo,
                "v1": hi,
                "unit": unit,
                "per_run_key": per_run_key,
            },
        )
    return None


def parse_plot_box_selection(
    tab: AnalysisTab,
    card_block_id: str,
    selected_data: dict[str, Any] | None,
) -> PendingVisualEdit | None:
    """Decode Plotly Box/X-Select ``selectedData`` on Histogram, 2D Scatter, Waveform View, or Visual Cut picker."""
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
    y0, y1 = (sorted((float(yr[0]), float(yr[1]))) if (yr and len(yr) == 2) else (None, None))

    if src_blk.block_type == "scatter_view" and y0 is not None and y1 is not None:
        xc = res.metadata.get("x_column", "peak_amplitude_v")
        yc = res.metadata.get("y_column", "area_vs")
        return PendingVisualEdit(
            card_block_id=card_block_id,
            kind="selection_2d",
            summary=f"2D Cut: {xc} [{x0:.3g}, {x1:.3g}] & {yc} [{y0:.3g}, {y1:.3g}]",
            payload={
                "input_kind": "features",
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
                "input_kind": "features",
                "x_column": xc,
                "x_min": x0,
                "x_max": x1,
                "run_name": res.metadata.get("run_name", "__ALL__"),
                "default_action": "cut",
            },
        )

    if src_blk.block_type == "waveform_view":
        in_kind = res.metadata.get("input_kind", "runs")
        t_unit = res.metadata.get("time_unit", "ns")
        to_ns = 1.0 if t_unit == "ns" else (1e3 if t_unit == "us" else 1e9)
        tx0, tx1 = x0 * to_ns, x1 * to_ns
        if y0 is not None and y1 is not None:
            return PendingVisualEdit(
                card_block_id=card_block_id,
                kind="selection_2d",
                summary=f"Waveform Cut: T [{tx0:.3g}, {tx1:.3g}] ns & V [{y0:.3g}, {y1:.3g}] V",
                payload={
                    "input_kind": in_kind,
                    "x_min": tx0,
                    "x_max": tx1,
                    "y_min": y0,
                    "y_max": y1,
                    "run_name": res.metadata.get("run_name", "__ALL__"),
                    "default_action": "cut",
                },
            )

    if src_blk.block_type == "visual_cut":
        in_kind = res.metadata.get("input_kind", "features")
        faxes = resolve_visual_cut_axes(src_blk.params.get("feature_axes"), src_blk.params.get("cut_mode"))
        if in_kind in ("runs", "average_waveforms") and y0 is not None and y1 is not None:
            return PendingVisualEdit(
                card_block_id=card_block_id,
                kind="selection_2d",
                summary=f"Cut Box: T [{x0:.3g}, {x1:.3g}] ns & V [{y0:.3g}, {y1:.3g}] V",
                payload={
                    "input_kind": in_kind,
                    "x_min": x0,
                    "x_max": x1,
                    "y_min": y0,
                    "y_max": y1,
                    "default_action": "cut",
                },
            )
        if faxes == "2d_box" and y0 is not None and y1 is not None:
            xc = src_blk.params.get("x_column", "area_vs")
            yc = src_blk.params.get("y_column", "peak_amplitude_v")
            return PendingVisualEdit(
                card_block_id=card_block_id,
                kind="selection_2d",
                summary=f"2D Cut: {xc} [{x0:.3g}, {x1:.3g}] & {yc} [{y0:.3g}, {y1:.3g}]",
                payload={
                    "input_kind": "features",
                    "x_column": xc,
                    "y_column": yc,
                    "x_min": x0,
                    "x_max": x1,
                    "y_min": y0,
                    "y_max": y1,
                    "default_action": "cut",
                },
            )
        col = src_blk.params.get("y_column", "peak_amplitude_v") if faxes == "1d_y" else src_blk.params.get("x_column", "area_vs")
        return PendingVisualEdit(
            card_block_id=card_block_id,
            kind="selection_1d",
            summary=f"1D Cut on {col}: [{x0:.3g}, {x1:.3g}]",
            payload={
                "input_kind": "features",
                "target_axis": "y" if faxes == "1d_y" else "x",
                "x_column": col if faxes != "1d_y" else src_blk.params.get("x_column", "area_vs"),
                "y_column": col if faxes == "1d_y" else src_blk.params.get("y_column", "peak_amplitude_v"),
                "x_min": x0,
                "x_max": x1,
                "default_action": "cut",
            },
        )

    return None
