"""Data models, shared DataPool, Run Metadata, explicit Input->Output variables, and cross-tab dependencies for Studio v3.0."""

from __future__ import annotations

import copy
import re
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go

import pulselab as pl
from pulselab.codegen.naming import slugify_identifier

# ---------------------------------------------------------------------------
# Filename Physical Parameter Auto-Parser (supports both legacy & uniform YYYY-MM-DD_Sample_PTxxx_xxV_Source_SC)
# ---------------------------------------------------------------------------

_DATE_RE = re.compile(r"(?<!\d)(\d{4}-\d{2}-\d{2})(?!\d)")
_PT_RES_RE = re.compile(r"(?<![A-Za-z0-9])PT(\d+(?:\.\d+)?)(?![A-Za-z0-9])", re.IGNORECASE)
_SOURCE_RE = re.compile(
    r"(?<![A-Za-z0-9])(\d{2,3}(?:Na|Am|Co|Cs|Fe|Sr|Ba|Eu|Bi|Mn|Cd|Gd|Cf|Pu)|LED|Dark|Laser)(?![A-Za-z0-9])"
)

_META_UNIT_PATTERNS: tuple[tuple[str, re.Pattern[str], float], ...] = (
    ("voltage_v", re.compile(r"(?<![A-Za-z0-9])(-?\d+(?:\.\d+)?)\s*V(?![A-Za-z])"), 1.0),
    ("voltage_v", re.compile(r"(?<![A-Za-z0-9])(-?\d+(?:\.\d+)?)\s*mV(?![A-Za-z])"), 1e-3),
    ("resistance_ohm", re.compile(r"(?<![A-Za-z0-9])(-?\d+(?:\.\d+)?)\s*(?:Ohm|ohm|Ω)(?![A-Za-z])"), 1.0),
    ("resistance_ohm", re.compile(r"(?<![A-Za-z0-9])(-?\d+(?:\.\d+)?)\s*(?:kOhm|kohm|kΩ)(?![A-Za-z])"), 1e3),
    ("temperature_k", re.compile(r"(?<![A-Za-z0-9])(-?\d+(?:\.\d+)?)\s*K(?![A-Za-z])"), 1.0),
    ("temperature_c", re.compile(r"(?<![A-Za-z0-9])(-?\d+(?:\.\d+)?)\s*(?:degC|°C|C)(?![A-Za-z])"), 1.0),
    ("energy_kev", re.compile(r"(?<![A-Za-z0-9])(-?\d+(?:\.\d+)?)\s*keV(?![A-Za-z])"), 1.0),
    ("energy_kev", re.compile(r"(?<![A-Za-z0-9])(-?\d+(?:\.\d+)?)\s*MeV(?![A-Za-z])"), 1e3),
    ("freq_mhz", re.compile(r"(?<![A-Za-z0-9])(-?\d+(?:\.\d+)?)\s*MHz(?![A-Za-z])"), 1.0),
)


def _round_sig(val: float, sig: int = 8) -> float:
    """Round float to ``sig`` significant figures (NEVER zeroes out 1e-8 V·s values like round(x, 6)!)."""
    return float(f"{float(val):.{sig}g}")


# ---------------------------------------------------------------------------
# Auto-detection of Replicate / Similarly-Named Runs for Merge Runs
# ---------------------------------------------------------------------------

_ISO_DATE_SUFFIX_RE = re.compile(r"\d{4}[-_]\d{2}[-_]\d{2}$")
_SEP_INDEX_SUFFIX_RE = re.compile(r"^(?P<base>.+?)(?:[_\-\s]+#?|\s*\()(?P<idx>\d{1,3})\)?$")
_ATTACHED_INDEX_SUFFIX_RE = re.compile(r"^(?P<base>.+?[A-Za-z])(?P<idx>\d{1,2})$")
_TRAILING_ALPHA_TOKEN_RE = re.compile(r"([A-Za-z]+)$")
_NATURAL_KEY_RE = re.compile(r"(\d+)")

# Trailing alphabetic prefixes that denote physical quantities / hardware channels rather than replicate numbers
_PROTECTED_NUMERIC_PREFIXES = frozenset(
    {"pt", "ch", "hv", "na", "am", "cs", "co", "ba", "eu", "sr", "fe", "cd", "mn", "bi", "pb", "ge", "si", "v", "k", "c"}
)


def _natural_sort_key(name: str) -> tuple[Any, ...]:
    parts = _NATURAL_KEY_RE.split(name)
    return tuple((0, int(p)) if p.isdigit() else (1, p.lower()) for p in parts)


def _extract_similar_run_base(run_name: str) -> str:
    """Return the canonical base name of ``run_name`` after stripping a trailing replicate index.

    Examples:
        - ``2026-12-22_CTC_PT762_..._long_HT_n`` & ``..._long_HT_n2`` -> ``..._long_HT_n``
        - ``2026-12-22_CTC_PT762_..._long_n`` & ``..._long_n2`` & ``..._long_n3`` -> ``..._long_n``
        - ``CTC_50V_1`` & ``CTC_50V_2`` -> ``CTC_50V``
        - ``CTC_PT842`` & ``CTC_PT843`` -> kept separate (``PT`` prefix is protected)
    """
    s = str(run_name or "").strip()
    if not s or _ISO_DATE_SUFFIX_RE.search(s):
        return s

    m_sep = _SEP_INDEX_SUFFIX_RE.match(s)
    if m_sep:
        base = m_sep.group("base").rstrip("_- ")
        if base:
            return base

    m_att = _ATTACHED_INDEX_SUFFIX_RE.match(s)
    if m_att:
        base = m_att.group("base")
        tok_m = _TRAILING_ALPHA_TOKEN_RE.search(base)
        tok = tok_m.group(1).lower() if tok_m else ""
        if tok and tok not in _PROTECTED_NUMERIC_PREFIXES:
            return base

    return s


def detect_similar_run_groups(run_names: list[str] | tuple[str, ...]) -> list[dict[str, Any]]:
    """Group similarly named runs (differing only by a trailing replicate number) for review in Merge Runs.

    Only groups with at least 2 runs are returned; singletons remain ungrouped.
    Each returned dict has ``{"id", "enabled", "output_name", "source_runs"}``.
    """
    buckets: dict[str, list[str]] = {}
    order: list[str] = []
    seen: set[str] = set()
    for raw in run_names:
        rn = str(raw or "").strip()
        if not rn or rn in seen:
            continue
        seen.add(rn)
        base = _extract_similar_run_base(rn)
        if base not in buckets:
            buckets[base] = []
            order.append(base)
        buckets[base].append(rn)

    groups: list[dict[str, Any]] = []
    g_idx = 1
    for base in order:
        members = buckets[base]
        if len(members) < 2:
            continue
        sorted_members = sorted(members, key=_natural_sort_key)
        groups.append(
            {
                "id": f"grp_{g_idx}",
                "enabled": True,
                "output_name": base,
                "source_runs": sorted_members,
            }
        )
        g_idx += 1
    return groups


def parse_metadata_from_run_name(run_name: str) -> dict[str, Any]:
    """Extract numeric & categorical physical parameters embedded in a run filename.

    Supports both uniform lab naming (``2026-12-17_CTC_PT880_51.2V_241Am_22Na_SC_1``)
    and legacy naming (``CTC_52.9V_1001Ohm_SC``).
    """
    base = run_name.split("/")[-1]
    found: dict[str, Any] = {}

    # 1. PT1000 resistance tag (e.g. PT802 -> 802.0 Ohm) takes priority for resistance_ohm
    pt_m = _PT_RES_RE.search(base)
    if pt_m:
        try:
            found["resistance_ohm"] = float(pt_m.group(1))
        except ValueError:
            pass

    # 2. Standard numeric unit patterns (voltage_v, legacy Ohm, temperature, energy, freq)
    for col, pat, scale in _META_UNIT_PATTERNS:
        if col in found:
            continue
        m = pat.search(base)
        if m:
            try:
                found[col] = _round_sig(float(m.group(1)) * scale, 9)
            except ValueError:
                pass

    # 3. Date (YYYY-MM-DD)
    date_m = _DATE_RE.search(base)
    if date_m:
        found["date"] = date_m.group(1)

    # 4. Sample name (token right after date, or leading pure-alpha token like CTC / LYSO)
    tokens = [tok for tok in base.split("_") if tok]
    if tokens:
        cand_idx = 1 if (_DATE_RE.fullmatch(tokens[0]) and len(tokens) > 1) else 0
        cand = tokens[cand_idx]
        if (
            re.fullmatch(r"[A-Za-z][A-Za-z0-9-]*", cand)
            and not _PT_RES_RE.fullmatch(cand)
            and not _SOURCE_RE.fullmatch(cand)
            and cand.upper() not in ("SC", "BIASTBD")
            and not cand.lower().startswith("run")
        ):
            found["sample"] = cand

    # 5. Radioactive / optical source(s) (supports multi-source e.g. 241Am_22Na -> "241Am, 22Na")
    srcs = list(dict.fromkeys(_SOURCE_RE.findall(base)))
    if srcs:
        found["sources"] = ", ".join(srcs)

    # 6. Single-cell flag
    if any(tok.upper() == "SC" for tok in tokens):
        found["run_type"] = "SC"
    elif "date" in found or "sources" in found or pt_m:
        found["run_type"] = "normal"

    return found


# ---------------------------------------------------------------------------
# Built-in Starter Presets for the Flexible 'Compute' Block
# ---------------------------------------------------------------------------

COMPUTE_PRESETS: dict[str, dict[str, Any]] = {
    "custom": {
        "label": "Custom Python",
        "sync_to_metadata": False,
        "code": (
            "# Selected variables are available by name, plus `meta` (DataFrame), `run_metadata` (dict), np, pd, pl.\n"
            "# Assign your output to `result` (DataFrame, dict, FeatureCollection, RunCollection, FitResult, or scalar).\n"
            "result = meta.copy()\n"
        ),
    },
    "pt1000_temp": {
        "label": "PT1000 Resistance → Temperature (°C, K)",
        "sync_to_metadata": True,
        "code": (
            "# Exact IEC 60751 / Callendar-Van Dusen inversion for PT1000 (accurate above & below 0 °C)\n"
            "R0, A, B, C = 1000.0, 3.9083e-3, -5.775e-7, -4.183e-12\n"
            "def pt1000_to_c(R):\n"
            "    if R is None or not np.isfinite(R):\n"
            "        return np.nan\n"
            "    if R >= R0:\n"
            "        return (-A + np.sqrt(A**2 - 4 * B * (1.0 - R / R0))) / (2 * B)\n"
            "    T = (R - R0) / (R0 * A)\n"
            "    for _ in range(8):\n"
            "        f = R0 * (1 + A*T + B*T**2 + C*(T - 100.0)*T**3) - R\n"
            "        df = R0 * (A + 2*B*T + C*(4*T**3 - 300.0*T**2))\n"
            "        T -= f / df\n"
            "    return float(T)\n"
            "\n"
            "df = meta.copy()\n"
            "df['temperature_c'] = [pt1000_to_c(r) for r in df['resistance_ohm']]\n"
            "df['temperature_k'] = df['temperature_c'] + 273.15\n"
            "result = df\n"
        ),
    },
    "ly_ratio": {
        "label": "Peak / Single-Cell → Photoelectrons & LY",
        "sync_to_metadata": False,
        "code": (
            "# Select your photopeak fit (first) and single-cell fit/calibration (second) in Source Variables.\n"
            "# Adjust energy_mev & parameter names as needed.\n"
            "energy_mev = 0.0595  # e.g. 241Am 59.5 keV (use 0.511 for 22Na)\n"
            "v_list = list(inputs.values())\n"
            "peak_src, sc_src = v_list[0], v_list[1]\n"
            "rows = []\n"
            "for rn, p_fit in (peak_src.items() if isinstance(peak_src, dict) else [('run', peak_src)]):\n"
            "    p_val, p_err = p_fit.parameters['mean'], p_fit.uncertainties['mean']\n"
            "    if isinstance(sc_src, dict):\n"
            "        sc_fit = sc_src.get(rn, next(iter(sc_src.values())))\n"
            "        sc_val, sc_err = sc_fit.parameters['mean'], sc_fit.uncertainties['mean']\n"
            "    elif hasattr(sc_src, 'single_cell_value'):\n"
            "        sc_val, sc_err = sc_src.single_cell_value, sc_src.single_cell_uncertainty\n"
            "    else:\n"
            "        sc_val, sc_err = sc_src.parameters['mean'], sc_src.uncertainties['mean']\n"
            "    n_pe = p_val / sc_val\n"
            "    n_pe_err = abs(n_pe) * np.sqrt((p_err / p_val)**2 + (sc_err / sc_val)**2)\n"
            "    rows.append({\n"
            "        'run_name': rn,\n"
            "        **run_metadata.get(rn, {}),\n"
            "        'photoelectrons': n_pe,\n"
            "        'photoelectrons_err': n_pe_err,\n"
            "        'light_yield_pe_per_mev': n_pe / energy_mev,\n"
            "        'light_yield_pe_per_mev_err': n_pe_err / energy_mev,\n"
            "    })\n"
            "result = pd.DataFrame(rows)\n"
        ),
    },
    "feature_col": {
        "label": "Add Derived Feature Column",
        "sync_to_metadata": False,
        "code": (
            "# Select a FeatureCollection variable in Source Variables to derive a new per-event column.\n"
            "fc_in = next(iter(inputs.values()))\n"
            "out = pl.FeatureCollection()\n"
            "for rn, ft in fc_in.items():\n"
            "    area = ft.column('area_vs', active_only=False)\n"
            "    amp = ft.column('peak_amplitude_v', active_only=False)\n"
            "    ratio = np.divide(area, amp, out=np.full_like(area, np.nan), where=np.abs(amp) > 1e-12)\n"
            "    out.add(ft.add_column('eff_width_s', ratio), name=rn)\n"
            "result = out\n"
        ),
    },
}


# ---------------------------------------------------------------------------
# Plug-and-play Block Catalog (Studio v3.0 — 5 categories, 16 blocks)
# ---------------------------------------------------------------------------

BLOCK_CATALOG: dict[str, dict[str, Any]] = {
    # Processing (Baseline Subtraction FIRST, Invert Polarity SECOND)
    "baseline_subtraction": {
        "category": "Processing",
        "label": "Baseline Subtraction",
        "description": "Subtract per-acquisition pre-trigger baseline over a time window or leading record fraction.",
        "produces_plot": False,
        "has_range_picker": True,
        "supports_batch": True,
        "default_scope": "batch",
        "badge_code": "SIG",
        "input_kinds": ("runs",),
        "output_kind": "runs",
        "output_prefix": "runs_bl",
        "default_params": {
            "window_mode": "time",  # "time" | "fraction"
            "window_start_ns": -140.0,
            "window_end_ns": -20.0,
            "fraction": 0.05,
            "method": "median",
            "clamp_to_axis": False,
            "anomaly_threshold_mv": 5.0,
        },
    },
    "invert_polarity": {
        "category": "Processing",
        "label": "Invert Polarity",
        "description": "Flip waveform voltage polarity (V -> -V).",
        "produces_plot": False,
        "has_range_picker": False,
        "supports_batch": True,
        "default_scope": "batch",
        "badge_code": "SIG",
        "input_kinds": ("runs",),
        "output_kind": "runs",
        "output_prefix": "runs_inv",
        "default_params": {},
    },
    "smoothing_filter": {
        "category": "Processing",
        "label": "Smoothing Filter",
        "description": "Moving average, Butterworth low-pass, or Savitzky-Golay filter.",
        "produces_plot": False,
        "has_range_picker": False,
        "supports_batch": True,
        "default_scope": "batch",
        "badge_code": "SIG",
        "input_kinds": ("runs",),
        "output_kind": "runs",
        "output_prefix": "runs_filt",
        "default_params": {
            "filter_type": "moving_average",
            "window_samples": 5,
            "cutoff_mhz": 80.0,
            "polyorder": 3,
        },
    },
    "time_alignment": {
        "category": "Processing",
        "label": "Time Alignment",
        "description": "Align waveforms in time on peak or leading-edge crossing (with optional sub-sample t=0).",
        "produces_plot": False,
        "has_range_picker": False,
        "supports_batch": True,
        "default_scope": "batch",
        "badge_code": "SIG",
        "input_kinds": ("runs",),
        "output_kind": "runs",
        "output_prefix": "runs_aligned",
        "default_params": {
            "method": "leading_edge",
            "threshold_fraction": 0.5,
            "polarity": "positive",
            "set_zero_at_crossing": False,
            "subsample_interpolation": False,
            "pre_trigger_fraction": 0.10,
        },
    },
    "crop_time_window": {
        "category": "Processing",
        "label": "Crop Time Window",
        "description": "Trim waveforms to an inclusive time range [start, end] ns.",
        "produces_plot": False,
        "has_range_picker": True,
        "supports_batch": True,
        "default_scope": "batch",
        "badge_code": "SIG",
        "input_kinds": ("runs",),
        "output_kind": "runs",
        "output_prefix": "runs_crop",
        "default_params": {
            "start_ns": -100.0,
            "end_ns": 220.0,
            "clamp_to_axis": False,
        },
    },
    "resample_grid": {
        "category": "Processing",
        "label": "Resample / Standardize Grid",
        "description": "Explicitly resample runs onto a common time grid (dt & window) and standardize vertical units/scale.",
        "produces_plot": False,
        "has_range_picker": False,
        "supports_batch": True,
        "default_scope": "batch",
        "badge_code": "SIG",
        "input_kinds": ("runs",),
        "output_kind": "runs",
        "output_prefix": "runs_grid",
        "default_params": {
            "dt_mode": "coarsest",  # "coarsest" | "finest" | "explicit"
            "target_dt_ns": 1.0,
            "range_mode": "intersection",  # "intersection" | "union" | "explicit"
            "range_start_ns": None,
            "range_end_ns": None,
            "fill_value": 0.0,
            "normalize_units": True,
            "scale_factor": 1.0,
        },
    },
    # Features & Transforms
    "compute_average_waveform": {
        "category": "Features & Transforms",
        "label": "Compute Average Waveform",
        "description": "Compute sample-wise mean, std, and SEM across active waveforms for each run.",
        "produces_plot": False,
        "has_range_picker": False,
        "supports_batch": True,
        "default_scope": "batch",
        "badge_code": "TRF",
        "input_kinds": ("runs",),
        "output_kind": "average_waveforms",
        "output_prefix": "avg_wfm",
        "default_params": {
            "run_filter": "__ALL__",
        },
    },
    "extract_features": {
        "category": "Features & Transforms",
        "label": "Extract Features",
        "description": "Extract pulse features from Waveforms or Average Waveforms, summary stats from Features, or parameter tables from Fits/Calibrations.",
        "produces_plot": False,
        "has_range_picker": True,
        "supports_batch": True,
        "default_scope": "batch",
        "badge_code": "TRF",
        "input_kinds": (
            "runs",
            "average_waveforms",
            "features",
            "fit_collection",
            "fit",
            "calibration_collection",
            "calibration",
            "light_yield_collection",
            "light_yield",
        ),
        "output_kind": "auto",
        "output_prefix": "features",
        "default_params": {
            "gate_mode": "window",  # "window" | "full_record"
            "peak_start_ns": -10.0,
            "peak_end_ns": 80.0,
            "gate_start_ns": -10.0,
            "gate_end_ns": 200.0,
            "polarity": "positive",
            "integration_method": "trapezoid",
            "impedance_ohm": None,
            "include_timing": False,
            "clamp_windows": True,
            "include_baseline_deviation": False,
        },
    },
    "split_runs": {
        "category": "Features & Transforms",
        "label": "Split Runs",
        "description": "Select a subset of runs manually or by name pattern (optionally saving excluded runs to a second variable).",
        "produces_plot": False,
        "has_range_picker": False,
        "supports_batch": False,
        "default_scope": "batch",
        "badge_code": "TRF",
        "input_kinds": (
            "runs",
            "features",
            "average_waveforms",
            "fit_collection",
            "calibration_collection",
            "light_yield_collection",
            "table",
        ),
        "output_kind": "auto",
        "output_prefix": "subset",
        "default_params": {
            "select_mode": "pattern",  # "pattern" | "manual"
            "pattern": "*_SC*",
            "use_regex": False,
            "case_sensitive": False,
            "invert": False,
            "selected_names": [],
            "emit_excluded": False,
            "excluded_var": "",
        },
    },
    "merge_runs": {
        "category": "Features & Transforms",
        "label": "Merge Runs",
        "description": "Combine selected runs (waveforms or features) into one pooled run, with optional explicit resampling, replace, .npz save, or standalone variable.",
        "produces_plot": False,
        "has_range_picker": False,
        "supports_batch": False,
        "default_scope": "batch",
        "badge_code": "TRF",
        "input_kinds": ("runs", "features"),
        "output_kind": "auto",
        "output_prefix": "merged",
        "default_params": {
            "merge_mode": "single",  # "single" | "groups"
            "source_runs": [],
            "merged_run_name": "merged_run",
            "merge_groups": [],  # list[{"id": str, "enabled": bool, "output_name": str, "source_runs": list[str]}]
            "replace_originals": False,
            "resample_mode": "none",  # "none" | "coarsest" | "finest"
            "range_mode": "intersection",  # "intersection" | "union"
            "fill_value": 0.0,
            "save_npz": False,
            "emit_standalone_var": False,
            "standalone_var": "",
        },
    },
    "visual_cut": {
        "category": "Features & Transforms",
        "label": "Visual Cut",
        "description": "Unified visual cut (Peak, Trigger, Stay Inside, In Region, Fit-Guided Relative, Crop) on Waveforms, Features, or Average Waveforms.",
        "produces_plot": False,
        "has_range_picker": True,
        "supports_batch": True,
        "default_scope": "batch",
        "badge_code": "CUT",
        "input_kinds": ("runs", "features", "average_waveforms"),
        "output_kind": "auto",
        "output_prefix": "cut",
        "default_params": {
            "cut_mode": "auto",  # runs/avg: "peak"|"trigger"|"stay_inside"|"crop"; features: "in_region"|"trigger_run"
            "feature_axes": "1d_x",  # for features: "1d_x" | "1d_y" | "2d_box"
            "relative_mode": "absolute",  # "absolute" | "fit_multiplier" | "fit_sigma"
            "ref_fit_var": "",
            "ref_param": "mean",
            "rel_lo": 0.98,
            "rel_hi": 1.10,
            "keep_inside": True,
            "use_x_min": False,
            "use_x_max": False,
            "use_y_min": False,
            "use_y_max": True,
            "x_column": "area_vs",
            "y_column": "peak_amplitude_v",
            "x_min": None,
            "x_max": None,
            "y_min": None,
            "y_max": None,
            "sync_masked_runs": True,
            "target_run": "__ALL__",
            "source_plot_id": "",
        },
    },
    "compute_fn": {
        "category": "Features & Transforms",
        "label": "Compute",
        "description": "Flexible Python calculation taking 1+ variables & Run Metadata to produce a new variable (e.g. PT1000→T, LY).",
        "produces_plot": False,
        "has_range_picker": False,
        "supports_batch": False,
        "default_scope": "compute",
        "badge_code": "fx",
        "input_kinds": (
            "runs",
            "features",
            "average_waveforms",
            "fit",
            "fit_collection",
            "calibration",
            "calibration_collection",
            "light_yield",
            "light_yield_collection",
            "table",
        ),
        "output_kind": "auto",
        "output_prefix": "calc",
        "default_params": {
            "source_vars": [],
            "preset": "custom",
            "code": COMPUTE_PRESETS["custom"]["code"],
            "sync_to_metadata": False,
        },
    },
    # Plots & Output
    "waveform_view": {
        "category": "Plots & Output",
        "label": "Waveform View",
        "description": "Visualize a RunCollection (Overlay / Persistence) or an AverageWaveform variable.",
        "produces_plot": True,
        "has_range_picker": False,
        "supports_batch": False,
        "default_scope": "single",
        "badge_code": "PLT",
        "input_kinds": ("runs", "average_waveforms"),
        "output_kind": None,
        "output_prefix": "",
        "default_params": {
            "view_mode": "overlay",
            "run_name": "",
            "max_traces": 25,
            "time_unit": "ns",
            "normalize_peak": False,
            "show_std_band": True,
            "highlight_anomalous_baseline": False,
            "anomaly_threshold_mv": 5.0,
        },
    },
    "histogram_view": {
        "category": "Plots & Output",
        "label": "1D Histogram",
        "description": "Single, Side-by-Side, or Multi-Run overlaid histograms with interactive selection.",
        "produces_plot": True,
        "has_range_picker": False,
        "supports_batch": True,
        "default_scope": "batch",
        "badge_code": "PLT",
        "input_kinds": ("features",),
        "output_kind": None,
        "output_prefix": "",
        "default_params": {
            "dist_mode": "multi_hist",
            "run_name": "",
            "metric": "area_vs",
            "metrics": ["peak_amplitude_v", "area_vs"],
            "bins": 200,
            "log_y": False,
            "normalize_area": True,
        },
    },
    "scatter_view": {
        "category": "Plots & Output",
        "label": "2D Scatter / Density",
        "description": "Cross-metric 2D correlation with interactive Box-Select cuts.",
        "produces_plot": True,
        "has_range_picker": False,
        "supports_batch": True,
        "default_scope": "batch",
        "badge_code": "PLT",
        "input_kinds": ("features",),
        "output_kind": None,
        "output_prefix": "",
        "default_params": {
            "scatter_mode": "multi_scatter",
            "run_name": "",
            "x_column": "peak_amplitude_v",
            "y_column": "area_vs",
        },
    },
    "output_view": {
        "category": "Plots & Output",
        "label": "Output",
        "description": "Inspect numeric tables, plot parameter trends (± err) vs Run Metadata, or overlay multiple variables with customizable styles.",
        "produces_plot": True,
        "has_range_picker": False,
        "supports_batch": False,
        "default_scope": "output",
        "badge_code": "OUT",
        "input_kinds": (
            "fit",
            "fit_collection",
            "calibration",
            "calibration_collection",
            "light_yield",
            "light_yield_collection",
            "features",
            "average_waveforms",
            "runs",
            "table",
        ),
        "output_kind": "table",
        "output_prefix": "out",
        "default_params": {
            "output_mode": "table",  # "table" | "trend" | "overlay"
            "source_vars": [],
            "x_source": "run_index",  # "run_index" | "run_name" | "meta:<col>" | "param:<key>" | "manual"
            "manual_x": "",
            "y_series": [],
            "y2_series": [],
            "dual_y": False,
            "show_error_bars": True,
            "plot_style": "markers+lines",
            "overlay_metric": "area_vs",
            "overlay_bins": 200,
            "overlay_normalize": False,
            "overlay_norm_mode": "none",  # "none" | "density" | "peak"
            "overlay_hist_style": "step",  # "step" | "filled" | "bars"
            "overlay_match_fit_scale": True,
            "overlay_show_fit_data": False,
            "x_min": None,
            "x_max": None,
            "y_min": None,
            "y_max": None,
            "log_x": False,
            "log_y": False,
            "plot_title": "",
            "x_label": "",
            "y_label": "",
            "y2_label": "",
            "color_palette": "default",
            "color_by": "auto",
            "line_width": 2.0,
            "trace_opacity": 0.90,
            "legend_pos": "bottom",
            "show_grid": True,
            "pub_frame": False,
            "paper_mode_enabled": False,
            "paper_card_fit": "fit_width",
            "paper_card_full_width": True,
            "paper_spec": {},
        },
    },
    # Fitting & Calibration
    "curve_fit": {
        "category": "Fitting & Calibration",
        "label": "Fit Function",
        "description": "Multi-input (Histogram, Avg Waveform, 2D Scatter, Output Series) single/batch fitting with all core models.",
        "produces_plot": True,
        "has_range_picker": False,
        "supports_batch": True,
        "default_scope": "batch",
        "badge_code": "FIT",
        "input_kinds": ("features", "average_waveforms", "runs", "table", "fit_collection"),
        "output_kind": "fit",
        "output_prefix": "fit",
        "default_params": {
            "run_name": "",
            "features_target": "histogram",  # "histogram" | "scatter"
            "metric": "area_vs",
            "x_column": "",
            "y_column": "",
            "y_err_column": "",
            "bins": 200,
            "model_choice": "gaussian",  # linear|gaussian|gaussian_linear|gaussian_exp|multi_gaussian|exponential|double_exponential|custom
            "num_peaks": 4,
            "with_linear_bg": False,
            "show_background": True,
            "auto_guess": True,
            "initial_guess": "",
            "bounds_text": "",
            "use_errors": True,
            "rebin_to_fit_range": True,
            "peak_relative_start": False,
            "peak_offset_mode": "samples",  # "samples" | "ns"
            "peak_offset_val": 5.0,
            "multi_start": True,
            "fit_min": None,
            "fit_max": None,
            "per_run_ranges": False,
            "run_ranges": {},
            "active_edit_run": "",
            "display_mode": "overlay",  # "overlay" | "single"
            "inspect_run": "",
            "show_components": False,
            "custom_code": "def custom_model(x, amp, mean, sigma):\n    return amp * np.exp(-0.5 * ((x - mean) / sigma) ** 2)",
        },
    },
    "single_cell_calibration": {
        "category": "Fitting & Calibration",
        "label": "Single-Cell Calibration",
        "description": "Single-run or batch 1 p.e. calibration (finger peaks or direct area), shareable across tabs.",
        "produces_plot": True,
        "has_range_picker": False,
        "supports_batch": True,
        "default_scope": "batch",
        "badge_code": "CAL",
        "input_kinds": ("features", "runs"),
        "output_kind": "calibration",
        "output_prefix": "calib_spe",
        "default_params": {
            "run_name": "",
            "mode": "peaks_linear",
            "metric": "area_vs",
            "bins": 120,
            "num_peaks": 4,
            "peak_centers": "",
            "display_mode": "overlay",
            "inspect_run": "",
        },
    },
    "light_yield": {
        "category": "Fitting & Calibration",
        "label": "Light Yield (WIP)",
        "description": "[WIP] Single-run or batch photoelectron conversion & crystal light yield from Features or pre-fitted peaks, with all physical factors explicit.",
        "produces_plot": True,
        "has_range_picker": False,
        "supports_batch": True,
        "default_scope": "batch",
        "badge_code": "CAL",
        "input_kinds": ("features", "fit", "fit_collection"),
        "output_kind": "light_yield",
        "output_prefix": "ly",
        "default_params": {
            "run_name": "",
            "calib_name": "",
            "energy_kev": 511.0,
            "pde": 0.40,
            "use_pde": True,
            "geometric_factor": 1.0,
            "sipm_temp_factor_col": "",
            "sipm_temp_factor_const": 1.0,
            "systematic_rel_pct": 0.0,
            "fit_param": "mean",
            "fit_min": None,
            "fit_max": None,
            "with_linear_bg": True,
            "with_exp_bg": False,
            "bins": 200,
            "add_pe_column": True,
            "display_mode": "overlay",
            "inspect_run": "",
        },
    },
    # Organization
    "section_note": {
        "category": "Organization",
        "label": "Section / Note",
        "description": "Text / Markdown separator card to organize cells (exports as Markdown cell in .ipynb and comment in .py).",
        "produces_plot": False,
        "has_range_picker": False,
        "supports_batch": False,
        "default_scope": "note",
        "badge_code": "MD",
        "input_kinds": (),
        "output_kind": None,
        "output_prefix": "",
        "default_params": {
            "title": "Section Title",
            "text": "",
        },
    },
}

CATALOG_CATEGORIES: tuple[str, ...] = (
    "Processing",
    "Features & Transforms",
    "Plots & Output",
    "Fitting & Calibration",
    "Organization",
)


@dataclass
class RunLoadRecord:
    """Provenance record for one run loaded into the shared DataPool."""

    run_name: str
    filename: str
    source_path: str
    format_name: str = "auto"
    max_acquisitions: int | None = None


@dataclass
class PipelineBlock:
    """One explicit Colab-style cell inside an AnalysisTab pipeline."""

    block_id: str
    block_type: str
    label: str
    enabled: bool = True
    comment: str = ""
    params: dict[str, Any] = field(default_factory=dict)
    input_var: str = ""  # empty => auto-chain from previous compatible step
    output_var: str = ""
    pin_output: bool = False
    scope_mode: str = "batch"  # "batch" | "subset" | "single" | "output" | "note"
    target_runs: list[str] = field(default_factory=list)
    picker_run: str = "__COMPARE_AVG__"  # "__COMPARE_AVG__" or a specific run name
    show_inline_picker: bool = False
    collapsed: bool = False
    sort_col: int | None = None
    sort_asc: bool = True
    active_range_target: str = "gate"  # "peak"|"gate" for extract_features; "x"|"y" for visual_cut 2D
    last_error: str | None = None
    last_summary: str = ""
    last_operation_desc: str = ""

    # Incremental execution & picker caches (zero recompute on cache hits)
    cache_compute_key: tuple[Any, ...] | None = field(default=None, repr=False)
    cache_output_var: Any = field(default=None, repr=False)
    cache_extra_vars: list[Any] = field(default_factory=list, repr=False)
    cache_scope: tuple[str, list[str]] | None = field(default=None, repr=False)
    cache_result: Any = field(default=None, repr=False)
    cache_summary: str = field(default="", repr=False)
    cache_op_desc: str = field(default="", repr=False)
    cache_picker_key: tuple[Any, ...] | None = field(default=None, repr=False)
    cache_picker_fig: Any = field(default=None, repr=False)
    cache_picker_bindings: list[dict[str, Any]] = field(default_factory=list, repr=False)

    def invalidate_cache(self) -> None:
        self.cache_compute_key = None
        self.cache_output_var = None
        self.cache_extra_vars = []
        self.cache_scope = None
        self.cache_result = None
        self.cache_picker_key = None
        self.cache_picker_fig = None
        self.cache_picker_bindings = []

    @property
    def supports_batch(self) -> bool:
        return bool(BLOCK_CATALOG[self.block_type]["supports_batch"])

    @property
    def produces_plot(self) -> bool:
        return bool(BLOCK_CATALOG[self.block_type]["produces_plot"])

    @property
    def has_range_picker(self) -> bool:
        return bool(BLOCK_CATALOG[self.block_type]["has_range_picker"])

    @property
    def category(self) -> str:
        return str(BLOCK_CATALOG[self.block_type]["category"])

    @property
    def output_kind(self) -> str | None:
        return BLOCK_CATALOG[self.block_type]["output_kind"]

    @property
    def input_kinds(self) -> tuple[str, ...]:
        return tuple(BLOCK_CATALOG[self.block_type]["input_kinds"])

    @property
    def badge_code(self) -> str:
        return str(BLOCK_CATALOG[self.block_type].get("badge_code", "TRF"))


@dataclass
class TabVariable:
    """Named data variable produced by a step (inspectable as a table in the Variables panel)."""

    name: str
    kind: str  # "runs" | "features" | "average_waveforms" | "fit" | "fit_collection" | "calibration" | "light_yield" | "table"
    value: Any
    producer_tab_id: str
    producer_block_id: str | None = None
    pinned: bool = False
    version_id: int = 0
    summary: str = ""
    table_head: list[str] = field(default_factory=list)
    table_rows: list[list[Any]] = field(default_factory=list)
    table_built: bool = False
    is_preview: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class BlockExecutionResult:
    """Visual and diagnostic output produced by executing one PipelineBlock."""

    figure: go.Figure | None = None
    picker_figure: go.Figure | None = None
    paper_preview_uri: str | None = None
    summary_text: str = ""
    error: str | None = None
    warnings: list[str] = field(default_factory=list)
    # Optional tabular data rendered directly inside a Fit Function or Output card
    table_head: list[str] = field(default_factory=list)
    table_rows: list[list[Any]] = field(default_factory=list)
    # Each binding maps Plotly shape_index -> {"target_block_id", "axis", "start_key", "end_key", "bound_role", ...}
    shape_bindings: list[dict[str, Any]] = field(default_factory=list)
    picker_shape_bindings: list[dict[str, Any]] = field(default_factory=list)
    is_preview: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class PendingVisualEdit:
    """Unapplied graphical interaction staged on a card (Preview -> explicit Apply)."""

    card_block_id: str
    kind: str  # "line_range_x" | "line_range_y" | "selection_1d" | "selection_2d" | "fit_range_drag"
    summary: str
    payload: dict[str, Any]


@dataclass
class ExportValidationResult:
    """Dependency & ordering check for multi-tab code/notebook export."""

    valid: bool
    ordered_tab_ids: list[str]
    missing_dependencies: dict[str, list[str]] = field(default_factory=dict)
    order_violations: list[str] = field(default_factory=list)
    required_tab_ids: list[str] = field(default_factory=list)
    messages: list[str] = field(default_factory=list)


@dataclass
class AnalysisTab:
    """Independent Colab-like analysis workspace living in a top-bar tab."""

    tab_id: str
    title: str
    selected_runs: list[str] = field(default_factory=list)  # empty => all runs in shared DataPool
    blocks: list[PipelineBlock] = field(default_factory=list)
    selected_block_id: str | None = None
    selected_var_name: str = ""
    var_sort_col: int | None = None
    var_sort_asc: bool = True
    overview_sort_col: int | None = None
    overview_sort_asc: bool = True
    grid_columns: int = 2

    # Explicit per-card pending graphical edits (zero global layout jump)
    pending_edits: dict[str, PendingVisualEdit] = field(default_factory=dict)
    selection_reset_seq: int = 0

    # Cached outputs from latest pipeline execution
    variables: dict[str, TabVariable] = field(default_factory=dict)
    resolved_inputs: dict[str, str] = field(default_factory=dict)
    resolved_scopes: dict[str, tuple[str, list[str]]] = field(default_factory=dict)
    last_processed_runs: pl.RunCollection = field(default_factory=pl.RunCollection)
    last_features: pl.FeatureCollection = field(default_factory=pl.FeatureCollection)
    block_results: dict[str, BlockExecutionResult] = field(default_factory=dict)
    _cached_raw_key: tuple[Any, ...] | None = field(default=None, repr=False)
    _cached_raw_var: TabVariable | None = field(default=None, repr=False)

    def get_block(self, block_id: str | None) -> PipelineBlock | None:
        if not block_id:
            return None
        for blk in self.blocks:
            if blk.block_id == block_id:
                return blk
        return None

    def find_first_block(self, block_type: str, enabled_only: bool = True) -> PipelineBlock | None:
        for blk in self.blocks:
            if blk.block_type == block_type and (not enabled_only or blk.enabled):
                return blk
        return None

    def block_index(self, block_id: str) -> int:
        for idx, blk in enumerate(self.blocks):
            if blk.block_id == block_id:
                return idx
        return -1

    def find_downstream_fit_for_viewer(self, viewer_block_id: str) -> PipelineBlock | None:
        """Return an existing downstream ``curve_fit`` block targeting ``viewer_block_id`` (or None)."""
        src_idx = self.block_index(viewer_block_id)
        if src_idx < 0:
            return None
        src_resolved_in = self.resolved_inputs.get(viewer_block_id, "")
        matches: list[PipelineBlock] = []
        for j in range(src_idx + 1, len(self.blocks)):
            cand = self.blocks[j]
            if cand.block_type != "curve_fit":
                continue
            cand_src = str(cand.params.get("source_plot_id") or "")
            cand_in = cand.input_var or self.resolved_inputs.get(cand.block_id, "")
            if (
                cand_src == viewer_block_id
                or j == src_idx + 1
                or (src_resolved_in and cand_in == src_resolved_in)
            ):
                matches.append(cand)
        if not matches:
            return None
        for m in matches:
            if m.block_id == self.selected_block_id:
                return m
        return matches[0]


@dataclass
class StudioSession:
    """Server-side RAM session holding the shared DataPool, Run Metadata, AnalysisTabs, and Pinned variables."""

    session_id: str
    raw_runs: pl.RunCollection = field(default_factory=pl.RunCollection)
    run_records: dict[str, RunLoadRecord] = field(default_factory=dict)
    base_run_metadata: dict[str, dict[str, Any]] = field(default_factory=dict)
    base_run_metadata_columns: list[str] = field(default_factory=list)
    compute_meta_overlays: dict[tuple[str, str], tuple[list[str], dict[str, dict[str, Any]]]] = field(
        default_factory=dict
    )
    run_metadata: dict[str, dict[str, Any]] = field(default_factory=dict)
    run_metadata_columns: list[str] = field(default_factory=list)
    meta_sort_col: str = "run_name"
    meta_sort_asc: bool = True
    loaded_folder: str | None = None
    processed_dir: str = field(default_factory=lambda: str(Path.home() / ".cache" / "pulselab" / "npz"))
    prefer_processed_cache: bool = True
    folder_layout: str = "auto"
    last_cache_hits: int = 0
    suggested_colab_data_dir: str = "/content/drive/MyDrive/PulseLabData"
    restored_project_name: str | None = None
    restored_project_path: str | None = None
    restored_project_title: str = "PulseLab Analysis"
    needs_data_reimport: bool = False
    active_theme: dict[str, Any] = field(default_factory=dict)
    folder_catalog: list[dict[str, Any]] = field(default_factory=list)
    excluded_catalog_files: list[str] = field(default_factory=list)
    catalog_edit_mode: bool = False
    catalog_override_open: bool = False
    catalog_warning_rules: dict[str, Any] = field(
        default_factory=lambda: {
            "group_by_type": True,
            "check_duration": True,
            "check_dt": True,
            "check_unit": True,
            "check_pretrigger": True,
            "expected_duration_ns": "",
            "expected_dt_ns": "",
            "expected_unit": "",
        }
    )
    catalog_status_overrides: dict[str, str] = field(default_factory=dict)
    catalog_metadata_overrides: dict[str, dict[str, Any]] = field(default_factory=dict)
    pt1000_params: dict[str, Any] = field(
        default_factory=lambda: {
            "mode": "iec60751",  # "iec60751" | "linear"
            "source_col": "resistance_ohm",
            "r0": 1000.0,
            "a": 3.9083e-3,
            "b": -5.775e-7,
            "c": -4.183e-12,
            "linear_slope": 0.2597,
            "linear_offset": -259.7,
        }
    )
    active_figure_studio_block_id: str | None = None
    figure_studio_active_panel: int = 0
    figure_composer_notes_scope: str = "panel"  # "panel" | "all"
    _bins_slider_echo: dict[str, tuple[int, int]] = field(default_factory=dict, repr=False)
    _autofocus_block_id: str | None = field(default=None, repr=False)

    tabs: dict[str, AnalysisTab] = field(default_factory=dict)
    tab_order: list[str] = field(default_factory=list)
    active_tab_id: str = ""
    shared_artifacts: dict[str, TabVariable] = field(default_factory=dict)
    raw_version: int = 0
    meta_version: int = 0
    _var_version_seq: int = 0
    _tab_counter: int = 0
    _block_counter: int = 0
    _stats_cache: dict[tuple[int, int], tuple[float, float, float, float, float, float]] = field(
        default_factory=dict, repr=False
    )
    _preview_avg_cache: dict[tuple[int, int], pl.AverageWaveform] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if not self.tab_order:
            self.create_tab(title="Analysis 1")

    def next_var_version(self) -> int:
        self._var_version_seq += 1
        return self._var_version_seq

    def get_dataset_stats(self, ds: pl.WaveformDataset) -> tuple[float, float, float, float, float, float]:
        """Return cached (t_min_ns, t_max_ns, v_min, v_max, mean_v, peak_v) for a WaveformDataset."""
        key = (id(ds.voltages), ds.num_active_acquisitions)
        cached = self._stats_cache.get(key)
        if cached is not None:
            return cached
        t_min_ns = float(ds.time_axis_s[0] * 1e9) if len(ds.time_axis_s) else -100.0
        t_max_ns = float(ds.time_axis_s[-1] * 1e9) if len(ds.time_axis_s) else 250.0
        act = ds.active_voltages
        if act.size > 0:
            stride = max(1, act.shape[0] // 2000)
            sample = act[::stride]
            v_min = float(np.nanmin(sample))
            v_max = float(np.nanmax(sample))
            mean_v = float(np.mean(sample, dtype=np.float64))
            peak_v = v_max
        else:
            v_min, v_max, mean_v, peak_v = -1.0, 1.0, float("nan"), float("nan")
        res = (t_min_ns, t_max_ns, v_min, v_max, mean_v, peak_v)
        if len(self._stats_cache) > 512:
            self._stats_cache.clear()
        self._stats_cache[key] = res
        return res

    @staticmethod
    def _detect_drive_mount_subpath(root: Path) -> str | None:
        """If ``root`` lives under an rclone/FUSE Google Drive mount, return its relative subpath."""
        try:
            resolved = root.resolve()
        except OSError:
            resolved = root
        proc_mounts = Path("/proc/mounts")
        if proc_mounts.exists():
            try:
                for line in proc_mounts.read_text(encoding="utf-8", errors="ignore").splitlines():
                    parts = line.split()
                    if len(parts) >= 3 and "rclone" in parts[2]:
                        mp = Path(parts[1].replace("\\040", " "))
                        if resolved == mp:
                            return ""
                        if mp in resolved.parents:
                            return str(resolved.relative_to(mp)).replace("\\", "/")
            except OSError:
                pass
        for idx, part in enumerate(resolved.parts):
            low = part.lower()
            if (low.startswith("gdrive") and "cache" not in low) or low in ("googledrive", "google drive", "mydrive"):
                tail = resolved.parts[idx + 1 :]
                return "/".join(tail)
        return None

    # ------------------------------------------------------------------
    # Run Metadata Management (Base + Per-Compute-Block Overlay Provenance)
    # ------------------------------------------------------------------

    def _ordered_overlay_keys(self) -> list[tuple[str, str]]:
        ordered: list[tuple[str, str]] = []
        valid_set: set[tuple[str, str]] = set()
        for tid in self.tab_order:
            tab = self.tabs.get(tid)
            if tab is None:
                continue
            for blk in tab.blocks:
                k = (tid, blk.block_id)
                if k in self.compute_meta_overlays and blk.enabled and blk.block_type == "compute_fn":
                    ordered.append(k)
                    valid_set.add(k)
        # Drop any orphaned overlays whose tab/block no longer exists
        stale = [k for k in self.compute_meta_overlays if k not in valid_set]
        for k in stale:
            self.compute_meta_overlays.pop(k, None)
        return ordered

    def get_effective_metadata_excluding(
        self, exclude_tab_id: str | None = None, exclude_block_id: str | None = None
    ) -> tuple[list[str], dict[str, dict[str, Any]]]:
        """Return effective (columns, metadata_by_run) excluding one Compute block's own overlay."""
        eff_cols = list(self.base_run_metadata_columns)
        eff_meta: dict[str, dict[str, Any]] = {rn: dict(entry) for rn, entry in self.base_run_metadata.items()}
        for k in self._ordered_overlay_keys():
            if exclude_tab_id is not None and exclude_block_id is not None and k == (exclude_tab_id, exclude_block_id):
                continue
            ocols, omap = self.compute_meta_overlays[k]
            for c in ocols:
                if c not in eff_cols:
                    eff_cols.append(c)
            for rn, vals in omap.items():
                if rn in self.raw_runs or rn in eff_meta or rn in self.run_records:
                    eff_meta.setdefault(rn, {}).update(vals)
        return eff_cols, eff_meta

    def rebuild_effective_run_metadata(self, bump_version: bool = True) -> bool:
        """Reconstruct ``run_metadata`` & ``run_metadata_columns`` cleanly from base + active Compute overlays."""
        eff_cols, eff_meta = self.get_effective_metadata_excluding(None, None)
        changed = (eff_cols != self.run_metadata_columns) or (eff_meta != self.run_metadata)
        self.run_metadata_columns = eff_cols
        self.run_metadata = eff_meta
        if changed and bump_version:
            self.meta_version += 1
        return changed

    def set_compute_metadata_overlay(
        self,
        tab_id: str,
        block_id: str,
        cols: list[str],
        values_by_run: dict[str, dict[str, Any]],
    ) -> bool:
        """Atomically replace a Compute block's synced metadata overlay (zero duplicates on rename!)."""
        key = (tab_id, block_id)
        if not cols:
            return self.clear_compute_metadata_overlay(tab_id, block_id)
        clean_cols = list(dict.fromkeys(str(c) for c in cols))
        clean_map = {rn: dict(v) for rn, v in values_by_run.items() if v}
        prev = self.compute_meta_overlays.get(key)
        if prev == (clean_cols, clean_map):
            return self.rebuild_effective_run_metadata(bump_version=True)
        self.compute_meta_overlays[key] = (clean_cols, clean_map)
        return self.rebuild_effective_run_metadata(bump_version=True)

    def clear_compute_metadata_overlay(self, tab_id: str, block_id: str) -> bool:
        """Remove a Compute block's synced metadata overlay, restoring base / other overlays cleanly."""
        key = (tab_id, block_id)
        if key not in self.compute_meta_overlays:
            return False
        self.compute_meta_overlays.pop(key, None)
        return self.rebuild_effective_run_metadata(bump_version=True)

    def compute_synced_column_set(self) -> set[str]:
        """Return metadata column names currently supplied by active Compute block overlays."""
        synced: set[str] = set()
        for k in self._ordered_overlay_keys():
            ocols, _ = self.compute_meta_overlays[k]
            synced.update(ocols)
        return synced

    def auto_parse_run_metadata(self, run_names: list[str] | None = None) -> list[str]:
        """Auto-extract numeric & categorical tags from loaded run names into base metadata."""
        targets = list(run_names) if run_names is not None else self.raw_runs.names
        added_cols: list[str] = []
        numeric_priority = ("resistance_ohm", "voltage_v", "temperature_c", "temperature_k", "energy_kev", "freq_mhz")
        for rn in targets:
            parsed = parse_metadata_from_run_name(rn)
            if not parsed:
                continue
            entry = self.base_run_metadata.setdefault(rn, {})
            ordered_keys = [k for k in numeric_priority if k in parsed] + [k for k in parsed if k not in numeric_priority]
            for col in ordered_keys:
                val = parsed[col]
                if col not in self.base_run_metadata_columns:
                    self.base_run_metadata_columns.append(col)
                    added_cols.append(col)
                entry.setdefault(col, val)
        if targets:
            changed = self.rebuild_effective_run_metadata(bump_version=True)
            if not changed:
                self.meta_version += 1
        return added_cols

    def add_metadata_column(self, col_name: str) -> str:
        clean = slugify_identifier(col_name, default="param")
        if clean not in self.base_run_metadata_columns:
            self.base_run_metadata_columns.append(clean)
            for rn in self.raw_runs.names:
                self.base_run_metadata.setdefault(rn, {})
            self.rebuild_effective_run_metadata(bump_version=True)
        return clean

    def remove_metadata_column(self, col_name: str) -> None:
        changed = False
        if col_name in self.base_run_metadata_columns:
            self.base_run_metadata_columns = [c for c in self.base_run_metadata_columns if c != col_name]
            for entry in self.base_run_metadata.values():
                entry.pop(col_name, None)
            changed = True
        for k, (ocols, omap) in list(self.compute_meta_overlays.items()):
            if col_name in ocols:
                new_cols = [c for c in ocols if c != col_name]
                for entry in omap.values():
                    entry.pop(col_name, None)
                if new_cols:
                    self.compute_meta_overlays[k] = (new_cols, omap)
                else:
                    self.compute_meta_overlays.pop(k, None)
                changed = True
        if changed:
            self.rebuild_effective_run_metadata(bump_version=True)

    def convert_pt1000_metadata(self, params: dict[str, Any] | None = None) -> int:
        """Convert PT1000 resistance column into ``temperature_c`` and ``temperature_k`` using editable constants."""
        cfg = dict(self.pt1000_params)
        if params:
            cfg.update({k: v for k, v in params.items() if v is not None and v != ""})
            self.pt1000_params = cfg

        mode = str(cfg.get("mode") or "iec60751")
        src_col = str(cfg.get("source_col") or "resistance_ohm")
        r0 = float(cfg.get("r0") or 1000.0)
        a_coef = float(cfg.get("a") if cfg.get("a") is not None else 3.9083e-3)
        b_coef = float(cfg.get("b") if cfg.get("b") is not None else -5.775e-7)
        c_coef = float(cfg.get("c") if cfg.get("c") is not None else -4.183e-12)
        lin_slope = float(cfg.get("linear_slope") if cfg.get("linear_slope") is not None else 0.2597)
        lin_offset = float(cfg.get("linear_offset") if cfg.get("linear_offset") is not None else -259.7)

        def _r_to_c(r_val: float) -> float:
            if mode == "linear":
                return float(lin_slope * r_val + lin_offset)
            if r_val >= r0 and abs(b_coef) > 1e-18:
                disc = a_coef**2 - 4.0 * b_coef * (1.0 - r_val / r0)
                if disc >= 0.0:
                    return float((-a_coef + np.sqrt(disc)) / (2.0 * b_coef))
            t_cur = (r_val - r0) / (r0 * a_coef) if abs(r0 * a_coef) > 1e-18 else 0.0
            for _ in range(10):
                f_val = r0 * (1.0 + a_coef * t_cur + b_coef * t_cur**2 + c_coef * (t_cur - 100.0) * t_cur**3) - r_val
                df_val = r0 * (a_coef + 2.0 * b_coef * t_cur + c_coef * (4.0 * t_cur**3 - 300.0 * t_cur**2))
                if abs(df_val) < 1e-18:
                    break
                t_cur -= f_val / df_val
            return float(t_cur)

        converted = 0
        for col in ("temperature_c", "temperature_k"):
            if col not in self.base_run_metadata_columns:
                self.base_run_metadata_columns.append(col)

        targets = list(self.raw_runs.names) or list(self.run_metadata.keys())
        for rn in targets:
            raw_r = self.run_metadata.get(rn, {}).get(src_col)
            if raw_r is None or str(raw_r).strip() == "":
                continue
            try:
                r_num = float(raw_r)
            except (TypeError, ValueError):
                continue
            if not np.isfinite(r_num):
                continue
            t_c = round(_r_to_c(r_num), 4)
            t_k = round(t_c + 273.15, 4)
            entry = self.base_run_metadata.setdefault(rn, {})
            entry["temperature_c"] = t_c
            entry["temperature_k"] = t_k
            converted += 1

        if converted > 0:
            self.rebuild_effective_run_metadata(bump_version=True)
        return converted

    def set_run_metadata_value(self, run_name: str, col_name: str, raw_val: Any) -> None:
        if col_name not in self.base_run_metadata_columns:
            self.base_run_metadata_columns.append(col_name)
        entry = self.base_run_metadata.setdefault(run_name, {})
        if raw_val is None or str(raw_val).strip() == "":
            entry.pop(col_name, None)
            new_v: Any = None
        else:
            text = str(raw_val).strip()
            try:
                new_v = float(text)
            except ValueError:
                new_v = text
            entry[col_name] = new_v
        # If an overlay currently owns this exact (run, col), keep manual edit consistent
        for ocols, omap in self.compute_meta_overlays.values():
            if col_name in ocols and run_name in omap:
                if new_v is None:
                    omap[run_name].pop(col_name, None)
                else:
                    omap[run_name][col_name] = new_v
        self.rebuild_effective_run_metadata(bump_version=True)

    def ensure_derived_run_metadata(self, run_name: str, source_runs: list[str] | None = None) -> None:
        """Populate metadata for a derived/merged run from its name and any identical source-run metadata."""
        entry = self.base_run_metadata.setdefault(run_name, {})
        parsed = parse_metadata_from_run_name(run_name)
        changed = False
        for col, val in parsed.items():
            if col not in self.base_run_metadata_columns:
                self.base_run_metadata_columns.append(col)
                changed = True
            if col not in entry:
                entry[col] = val
                changed = True
        if source_runs:
            for col in list(self.base_run_metadata_columns):
                if col in entry:
                    continue
                vals = [self.run_metadata.get(rn, {}).get(col) for rn in source_runs]
                non_null = [v for v in vals if v is not None]
                if len(non_null) == len(source_runs) and all(v == non_null[0] for v in non_null[1:]):
                    entry[col] = non_null[0]
                    changed = True
        if changed:
            self.rebuild_effective_run_metadata(bump_version=True)

    @staticmethod
    def _parse_allowed_floats(raw: Any) -> list[float]:
        out: list[float] = []
        for tok in str(raw or "").split(","):
            s = tok.strip()
            if not s:
                continue
            try:
                v = float(s)
                if np.isfinite(v):
                    out.append(v)
            except ValueError:
                continue
        return out

    @staticmethod
    def _parse_allowed_strings(raw: Any) -> list[str]:
        return [tok.strip() for tok in str(raw or "").split(",") if tok.strip()]

    def evaluate_catalog_warnings(self) -> list[dict[str, Any]]:
        """Apply metadata edits, configurable warning rules, and per-row status overrides to ``folder_catalog``."""
        rows = self.folder_catalog
        if not rows:
            return []

        rules = dict(self.catalog_warning_rules or {})
        group_by_type = bool(rules.get("group_by_type", True))
        chk_dur = bool(rules.get("check_duration", True))
        chk_dt = bool(rules.get("check_dt", True))
        chk_unit = bool(rules.get("check_unit", True))
        chk_pre = bool(rules.get("check_pretrigger", True))
        allowed_durs = self._parse_allowed_floats(rules.get("expected_duration_ns"))
        allowed_dts = self._parse_allowed_floats(rules.get("expected_dt_ns"))
        allowed_units = self._parse_allowed_strings(rules.get("expected_unit"))

        # 1. Apply any pre-load metadata edits cleanly without mutating original parsed fields
        for r in rows:
            fn = r["filename"]
            ov = self.catalog_metadata_overrides.get(fn) or {}
            orig_rn = str(r.get("orig_run_name") or r.get("run_name") or fn)
            r["run_name"] = str(ov.get("run_name") or orig_rn).strip() or orig_rn
            r["run_type"] = str(ov["run_type"]) if "run_type" in ov else str(r.get("orig_run_type") or "")
            r["resistance_ohm"] = ov["resistance_ohm"] if "resistance_ohm" in ov else r.get("orig_resistance_ohm")
            r["voltage_v"] = ov["voltage_v"] if "voltage_v" in ov else r.get("orig_voltage_v")
            r["sources"] = str(ov["sources"]) if "sources" in ov else str(r.get("orig_sources") or "")

        # 2. Build modal geometry defaults per group (e.g. 'SC' vs 'normal')
        groups: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            if r.get("status") != "ok":
                continue
            gkey = (str(r.get("run_type") or "other").strip().lower() or "other") if group_by_type else "all"
            groups.setdefault(gkey, []).append(r)

        def _modal_num(vals: list[float], ndigits: int = 4) -> float | None:
            if not vals:
                return None
            counts: dict[float, int] = {}
            for v in vals:
                rv = round(float(v), ndigits)
                counts[rv] = counts.get(rv, 0) + 1
            return max(counts, key=lambda k: counts[k])

        def _modal_str(vals: list[str]) -> str | None:
            if not vals:
                return None
            counts: dict[str, int] = {}
            for v in vals:
                counts[v] = counts.get(v, 0) + 1
            return max(counts, key=lambda k: counts[k])

        group_modes: dict[str, dict[str, Any]] = {}
        for gkey, grows in groups.items():
            durs = [float(x["duration_ns"]) for x in grows if x.get("duration_ns") is not None]
            dts = [float(x["sample_interval_ns"]) for x in grows if x.get("sample_interval_ns") is not None]
            units = [str(x.get("vertical_unit") or "") for x in grows if x.get("vertical_unit")]
            group_modes[gkey] = {
                "dur": _modal_num(durs, 2),
                "multi_dur": len({round(v, 2) for v in durs}) > 1,
                "dt": _modal_num(dts, 5),
                "multi_dt": len({round(v, 5) for v in dts}) > 1,
                "unit": _modal_str(units),
                "multi_unit": len(set(units)) > 1,
            }

        # 3. Compute auto warnings + apply explicit per-row status overrides
        for r in rows:
            fn = r["filename"]
            if r.get("status") != "ok":
                r["auto_warnings"] = str(r.get("orig_warnings") or r.get("status") or "unreadable header")
                r["warnings"] = r["auto_warnings"]
                r["status_override"] = ""
                continue

            gkey = (str(r.get("run_type") or "other").strip().lower() or "other") if group_by_type else "all"
            gm = group_modes.get(gkey, {})
            warns: list[str] = []

            dur = r.get("duration_ns")
            if chk_dur and dur is not None:
                if allowed_durs:
                    if not any(np.isclose(dur, ref, rtol=1e-3, atol=1e-6) for ref in allowed_durs):
                        exp_txt = "/".join(f"{v:g}" for v in allowed_durs)
                        warns.append(f"diff duration ({dur:g} ns vs {exp_txt} ns)")
                elif gm.get("multi_dur") and gm.get("dur") is not None and not np.isclose(dur, gm["dur"], rtol=1e-3):
                    warns.append(f"diff duration ({dur:g} ns vs {gm['dur']:g} ns)")

            dt_v = r.get("sample_interval_ns")
            if chk_dt and dt_v is not None:
                if allowed_dts:
                    if not any(np.isclose(dt_v, ref, rtol=1e-3, atol=1e-9) for ref in allowed_dts):
                        exp_txt = "/".join(f"{v:g}" for v in allowed_dts)
                        warns.append(f"diff dt ({dt_v:.3g} ns vs {exp_txt} ns)")
                elif gm.get("multi_dt") and gm.get("dt") is not None and not np.isclose(dt_v, gm["dt"], rtol=1e-3):
                    warns.append(f"diff dt ({dt_v:.3g} ns vs {gm['dt']:.3g} ns)")

            u_v = str(r.get("vertical_unit") or "")
            if chk_unit and u_v:
                if allowed_units:
                    if u_v not in allowed_units:
                        warns.append(f"diff unit ({u_v} vs {'/'.join(allowed_units)})")
                elif gm.get("multi_unit") and gm.get("unit") and u_v != gm["unit"]:
                    warns.append(f"diff unit ({u_v} vs {gm['unit']})")

            pre_v = r.get("pretrigger_ns")
            if chk_pre and pre_v is not None and float(pre_v) <= 0.0:
                warns.append("no pre-trigger (XStart >= 0)")

            auto_w = "; ".join(warns)
            r["auto_warnings"] = auto_w
            st_ov = str(self.catalog_status_overrides.get(fn) or "")
            r["status_override"] = st_ov
            if st_ov == "ok":
                r["warnings"] = ""
            elif st_ov == "warn":
                r["warnings"] = auto_w or "flagged manually"
            else:
                r["warnings"] = auto_w
        return rows

    def scan_folder_catalog(
        self,
        directory: str | Path,
        pattern: str = "*",
        folder_layout: str | None = None,
    ) -> list[dict[str, Any]]:
        """Header-only scan of all recognized files in ``directory`` with auto-parsed metadata & configurable warnings."""
        root = Path(directory).expanduser()
        layout = folder_layout or self.folder_layout or "auto"
        df = pl.catalog_folder(root, pattern=pattern or "*", folder_layout=layout)
        rows: list[dict[str, Any]] = []
        for _, r in df.iterrows():
            rn = str(r["run_name"])
            parsed = parse_metadata_from_run_name(rn)
            rows.append(
                {
                    "run_name": rn,
                    "orig_run_name": rn,
                    "filename": str(r["filename"]),
                    "path": str(r["path"]),
                    "num_acquisitions": int(r["num_acquisitions"]),
                    "record_length": int(r["record_length"]),
                    "sample_interval_ns": float(r["sample_interval_s"] * 1e9) if np.isfinite(r["sample_interval_s"]) else None,
                    "duration_ns": float(r["duration_s"] * 1e9) if np.isfinite(r["duration_s"]) else None,
                    "pretrigger_ns": float(r["pretrigger_s"] * 1e9) if np.isfinite(r["pretrigger_s"]) else None,
                    "vertical_unit": str(r["vertical_unit"]),
                    "status": str(r["status"]),
                    "orig_warnings": str(r["warnings"]),
                    "auto_warnings": str(r["warnings"]),
                    "warnings": str(r["warnings"]),
                    "status_override": "",
                    "resistance_ohm": parsed.get("resistance_ohm"),
                    "orig_resistance_ohm": parsed.get("resistance_ohm"),
                    "voltage_v": parsed.get("voltage_v"),
                    "orig_voltage_v": parsed.get("voltage_v"),
                    "sources": parsed.get("sources", ""),
                    "orig_sources": parsed.get("sources", ""),
                    "run_type": parsed.get("run_type", ""),
                    "orig_run_type": parsed.get("run_type", ""),
                }
            )
        self.folder_catalog = rows
        return self.evaluate_catalog_warnings()

    def get_loaded_geometry_warnings(self) -> list[str]:
        """Return compact non-intrusive warnings if loaded runs differ in duration, dt, or vertical units."""
        if len(self.raw_runs) <= 1:
            return []
        durs = sorted({round(ds.metadata.duration_s * 1e9, 1) for ds in self.raw_runs.values()})
        dts = sorted({round(ds.metadata.sample_interval_s * 1e9, 4) for ds in self.raw_runs.values()})
        units = sorted({str(ds.metadata.vertical_unit) for ds in self.raw_runs.values()})
        warns: list[str] = []
        if len(durs) > 1:
            d_txt = ", ".join(f"{d:g} ns" for d in durs[:4]) + ("…" if len(durs) > 4 else "")
            warns.append(f"Mixed durations ({len(durs)}): {d_txt}")
        if len(dts) > 1:
            dt_txt = ", ".join(f"{d:g} ns" for d in dts[:4]) + ("…" if len(dts) > 4 else "")
            warns.append(f"Mixed sampling steps dt ({len(dts)}): {dt_txt}")
        if len(units) > 1:
            warns.append(f"Mixed vertical units: {', '.join(units)}")
        return warns

    # ------------------------------------------------------------------
    # Shared DataPool management
    # ------------------------------------------------------------------

    def load_file(
        self,
        file_path: str | Path,
        run_name: str | None = None,
        max_acquisitions: int | None = None,
        processed_dir: str | Path | None = None,
        prefer_processed_cache: bool | None = None,
    ) -> pl.WaveformDataset:
        path = Path(file_path).expanduser()
        rname = run_name or path.stem
        use_cache = self.prefer_processed_cache if prefer_processed_cache is None else bool(prefer_processed_cache)
        pdir = Path(processed_dir if processed_dir is not None else self.processed_dir).expanduser() if (use_cache and (processed_dir or self.processed_dir)) else None
        actual_path = path
        cache_hit = False
        if pdir is not None and path.suffix.lower() != ".npz":
            for cand in (pdir / f"{rname}.npz", pdir / f"{path.stem}.npz"):
                if cand.exists() and cand.is_file():
                    actual_path = cand
                    cache_hit = True
                    break
        dataset = pl.load_waveforms(actual_path, run_name=rname, max_acquisitions=max_acquisitions)
        self.last_cache_hits = 1 if cache_hit else 0
        self.raw_runs.add(dataset, name=dataset.run_name)
        self.raw_version += 1
        self.needs_data_reimport = False
        rel_single = path.name
        if self.loaded_folder:
            loaded_root = Path(self.loaded_folder).expanduser()
            if loaded_root in path.parents:
                rel_single = str(path.relative_to(loaded_root)).replace("\\", "/")
        self.run_records[dataset.run_name] = RunLoadRecord(
            run_name=dataset.run_name,
            filename=rel_single,
            source_path=str(path),
            format_name=dataset.metadata.source_format,
            max_acquisitions=max_acquisitions,
        )
        self.auto_parse_run_metadata([dataset.run_name])
        return dataset

    def load_folder(
        self,
        directory: str | Path,
        pattern: str = "*",
        recursive: bool = False,
        max_acquisitions: int | None = None,
        folder_layout: str | None = None,
        processed_dir: str | Path | None = None,
        prefer_processed_cache: bool | None = None,
        exclude_files: set[str] | list[str] | None = None,
    ) -> list[str]:
        root = Path(directory).expanduser()
        layout = folder_layout or self.folder_layout or "auto"
        use_cache = self.prefer_processed_cache if prefer_processed_cache is None else bool(prefer_processed_cache)
        pdir = (processed_dir if processed_dir is not None else self.processed_dir) if use_cache else None
        excl_set = set(exclude_files) if exclude_files is not None else set(self.excluded_catalog_files)
        meta_ov_map = dict(self.catalog_metadata_overrides or {})
        has_custom_names = any(bool((ov or {}).get("run_name")) for ov in meta_ov_map.values())

        if excl_set or has_custom_names:
            # Load selectively skipping excluded catalog filenames/run names & honoring pre-load run_name edits
            all_files = pl.discover_run_files(root, pattern=pattern, recursive=recursive, folder_layout=layout)
            is_nested = layout != "flat" and any(p.parent != root for p in all_files)
            from pulselab.io.registry import _find_cached_npz, _infer_clean_run_name

            proc_root = Path(pdir).expanduser() if pdir else None
            loaded = pl.RunCollection()
            seen_names: set[str] = set()
            loaded_rel_by_name: dict[str, str] = {}
            for fpath in all_files:
                rel_fn = str(fpath.relative_to(root)).replace("\\", "/") if root in fpath.parents else fpath.name
                rn_base = _infer_clean_run_name(root, fpath, recursive=is_nested)
                ov_entry = meta_ov_map.get(rel_fn) or meta_ov_map.get(fpath.name) or {}
                desired_base = str(ov_entry.get("run_name") or rn_base).strip() or rn_base
                rn_u = desired_base
                suf = 2
                while rn_u in seen_names:
                    rn_u = f"{desired_base}_{suf}"
                    suf += 1
                seen_names.add(rn_u)
                if rel_fn in excl_set or fpath.name in excl_set or rn_base in excl_set or rn_u in excl_set or str(fpath) in excl_set:
                    continue
                cached = _find_cached_npz(rn_base, fpath, proc_root) or _find_cached_npz(rn_u, fpath, proc_root)
                src_p = cached if cached is not None else fpath
                ds = pl.load_waveforms(src_p, run_name=rn_u, max_acquisitions=max_acquisitions)
                if src_p != fpath:
                    from dataclasses import replace as _dc_replace

                    rm = dict(ds.metadata.raw_metadata)
                    rm["raw_source_path"] = str(fpath)
                    ds = _dc_replace(ds, metadata=_dc_replace(ds.metadata, raw_metadata=rm))
                loaded.add(ds, name=rn_u)
                loaded_rel_by_name[rn_u] = rel_fn
            if len(loaded) == 0:
                raise FileNotFoundError("All discovered runs in this folder are currently excluded in the Catalog.")
        else:
            loaded_rel_by_name = {}
            loaded = pl.load_folder(
                root,
                pattern=pattern,
                recursive=recursive,
                max_acquisitions=max_acquisitions,
                folder_layout=layout,
                processed_dir=pdir or None,
            )
        self.loaded_folder = str(root)
        drive_sub = self._detect_drive_mount_subpath(root)
        if drive_sub is not None:
            self.suggested_colab_data_dir = (
                f"/content/drive/MyDrive/{drive_sub}" if drive_sub else "/content/drive/MyDrive"
            )
        added: list[str] = []
        hits = 0
        for name, ds in loaded.items():
            self.raw_runs.add(ds, name=name)
            actual_src = ds.source_paths[0] if ds.source_paths else root / f"{name}.csv"
            raw_meta_src = ds.metadata.raw_metadata.get("raw_source_path") if ds.metadata.raw_metadata else None
            raw_src = Path(str(raw_meta_src)) if raw_meta_src else actual_src
            if actual_src.suffix.lower() == ".npz" and (
                raw_meta_src is not None or (pdir and Path(pdir).expanduser() in actual_src.parents)
            ):
                hits += 1
            rel_name = str(raw_src.relative_to(root)).replace("\\", "/") if root in raw_src.parents else raw_src.name
            self.run_records[name] = RunLoadRecord(
                run_name=name,
                filename=rel_name,
                source_path=str(raw_src),
                format_name=ds.metadata.source_format,
                max_acquisitions=max_acquisitions,
            )
            added.append(name)
        self.last_cache_hits = hits
        self.raw_version += 1
        self.needs_data_reimport = False
        self.auto_parse_run_metadata(added)
        # Apply any pre-load metadata edits made inside the Folder Catalog modal
        if meta_ov_map:
            meta_changed = False
            for name in added:
                rec = self.run_records.get(name)
                rel_fn = loaded_rel_by_name.get(name) or (rec.filename if rec else "")
                ov = meta_ov_map.get(rel_fn) or (meta_ov_map.get(Path(rel_fn).name) if rel_fn else None)
                if not isinstance(ov, dict):
                    continue
                entry = self.base_run_metadata.setdefault(name, {})
                for col in ("run_type", "resistance_ohm", "voltage_v", "sources"):
                    if col in ov:
                        if col not in self.base_run_metadata_columns:
                            self.base_run_metadata_columns.append(col)
                        val_ov = ov[col]
                        if val_ov is None or str(val_ov).strip() == "":
                            entry.pop(col, None)
                        else:
                            entry[col] = val_ov
                        meta_changed = True
            if meta_changed:
                self.rebuild_effective_run_metadata(bump_version=True)
        return added

    def sync_and_load_gdrive(
        self,
        source: str,
        backend: str = "auto",
        pattern: str = "*",
        max_acquisitions: int | None = None,
        credentials_path: str | None = None,
        cache_dir: str | Path | None = None,
    ) -> tuple[Path, list[str]]:
        """Sync a Google Drive folder locally and load all recognized runs into the shared DataPool."""
        local_dir = pl.sync_gdrive_folder(
            source=source,
            cache_dir=cache_dir,
            backend=backend,  # type: ignore[arg-type]
            pattern=pattern,
            credentials_path=credentials_path or None,
        )
        added = self.load_folder(local_dir, pattern=pattern, recursive=True, max_acquisitions=max_acquisitions)
        if ":" in source and not source.startswith(("http://", "https://")):
            subpath = source.split(":", 1)[1].strip("/")
            self.suggested_colab_data_dir = f"/content/drive/MyDrive/{subpath}" if subpath else "/content/drive/MyDrive"
        return local_dir, added

    def remove_run(self, run_name: str) -> None:
        if run_name in self.raw_runs:
            self.raw_runs.remove(run_name)
            self.raw_version += 1
        self.run_records.pop(run_name, None)
        self.base_run_metadata.pop(run_name, None)
        for _, omap in self.compute_meta_overlays.values():
            omap.pop(run_name, None)
        self.rebuild_effective_run_metadata(bump_version=True)
        for tab in self.tabs.values():
            if run_name in tab.selected_runs:
                tab.selected_runs = [r for r in tab.selected_runs if r != run_name]

    def clear_all_runs(self) -> None:
        self.raw_runs = pl.RunCollection()
        self.raw_version += 1
        self.run_records.clear()
        self.base_run_metadata.clear()
        self.base_run_metadata_columns.clear()
        self.compute_meta_overlays.clear()
        self.run_metadata.clear()
        self.run_metadata_columns.clear()
        self.meta_version += 1
        self.loaded_folder = None
        self.restored_project_name = None
        self.needs_data_reimport = False
        self.shared_artifacts.clear()
        self._stats_cache.clear()
        self._preview_avg_cache.clear()
        for tab in self.tabs.values():
            tab.selected_runs = []
            tab.variables.clear()
            tab.resolved_inputs.clear()
            tab.resolved_scopes.clear()
            tab._cached_raw_key = None
            tab._cached_raw_var = None
            tab.last_processed_runs = pl.RunCollection()
            tab.last_features = pl.FeatureCollection()
            tab.block_results.clear()
            tab.pending_edits.clear()
            for blk in tab.blocks:
                blk.invalidate_cache()

    def save_run_cache(self, run_name: str, output_dir: str | Path | None = None) -> Path:
        """Save ``run_name`` to ``.npz`` inside ``processed_dir``, falling back on read-only mounts."""
        ds = self.raw_runs[run_name]
        primary_dir = Path(output_dir if output_dir is not None else self.processed_dir).expanduser()
        safe_name = run_name.replace("/", "_")
        out_path = primary_dir / f"{safe_name}.npz"
        try:
            return pl.save_dataset_cache(ds, out_path)
        except OSError:
            slug = slugify_identifier(primary_dir.parent.name or primary_dir.name, default="local")
            fallback_dir = Path.home() / ".cache" / "pulselab" / "npz" / slug
            return pl.save_dataset_cache(ds, fallback_dir / f"{safe_name}.npz")

    def save_all_runs_cache(self, output_dir: str | Path | None = None) -> tuple[Path, int]:
        """Save every loaded run into ``processed_dir`` as ``.npz`` cache files."""
        target = Path(output_dir if output_dir is not None else self.processed_dir).expanduser()
        last_dir = target
        count = 0
        for rn in self.raw_runs.names:
            saved = self.save_run_cache(rn, target)
            last_dir = saved.parent
            count += 1
        return last_dir, count

    # ------------------------------------------------------------------
    # Multi-Tab Lifecycle
    # ------------------------------------------------------------------

    @property
    def active_tab(self) -> AnalysisTab:
        if self.active_tab_id not in self.tabs:
            if not self.tab_order:
                self.create_tab(title="Analysis 1")
            else:
                self.active_tab_id = self.tab_order[0]
        return self.tabs[self.active_tab_id]

    def create_tab(
        self,
        title: str | None = None,
        selected_runs: list[str] | None = None,
    ) -> AnalysisTab:
        self._tab_counter += 1
        tab_id = f"tab_{self._tab_counter}"
        tab = AnalysisTab(
            tab_id=tab_id,
            title=title or f"Analysis {self._tab_counter}",
            selected_runs=list(selected_runs or []),
        )
        self.tabs[tab_id] = tab
        self.tab_order.append(tab_id)
        self.active_tab_id = tab_id
        return tab

    def duplicate_tab(self, tab_id: str) -> AnalysisTab:
        src = self.tabs[tab_id]
        self._tab_counter += 1
        new_id = f"tab_{self._tab_counter}"
        cloned_blocks: list[PipelineBlock] = []
        for blk in src.blocks:
            self._block_counter += 1
            out_name = f"{blk.output_var}_copy" if blk.output_var else ""
            cloned_blocks.append(
                PipelineBlock(
                    block_id=f"blk_{self._block_counter}",
                    block_type=blk.block_type,
                    label=blk.label,
                    enabled=blk.enabled,
                    params=copy.deepcopy(blk.params),
                    input_var="",
                    output_var=out_name,
                    pin_output=False,
                    scope_mode=blk.scope_mode,
                    target_runs=list(blk.target_runs),
                    picker_run=blk.picker_run,
                    show_inline_picker=blk.show_inline_picker,
                    active_range_target=blk.active_range_target,
                )
            )
        new_tab = AnalysisTab(
            tab_id=new_id,
            title=f"{src.title} (Copy)",
            selected_runs=list(src.selected_runs),
            blocks=cloned_blocks,
            selected_block_id=cloned_blocks[0].block_id if cloned_blocks else None,
            grid_columns=src.grid_columns,
        )
        self.tabs[new_id] = new_tab
        idx = self.tab_order.index(tab_id)
        self.tab_order.insert(idx + 1, new_id)
        self.active_tab_id = new_id
        return new_tab

    def rename_tab(self, tab_id: str, new_title: str) -> None:
        cleaned = new_title.strip()
        if cleaned and tab_id in self.tabs:
            self.tabs[tab_id].title = cleaned

    def close_tab(self, tab_id: str) -> None:
        if tab_id not in self.tabs:
            return
        self.shared_artifacts = {
            k: v for k, v in self.shared_artifacts.items() if v.producer_tab_id != tab_id
        }
        removed_overlay = False
        for k in [key for key in self.compute_meta_overlays if key[0] == tab_id]:
            self.compute_meta_overlays.pop(k, None)
            removed_overlay = True
        self.tabs.pop(tab_id)
        self.tab_order = [tid for tid in self.tab_order if tid != tab_id]
        if removed_overlay:
            self.rebuild_effective_run_metadata(bump_version=True)
        if not self.tab_order:
            self.create_tab(title="Analysis 1")
        elif self.active_tab_id == tab_id:
            self.active_tab_id = self.tab_order[0]

    def move_tab(self, tab_id: str, direction: int) -> None:
        if tab_id not in self.tab_order:
            return
        idx = self.tab_order.index(tab_id)
        new_idx = idx + direction
        if 0 <= new_idx < len(self.tab_order):
            self.tab_order[idx], self.tab_order[new_idx] = self.tab_order[new_idx], self.tab_order[idx]

    def set_tab_runs(self, tab_id: str, run_names: list[str]) -> None:
        tab = self.tabs[tab_id]
        tab.selected_runs = [r for r in run_names if r in self.raw_runs]

    def resolve_tab_input_runs(self, tab: AnalysisTab) -> pl.RunCollection:
        if not tab.selected_runs:
            return self.raw_runs
        subset = pl.RunCollection()
        for rn in tab.selected_runs:
            if rn in self.raw_runs:
                subset.add(self.raw_runs[rn], name=rn)
        return subset

    # ------------------------------------------------------------------
    # Plug-and-Play Block Operations
    # ------------------------------------------------------------------

    def _allocate_output_var(self, tab: AnalysisTab, block_type: str) -> str:
        prefix = BLOCK_CATALOG[block_type]["output_prefix"]
        if not prefix:
            return ""
        used = {b.output_var for b in tab.blocks if b.output_var} | set(self.shared_artifacts.keys())
        idx = 1
        while f"{prefix}_{idx}" in used:
            idx += 1
        return f"{prefix}_{idx}"

    def add_block(
        self,
        tab_id: str,
        block_type: str,
        params: dict[str, Any] | None = None,
        label: str | None = None,
        input_var: str = "",
        output_var: str | None = None,
        pin_output: bool | None = None,
    ) -> PipelineBlock:
        if block_type not in BLOCK_CATALOG:
            raise ValueError(f"Unknown block type '{block_type}'.")
        tab = self.tabs[tab_id]
        spec = BLOCK_CATALOG[block_type]
        self._block_counter += 1
        merged_params = copy.deepcopy(spec["default_params"])
        if params:
            merged_params.update(params)

        ref_runs = tab.last_processed_runs if len(tab.last_processed_runs) > 0 else self.raw_runs
        if len(ref_runs) > 0:
            first_ds = next(iter(ref_runs.values()))
            t_min_ns = round(float(first_ds.time_axis_s[0] * 1e9), 1)
            t_max_ns = round(float(first_ds.time_axis_s[-1] * 1e9), 1)
            if block_type == "baseline_subtraction" and not params:
                merged_params["window_start_ns"] = max(t_min_ns, min(t_max_ns, merged_params["window_start_ns"]))
                merged_params["window_end_ns"] = max(
                    merged_params["window_start_ns"], min(t_max_ns, merged_params["window_end_ns"])
                )
            elif block_type == "crop_time_window" and not params:
                merged_params["start_ns"] = round(t_min_ns + 0.05 * (t_max_ns - t_min_ns), 2)
                merged_params["end_ns"] = round(t_max_ns - 0.05 * (t_max_ns - t_min_ns), 2)
            elif block_type == "extract_features" and not params:
                merged_params["peak_start_ns"] = max(t_min_ns, min(t_max_ns, merged_params["peak_start_ns"]))
                merged_params["peak_end_ns"] = max(merged_params["peak_start_ns"], min(t_max_ns, merged_params["peak_end_ns"]))
                if merged_params["peak_start_ns"] >= merged_params["peak_end_ns"]:
                    merged_params["peak_start_ns"] = t_min_ns
                    merged_params["peak_end_ns"] = t_max_ns
                merged_params["gate_start_ns"] = max(t_min_ns, min(t_max_ns, merged_params["gate_start_ns"]))
                merged_params["gate_end_ns"] = max(merged_params["gate_start_ns"], min(t_max_ns, merged_params["gate_end_ns"]))
                if merged_params["gate_start_ns"] >= merged_params["gate_end_ns"]:
                    merged_params["gate_start_ns"] = t_min_ns
                    merged_params["gate_end_ns"] = t_max_ns
            elif block_type == "light_yield" and not merged_params.get("calib_name"):
                calibs = self.available_calibrations(tab_id)
                if calibs:
                    merged_params["calib_name"] = calibs[-1]

        resolved_out = (
            slugify_identifier(output_var, default=spec["output_prefix"] or "var")
            if output_var
            else self._allocate_output_var(tab, block_type)
        )
        default_pin = block_type == "single_cell_calibration"
        blk = PipelineBlock(
            block_id=f"blk_{self._block_counter}",
            block_type=block_type,
            label=label or spec["label"],
            enabled=True,
            params=merged_params,
            input_var=input_var,
            output_var=resolved_out,
            pin_output=default_pin if pin_output is None else bool(pin_output),
            scope_mode=str(spec["default_scope"]),
        )
        tab.blocks.append(blk)
        tab.selected_block_id = blk.block_id
        if block_type == "section_note":
            self._autofocus_block_id = blk.block_id
        return blk

    def remove_block(self, tab_id: str, block_id: str) -> None:
        tab = self.tabs[tab_id]
        removed = tab.get_block(block_id)
        tab.blocks = [b for b in tab.blocks if b.block_id != block_id]
        tab.selection_reset_seq += 1
        tab.block_results.pop(block_id, None)
        tab.pending_edits.pop(block_id, None)
        tab.resolved_inputs.pop(block_id, None)
        tab.pending_edits = {
            k: v
            for k, v in tab.pending_edits.items()
            if v.payload.get("target_block_id") != block_id
        }
        if removed and removed.output_var:
            tab.variables.pop(removed.output_var, None)
            tab.variables.pop(f"{removed.output_var}_runs", None)
            excl_n = str(removed.params.get("excluded_var") or "").strip() or f"{removed.output_var}_excluded"
            tab.variables.pop(excl_n, None)
            merged_raw = str(removed.params.get("standalone_var") or "").strip() or slugify_identifier(
                str(removed.params.get("merged_run_name") or "merged_run"), default="merged_run"
            )
            if removed.block_type == "merge_runs":
                tab.variables.pop(merged_raw, None)
            if tab.selected_var_name in (removed.output_var, f"{removed.output_var}_runs", excl_n, merged_raw):
                tab.selected_var_name = next(iter(tab.variables.keys()), "")
        self.shared_artifacts = {
            k: v
            for k, v in self.shared_artifacts.items()
            if not (v.producer_tab_id == tab_id and v.producer_block_id == block_id)
        }
        self.clear_compute_metadata_overlay(tab_id, block_id)
        if tab.selected_block_id == block_id:
            tab.selected_block_id = tab.blocks[0].block_id if tab.blocks else None

    def move_block(self, tab_id: str, block_id: str, direction: int) -> None:
        tab = self.tabs[tab_id]
        idx = tab.block_index(block_id)
        if idx < 0:
            return
        new_idx = idx + direction
        if 0 <= new_idx < len(tab.blocks):
            tab.blocks[idx], tab.blocks[new_idx] = tab.blocks[new_idx], tab.blocks[idx]

    def reorder_block(self, tab_id: str, block_id: str, target_index: int) -> bool:
        """Move ``block_id`` directly to ``target_index`` (0-based) within ``tab_id``."""
        tab = self.tabs[tab_id]
        idx = tab.block_index(block_id)
        if idx < 0 or not tab.blocks:
            return False
        clamped = max(0, min(len(tab.blocks) - 1, int(target_index)))
        if clamped == idx:
            return False
        blk = tab.blocks.pop(idx)
        tab.blocks.insert(clamped, blk)
        return True

    def toggle_block(self, tab_id: str, block_id: str) -> None:
        blk = self.tabs[tab_id].get_block(block_id)
        if blk is not None:
            blk.enabled = not blk.enabled
            if not blk.enabled and blk.block_type == "compute_fn":
                self.clear_compute_metadata_overlay(tab_id, block_id)

    def toggle_block_collapsed(self, tab_id: str, block_id: str) -> None:
        blk = self.tabs[tab_id].get_block(block_id)
        if blk is not None:
            blk.collapsed = not blk.collapsed

    def toggle_pin_block(self, tab_id: str, block_id: str) -> None:
        blk = self.tabs[tab_id].get_block(block_id)
        if blk is not None and blk.output_var:
            blk.pin_output = not blk.pin_output

    def toggle_inline_picker(self, tab_id: str, block_id: str) -> None:
        blk = self.tabs[tab_id].get_block(block_id)
        if blk is not None and blk.has_range_picker:
            blk.show_inline_picker = not blk.show_inline_picker

    def rename_block_output_var(self, tab_id: str, block_id: str, new_name: str) -> bool:
        """Rename a block's output variable, migrating downstream refs & cached artifacts in place."""
        tab = self.tabs[tab_id]
        blk = tab.get_block(block_id)
        if blk is None or blk.output_kind is None:
            return False
        raw = str(new_name or "").strip()
        if not raw:
            return False
        clean_new = slugify_identifier(raw, default=blk.output_var or "var")
        old_name = blk.output_var
        if clean_new == old_name:
            return False

        blk.output_var = clean_new

        # Migrate primary cached variable
        cached_var = tab.variables.pop(old_name, None) or blk.cache_output_var
        if cached_var is not None:
            cached_var.name = clean_new
            tab.variables[clean_new] = cached_var
            blk.cache_output_var = cached_var

        # Migrate optional companion variables (`<old>_runs` or `<old>_excluded`)
        pairs: list[tuple[str, str]] = [(f"{old_name}_runs", f"{clean_new}_runs")]
        if blk.block_type == "split_runs" and not str(blk.params.get("excluded_var") or "").strip():
            pairs.append((f"{old_name}_excluded", f"{clean_new}_excluded"))
        old_runs, new_runs = pairs[0]
        for ok, nk in pairs:
            extra_var = tab.variables.pop(ok, None)
            if extra_var is not None:
                extra_var.name = nk
                tab.variables[nk] = extra_var
            for ev in blk.cache_extra_vars:
                if ev.name == ok:
                    ev.name = nk

        for old_k, new_k in [(old_name, clean_new), *pairs]:
            if old_k in self.shared_artifacts and self.shared_artifacts[old_k].producer_block_id == block_id:
                art = self.shared_artifacts.pop(old_k)
                art.name = new_k
                if blk.pin_output:
                    self.shared_artifacts[new_k] = art

        if tab.selected_var_name == old_name:
            tab.selected_var_name = clean_new
        else:
            for ok, nk in pairs:
                if tab.selected_var_name == ok:
                    tab.selected_var_name = nk
                    break

        # Propagate explicit downstream references
        for other_tab in self.tabs.values():
            for other_blk in other_tab.blocks:
                if other_blk.block_id == block_id:
                    continue
                if other_blk.input_var == old_name:
                    other_blk.input_var = clean_new
                elif other_blk.input_var == old_runs:
                    other_blk.input_var = new_runs
                if other_tab.resolved_inputs.get(other_blk.block_id) == old_name:
                    other_tab.resolved_inputs[other_blk.block_id] = clean_new
                elif other_tab.resolved_inputs.get(other_blk.block_id) == old_runs:
                    other_tab.resolved_inputs[other_blk.block_id] = new_runs
                if other_blk.block_type == "light_yield" and other_blk.params.get("calib_name") == old_name:
                    other_blk.params["calib_name"] = clean_new
                if other_blk.block_type in ("output_view", "compute_fn"):
                    sv = other_blk.params.get("source_vars") or []
                    if old_name in sv or old_runs in sv:
                        other_blk.params["source_vars"] = [
                            clean_new if v == old_name else (new_runs if v == old_runs else v) for v in sv
                        ]
                    if other_blk.block_type == "output_view":
                        for skey in ("y_series", "y2_series"):
                            ys = other_blk.params.get(skey) or []
                            other_blk.params[skey] = [
                                s.replace(f"{old_name}::", f"{clean_new}::", 1) if s.startswith(f"{old_name}::") else s
                                for s in ys
                            ]
        return True

    def update_block_params(self, tab_id: str, block_id: str, updates: dict[str, Any]) -> None:
        blk = self.tabs[tab_id].get_block(block_id)
        if blk is None:
            return
        if "__input_var__" in updates:
            blk.input_var = str(updates.pop("__input_var__") or "").strip()
        if "__output_var__" in updates:
            self.rename_block_output_var(tab_id, block_id, str(updates.pop("__output_var__") or ""))
        if "__pin_output__" in updates:
            blk.pin_output = bool(updates.pop("__pin_output__"))
        if "__scope_mode__" in updates:
            blk.scope_mode = str(updates.pop("__scope_mode__") or "batch")
        if "__target_runs__" in updates:
            raw_tr = updates.pop("__target_runs__")
            blk.target_runs = list(raw_tr or [])
        if "__picker_run__" in updates:
            blk.picker_run = str(updates.pop("__picker_run__") or "__COMPARE_AVG__")
        if "__active_range_target__" in updates:
            blk.active_range_target = str(updates.pop("__active_range_target__") or "gate")
        blk.params.update(updates)

    def available_calibrations(self, tab_id: str | None = None) -> list[str]:
        names: list[str] = []
        calib_kinds = ("calibration", "calibration_collection")
        if tab_id and tab_id in self.tabs:
            for name, var in self.tabs[tab_id].variables.items():
                if var.kind in calib_kinds and name not in names:
                    names.append(name)
        for name, art in self.shared_artifacts.items():
            if art.kind in calib_kinds and name not in names:
                names.append(name)
        return names

    def available_variables_for_block(self, tab: AnalysisTab, block_id: str) -> list[TabVariable]:
        """Return variables visible to ``block_id``: upstream tab variables + pinned cross-tab variables."""
        blk = tab.get_block(block_id)
        if blk is None:
            return []
        allowed = set(blk.input_kinds)
        idx = tab.block_index(block_id)
        upstream_block_ids = {b.block_id for b in tab.blocks[:idx]}

        found: list[TabVariable] = []
        seen: set[str] = set()
        for name, var in tab.variables.items():
            if var.kind in allowed and (var.producer_block_id is None or var.producer_block_id in upstream_block_ids):
                found.append(var)
                seen.add(name)
        for name, art in self.shared_artifacts.items():
            if art.kind in allowed and art.producer_tab_id != tab.tab_id and name not in seen:
                found.append(art)
                seen.add(name)
        return found

    # ------------------------------------------------------------------
    # Visual Preview -> Explicit Apply Protocol (per-card, zero jitter)
    # ------------------------------------------------------------------

    def stage_visual_edit(self, tab_id: str, card_block_id: str, edit: PendingVisualEdit) -> None:
        self.tabs[tab_id].pending_edits[card_block_id] = edit

    def discard_visual_edit(self, tab_id: str, card_block_id: str) -> None:
        tab = self.tabs[tab_id]
        tab.pending_edits.pop(card_block_id, None)
        tab.selection_reset_seq += 1

    def apply_visual_edit(
        self,
        tab_id: str,
        card_block_id: str,
        target_action: str | None = None,
    ) -> str:
        tab = self.tabs[tab_id]
        edit = tab.pending_edits.pop(card_block_id, None)
        tab.selection_reset_seq += 1
        if edit is None:
            return "No pending visual edit."

        payload = edit.payload
        if edit.kind in ("line_range_x", "line_range_y", "fit_range_drag"):
            target_blk = tab.get_block(payload["target_block_id"])
            if target_blk is None:
                return "Target block no longer exists."
            if payload.get("single_key"):
                sk = str(payload["single_key"])
                val_s = _round_sig(float(payload["val"]), 8)
                target_blk.params[sk] = val_s
                if target_blk.block_type == "visual_cut":
                    target_blk.params[f"use_{sk}"] = True
                tab.selected_block_id = target_blk.block_id
                unit = payload.get("unit") or ""
                return f"Updated {target_blk.label} ({sk}) to {val_s:.4g}{(' ' + unit) if unit else ''}."

            v0, v1 = sorted((_round_sig(float(payload["v0"]), 8), _round_sig(float(payload["v1"]), 8)))
            if edit.kind == "fit_range_drag" and payload.get("per_run_key"):
                rr = dict(target_blk.params.get("run_ranges") or {})
                rr[str(payload["per_run_key"])] = [v0, v1]
                target_blk.params["run_ranges"] = rr
                tab.selected_block_id = target_blk.block_id
                return f"Updated fit range for {payload['per_run_key']} to [{v0:.4g}, {v1:.4g}]."
            s_key, e_key = payload["start_key"], payload["end_key"]
            target_blk.params[s_key] = v0
            target_blk.params[e_key] = v1
            if target_blk.block_type == "visual_cut":
                if s_key == "x_min":
                    if payload.get("enable_min", True):
                        target_blk.params["use_x_min"] = True
                    if payload.get("enable_max", True):
                        target_blk.params["use_x_max"] = True
                elif s_key == "y_min":
                    if payload.get("enable_min", True):
                        target_blk.params["use_y_min"] = True
                    if payload.get("enable_max", True):
                        target_blk.params["use_y_max"] = True
            tab.selected_block_id = target_blk.block_id
            unit = payload.get("unit") or ("ns" if edit.kind == "line_range_x" else "V" if edit.kind == "line_range_y" else "")
            return f"Updated {target_blk.label} to [{v0:.4g}, {v1:.4g}]{(' ' + unit) if unit else ''}."

        if edit.kind in ("selection_1d", "selection_2d"):
            action = target_action or payload.get("default_action", "cut")
            src_idx = tab.block_index(card_block_id)
            src_blk = tab.get_block(card_block_id)
            src_resolved_in = tab.resolved_inputs.get(card_block_id, "")
            src_scoped_runs = (tab.resolved_scopes.get(card_block_id) or ("", []))[1]

            if action in ("fit_range", "new_fit"):
                fit_blk: PipelineBlock | None = None
                if action == "fit_range":
                    fit_blk = tab.find_downstream_fit_for_viewer(card_block_id)
                if fit_blk is None:
                    # Insert right after any consecutive curve_fit blocks already following this viewer
                    insert_at = src_idx + 1 if src_idx >= 0 else len(tab.blocks)
                    if action == "new_fit" and src_idx >= 0:
                        while insert_at < len(tab.blocks) and tab.blocks[insert_at].block_type == "curve_fit":
                            insert_at += 1
                    fit_blk = self.add_block(tab_id, "curve_fit", input_var=src_resolved_in)
                    if src_idx >= 0 and tab.blocks[-1].block_id == fit_blk.block_id:
                        tab.blocks.pop()
                        tab.blocks.insert(insert_at, fit_blk)
                fit_blk.enabled = True
                fit_blk.params["source_plot_id"] = card_block_id
                if src_resolved_in:
                    fit_blk.input_var = src_resolved_in
                if src_blk and src_blk.block_type == "scatter_view":
                    fit_blk.params["features_target"] = "scatter"
                    fit_blk.params["x_column"] = payload.get("x_column", "peak_amplitude_v")
                    fit_blk.params["y_column"] = payload.get("y_column", "area_vs")
                elif src_blk and src_blk.block_type == "histogram_view":
                    fit_blk.params["features_target"] = "histogram"
                    if payload.get("x_column"):
                        fit_blk.params["metric"] = payload["x_column"]
                fit_blk.params["fit_min"] = float(payload["x_min"])
                fit_blk.params["fit_max"] = float(payload["x_max"])
                if payload.get("run_name") and payload["run_name"] != "__ALL__":
                    fit_blk.scope_mode = "subset"
                    fit_blk.target_runs = [payload["run_name"]]
                    fit_blk.params["run_name"] = payload["run_name"]
                elif src_scoped_runs:
                    fit_blk.params["run_name"] = src_scoped_runs[0]
                tab.selected_block_id = fit_blk.block_id
                verb = "Created new Fit Function with" if action == "new_fit" else "Set Fit Function"
                return f"{verb} range [{payload['x_min']:.4g}, {payload['x_max']:.4g}]."

            if action == "ly_range":
                ly_blk: PipelineBlock | None = None
                if 0 <= src_idx + 1 < len(tab.blocks) and tab.blocks[src_idx + 1].block_type == "light_yield":
                    ly_blk = tab.blocks[src_idx + 1]
                if ly_blk is None:
                    ly_blk = self.add_block(tab_id, "light_yield", input_var=src_resolved_in)
                    if src_idx >= 0 and tab.blocks[-1].block_id == ly_blk.block_id:
                        tab.blocks.pop()
                        tab.blocks.insert(src_idx + 1, ly_blk)
                ly_blk.enabled = True
                if src_resolved_in:
                    ly_blk.input_var = src_resolved_in
                ly_blk.params["fit_min"] = float(payload["x_min"])
                ly_blk.params["fit_max"] = float(payload["x_max"])
                if payload.get("run_name") and payload["run_name"] != "__ALL__":
                    ly_blk.params["run_name"] = payload["run_name"]
                elif src_scoped_runs and ly_blk.params.get("run_name") not in src_scoped_runs:
                    ly_blk.params["run_name"] = src_scoped_runs[0]
                tab.selected_block_id = ly_blk.block_id
                return f"Set Light Yield range to [{payload['x_min']:.4g}, {payload['x_max']:.4g}]."

            # Unified Visual Cut: ALWAYS reuse/insert IMMEDIATELY AFTER the source plot (idx + 1)
            # OR update in-place if the selection came directly from the Visual Cut's own inline picker!
            if src_blk is not None and src_blk.block_type == "visual_cut":
                cut_blk = src_blk
            else:
                cut_blk = None
                if 0 <= src_idx + 1 < len(tab.blocks) and tab.blocks[src_idx + 1].block_type == "visual_cut":
                    cut_blk = tab.blocks[src_idx + 1]
                if cut_blk is None:
                    cut_blk = self.add_block(tab_id, "visual_cut", input_var=src_resolved_in)
                    if src_idx >= 0 and tab.blocks[-1].block_id == cut_blk.block_id:
                        tab.blocks.pop()
                        tab.blocks.insert(src_idx + 1, cut_blk)
                cut_blk.params["source_plot_id"] = card_block_id
                if src_resolved_in:
                    cut_blk.input_var = src_resolved_in

            cut_blk.enabled = True
            in_kind = payload.get("input_kind", "features")
            if in_kind in ("runs", "average_waveforms"):
                if cut_blk.params.get("cut_mode") in (None, "", "auto", "y_range", "box_2d", "filter_runs"):
                    cut_blk.params["cut_mode"] = "peak"
                if edit.kind == "selection_2d" and payload.get("x_min") is not None and payload.get("y_min") is not None:
                    cut_blk.params["x_min"] = _round_sig(float(payload["x_min"]), 8)
                    cut_blk.params["x_max"] = _round_sig(float(payload["x_max"]), 8)
                    cut_blk.params["y_min"] = _round_sig(float(payload["y_min"]), 8)
                    cut_blk.params["y_max"] = _round_sig(float(payload["y_max"]), 8)
                    cut_blk.params["use_x_min"] = True
                    cut_blk.params["use_x_max"] = True
                    cut_blk.params["use_y_min"] = True
                    cut_blk.params["use_y_max"] = True
                elif payload.get("y_min") is not None:
                    cut_blk.params["y_min"] = _round_sig(float(payload["y_min"]), 8)
                    cut_blk.params["y_max"] = _round_sig(float(payload["y_max"]), 8)
                    cut_blk.params["use_y_min"] = True
                    cut_blk.params["use_y_max"] = True
            else:
                if cut_blk.params.get("cut_mode") not in ("in_region", "trigger_run"):
                    cut_blk.params["cut_mode"] = "in_region"
                if edit.kind == "selection_2d":
                    cut_blk.params["feature_axes"] = "2d_box"
                    cut_blk.params["x_column"] = payload.get("x_column", cut_blk.params.get("x_column", "area_vs"))
                    cut_blk.params["y_column"] = payload.get("y_column", cut_blk.params.get("y_column", "peak_amplitude_v"))
                    cut_blk.params["x_min"] = _round_sig(float(payload["x_min"]), 8)
                    cut_blk.params["x_max"] = _round_sig(float(payload["x_max"]), 8)
                    cut_blk.params["y_min"] = _round_sig(float(payload["y_min"]), 8)
                    cut_blk.params["y_max"] = _round_sig(float(payload["y_max"]), 8)
                    cut_blk.params["use_x_min"] = True
                    cut_blk.params["use_x_max"] = True
                    cut_blk.params["use_y_min"] = True
                    cut_blk.params["use_y_max"] = True
                elif payload.get("target_axis") == "y":
                    cut_blk.params["feature_axes"] = "1d_y"
                    cut_blk.params["y_column"] = payload.get("y_column", cut_blk.params.get("y_column", "peak_amplitude_v"))
                    cut_blk.params["y_min"] = _round_sig(float(payload["x_min"]), 8)
                    cut_blk.params["y_max"] = _round_sig(float(payload["x_max"]), 8)
                    cut_blk.params["use_y_min"] = True
                    cut_blk.params["use_y_max"] = True
                    cut_blk.params["use_x_min"] = False
                    cut_blk.params["use_x_max"] = False
                else:
                    cut_blk.params["feature_axes"] = "1d_x"
                    cut_blk.params["x_column"] = payload.get("x_column", cut_blk.params.get("x_column", "area_vs"))
                    cut_blk.params["x_min"] = _round_sig(float(payload["x_min"]), 8)
                    cut_blk.params["x_max"] = _round_sig(float(payload["x_max"]), 8)
                    cut_blk.params["use_x_min"] = True
                    cut_blk.params["use_x_max"] = True
                    cut_blk.params["use_y_min"] = False
                    cut_blk.params["use_y_max"] = False
            cut_blk.params["target_run"] = "__ALL__"
            tab.selected_block_id = cut_blk.block_id
            return f"Applied Visual Cut ({cut_blk.params['cut_mode']})."

        return "Visual edit applied."

    # ------------------------------------------------------------------
    # Cross-Tab Dependency Analysis & Export Validation
    # ------------------------------------------------------------------

    def get_tab_dependencies(self, tab_id: str) -> list[str]:
        """Return ordered list of upstream tab_ids that ``tab_id`` depends on via any pinned variable."""
        tab = self.tabs[tab_id]
        deps: list[str] = []
        for blk in tab.blocks:
            if not blk.enabled:
                continue
            referenced_names: list[str] = []
            if blk.input_var:
                referenced_names.append(blk.input_var)
            if blk.block_type == "light_yield":
                cname = str(blk.params.get("calib_name") or "").strip()
                if cname:
                    referenced_names.append(cname)
            if blk.block_type in ("output_view", "compute_fn"):
                for sv in blk.params.get("source_vars") or []:
                    if sv:
                        referenced_names.append(str(sv))
            for ref in referenced_names:
                if ref in self.shared_artifacts:
                    prod_tab = self.shared_artifacts[ref].producer_tab_id
                    if prod_tab != tab_id and prod_tab in self.tabs and prod_tab not in deps:
                        deps.append(prod_tab)
        return deps

    def validate_export_selection(self, selected_tab_ids: list[str]) -> ExportValidationResult:
        """Validate selected export tabs against cross-tab dependencies and top-bar order."""
        selected_set = set(selected_tab_ids)
        ordered = [tid for tid in self.tab_order if tid in selected_set]

        missing: dict[str, list[str]] = {}
        order_violations: list[str] = []
        messages: list[str] = []

        required_set = set(ordered)
        queue = list(ordered)
        while queue:
            cur = queue.pop(0)
            for dep in self.get_tab_dependencies(cur):
                if dep not in selected_set:
                    missing.setdefault(cur, [])
                    if dep not in missing[cur]:
                        missing[cur].append(dep)
                if dep not in required_set:
                    required_set.add(dep)
                    queue.append(dep)

        for tab_id, dep_ids in missing.items():
            tab_title = self.tabs[tab_id].title
            dep_titles = ", ".join(f"'{self.tabs[d].title}'" for d in dep_ids)
            messages.append(
                f"Tab '{tab_title}' depends on variable(s) produced in unselected tab(s): {dep_titles}."
            )

        pos = {tid: i for i, tid in enumerate(self.tab_order)}
        for tid in ordered:
            for dep in self.get_tab_dependencies(tid):
                if dep in selected_set and pos[dep] > pos[tid]:
                    msg = (
                        f"Tab '{self.tabs[tid].title}' appears before '{self.tabs[dep].title}', "
                        "which produces a variable it depends on. Move the producer tab to the left."
                    )
                    order_violations.append(msg)
                    messages.append(msg)

        required_ordered = [tid for tid in self.tab_order if tid in required_set]
        valid = bool(ordered) and not missing and not order_violations
        if not ordered:
            messages.append("Select at least one analysis tab to export.")

        return ExportValidationResult(
            valid=valid,
            ordered_tab_ids=ordered,
            missing_dependencies=missing,
            order_violations=order_violations,
            required_tab_ids=required_ordered,
            messages=messages,
        )


class SessionStore:
    """Thread-safe in-memory registry mapping Dash session IDs to StudioSession instances."""

    def __init__(self, default_theme: dict[str, Any] | None = None) -> None:
        self._lock = threading.Lock()
        self._sessions: dict[str, StudioSession] = {}
        self._default_theme: dict[str, Any] = copy.deepcopy(default_theme) if default_theme else {}

    def get_or_create(self, session_id: str | None) -> StudioSession:
        with self._lock:
            sid = session_id or str(uuid.uuid4())
            if sid not in self._sessions:
                self._sessions[sid] = StudioSession(
                    session_id=sid,
                    active_theme=copy.deepcopy(self._default_theme),
                )
            return self._sessions[sid]
