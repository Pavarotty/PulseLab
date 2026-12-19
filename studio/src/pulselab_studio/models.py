"""Data models, shared DataPool, explicit Input->Output variables, and cross-tab dependencies for Studio v2.1."""

from __future__ import annotations

import copy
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
# Plug-and-play Block Catalog (15 blocks across 4 categories)
# ---------------------------------------------------------------------------

BLOCK_CATALOG: dict[str, dict[str, Any]] = {
    # Processing
    "invert_polarity": {
        "category": "Processing",
        "label": "Invert Polarity",
        "description": "Flip waveform voltage polarity (V -> -V).",
        "produces_plot": False,
        "has_range_picker": False,
        "supports_batch": True,
        "default_scope": "batch",
        "input_kinds": ("runs",),
        "output_kind": "runs",
        "output_prefix": "runs_inv",
        "default_params": {},
    },
    "baseline_subtraction": {
        "category": "Processing",
        "label": "Baseline Subtraction",
        "description": "Subtract per-acquisition pre-trigger baseline over [start, end] ns.",
        "produces_plot": False,
        "has_range_picker": True,
        "supports_batch": True,
        "default_scope": "batch",
        "input_kinds": ("runs",),
        "output_kind": "runs",
        "output_prefix": "runs_bl",
        "default_params": {
            "window_start_ns": -140.0,
            "window_end_ns": -20.0,
            "method": "median",
        },
    },
    "smoothing_filter": {
        "category": "Processing",
        "label": "Smoothing Filter",
        "description": "Moving average, Butterworth low-pass, or Savitzky-Golay filter.",
        "produces_plot": False,
        "has_range_picker": False,
        "supports_batch": True,
        "default_scope": "batch",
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
        "description": "Align waveforms in time on peak or leading-edge crossing.",
        "produces_plot": False,
        "has_range_picker": False,
        "supports_batch": True,
        "default_scope": "batch",
        "input_kinds": ("runs",),
        "output_kind": "runs",
        "output_prefix": "runs_aligned",
        "default_params": {
            "method": "leading_edge",
            "threshold_fraction": 0.5,
            "polarity": "positive",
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
        "input_kinds": ("runs",),
        "output_kind": "runs",
        "output_prefix": "runs_crop",
        "default_params": {
            "start_ns": -100.0,
            "end_ns": 220.0,
        },
    },
    "saturation_cut": {
        "category": "Processing",
        "label": "Saturation Cut",
        "description": "Mask out waveforms clipping outside horizontal [min_v, max_v] thresholds.",
        "produces_plot": False,
        "has_range_picker": True,
        "supports_batch": True,
        "default_scope": "batch",
        "input_kinds": ("runs",),
        "output_kind": "runs",
        "output_prefix": "runs_nosat",
        "default_params": {
            "min_v": -1.0,
            "max_v": 1.0,
            "use_min": False,
            "use_max": True,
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
        "description": "Compute peak amplitude, peak time, integral area, charge, and optional timing.",
        "produces_plot": False,
        "has_range_picker": True,
        "supports_batch": True,
        "default_scope": "batch",
        "input_kinds": ("runs",),
        "output_kind": "features",
        "output_prefix": "features",
        "default_params": {
            "peak_start_ns": -10.0,
            "peak_end_ns": 80.0,
            "gate_start_ns": -10.0,
            "gate_end_ns": 200.0,
            "polarity": "positive",
            "integration_method": "trapezoid",
            "impedance_ohm": None,
            "include_timing": False,
        },
    },
    "visual_cut": {
        "category": "Features & Transforms",
        "label": "Visual Selection Cut",
        "description": "Apply 1D range or 2D box selection mask captured directly from plots.",
        "produces_plot": False,
        "has_range_picker": False,
        "supports_batch": True,
        "default_scope": "batch",
        "input_kinds": ("features",),
        "output_kind": "features",
        "output_prefix": "features_cut",
        "default_params": {
            "target_run": "__ALL__",
            "mode": "1d",
            "x_column": "area_vs",
            "x_min": None,
            "x_max": None,
            "y_column": "peak_amplitude_v",
            "y_min": None,
            "y_max": None,
        },
    },
    # Plots
    "waveform_view": {
        "category": "Plots",
        "label": "Waveform View",
        "description": "Visualize a RunCollection (Overlay / Persistence) or an AverageWaveform variable.",
        "produces_plot": True,
        "has_range_picker": False,
        "supports_batch": False,
        "default_scope": "single",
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
        },
    },
    "histogram_view": {
        "category": "Plots",
        "label": "1D Histogram",
        "description": "Single, Side-by-Side, or Multi-Run overlaid histograms with X-Select.",
        "produces_plot": True,
        "has_range_picker": False,
        "supports_batch": True,
        "default_scope": "batch",
        "input_kinds": ("features",),
        "output_kind": None,
        "output_prefix": "",
        "default_params": {
            "dist_mode": "multi_hist",
            "run_name": "",
            "metric": "area_vs",
            "metrics": ["peak_amplitude_v", "area_vs"],
            "bins": 100,
            "log_y": False,
            "normalize_area": True,
        },
    },
    "scatter_view": {
        "category": "Plots",
        "label": "2D Scatter / Density",
        "description": "Cross-metric 2D correlation with interactive Box-Select cuts.",
        "produces_plot": True,
        "has_range_picker": False,
        "supports_batch": True,
        "default_scope": "batch",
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
    # Fitting & Calibration
    "curve_fit": {
        "category": "Fitting & Calibration",
        "label": "Curve Fit",
        "description": "Built-in models or arbitrary custom Python callable (fit_function).",
        "produces_plot": True,
        "has_range_picker": False,
        "supports_batch": False,
        "default_scope": "single",
        "input_kinds": ("features", "average_waveforms", "runs"),
        "output_kind": "fit",
        "output_prefix": "fit",
        "default_params": {
            "run_name": "",
            "target_type": "histogram",
            "metric": "area_vs",
            "bins": 120,
            "model_choice": "gaussian",
            "fit_min": None,
            "fit_max": None,
            "num_peaks": 4,
            "custom_code": "def custom_model(x, amp, mean, sigma):\n    return amp * np.exp(-0.5 * ((x - mean) / sigma) ** 2)",
            "initial_guess": "",
        },
    },
    "single_cell_calibration": {
        "category": "Fitting & Calibration",
        "label": "Single-Cell Calibration",
        "description": "1 p.e. calibration (finger peaks or direct area), shareable across tabs.",
        "produces_plot": True,
        "has_range_picker": False,
        "supports_batch": False,
        "default_scope": "single",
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
        },
    },
    "light_yield": {
        "category": "Fitting & Calibration",
        "label": "Light Yield (WIP)",
        "description": "[WIP] Photoelectron conversion & crystal light yield using a saved 1 p.e. calibration.",
        "produces_plot": True,
        "has_range_picker": False,
        "supports_batch": False,
        "default_scope": "single",
        "input_kinds": ("features",),
        "output_kind": "light_yield",
        "output_prefix": "ly",
        "default_params": {
            "run_name": "",
            "calib_name": "",
            "energy_kev": 511.0,
            "pde": 0.40,
            "use_pde": True,
            "fit_min": None,
            "fit_max": None,
            "with_linear_bg": True,
            "bins": 120,
            "add_pe_column": True,
        },
    },
}

CATALOG_CATEGORIES: tuple[str, ...] = (
    "Processing",
    "Features & Transforms",
    "Plots",
    "Fitting & Calibration",
)


@dataclass
class RunLoadRecord:
    """Provenance record for one run loaded into the shared DataPool."""

    run_name: str
    filename: str
    source_path: str
    format_name: str = "auto"
    max_acquisitions: int | None = None
    is_demo: bool = False


@dataclass
class PipelineBlock:
    """One explicit Colab-style cell inside an AnalysisTab pipeline."""

    block_id: str
    block_type: str
    label: str
    enabled: bool = True
    params: dict[str, Any] = field(default_factory=dict)
    input_var: str = ""  # empty => auto-chain from previous compatible step
    output_var: str = ""
    pin_output: bool = False
    scope_mode: str = "batch"  # "batch" (all input runs) | "subset" (selected runs) | "single"
    target_runs: list[str] = field(default_factory=list)
    picker_run: str = "__COMPARE_AVG__"  # "__COMPARE_AVG__" or a specific run name
    show_inline_picker: bool = False
    active_range_target: str = "gate"  # "peak" | "gate" for extract_features
    last_error: str | None = None
    last_summary: str = ""
    last_operation_desc: str = ""

    # Incremental execution & picker caches (zero recompute on cache hits)
    cache_compute_key: tuple[Any, ...] | None = field(default=None, repr=False)
    cache_output_var: Any = field(default=None, repr=False)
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


@dataclass
class TabVariable:
    """Named data variable produced by a step (inspectable as a table in the Variables panel)."""

    name: str
    kind: str  # "runs" | "features" | "average_waveforms" | "fit" | "calibration" | "light_yield"
    value: Any
    producer_tab_id: str
    producer_block_id: str | None = None
    pinned: bool = False
    version_id: int = 0
    summary: str = ""
    table_head: list[str] = field(default_factory=list)
    table_rows: list[list[Any]] = field(default_factory=list)
    table_built: bool = False


@dataclass
class BlockExecutionResult:
    """Visual and diagnostic output produced by executing one PipelineBlock."""

    figure: go.Figure | None = None
    picker_figure: go.Figure | None = None
    summary_text: str = ""
    error: str | None = None
    # Each binding maps Plotly shape_index -> {"target_block_id", "axis", "param_key", "bound_role", "ns_to_disp", "label"}
    shape_bindings: list[dict[str, Any]] = field(default_factory=list)
    picker_shape_bindings: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class PendingVisualEdit:
    """Unapplied graphical interaction staged on a card (Preview -> explicit Apply)."""

    card_block_id: str
    kind: str  # "line_range_x" | "line_range_y" | "selection_1d" | "selection_2d"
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
    grid_columns: int = 2

    # Explicit per-card pending graphical edits (zero global layout jump)
    pending_edits: dict[str, PendingVisualEdit] = field(default_factory=dict)

    # Cached outputs from latest pipeline execution
    variables: dict[str, TabVariable] = field(default_factory=dict)
    resolved_inputs: dict[str, str] = field(default_factory=dict)
    resolved_scopes: dict[str, tuple[str, list[str]]] = field(default_factory=dict)  # block_id -> (kind_label, run_names)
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


@dataclass
class StudioSession:
    """Server-side RAM session holding the shared DataPool, open AnalysisTabs, and Pinned variables."""

    session_id: str
    raw_runs: pl.RunCollection = field(default_factory=pl.RunCollection)
    run_records: dict[str, RunLoadRecord] = field(default_factory=dict)
    loaded_folder: str | None = None
    suggested_colab_data_dir: str = "/content/drive/MyDrive/PulseLabData"

    tabs: dict[str, AnalysisTab] = field(default_factory=dict)
    tab_order: list[str] = field(default_factory=list)
    active_tab_id: str = ""
    shared_artifacts: dict[str, TabVariable] = field(default_factory=dict)
    raw_version: int = 0
    _var_version_seq: int = 0
    _tab_counter: int = 0
    _block_counter: int = 0
    _stats_cache: dict[tuple[int, int], tuple[float, float, float, float, float, float]] = field(
        default_factory=dict, repr=False
    )
    _preview_avg_cache: dict[tuple[int, int], pl.AverageWaveform] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if not self.tab_order:
            self.create_tab(title="Analysis 1", starter_blocks=True)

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
            # Sample at most 2000 waveforms uniformly for instant UI slider bounds & overview stats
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
        # 1. Check /proc/mounts for fuse.rclone mount points on Linux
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
        # 2. Fallback heuristic for mounted Google Drive folder names (e.g. ~/gdriveuni/..., ~/GoogleDrive/...)
        for idx, part in enumerate(resolved.parts):
            low = part.lower()
            if (low.startswith("gdrive") and "cache" not in low) or low in ("googledrive", "google drive", "mydrive"):
                tail = resolved.parts[idx + 1 :]
                return "/".join(tail)
        return None

    # ------------------------------------------------------------------
    # Shared DataPool management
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
        self.raw_version += 1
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
            root, pattern=pattern, recursive=recursive, max_acquisitions=max_acquisitions
        )
        self.loaded_folder = str(root)
        drive_sub = self._detect_drive_mount_subpath(root)
        if drive_sub is not None:
            self.suggested_colab_data_dir = (
                f"/content/drive/MyDrive/{drive_sub}" if drive_sub else "/content/drive/MyDrive"
            )
        added: list[str] = []
        for name, ds in loaded.items():
            self.raw_runs.add(ds, name=name)
            src = ds.source_paths[0] if ds.source_paths else root / f"{name}.csv"
            rel_name = str(src.relative_to(root)).replace("\\", "/") if root in src.parents else src.name
            self.run_records[name] = RunLoadRecord(
                run_name=name,
                filename=rel_name,
                source_path=str(src),
                format_name=ds.metadata.source_format,
                max_acquisitions=max_acquisitions,
                is_demo=False,
            )
            added.append(name)
        self.raw_version += 1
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
        # Suggest matching Colab Drive path when rclone remote:subpath is used (wins over cache dir path)
        if ":" in source and not source.startswith(("http://", "https://")):
            subpath = source.split(":", 1)[1].strip("/")
            self.suggested_colab_data_dir = f"/content/drive/MyDrive/{subpath}" if subpath else "/content/drive/MyDrive"
        return local_dir, added

    def load_demo_multi_run_set(self) -> list[str]:
        demo_runs = build_demo_multi_run_collection()
        added: list[str] = []
        for name, ds in demo_runs.items():
            self.raw_runs.add(ds, name=name)
            self.run_records[name] = RunLoadRecord(
                run_name=name,
                filename=f"{name}.csv",
                source_path=f"<synthetic>/{name}.csv",
                format_name="rohde_schwarz_csv",
                max_acquisitions=None,
                is_demo=True,
            )
            added.append(name)
        self.raw_version += 1
        return added

    def remove_run(self, run_name: str) -> None:
        if run_name in self.raw_runs:
            self.raw_runs.remove(run_name)
            self.raw_version += 1
        self.run_records.pop(run_name, None)
        for tab in self.tabs.values():
            if run_name in tab.selected_runs:
                tab.selected_runs = [r for r in tab.selected_runs if r != run_name]

    def clear_all_runs(self) -> None:
        self.raw_runs = pl.RunCollection()
        self.raw_version += 1
        self.run_records.clear()
        self.loaded_folder = None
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

    def save_run_cache(self, run_name: str, output_dir: str | Path) -> Path:
        """Save ``run_name`` to ``.npz``, automatically falling back to ``~/.cache/pulselab/npz`` on read-only mounts."""
        ds = self.raw_runs[run_name]
        primary_dir = Path(output_dir).expanduser()
        out_path = primary_dir / f"{run_name}.npz"
        try:
            return pl.save_dataset_cache(ds, out_path)
        except OSError:
            slug = slugify_identifier(primary_dir.parent.name or primary_dir.name, default="local")
            fallback_dir = Path.home() / ".cache" / "pulselab" / "npz" / slug
            return pl.save_dataset_cache(ds, fallback_dir / f"{run_name}.npz")

    # ------------------------------------------------------------------
    # Multi-Tab Lifecycle
    # ------------------------------------------------------------------

    @property
    def active_tab(self) -> AnalysisTab:
        if self.active_tab_id not in self.tabs:
            if not self.tab_order:
                self.create_tab(title="Analysis 1", starter_blocks=True)
            else:
                self.active_tab_id = self.tab_order[0]
        return self.tabs[self.active_tab_id]

    def create_tab(
        self,
        title: str | None = None,
        selected_runs: list[str] | None = None,
        starter_blocks: bool = False,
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
        if starter_blocks:
            self.add_block(tab_id, "baseline_subtraction")
            self.add_block(tab_id, "waveform_view")
            self.add_block(tab_id, "extract_features")
            self.add_block(tab_id, "histogram_view")
            tab.selected_block_id = tab.blocks[0].block_id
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
        self.tabs.pop(tab_id)
        self.tab_order = [tid for tid in self.tab_order if tid != tab_id]
        if not self.tab_order:
            self.create_tab(title="Analysis 1", starter_blocks=True)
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

        if len(self.raw_runs) > 0:
            first_ds = next(iter(self.raw_runs.values()))
            t_min_ns = float(first_ds.time_axis_s[0] * 1e9)
            t_max_ns = float(first_ds.time_axis_s[-1] * 1e9)
            if block_type == "crop_time_window" and not params:
                merged_params["start_ns"] = round(t_min_ns + 0.05 * (t_max_ns - t_min_ns), 2)
                merged_params["end_ns"] = round(t_max_ns - 0.05 * (t_max_ns - t_min_ns), 2)
            elif block_type == "light_yield" and not merged_params.get("calib_name"):
                calibs = self.available_calibrations(tab_id)
                if calibs:
                    merged_params["calib_name"] = calibs[-1]

        resolved_out = (
            slugify_identifier(output_var, default=spec["output_prefix"] or "var")
            if output_var
            else self._allocate_output_var(tab, block_type)
        )
        # Single-cell calibrations are pinned by default so other tabs can consume them directly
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
        return blk

    def remove_block(self, tab_id: str, block_id: str) -> None:
        tab = self.tabs[tab_id]
        removed = tab.get_block(block_id)
        tab.blocks = [b for b in tab.blocks if b.block_id != block_id]
        tab.block_results.pop(block_id, None)
        tab.pending_edits.pop(block_id, None)
        tab.resolved_inputs.pop(block_id, None)
        # Also remove any pending edits targeting this block
        tab.pending_edits = {
            k: v
            for k, v in tab.pending_edits.items()
            if v.payload.get("target_block_id") != block_id
        }
        if removed and removed.output_var:
            tab.variables.pop(removed.output_var, None)
            if tab.selected_var_name == removed.output_var:
                tab.selected_var_name = next(iter(tab.variables.keys()), "")
        self.shared_artifacts = {
            k: v
            for k, v in self.shared_artifacts.items()
            if not (v.producer_tab_id == tab_id and v.producer_block_id == block_id)
        }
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

    def toggle_block(self, tab_id: str, block_id: str) -> None:
        blk = self.tabs[tab_id].get_block(block_id)
        if blk is not None:
            blk.enabled = not blk.enabled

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

        # Migrate cached variable in tab.variables and blk.cache_output_var (preserving version_id!)
        cached_var = tab.variables.pop(old_name, None) or blk.cache_output_var
        if cached_var is not None:
            cached_var.name = clean_new
            tab.variables[clean_new] = cached_var
            blk.cache_output_var = cached_var

        if old_name in self.shared_artifacts and self.shared_artifacts[old_name].producer_block_id == block_id:
            art = self.shared_artifacts.pop(old_name)
            art.name = clean_new
            if blk.pin_output:
                self.shared_artifacts[clean_new] = art

        if tab.selected_var_name == old_name:
            tab.selected_var_name = clean_new

        # Propagate explicit downstream references so renaming never breaks downstream cells!
        for other_tab in self.tabs.values():
            for other_blk in other_tab.blocks:
                if other_blk.block_id == block_id:
                    continue
                if other_blk.input_var == old_name:
                    other_blk.input_var = clean_new
                if other_tab.resolved_inputs.get(other_blk.block_id) == old_name:
                    other_tab.resolved_inputs[other_blk.block_id] = clean_new
                if other_blk.block_type == "light_yield" and other_blk.params.get("calib_name") == old_name:
                    other_blk.params["calib_name"] = clean_new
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
        if tab_id and tab_id in self.tabs:
            for name, var in self.tabs[tab_id].variables.items():
                if var.kind == "calibration" and name not in names:
                    names.append(name)
        for name, art in self.shared_artifacts.items():
            if art.kind == "calibration" and name not in names:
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
        self.tabs[tab_id].pending_edits.pop(card_block_id, None)

    def apply_visual_edit(
        self,
        tab_id: str,
        card_block_id: str,
        target_action: str | None = None,
    ) -> str:
        tab = self.tabs[tab_id]
        edit = tab.pending_edits.pop(card_block_id, None)
        if edit is None:
            return "No pending visual edit."

        payload = edit.payload
        if edit.kind in ("line_range_x", "line_range_y"):
            target_blk = tab.get_block(payload["target_block_id"])
            if target_blk is None:
                return "Target block no longer exists."
            s_key, e_key = payload["start_key"], payload["end_key"]
            v0, v1 = sorted((float(payload["v0"]), float(payload["v1"])))
            target_blk.params[s_key] = round(v0, 4)
            target_blk.params[e_key] = round(v1, 4)
            tab.selected_block_id = target_blk.block_id
            unit = "ns" if edit.kind == "line_range_x" else "V"
            return f"Updated {target_blk.label} to [{v0:.3g}, {v1:.3g}] {unit}."

        if edit.kind in ("selection_1d", "selection_2d"):
            action = target_action or payload.get("default_action", "cut")
            src_idx = tab.block_index(card_block_id)
            src_resolved_in = tab.resolved_inputs.get(card_block_id, "")
            src_scoped_runs = (tab.resolved_scopes.get(card_block_id) or ("", []))[1]

            if action == "fit_range":
                # Reuse ONLY an immediately following curve_fit; otherwise insert right after this histogram!
                fit_blk: PipelineBlock | None = None
                if 0 <= src_idx + 1 < len(tab.blocks) and tab.blocks[src_idx + 1].block_type == "curve_fit":
                    fit_blk = tab.blocks[src_idx + 1]
                if fit_blk is None:
                    fit_blk = self.add_block(tab_id, "curve_fit", input_var=src_resolved_in)
                    if src_idx >= 0 and tab.blocks[-1].block_id == fit_blk.block_id:
                        tab.blocks.pop()
                        tab.blocks.insert(src_idx + 1, fit_blk)
                fit_blk.enabled = True
                if src_resolved_in:
                    fit_blk.input_var = src_resolved_in
                fit_blk.params["fit_min"] = float(payload["x_min"])
                fit_blk.params["fit_max"] = float(payload["x_max"])
                if payload.get("x_column"):
                    fit_blk.params["metric"] = payload["x_column"]
                if payload.get("run_name") and payload["run_name"] != "__ALL__":
                    fit_blk.params["run_name"] = payload["run_name"]
                elif src_scoped_runs and fit_blk.params.get("run_name") not in src_scoped_runs:
                    fit_blk.params["run_name"] = src_scoped_runs[0]
                tab.selected_block_id = fit_blk.block_id
                return f"Set Curve Fit range to [{payload['x_min']:.4g}, {payload['x_max']:.4g}]."

            if action == "ly_range":
                # Reuse ONLY an immediately following light_yield; otherwise insert right after this histogram!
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

            # Apply as Visual Selection Cut (place right before the source plot card or reuse an adjacent cut)
            cut_blk: PipelineBlock | None = None
            if src_idx > 0 and tab.blocks[src_idx - 1].block_type == "visual_cut":
                cut_blk = tab.blocks[src_idx - 1]
            elif 0 <= src_idx + 1 < len(tab.blocks) and tab.blocks[src_idx + 1].block_type == "visual_cut":
                cut_blk = tab.blocks[src_idx + 1]
            else:
                cut_blk = tab.find_first_block("visual_cut", enabled_only=False)
            if cut_blk is None:
                cut_blk = self.add_block(tab_id, "visual_cut", input_var=src_resolved_in)
                insert_at = src_idx if src_idx >= 0 else len(tab.blocks) - 1
                if tab.blocks[-1].block_id == cut_blk.block_id:
                    tab.blocks.pop()
                    tab.blocks.insert(insert_at, cut_blk)
            cut_blk.enabled = True
            cut_blk.params["mode"] = "2d" if edit.kind == "selection_2d" else "1d"
            cut_blk.params["x_column"] = payload.get("x_column", "area_vs")
            cut_blk.params["x_min"] = float(payload["x_min"])
            cut_blk.params["x_max"] = float(payload["x_max"])
            if edit.kind == "selection_2d":
                cut_blk.params["y_column"] = payload.get("y_column", "peak_amplitude_v")
                cut_blk.params["y_min"] = float(payload["y_min"])
                cut_blk.params["y_max"] = float(payload["y_max"])
            else:
                cut_blk.params["y_min"] = None
                cut_blk.params["y_max"] = None
            if payload.get("run_name"):
                cut_blk.params["target_run"] = payload["run_name"]
            tab.selected_block_id = cut_blk.block_id
            return f"Applied {cut_blk.params['mode'].upper()} cut on {cut_blk.params['x_column']}."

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

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sessions: dict[str, StudioSession] = {}

    def get_or_create(self, session_id: str | None) -> StudioSession:
        with self._lock:
            sid = session_id or str(uuid.uuid4())
            if sid not in self._sessions:
                self._sessions[sid] = StudioSession(session_id=sid)
            return self._sessions[sid]


# ---------------------------------------------------------------------------
# Synthetic 4-run demo dataset
# ---------------------------------------------------------------------------


def build_demo_multi_run_collection(seed: int = 42) -> pl.RunCollection:
    """Create a realistic 4-run synthetic dataset (1 SiPM SPE run + 3 bias-scan crystal runs)."""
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

    collection = pl.RunCollection()

    # 1. SiPM single-cell finger spectrum run (1 cell ~ 2.5e-10 V*s)
    spe_counts = [(0, 150), (1, 210), (2, 150), (3, 90)]
    true_cell_area = 2.5e-10
    spe_amp_per_pe = true_cell_area / unit_area
    spe_amps = np.concatenate(
        [rng.normal(k * spe_amp_per_pe, 0.14 * spe_amp_per_pe, size=n) for k, n in spe_counts]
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

    # 2. Three crystal bias-voltage runs
    for label, gain_factor, offset_v in [
        ("LYSO_50.0V", 1.00, -0.0015),
        ("LYSO_51.0V", 1.18, -0.0018),
        ("LYSO_52.0V", 1.38, -0.0020),
    ]:
        pe_photopeak = rng.normal(800.0 * gain_factor, 42.0 * gain_factor, size=360)
        pe_compton = rng.uniform(180.0 * gain_factor, 650.0 * gain_factor, size=140)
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
