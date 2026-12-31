# PulseLab Core (v2.4) — User & API Guide

> **A human-first handbook for `pulselab`**: how the library thinks about your oscilloscope data, end-to-end physics recipes (including folder-level multi-run comparisons on Google Colab), and a practical reference for every public class and function.
>
> *Maintenance guarantee:* every public symbol in `pulselab.__all__` is automatically checked against this guide by `tests/test_api_guide_coverage.py`, so this handbook stays up to date as the library grows.

---

## Table of Contents

1. [How PulseLab Thinks About Your Data](#1-how-pulselab-thinks-about-your-data)
2. [End-to-End Practical Recipes](#2-end-to-end-practical-recipes)
3. [Loading Data, Folders, Caching & Exporting (`pulselab.io`)](#3-loading-data-folders-caching--exporting-pulselabio)
4. [Core Data Containers (`pulselab.models`)](#4-core-data-containers-pulselabmodels)
5. [Waveform Pre-Processing (`pulselab.processing`)](#5-waveform-pre-processing-pulselabprocessing)
6. [Feature Extraction (`pulselab.features`)](#6-feature-extraction-pulselabfeatures)
7. [Histograms, Averaging & Event Selection (`pulselab.analysis`)](#7-histograms-averaging--event-selection-pulselabanalysis)
8. [Curve Fitting & Built-In Physical Models (`pulselab.analysis.fitting`)](#8-curve-fitting--built-in-physical-models-pulselabanalysisfitting)
9. [Single-Cell Calibration & Crystal Light Yield (`pulselab.analysis.light_yield`)](#9-single-cell-calibration--crystal-light-yield-pulselabanalysislight_yield)
10. [Interactive Plotly Visualizations (`pulselab.plotting`)](#10-interactive-plotly-visualizations-pulselabplotting)
11. [Code Generation, Notebook Export & Execution (`pulselab.codegen`)](#11-code-generation-notebook-export--execution-pulselabcodegen)

---

## 1. How PulseLab Thinks About Your Data

Every analysis in PulseLab follows a straightforward five-stage pipeline:

```text
Oscilloscope files / Folder (.csv + .Wfm.csv or .npz)
        │
        ▼  pl.load_waveforms / pl.load_folder
WaveformDataset  (single run)  or  RunCollection  (many runs)
        │
        ▼  pl.subtract_baseline / filters / alignment
Cleaned WaveformDataset / RunCollection
        │
        ▼  pl.extract_standard_features / pl.extract_features_for_runs
PulseFeatures  (single table)  or  FeatureCollection  (multi-run tables)
        │
        ▼  Histograms, cuts, fits, single-cell calibration, light yield
HistogramResult / FitResult / SingleCellCalibration / LightYieldResult
        │
        ▼  pl.plot_*  &  pl.emit_colab_notebook
Interactive Plotly figures  &  reproducible Python / Colab notebooks
```

### Key Design Principles You Should Know

- **SI units everywhere in code**:
  - Time parameters are in **seconds (`s`)** (e.g., `-140 ns` is `-140e-9` or `-1.4e-7`). Plotting functions convert the display axis to `ns` or `us` automatically via `time_unit="ns"`.
  - Voltages are in **volts (`V`)**, integrated pulse areas in **volt-seconds (`V·s`)**, charges in **coulombs (`C`)**, impedances in **ohms (`Ω`)**, frequencies in **hertz (`Hz`)**, and gamma-ray energies in **keV**.
- **Non-destructive transforms & masks**:
  - Processing functions (`subtract_baseline`, `apply_lowpass_filter`, etc.) return a **new** `WaveformDataset` and record what happened in `dataset.processing_history`. Your raw data stays untouched.
  - Event cuts (`filter_by_feature_range`, `filter_by_2d_box`, `filter_saturated_waveforms`) produce a boolean `active_mask`. Applying a mask hides rejected events without deleting rows or copying voltage arrays.
- **Single-run and multi-run symmetry**:
  - For a single file, work with `WaveformDataset` and `PulseFeatures`.
  - For a whole folder of measurements (e.g., a bias-voltage scan), load a `RunCollection` via `pl.load_folder(...)`, apply any preprocessing uniformly with `runs.apply(pl.subtract_baseline, ...)`, and extract all feature tables at once with `pl.extract_features_for_runs(...)`.

---

## 2. End-to-End Practical Recipes

### Recipe A — Analyze & Compare an Entire Folder on Google Colab

This is the most common workflow when your oscilloscope runs live in a Google Drive folder (for example, several bias voltages or crystals, in any format supported by `ParserRegistry`):

```python
import pulselab as pl

# 1. Load every supported oscilloscope run in a folder (format auto-detected via ParserRegistry)
DATA_DIR = "/content/drive/MyDrive/PulseLabData/bias_scan"
runs = pl.load_folder(DATA_DIR, max_acquisitions=5000)  # omit max_acquisitions for full files
print("Loaded runs:", runs.names)

# 2. Apply the exact same pre-processing across all runs
corrected = runs.apply(
    pl.subtract_baseline,
    window_start_s=-140e-9,
    window_end_s=-20e-9,
    method="median",
)

# 3. Extract amplitude, area, charge, and timing for every run
features = pl.extract_features_for_runs(
    corrected,
    baseline_window_s=(-140e-9, -20e-9),
    peak_window_s=(-10e-9, 80e-9),
    integration_gate_s=(-10e-9, 250e-9),
    polarity="positive",
    include_timing=True,
)
print(features.summary_table(columns=["peak_amplitude_v", "area_vs"]))

# 4. Compare average pulse shapes, area spectra, and 2D correlations side by side
avg_wfms = pl.compute_multi_run_average_waveforms(corrected)
pl.plot_multi_run_average_waveforms(avg_wfms, normalize_peak=False).show()

area_hists = pl.compute_multi_run_histograms(features, "area_vs", bins=120)
pl.plot_multi_run_histograms(area_hists, normalize_area=True, log_y=False).show()

pl.plot_multi_run_scatter(features, x_column="peak_amplitude_v", y_column="area_vs").show()
```

### Recipe B — Inspect a Single Run, Apply a 2D Cut, and Check Selected Waveforms

```python
import pulselab as pl

raw = pl.load_waveforms("CTC_50.1V_802Ohm_Na.csv")
corrected = pl.subtract_baseline(raw, window_start_s=-140e-9, window_end_s=-20e-9)

# Visual check of raw traces with baseline & integration windows shaded
pl.plot_waveforms_overlay(
    corrected,
    max_traces=25,
    baseline_window_s=(-140e-9, -20e-9),
    integration_gate_s=(-10e-9, 200e-9),
).show()

# Extract features and plot Area vs Amplitude
feats = pl.extract_standard_features(
    corrected,
    baseline_window_s=(-140e-9, -20e-9),
    integration_gate_s=(-10e-9, 200e-9),
)
pl.plot_metric_scatter(feats, x_column="peak_amplitude_v", y_column="area_vs", mode="density").show()

# Cut out saturated pulses and select a specific 2D region
not_sat = pl.filter_saturated_waveforms(corrected, max_voltage_v=0.45)
roi = pl.filter_by_2d_box(
    feats,
    x_column="peak_amplitude_v",
    y_column="area_vs",
    x_range=(0.02, 0.08),
    y_range=(1.0e-9, 5.0e-9),
)
mask = pl.combine_masks(not_sat, roi, mode="and")
sel_ds, sel_feats = pl.apply_selection_mask(corrected, feats, mask)

# Inspect the average pulse of ONLY the selected events
pl.plot_average_waveform(pl.compute_average_waveform(sel_ds)).show()
```

### Recipe C — SiPM Single-Cell Calibration & Crystal Light Yield

```python
import pulselab as pl

# 1. Calibrate 1 p.e. from a low-light SiPM finger spectrum
spe_raw = pl.subtract_baseline(pl.load_waveforms("SiPM_SPE_50V.csv"), -140e-9, -20e-9)
spe_feats = pl.extract_standard_features(spe_raw, integration_gate_s=(-10e-9, 150e-9))
spe_hist = pl.compute_feature_histogram(spe_feats, "area_vs", bins=140)

calib = pl.calibrate_single_cell_from_peaks(spe_hist, num_peaks=4, estimator="linear_regression")
print(calib.summary_text())
pl.plot_single_cell_calibration(spe_hist, calib).show()

# 2. Convert a crystal measurement (e.g. Na-22 511 keV) into photoelectrons & p.e./MeV
cry_raw = pl.subtract_baseline(pl.load_waveforms("LYSO_Na22_50V.csv"), -140e-9, -20e-9)
cry_feats = pl.extract_standard_features(cry_raw, integration_gate_s=(-10e-9, 250e-9))
cry_feats = pl.add_photoelectron_column(cry_feats, calib)

ly, photopeak_hist, photopeak_fit = pl.compute_light_yield_from_photopeak(
    cry_feats,
    single_cell_calibration=calib,
    photopeak_fit_range=(2.0e-7, 4.0e-7),
    energy_kev=511.0,
    photon_detection_efficiency=0.40,
)
print(ly.summary_text())
pl.plot_histogram(photopeak_hist, fit_result=photopeak_fit).show()
```

### Recipe D — Fit Any Custom Mathematical Function

```python
import numpy as np
import pulselab as pl

def crystal_pulse(t, amp, tau_rise, tau_decay, t0):
    dt = np.maximum(t - t0, 0.0)
    return amp * (np.exp(-dt / tau_decay) - np.exp(-dt / tau_rise))

avg = pl.compute_average_waveform(corrected)
fit = pl.fit_average_waveform(
    avg,
    model_fn=crystal_pulse,
    initial_guess={"amp": 0.05, "tau_rise": 5e-9, "tau_decay": 40e-9, "t0": 0.0},
    fit_range=(-5e-9, 200e-9),
)
print(fit.summary_text())
pl.plot_average_waveform(avg, fit_result=fit).show()
```

---

## 3. Loading Data, Folders, Caching & Exporting (`pulselab.io`)

### `inspect_metadata`
Quickly reads acquisition settings (number of waveforms, record length, sampling rate, impedance, raw header fields) **without loading the waveform matrix into RAM**. Use this before opening very large files.

```python
meta = pl.inspect_metadata(path, format_name="auto")
```
- **Parameters**: `path` (`str | Path` — any file supported by a registered parser in `ParserRegistry`, or a `.npz` cache), `format_name` (`"auto"` or registered format name).
- **Returns**: `AcquisitionMetadata`.
- **Example**:
  ```python
  meta = pl.inspect_metadata("CTC_50.1V_802Ohm_Na.csv")
  print(meta.num_acquisitions, meta.sampling_rate_hz / 1e9, "GS/s")
  ```

### `load_waveforms`
Loads a single oscilloscope measurement (or a cached `.npz` file) into a standardized `WaveformDataset`.

```python
ds = pl.load_waveforms(path, run_name=None, format_name="auto", max_acquisitions=None, dtype=np.float32)
```
- **Parameters**:
  - `path`: oscilloscope export file (auto-detected by `ParserRegistry`) or PulseLab `.npz` cache.
  - `run_name`: custom label (defaults to the filename stem).
  - `format_name`: `"auto"` or any registered parser name (see `pl.ParserRegistry.available_formats()`).
  - `max_acquisitions`: optional cap (e.g. `2000`) to preview huge files quickly.
  - `dtype`: memory storage type (`np.float32` halves RAM usage vs `np.float64`).
- **Returns**: `WaveformDataset`.

### `load_multiple_runs`
Loads an explicit mapping `{run_name: path}` or list of file paths into a `RunCollection` for side-by-side comparison.

```python
runs = pl.load_multiple_runs(
    {"50.1V": "run_50.1V.csv", "51.0V": "run_51.0V.csv"},
    max_acquisitions=5000,
)
```
- **Returns**: `RunCollection`.

### `discover_run_files`
Scans a folder and returns all recognized oscilloscope run paths in sorted order (skipping companion data files when a format uses paired header/data files). Supports flat folders, per-run subfolders (`waveforms/<run>/<run>.csv`), and arbitrary recursive trees via `folder_layout`.

```python
files = pl.discover_run_files(directory, pattern="*", recursive=False, folder_layout="auto")
```
- **Parameters**: `directory` (`str | Path`), `pattern` (glob filter, e.g. `"*50V*.csv"`), `recursive` (`True` to scan all nested subfolders), `folder_layout` (`"auto"`, `"flat"`, `"run_subfolders"`, or `"recursive"`).
- **Returns**: `list[Path]`.

### `catalog_folder`
Header-only folder scanner that inspects every recognized oscilloscope or `.npz` file without loading waveform matrices into RAM. Compares record durations, sample intervals (`dt`), and vertical units across the folder and automatically flags anomalous or mismatched files in a `"warnings"` column.

```python
catalog_df = pl.catalog_folder(directory, pattern="*", recursive=False, folder_layout="auto")
print(catalog_df[["run_name", "num_acquisitions", "duration_ns", "sample_interval_ns", "warnings"]])
```
- **Parameters**: `directory` (`str | Path`), `pattern` (`"*"`), `recursive` (`False`), `folder_layout` (`"auto"`, `"flat"`, `"run_subfolders"`, `"recursive"`).
- **Returns**: `pandas.DataFrame` with one row per discovered file (`filename`, `run_name`, `path`, `format`, `status`, `num_acquisitions`, `record_length`, `sample_interval_ns`, `duration_ns`, `pretrigger_ns`, `vertical_unit`, `warnings`, plus auto-parsed filename metadata).

### `load_folder`
Loads **every recognized run inside a folder** directly into a `RunCollection` — ideal for studying a whole measurement campaign on Google Drive or locally. Supports flat folders, per-run subfolders (`waveforms/<run>/<run>.csv`), and automatic `.npz` cache lookup from a separate `processed_dir` before parsing heavy raw oscilloscope files.

```python
runs = pl.load_folder(
    directory,
    pattern="*",
    recursive=False,
    format_name="auto",
    max_acquisitions=None,
    dtype=np.float32,
    folder_layout="auto",
    processed_dir=None,
)
```
- **Parameters**: `directory`, optional glob `pattern` (e.g. `"*.csv"` or `"*.npz"`), `recursive`, `format_name`, `max_acquisitions`, `dtype`, `folder_layout` (`"auto"`, `"flat"`, `"run_subfolders"`, `"recursive"`), `processed_dir` (optional folder containing pre-saved `<run_name>.npz` caches checked automatically before reading raw files).
- **Returns**: `RunCollection` (keys are clean run names without duplicating `<run>/<run>` when a subfolder matches its inner filename).
- **Example**:
  ```python
  runs = pl.load_folder(
      "/home/pava/gdriveuni/Thesis/CTC/Data/waveforms",
      folder_layout="auto",
      processed_dir="/home/pava/gdriveuni/Thesis/CTC/Data/processed",
      max_acquisitions=5000,
  )
  ```

### `list_rclone_remotes`
Returns the list of `rclone` remotes configured on your local machine (e.g., `["gdrive:"]`), or an empty list if `rclone` is not installed or configured. Useful for browsing Google Drive locally outside Colab.

```python
remotes = pl.list_rclone_remotes()
```

### `sync_gdrive_folder`
Synchronizes a Google Drive folder to a local cache directory (`~/.cache/pulselab/gdrive/...`) so you can inspect and analyze real Drive datasets locally in Python or **PulseLab Studio** without Google Colab. Supports:
- **`rclone`** remotes (e.g., `"gdrive:PulseLabData/bias_scan"` — incremental sync, zero Google Cloud project required after a one-time `rclone config`).
- **Shared Google Drive folder/file URLs** via optional `gdown` (`pip install -e ".[gdrive]"`).
- **Google Drive API OAuth2** via optional `google-api-python-client` + `google-auth-oauthlib` (`credentials.json`).

```python
local_dir = pl.sync_gdrive_folder("gdrive:PulseLabData/bias_scan")
runs = pl.load_folder(local_dir, max_acquisitions=5000)
```
- **Parameters**: `source` (`str`), `cache_dir` (`str | Path | None`), `backend` (`"auto"`, `"rclone"`, `"gdown"`, `"api"`), `pattern` (glob filter for `rclone`), `credentials_path` (optional OAuth JSON).
- **Returns**: `Path` to the synchronized local folder.

### `save_dataset_cache`
Saves a `WaveformDataset` (voltages, time axis, active mask, metadata, tags, history) into a compressed binary `.npz` archive. Reloading `.npz` is typically 10–50× faster than re-parsing large text-based oscilloscope exports.

```python
cache_path = pl.save_dataset_cache(dataset, "cache/run_50V.npz")
```
- **Returns**: `Path` to the written `.npz` file.

### `load_dataset_cache`
Reloads a `.npz` archive created by `save_dataset_cache`. Note that `pl.load_waveforms("file.npz")` also calls this automatically through `PulseLabNpzParser`.

```python
ds = pl.load_dataset_cache("cache/run_50V.npz")
```
- **Returns**: `WaveformDataset`.

### `export_features_csv`
Exports a single `PulseFeatures` or a multi-run `FeatureCollection` (as a tidy long table with a `run_name` column) to CSV.

```python
pl.export_features_csv(features, "exports/features.csv", active_only=True)
```
- **Returns**: `Path`.

### `export_average_waveform_csv`
Exports an `AverageWaveform` (`time_s`, `mean_voltage_v`, `std_voltage_v`, `sem_voltage_v`) to CSV.

```python
pl.export_average_waveform_csv(avg_wfm, "exports/avg_pulse.csv")
```
- **Returns**: `Path`.

### `export_figure`
Saves any Plotly figure returned by `pl.plot_*` as interactive `.html`, `.json`, or static publication images (`.png`, `.svg`, `.pdf` — static formats require the optional `kaleido` package).

```python
pl.export_figure(fig, "exports/spectrum.html", width=1000, height=600, scale=2.0)
```
- **Returns**: `Path`.

### `BaseOscilloscopeParser`
Abstract base class for adding support for new oscilloscope brands (Tektronix, LeCroy, Keysight, CAEN, etc.). Subclass it and implement `format_name`, `can_parse(path)`, `read_metadata(path)`, and `load(path, run_name, max_acquisitions, dtype)`.

### `ParserRegistry`
Central registry mapping format names to parser classes. Automatically detects formats when `format_name="auto"`.

```python
print(pl.ParserRegistry.available_formats())  # ['rohde_schwarz_csv', 'pulselab_npz']

@pl.ParserRegistry.register
class MyScopeParser(pl.BaseOscilloscopeParser):
    format_name = "my_scope"
    ...
```

### `RohdeSchwarzCsvParser`
Built-in parser for Rohde & Schwarz paired `<name>.csv` (colon-delimited metadata header) + `<name>.Wfm.csv` (waveform samples). Tolerates truncated/partial files with a warning and loads all complete acquisitions.

### `PulseLabNpzParser`
Built-in parser (`format_name="pulselab_npz"`) enabling `pl.load_waveforms`, `pl.inspect_metadata`, and `pl.load_folder` to load `.npz` caches seamlessly alongside raw oscilloscope files.

---

## 4. Core Data Containers (`pulselab.models`)

### `AcquisitionMetadata`
Immutable dataclass holding instrumental acquisition parameters independent of oscilloscope vendor.
- **Key fields**: `sample_interval_s` (s), `record_length`, `num_acquisitions`, `time_start_s` (s), `time_stop_s` (s), `impedance_ohm` (Ω), `vertical_unit`, `horizontal_unit`, `channel_name`, `source_format`, `raw_metadata`.
- **Properties & methods**: `.sampling_rate_hz`, `.duration_s`, `.summary_dict()`.

### `WaveformDataset`
The fundamental single-run container: one shared 1D `time_axis_s` and a 2D `voltages` matrix of shape `(num_acquisitions, record_length)`, plus a boolean `active_mask`.
- **Key properties**: `.num_acquisitions`, `.num_active_acquisitions`, `.record_length`, `.active_indices`, `.active_voltages`.
- **Key methods**:
  - `.with_mask(new_mask, reason="...")` — returns a lightweight view with a new boolean mask (does not copy `voltages`).
  - `.with_voltages(new_voltages, reason="...", time_axis_s=None)` — returns a new dataset with updated waveforms.
  - `.materialize_active()` — compacts the dataset to keep only active acquisitions in memory.
  - `.slice_acquisitions(indices)` — takes a slice or list of acquisition indices.

### `RunCollection`
Ordered dictionary-like container of named `WaveformDataset` objects for multi-run workflows.
- **Key methods**: `.add(dataset, name=None)`, `.remove(name)`, `.names`, `name in runs`, `runs[name]`, `.items()`, `.values()`.
- **Power feature — `.apply(transform_fn, *args, **kwargs)`**: applies any `WaveformDataset -> WaveformDataset` function uniformly to every run:
  ```python
  clean_runs = raw_runs.apply(pl.subtract_baseline, window_start_s=-140e-9, window_end_s=-20e-9)
  ```

### `PulseFeatures`
Per-acquisition feature table (`pandas.DataFrame`) with an `acquisition_id` column, matching `active_mask`, and provenance dictionary `extraction_params`.
- **Key properties**: `.num_rows`, `.num_active`, `.active_table`, `.feature_columns`.
- **Key methods**: `.column(name, active_only=True)`, `.add_column(name, values, params=None)`, `.with_mask(mask)`, `.summary(active_only=True)`, `.to_csv(path, active_only=True)`.

### `FeatureCollection`
Ordered multi-run container of `PulseFeatures`.
- **Key methods**: `.add(features, name=None)`, `.remove(name)`, `.names`, `name in fc`, `fc[name]`, `.to_long_dataframe(active_only=True)`, `.summary_table(columns=None, active_only=True)`.

### `AverageWaveform`
Frozen dataclass produced by waveform averaging.
- **Fields**: `run_name`, `time_axis_s`, `mean_voltage_v`, `std_voltage_v`, `sem_voltage_v`, `num_waveforms_averaged`, `alignment_method`, `vertical_unit`.

### `HistogramResult`
Frozen dataclass holding a 1D histogram with Poisson errors.
- **Fields & properties**: `run_name`, `variable_name`, `unit`, `bin_edges`, `bin_centers`, `counts`, `uncertainties`, `num_entries`, `underflow`, `overflow`, `is_density`, `.bin_width`.

### `FitResult`
Frozen dataclass returned by every fitting function.
- **Fields**: `model_name`, `parameter_names`, `parameters` (dict), `uncertainties` (dict), `covariance` (2D array), `x_fit`, `y_fit`, `y_predicted`, `residuals`, `x_curve`, `y_curve`, `chi2`, `ndf`, `reduced_chi2`, `p_value` (chi-square goodness-of-fit upper-tail probability when uncertainties are supplied), `r_squared`, `fit_range`.
- **Methods**: `.evaluate(x)` to evaluate the fitted function at new points, `.summary_text()` for a formatted report.

### `SingleCellCalibration`
Frozen dataclass representing the 1-photoelectron (1-cell) response of a SiPM or photodetector.
- **Fields**: `method`, `metric_name`, `unit`, `single_cell_value`, `single_cell_uncertainty`, `pedestal_offset`, `pedestal_uncertainty`, `peak_positions`, `peak_uncertainties`, `consecutive_differences`, `fit_result`, `notes`.
- **Method**: `.summary_text()`.

### `LightYieldResult`
Frozen dataclass containing photoelectron counts and crystal light yield with full error propagation.
- **Fields**: `run_name`, `total_signal_value`, `total_signal_uncertainty`, `signal_unit`, `single_cell_calibration`, `photoelectrons`, `photoelectrons_uncertainty`, `energy_kev`, `light_yield_pe_per_mev`, `light_yield_uncertainty_pe_per_mev`, `photon_detection_efficiency`, `photons_per_mev`, `photons_per_mev_uncertainty`.
- **Method**: `.summary_text()`.

### Dataset Helper Functions

#### `merge_datasets`
Combines one or more `WaveformDataset` objects (or a `RunCollection`) into a single `WaveformDataset` — ideal for combining repeated measurements taken under identical conditions to boost statistics, or renaming/duplicating a single run. When runs were acquired with different sampling intervals or time windows, pass `resample="coarsest"` or `"finest"` to explicitly standardize them onto a shared grid before concatenation (default `resample="none"` refuses silent mismatches).

```python
merged = pl.merge_datasets(
    [runs["run_part1"], runs["run_part2"]],
    run_name="CTC_50.1V_merged",
    active_only=True,
    resample="none",          # or "coarsest" / "finest"
    range_mode="intersection", # or "union"
    fill_value=0.0,
)
```
- **Parameters**:
  - `datasets`: sequence of `WaveformDataset` objects or a `RunCollection`.
  - `run_name`: label assigned to the resulting dataset.
  - `active_only`: `True` (default) concatenates only currently active acquisitions so upstream masks stay respected and `.npz` caches remain compact; `False` preserves all rows and concatenates masks.
  - `resample`: `"none"` (strict geometry check, default), `"coarsest"`, or `"finest"`.
  - `range_mode`: `"intersection"` or `"union"` when resampling.
  - `fill_value`: fill voltage (`V`) outside a dataset's native range when `range_mode="union"`.
- **Returns**: `WaveformDataset` (with combined `source_paths`, updated `num_acquisitions`, and `tags["merged_from"]`).

#### `merge_features`
Pools multiple `PulseFeatures` tables (or a `FeatureCollection`) into a single combined `PulseFeatures` table, **independently of the original waveform acquisition windows**. Preserves the union of feature columns, re-indexes `acquisition_id`, and records a `"source_run"` provenance column.

```python
pooled_spe = pl.merge_features(
    [feats["run_SC_1"], feats["run_SC_2"]],
    run_name="SC_pooled",
    active_only=True,
)
```
- **Parameters**: `features_list` (`Sequence[PulseFeatures] | FeatureCollection`), `run_name` (`str`), `active_only` (`bool`, default `True`).
- **Returns**: `PulseFeatures`.

---

## 5. Waveform Pre-Processing (`pulselab.processing`)

All functions below operate on a `WaveformDataset` (and can therefore be applied to a whole `RunCollection` via `runs.apply(...)`).

### `estimate_baseline`
Estimates each acquisition's DC baseline offset and RMS noise inside a pre-trigger time window.

```python
baseline_v, noise_std_v = pl.estimate_baseline(
    dataset, window_start_s=-140e-9, window_end_s=-20e-9, method="mean"
)
```
- **Parameters**: `window_start_s`, `window_end_s` (seconds; `None` means edge of record), `method` (`"mean"` or `"median"` — `"median"` is more robust against pre-trigger dark pulses).
- **Returns**: `(baseline_values_v, baseline_std_v)` — two 1D arrays of length `num_acquisitions`.

### `subtract_baseline`
Subtracts the per-acquisition baseline estimated inside `[window_start_s, window_end_s]` (fixed time mode) or the leading `fraction` of each waveform (`window_mode="fraction"`, which adapts cleanly across runs with different time windows). Always run this before computing amplitudes or areas.

```python
corrected = pl.subtract_baseline(raw, window_start_s=-140e-9, window_end_s=-20e-9, method="median")
# Or adaptive leading-fraction baseline for multi-window folders:
corrected = pl.subtract_baseline(raw, window_mode="fraction", fraction=0.05, method="median")
```
- **Parameters**: `window_start_s`, `window_end_s`, `method` (`"mean"` or `"median"`), `window_mode` (`"time"` or `"fraction"`), `fraction` (default `0.05`), `clamp_to_axis` (`bool`, clamps requested time bounds to each run's actual time axis).
- **Returns**: new `WaveformDataset`.

### `detect_anomalous_baselines`
Flags acquisitions whose pre-trigger baseline deviates significantly from the run's reference baseline (e.g., due to pre-trigger pile-up, dark counts, or slow tail recovery from a prior pulse).

```python
bl_vals, _ = pl.estimate_baseline(raw, window_mode="fraction", fraction=0.05, method="median")
anom_mask, deviations_v = pl.detect_anomalous_baselines(
    bl_vals, threshold_v=0.005, reference_percentile=5.0, polarity="positive"
)
print(f"Anomalous baseline fraction: {100 * anom_mask.mean():.1f}%")
```
- **Parameters**: `baseline_values_v` (1D array from `estimate_baseline`), `threshold_v` (absolute deviation threshold in `V`), `reference_percentile` (default `5.0`), `polarity` (`"positive"`, `"negative"`, or `"both"`).
- **Returns**: `(anomalous_mask, deviations_v)`.

### Multi-Window Resampling & Vertical Scale Normalization

#### `normalize_vertical_scale`
Converts a `WaveformDataset` whose vertical unit is not `"V"` (e.g. `"mV"`, `"uV"`, `"kV"`) into standard volts (`"V"`) and optionally multiplies by an explicit `scale_factor` (such as an attenuator or amplifier gain factor).

```python
ds_volts = pl.normalize_vertical_scale(ds, scale_factor=1.0)
```
- **Returns**: new `WaveformDataset` with `metadata.vertical_unit == "V"`.

#### `resample_dataset`
Resamples every waveform in a `WaveformDataset` onto a specified target 1D `target_time_axis_s` via linear interpolation, explicitly filling out-of-range regions with `fill_value` (`0.0` V or `np.nan`).

```python
ds_common = pl.resample_dataset(ds, target_time_axis_s=common_t, fill_value=0.0)
```
- **Returns**: new `WaveformDataset` with updated `time_axis_s`, `record_length`, and `sample_interval_s`.

#### `standardize_run_grid`
Explicitly standardizes every run in a `RunCollection` onto a common time grid and consistent vertical scale (`V`) — essential when combining or comparing runs recorded with different oscilloscope horizontal windows, sampling rates (`dt`), or vertical units.

```python
std_runs = pl.standardize_run_grid(
    runs,
    dt_mode="coarsest",        # "coarsest", "finest", or "explicit"
    target_dt_s=None,          # required when dt_mode="explicit"
    range_mode="intersection", # "intersection", "union", or "explicit"
    time_range_s=None,         # (t_start_s, t_end_s) when range_mode="explicit"
    fill_value=0.0,
    normalize_units=True,
    scale_factor=1.0,
)
```
- **Returns**: new `RunCollection` where all runs share identical `time_axis_s` and `sample_interval_s`.

### `invert_polarity`
Flips voltage sign (`V -> -V`). Convenient if your oscilloscope records negative-going pulses and you want positive waveforms everywhere.

```python
pos = pl.invert_polarity(raw)
```
- **Returns**: new `WaveformDataset`.

### `apply_moving_average`
Applies a centered moving-average smoothing filter of width `window_samples`.

```python
smooth = pl.apply_moving_average(corrected, window_samples=5)
```
- **Returns**: new `WaveformDataset`.

### `apply_lowpass_filter`
Applies a zero-phase Butterworth low-pass filter (`scipy.signal.sosfiltfilt`) to suppress high-frequency electronic noise without shifting pulse timing.

```python
filtered = pl.apply_lowpass_filter(corrected, cutoff_hz=80e6, order=4)
```
- **Parameters**: `cutoff_hz` (must lie strictly between `0` and Nyquist = `0.5 * sampling_rate_hz`), `order` (default `4`).
- **Returns**: new `WaveformDataset`.

### `apply_savgol_filter`
Applies a Savitzky-Golay polynomial smoothing filter that preserves peak heights and rise edges better than a boxcar average.

```python
smooth = pl.apply_savgol_filter(corrected, window_samples=11, polyorder=3)
```
- **Parameters**: `window_samples` (must be odd and `> polyorder`), `polyorder` (default `3`).
- **Returns**: new `WaveformDataset`.

### `crop_time_window`
Crops every waveform to the inclusive time interval `[start_s, end_s]`. Useful for trimming long dead tails before averaging or persistence plotting.

```python
cropped = pl.crop_time_window(corrected, start_s=-50e-9, end_s=300e-9)
```
- **Returns**: new `WaveformDataset`.

### `align_waveforms`
Time-aligns acquisitions to remove trigger jitter before computing an average waveform.

```python
aligned = pl.align_waveforms(
    corrected, method="leading_edge", threshold_fraction=0.5, polarity="positive"
)
```
- **Parameters**: `method` (`"peak"` or `"leading_edge"`), `threshold_fraction` (default `0.5`, used for `"leading_edge"`), `polarity` (`"positive"` or `"negative"`).
- **Returns**: new `WaveformDataset`.

---

## 6. Feature Extraction (`pulselab.features`)

### Atomic Extractors (Return 1D `np.ndarray`)

Use these when you want one specific quantity or want to build custom derived columns.

#### `compute_peak_amplitude`
Maximum pulse amplitude (in `V`) inside an optional time window.

```python
peaks_v = pl.compute_peak_amplitude(
    corrected, search_start_s=-10e-9, search_end_s=80e-9, polarity="positive"
)
```
- **Parameters**: `search_start_s`, `search_end_s`, `polarity` (`"positive"`, `"negative"`, or `"absolute"`).

#### `compute_peak_time`
Timestamp (in `s`) at which each acquisition reaches its peak inside `[search_start_s, search_end_s]`.

```python
t_peak_s = pl.compute_peak_time(corrected, search_start_s=-10e-9, search_end_s=80e-9, polarity="positive")
```

#### `compute_integral_area`
Integrates waveform voltage over `[gate_start_s, gate_end_s]`, returning area in **`V·s`**.

```python
area_vs = pl.compute_integral_area(
    corrected, gate_start_s=-10e-9, gate_end_s=200e-9, method="trapezoid", polarity="positive"
)
```
- **Parameters**: `gate_start_s`, `gate_end_s`, `method` (`"trapezoid"` or `"sum"`), `polarity` (`"positive"`, `"negative"`, or `"signed"`).

#### `compute_charge`
Converts integrated area (`V·s`) into electrical charge (`C`) via $Q = \text{Area} / R$. Accepts either a scalar or a NumPy array.

```python
charge_c = pl.compute_charge(area_vs, impedance_ohm=50.0)
```

#### `compute_tail_to_total_ratio`
Computes the Pulse Shape Discrimination (PSD) ratio $\text{Area}_{\text{tail}} / \text{Area}_{\text{total}}$.

```python
psd = pl.compute_tail_to_total_ratio(
    corrected,
    total_gate_s=(-10e-9, 250e-9),
    tail_gate_s=(30e-9, 250e-9),
)
```

#### `compute_rise_time`
Leading-edge rise time in seconds (default 10%–90% of peak amplitude, linearly interpolated between samples). Returns `NaN` if crossings cannot be found.

```python
rt_s = pl.compute_rise_time(corrected, low_fraction=0.1, high_fraction=0.9, polarity="positive")
```

#### `compute_fwhm`
Full Width at Half Maximum (FWHM) in seconds around the pulse peak, linearly interpolated.

```python
fwhm_s = pl.compute_fwhm(corrected, polarity="positive")
```

#### `compute_time_over_threshold`
Total duration (in `s`) during which the waveform stays at or above `threshold_v`.

```python
tot_s = pl.compute_time_over_threshold(corrected, threshold_v=0.005, polarity="positive")
```

### Composed Feature Pipelines

#### `extract_standard_features`
Runs the standard set of atomic extractors in one call and packs everything into a `PulseFeatures` table (`peak_amplitude_v`, `peak_time_s`, `area_vs`, optional `baseline_v`/`baseline_std_v`, `charge_c`, `rise_time_s`, `fwhm_s`, `time_over_threshold_s`).

```python
feats = pl.extract_standard_features(
    corrected,
    baseline_window_s=(-140e-9, -20e-9),
    peak_window_s=(-10e-9, 80e-9),
    integration_gate_s=(-10e-9, 200e-9),
    polarity="positive",
    integration_method="trapezoid",
    impedance_ohm=None,      # defaults to dataset.metadata.impedance_ohm
    include_timing=False,    # set True for rise_time_s and fwhm_s
    tot_threshold_v=None,    # set float (V) to include time_over_threshold_s
)
```
- **Tip**: `extract_standard_features` records `baseline_v` for diagnostics, so remember to call `pl.subtract_baseline` *before* extracting features.

#### `extract_features_for_runs`
Runs `extract_standard_features` with identical settings across every run in a `RunCollection`.

```python
feature_collection = pl.extract_features_for_runs(
    corrected_runs,
    baseline_window_s=(-140e-9, -20e-9),
    integration_gate_s=(-10e-9, 200e-9),
)
```
- **Returns**: `FeatureCollection`.

#### `extract_average_waveform_features`
Extracts per-run scalar pulse features **with SEM-propagated uncertainties** directly from an `AverageWaveform` or a `dict[str, AverageWaveform]`. Useful when you want low-noise pulse amplitudes, peak times, areas, charges, or timing quantities across runs for downstream calculations and trend fits.

```python
avg_table = pl.extract_average_waveform_features(
    avgs,
    baseline_window_s=(-140e-9, -20e-9),
    peak_window_s=(-10e-9, 80e-9),
    integration_gate_s=(-10e-9, 200e-9),
    polarity="positive",
    integration_method="trapezoid",
    impedance_ohm=50.0,
    include_timing=True,
)
```
- **Returns**: `pandas.DataFrame` with one row per run (`run_name`, `num_waveforms_averaged`, `peak_amplitude_v`, `peak_amplitude_v_err`, `peak_time_s`, `area_vs`, `area_vs_err`, `charge_c`, `charge_c_err`, optional `baseline_v`, `baseline_std_v`, `rise_time_s`, `fwhm_s`).

---

## 7. Histograms, Averaging & Event Selection (`pulselab.analysis`)

### Histograms & Peak Finding

#### `compute_histogram`
Builds a `HistogramResult` (with bin centers, counts or density, and Poisson $\sqrt{N}$ uncertainties) from any 1D array.

```python
hist = pl.compute_histogram(
    values, bins=120, value_range=None, variable_name="area_vs", unit="V·s", run_name="run_1", density=False
)
```

#### `compute_feature_histogram`
Shortcut to build a `HistogramResult` directly from a named column of `PulseFeatures` (auto-fills physical units for standard columns).

```python
hist_area = pl.compute_feature_histogram(feats, "area_vs", bins=120, active_only=True)
```

#### `compute_multi_run_histograms`
Computes aligned histograms of the same metric across all runs in a `FeatureCollection`. With `shared_binning=True` (default), all runs share the exact same bin edges for fair visual comparison.

```python
hists = pl.compute_multi_run_histograms(feature_collection, "area_vs", bins=120, shared_binning=True)
```
- **Returns**: `dict[str, HistogramResult]`.

#### `detect_histogram_peaks`
Finds prominent local maxima in a 1D histogram (powered by `scipy.signal.find_peaks`) — useful for discovering SiPM finger peaks automatically.

```python
peaks_df = pl.detect_histogram_peaks(spe_hist, prominence=None, distance_bins=3, min_height=None, max_peaks=5)
```
- **Returns**: `pandas.DataFrame` with columns `["bin_index", "center", "height", "prominence"]`.

### Waveform Averaging

#### `compute_average_waveform`
Computes sample-wise mean, standard deviation (`std`), and standard error of the mean (`sem`) across active (or explicitly masked) waveforms.

```python
avg = pl.compute_average_waveform(corrected, mask=None, alignment_method="none")
```
- **Returns**: `AverageWaveform`.

#### `compute_multi_run_average_waveforms`
Computes an `AverageWaveform` for every run in a `RunCollection`.

```python
avgs = pl.compute_multi_run_average_waveforms(corrected_runs, masks=None)
```
- **Returns**: `dict[str, AverageWaveform]`.

### Non-Destructive Event Selection & Cuts

#### `filter_by_feature_range`
Returns a boolean mask keeping acquisitions whose value in `column_name` falls in `[min_value, max_value]` (either bound can be `None`; set `invert=True` to exclude events inside the range instead).

```python
mask = pl.filter_by_feature_range(feats, "area_vs", min_value=1e-9, max_value=4e-9, invert=False)
```

#### `filter_by_2d_box`
Returns a boolean mask keeping acquisitions inside (or outside when `invert=True`) a rectangular 2D region (e.g., an Area vs Amplitude band).

```python
mask = pl.filter_by_2d_box(
    feats,
    x_column="peak_amplitude_v",
    y_column="area_vs",
    x_range=(0.01, 0.05),
    y_range=(0.5e-9, 3.0e-9),
    invert=False,
)
```

#### `filter_by_relative_reference`
Returns a boolean mask keeping (or excluding when `invert=True`) events relative to a per-run reference value — typically a fitted photopeak position $\mu_{\text{run}}$ and optional width $\sigma_{\text{run}}$. Supports both **multiplier bounds** (`[low_factor * ref, high_factor * ref]`, e.g., `[0.7, 1.3] * mu_run`) and **sigma bounds** (`[ref - low_sigma * sigma, ref + high_sigma * sigma]`).

```python
# Keep events within [0.7, 1.3] * photopeak_mean for pulse-shape averaging
mask = pl.filter_by_relative_reference(
    feats,
    column_name="area_vs",
    reference_value=fit.parameters["mean"],
    low_factor=0.7,
    high_factor=1.3,
)
```
- **Parameters**: `features`, `column_name`, `reference_value`, `low_factor`, `high_factor`, `sigma_value`, `low_sigma`, `high_sigma`, `invert`, `respect_existing_mask`.
- **Returns**: boolean `np.ndarray` mask.

#### `filter_saturated_waveforms`
Returns a boolean mask rejecting acquisitions that clip below `min_voltage_v` or above `max_voltage_v` (set `invert=True` to select only the clipping events).

```python
clean_mask = pl.filter_saturated_waveforms(raw, min_voltage_v=-0.5, max_voltage_v=0.5)
```

#### `filter_waveforms_by_window`
Filters waveforms using single or double voltage thresholds either across the full trace or inside a time window `time_window_s=(t_start_s, t_end_s)`. Choose:
- `rule="peak"`: checks whether each waveform's **peak amplitude** (`max` in the window) falls inside `[min_voltage_v, max_voltage_v]` — ideal for selecting pulse-height bands without being fooled by 0 V baseline points.
- `rule="any"` (**Trigger**): keeps the entire waveform if **at least one sample** in the window enters `[min_voltage_v, max_voltage_v]`.
- `rule="all"` (**Stay Inside**): requires **every sample** in the window to remain inside `[min_voltage_v, max_voltage_v]` (anti-saturation / baseline stability).

Set `invert=True` to exclude matching events instead.

```python
mask = pl.filter_waveforms_by_window(
    corrected,
    min_voltage_v=0.05,
    max_voltage_v=0.35,
    time_window_s=(-10e-9, 150e-9),
    rule="peak",
    invert=False,
)
```

#### `combine_masks`
Combines any number of boolean masks with `mode="and"` (intersection) or `mode="or"` (union).

```python
combined = pl.combine_masks(clean_mask, roi_mask, mode="and")
```

#### `apply_selection_mask`
Applies the same boolean mask consistently to both a `WaveformDataset` and its paired `PulseFeatures`.

```python
sel_ds, sel_feats = pl.apply_selection_mask(corrected, feats, combined, reason="photopeak_roi")
```
- **Returns**: `(WaveformDataset, PulseFeatures)`.

---

## 8. Curve Fitting & Built-In Physical Models (`pulselab.analysis.fitting`)

PulseLab automatically normalizes parameters internally to $O(1)$ before calling `scipy.optimize.curve_fit`, so fits converge accurately even when physical quantities are $\sim 10^{-10}\text{ V}\cdot\text{s}$ or $\sim 10^{-9}\text{ s}$.

### Fitting Engines

#### `fit_function`
Fits **any** Python callable `model_fn(x, *params)` to 1D `(x, y)` data. Automatically infers parameter names from your function signature (or from a dict `initial_guess`).

```python
fit = pl.fit_function(
    x=x,
    y=y,
    model_fn=my_func,
    initial_guess={"amp": 1.0, "tau": 30e-9},
    sigma=y_err,
    fit_range=(0.0, 200e-9),
    bounds={"amp": (0.0, np.inf), "tau": (1e-9, 1e-6)},
)
print(fit.summary_text())
```
- **Returns**: `FitResult`.

#### `fit_histogram`
Fits any callable `model_fn(x, *params)` to a `HistogramResult`, using Poisson bin uncertainties (`use_poisson_errors=True`) and skipping empty bins (`ignore_empty_bins=True`) by default.

```python
fit = pl.fit_histogram(hist, model_fn=pl.gaussian_model, initial_guess={"amplitude": 200, "mean": 2e-9, "sigma": 2e-10})
```

#### `fit_average_waveform`
Fits any callable (e.g., `pl.exponential_decay_model` or `pl.double_exponential_decay_model`) to an `AverageWaveform`, weighting by the sample-wise SEM (`use_sem_errors=True`).

```python
fit = pl.fit_average_waveform(
    avg_wfm,
    model_fn=pl.double_exponential_decay_model,
    initial_guess={"amplitude_fast": 0.03, "tau_fast": 15e-9, "amplitude_slow": 0.01, "tau_slow": 120e-9, "offset": 0.0},
    fit_range=(10e-9, 300e-9),
)
```

#### `fit_gaussian_peak`
Convenience wrapper that automatically estimates initial guesses and bounds for a single Gaussian peak (optionally on top of a linear background for gamma photopeaks).

```python
fit = pl.fit_gaussian_peak(hist, fit_range=(2.0e-7, 4.0e-7), with_linear_background=True)
```

#### `fit_multi_gaussian_peaks`
Simultaneously fits multiple Gaussian peaks (ideal for SiPM single-cell finger spectra). You can either pass approximate `peak_centers` or let PulseLab auto-detect them via `num_peaks` / `prominence`.

```python
fit = pl.fit_multi_gaussian_peaks(spe_hist, num_peaks=4, with_linear_background=False)
```

### Built-In Models

All built-in models follow `model(x, *params)` and can be passed directly to `fit_function`, `fit_histogram`, or `fit_average_waveform`:

- ### `linear_model`
  `linear_model(x, slope, intercept)` → $y = \text{slope}\cdot x + \text{intercept}$.
- ### `gaussian_model`
  `gaussian_model(x, amplitude, mean, sigma)` → $A \exp\!\left(-\tfrac{1}{2}((x-\mu)/\sigma)^2\right)$.
- ### `gaussian_plus_linear_model`
  `gaussian_plus_linear_model(x, amplitude, mean, sigma, background_slope, background_intercept)` → Gaussian peak + linear background.
- ### `gaussian_plus_exponential_model`
  `gaussian_plus_exponential_model(x, amplitude, mean, sigma, bg_amplitude, bg_rate)` → Gaussian peak on top of a decaying exponential background $B_0 \exp(-r x)$ (ideal for gamma photopeaks on Compton/noise continua; also available via `pl.fit_gaussian_peak(hist, with_exponential_background=True)`).
- ### `exponential_decay_model`
  `exponential_decay_model(x, amplitude, tau, offset)` → $A \exp(-x/\tau) + \text{offset}$.
- ### `double_exponential_decay_model`
  `double_exponential_decay_model(x, amplitude_fast, tau_fast, amplitude_slow, tau_slow, offset)` → fast + slow scintillation decay components + offset.
- ### `make_multi_gaussian_model`
  Factory returning `(multi_gaussian_fn, param_names)` for `num_peaks` Gaussians (`amp_k`, `mean_k`, `sigma_k`, plus optional `background_slope`, `background_intercept`).
  ```python
  model_fn, param_names = pl.make_multi_gaussian_model(num_peaks=3, with_linear_background=False)
  ```

### Fit Helpers & Diagnostics

#### `evaluate_fit_background`
Evaluates only the background component of a `FitResult` (linear or exponential background) over `x` (defaulting to `fit_result.x_curve`), enabling clean dotted background overlays beneath fitted photopeaks. Returns `None` if the fit model has no separate background parameters.

```python
bg_y = pl.evaluate_fit_background(fit_result)
```

#### `compute_peak_significance`
Computes the statistical peak significance ($A / \sigma_A$, in units of $\sigma$) for a fitted Gaussian peak (`FitResult`). Returns `None` if amplitude or uncertainty is unavailable.

```python
sigma_sig = pl.compute_peak_significance(fit_result)
```

#### `estimate_double_exponential_guess`
Generates a list of diverse multi-start initial parameter dictionaries (`amplitude_fast`, `tau_fast`, `amplitude_slow`, `tau_slow`, `offset`) tailored to the scale and span of a decay tail `(x, y)` so `double_exponential_decay_model` fits converge reliably across fast/slow scintillators.

```python
guesses = pl.estimate_double_exponential_guess(avg.time_axis_s, avg.mean_voltage_v)
fit = pl.fit_average_waveform(
    avg, pl.double_exponential_decay_model, initial_guess=guesses[0], start_after_peak_samples=5
)
```

---

## 9. Single-Cell Calibration & Crystal Light Yield (`pulselab.analysis.light_yield`)

### `calibrate_single_cell_from_peaks`
Calibrates the 1-photoelectron response from a SiPM finger spectrum (`0, 1, 2, ... p.e.` peaks) using either:
- `estimator="consecutive_mean"`: weighted average of consecutive peak differences $\mu_{k+1} - \mu_k$.
- `estimator="linear_regression"`: weighted linear fit $\mu_k = \text{pedestal} + k \cdot A_{\text{cell}}$.

```python
calib = pl.calibrate_single_cell_from_peaks(
    spe_hist,
    peak_centers=None,       # optional approximate centers; auto-detected if None
    num_peaks=4,
    estimator="linear_regression",
)
```
- **Returns**: `SingleCellCalibration`.

### `calibrate_single_cell_from_area`
Calibrates the 1-cell area directly from isolated single-cell events when a multi-peak finger spectrum is not available. Supports three methods:
- `"feature_mean"`: mean and SEM of selected events in `features`.
- `"gaussian_fit"`: single Gaussian peak fit to the selected 1-cell histogram.
- `"average_waveform_integral"`: integrates the average waveform of selected 1-cell pulses over `integration_gate_s` and propagates waveform SEM.

```python
calib = pl.calibrate_single_cell_from_area(
    dataset=spe_ds,
    method="average_waveform_integral",
    integration_gate_s=(-10e-9, 120e-9),
)
```
- **Returns**: `SingleCellCalibration`.

### `convert_area_to_photoelectrons` *(WIP)*
> **Work in Progress:** The current implementation uses a simple linear conversion $N_{\text{p.e.}} = (\text{value} - \text{pedestal}) / A_{\text{cell}}$. In practice, the relationship between integrated signal and fired photoelectrons can depend non-trivially on the specific SiPM model (e.g., optical crosstalk, pixel saturation/non-linearity, afterpulsing). This function will be refined in a future update.

Converts a scalar or array of pulse areas (or charges) into fired photoelectrons:

```python
n_pe = pl.convert_area_to_photoelectrons(area_values, calib, subtract_pedestal=False)
```

### `add_photoelectron_column`
Returns a new `PulseFeatures` table with a calibrated `"photoelectrons"` column added.

```python
calibrated_features = pl.add_photoelectron_column(crystal_features, calib, subtract_pedestal=False)
```

### `compute_light_yield` *(WIP)*
> **Work in Progress:** The light-yield formulas and uncertainty propagation in this function are marked as WIP pending manual physics review and validation.

Computes $N_{\text{p.e.}}$, crystal light yield ($\text{p.e./MeV}$ when `energy_kev` is provided), and optional PDE-corrected intrinsic photon yield ($\text{ph/MeV}$) with uncertainty propagation.

```python
ly = pl.compute_light_yield(
    total_signal_value=3.0e-7,
    total_signal_uncertainty=1.5e-9,
    single_cell_calibration=calib,
    energy_kev=511.0,
    photon_detection_efficiency=0.40,
    run_name="LYSO_Na22",
)
```
- **Returns**: `LightYieldResult`.

### `compute_light_yield_from_photopeak`
End-to-end helper: builds the feature histogram, fits the gamma photopeak with `fit_gaussian_peak`, and calls `compute_light_yield`.

```python
ly, hist, fit = pl.compute_light_yield_from_photopeak(
    crystal_features,
    single_cell_calibration=calib,
    photopeak_fit_range=(2.0e-7, 4.0e-7),
    energy_kev=511.0,
    with_linear_background=True,
    bins=150,
    photon_detection_efficiency=0.40,
)
```
- **Returns**: `(LightYieldResult, HistogramResult, FitResult)`.

---

## 10. Interactive Plotly Visualizations (`pulselab.plotting`)

Every `plot_*` function returns a standard `plotly.graph_objects.Figure`. Call `.show()` in Jupyter/Colab, or pass it to `pl.export_figure(fig, "out.html")`.

### `plot_waveforms_overlay`
Plots individual waveforms overlaid with optional shaded baseline/integration windows and horizontal threshold lines. By default, `show_legend=None` automatically hides the legend when more than 8 traces are shown (hover labels still identify every `Acq #N`) so the title never collides with trace labels.
```python
pl.plot_waveforms_overlay(
    corrected, max_traces=30, baseline_window_s=(-140e-9, -20e-9),
    integration_gate_s=(-10e-9, 200e-9), thresholds_v=[0.005], time_unit="ns",
    show_legend=None,
).show()
```

### `plot_average_waveform`
Plots an `AverageWaveform` with an optional $\pm 1\sigma$ shaded band, overlaid `FitResult` curve, and integration gate.
```python
pl.plot_average_waveform(avg_wfm, show_std_band=True, fit_result=decay_fit, time_unit="ns").show()
```

### `plot_multi_run_average_waveforms`
Compares average waveforms from multiple runs on the same axes. Set `normalize_peak=True` to compare pulse shapes independently of gain/bias amplitude.
```python
pl.plot_multi_run_average_waveforms(avgs, normalize_peak=True, time_unit="ns").show()
```

### `plot_persistence_map`
Oscilloscope-style 2D density heatmap over all active waveforms (`log_color=True` reveals rare afterpulses or double pulses).
```python
pl.plot_persistence_map(corrected, time_bins=250, voltage_bins=120, log_color=True).show()
```

### `plot_histogram`
Plots a single 1D `HistogramResult` with optional `FitResult`, individual Gaussian peak components (`show_gaussian_components=True`), highlighted `selection_range`, and `log_y`.
```python
pl.plot_histogram(spe_hist, fit_result=finger_fit, show_gaussian_components=True, log_y=False).show()
```

### `plot_separate_histograms`
Plots multiple independent histograms in separate subplots (e.g., Amplitude and Area side by side), with optional per-subplot `fit_results`.
```python
pl.plot_separate_histograms({"Amplitude": hist_amp, "Area": hist_area}, columns=2).show()
```

### `plot_multi_run_histograms`
Overlays the same metric across multiple runs (`overlay_mode="lines"` step histograms or `"bars"`), with optional `normalize_area=True` and `log_y=True`.
```python
pl.plot_multi_run_histograms(area_hists, normalize_area=True, overlay_mode="lines").show()
```

### `plot_metric_scatter`
Cross-metric 2D correlation (e.g., Area vs Peak Amplitude) in fast WebGL `"scatter"` mode (with optional `color_column`) or 2D `"density"` heatmap mode, plus an optional `selection_box`.
```python
pl.plot_metric_scatter(feats, x_column="peak_amplitude_v", y_column="area_vs", mode="scatter").show()
```

### `plot_multi_run_scatter`
Overlays a 2D cross-metric scatter across all runs in a `FeatureCollection`.
```python
pl.plot_multi_run_scatter(feature_collection, x_column="peak_amplitude_v", y_column="area_vs").show()
```

### `plot_single_cell_calibration`
Two-panel diagnostic figure showing the fitted finger spectrum on the left and the fitted peak positions vs peak index $k$ (with linear calibration line) on the right.
```python
pl.plot_single_cell_calibration(spe_hist, calib).show()
```

### `plot_xy_fit`
Plots 1D `(x, y)` scatter or multi-run parameter trends with optional vertical error bars (`y_err`) and an overlaid `FitResult` curve (for example, fitted photopeak area vs temperature or voltage).
```python
pl.plot_xy_fit(temps_c, areas, y_err=area_errs, fit_result=trend_fit, x_label="Temperature [°C]", y_label="1-Cell Area [V·s]").show()
```

---

### Paper-Ready Matplotlib Figure Engine (`pulselab.plotting.figures`)

For journal figures, thesis plots, and multi-panel GridSpec compositions, PulseLab includes an open, registry-driven, thread-safe Matplotlib figure engine (also powering **Figure Composer** inside PulseLab Studio — see [`docs/FIGURE_COMPOSER_GUIDE.md`](FIGURE_COMPOSER_GUIDE.md)). All layouts, style presets, unit conversions, panel renderers, and annotation renderers live in extensible registries so you can add custom styles or plot layers without touching core code.

#### `default_panel_spec`
Returns a normalized single-panel specification dictionary (`panel_kind="overlay"` or `"trend"`, unit conversions `x_unit`/`y_unit`, histogram style, error bars, dotted fit background, ±1σ band, axis limits, legend placement).

```python
panel = pl.default_panel_spec(panel_kind="overlay")
```

#### `default_figure_spec`
Creates a complete multi-panel figure specification (`layout`, `style_preset`, `style_overrides`, `global` colorbar config, `panels`, `annotations`). Built-in layouts: `"dynamic_grid"` (arbitrary rows and columns via per-panel `row`, `width_ratio`, and `layout_opts["row_ratios"]`), `"single"`, `"side_by_side"`, `"stacked"`, `"overview_zoom_1"`, `"overview_zoom_2"`, `"small_multiples"`. Built-in style presets: `"paper_serif"`, `"aps_single"`, `"nature_sans"`, `"thesis_wide"`.

```python
spec = pl.default_figure_spec(layout="overview_zoom_2", style_preset="paper_serif")
```

#### `build_matplotlib_figure`
Builds a thread-safe `matplotlib.figure.Figure` (`FigureCanvasAgg`, no global `pyplot` state) from a `figure_spec` dictionary, a `data_sources` map (`{var_name: {"kind": ..., "value": ..., "metadata": ...}}`), and optional `run_metadata`.

```python
fig = pl.build_matplotlib_figure(
    spec,
    data_sources={"feats": {"kind": "features", "value": feature_collection, "metadata": {}}},
    run_metadata=run_metadata,
)
```

#### `export_matplotlib_figure`
Saves a `matplotlib.figure.Figure` to high-DPI raster (`png`) or vector (`pdf`, `svg`, `eps`) output with tight bounding boxes.

```python
pl.export_matplotlib_figure(fig, "figures/spectrum_overview.pdf", dpi=300)
```

#### `figure_to_base64_data_uri`
Renders a `matplotlib.figure.Figure` into an in-memory PNG/SVG base64 data URI (`data:image/png;base64,...`) suitable for embedding in web UIs, notebooks, or HTML reports.

```python
uri = pl.figure_to_base64_data_uri(fig, fmt="png", dpi=150)
```

#### `register_figure_style`
Registers a custom style preset (dimensions, font family, font sizes, boxed spines, inward/outward ticks, grid style, DPI) so it becomes immediately available in both `build_matplotlib_figure` and Figure Composer.

```python
pl.register_figure_style("my_journal", {"label": "My Journal", "width_in": 6.5, "height_in": 4.2, "font_family": "serif"})
```

#### `register_axis_unit`
Registers a custom axis unit conversion `(key, label, factor, unit)` (built-ins include `native`, `mv_ns` for `V·s → mV·ns`, `nv_s`, `pc`, `fc`, `ns`, `us`, `ms`, `mv`).

```python
pl.register_axis_unit("uv", label="V → µV (×10⁶)", factor=1e6, unit="µV")
```

#### `register_figure_layout`
Registers a custom GridSpec layout builder function `(fig, opts) -> list[Axes]` under a named key.

```python
pl.register_figure_layout("custom_2x2", "Custom 2×2 Grid", 4, "Four equal panels.", my_grid_builder)
```

#### `register_panel_renderer`
Registers a custom panel renderer `(ax, panel_cfg, global_cfg, style_cfg, data_sources, run_metadata) -> context_dict` for new plot types.

```python
pl.register_panel_renderer("my_panel_kind", my_panel_renderer_fn)
```

#### `register_annotation_renderer`
Registers a custom annotation layer `(ax, ann_cfg, panel_ctx, panel_cfg) -> None` alongside built-ins (`vline`, `hline`, `hband`, `vband`, `point_labels`, `textbox`).

```python
pl.register_annotation_renderer("my_callout", my_callout_renderer_fn)
```

---

## 11. Code Generation, Notebook Export & Execution (`pulselab.codegen`)

These classes power **PulseLab Studio's** live code generator and let you programmatically build reproducible Python scripts and Google Colab notebooks.

### `EnvironmentConfig`
Configures how generated scripts/notebooks set up their environment (`execution_mode="colab_drive"` or `"local"`, `data_dir`, `github_repo_url`, `auto_install_on_colab`, `mount_google_drive`).

### `AnalysisProject`
Declarative container representing a full analysis session: `title`, `description`, `environment`, `run_sources`, `shared_steps`, and `plot_sections`.
- **Methods**: `.add_run(run_name, filename, ...)`, `.add_shared_step(function_name, desired_output, arguments, comment)`, `.add_plot_section(title, description, steps)`.

### `AnalysisStep`
One atomic function call inside `AnalysisProject.shared_steps` or a `PlotSection` (`function_name`, `output_variable`, `arguments`, `comment`, optional `raw_code_override`).

### `PlotSection`
Logical notebook section grouping local analysis steps and one Plotly figure (`title`, `description`, `steps`, `figure_variable`, optional `custom_code_override`).

### `CodeReference`
Marks an argument value inside `AnalysisStep.arguments` as a raw Python variable/expression reference (rather than a string literal) when emitting code:
```python
arguments={"dataset": pl.CodeReference("corrected_runs")}
```

### `emit_python_script`
Converts an `AnalysisProject` into a clean, cell-delimited (`# %%`) standalone Python script string.
```python
code_str = pl.emit_python_script(project, show_figures=True)
```

### `emit_colab_notebook`
Converts an `AnalysisProject` into an `nbformat.NotebookNode` with structured Markdown headings and Colab Drive/install cells.
```python
nb = pl.emit_colab_notebook(project)
```

### `save_colab_notebook`
Writes an `AnalysisProject` directly to a `.ipynb` file ready to upload to Google Colab.
```python
pl.save_colab_notebook(project, "exports/my_analysis_colab.ipynb")
```

### `CodeRunner`
Executes generated or user-edited PulseLab Python snippets inside an isolated namespace pre-populated with `pl`, `np`, `pd`, and `go`, capturing stdout, stderr, tracebacks, and all Plotly `go.Figure` objects produced.
```python
runner = pl.CodeRunner()
outcome = runner.execute("fig = pl.plot_histogram(hist)")
```

### `ExecutionOutcome`
Result dataclass returned by `CodeRunner.execute(...)` with fields `success`, `stdout`, `stderr`, `error_traceback`, `figures`, and `variables`.
