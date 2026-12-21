# PulseLab

**PulseLab** is a modular scientific Python library for oscilloscope waveform analysis, multi-run comparisons, arbitrary function fitting, and SiPM / crystal light-yield characterization, paired with a strictly decoupled visual application (`pulselab-studio`).

## Architecture & Decoupling

- **`pulselab` (root package, `src/pulselab/`)**: 100% standalone scientific backend. Zero UI dependencies (`numpy`, `scipy`, `pandas`, `plotly`, `nbformat`). Installs cleanly in Google Colab directly from GitHub.
- **`pulselab-studio` (`studio/`)**: Separate graphical package (Plotly Dash) acting solely as an interactive visual wrapper and live code generator on top of `pulselab`.

## Key Features (v1 Core)

- **Extensible Oscilloscope I/O (`pulselab.io`)**: Adapter + Factory registry (`ParserRegistry`) with built-in **Rohde & Schwarz** `.csv` + `.Wfm.csv` loader, metadata inspector, and fast `.npz` caching.
- **Atomic & Composable Pipeline (`pulselab.processing`, `pulselab.features`)**: Baseline estimation/subtraction, filtering, window cropping/alignment, peak amplitudes, integrated areas, charges ($Q = \text{Area}/R$), timing metrics (rise time, FWHM, ToT), and multi-run `RunCollection` / `FeatureCollection`.
- **Arbitrary Function Fitting (`pulselab.analysis.fitting`)**: Fit any user-defined Python callable `f(x, *params)` with automatic parameter name discovery, bounds, weighted errors, $\chi^2/\text{ndf}$, $R^2$, plus built-in Gaussian, multi-Gaussian, linear, and single/double exponential models.
- **Single-Cell Calibration & Crystal Light Yield (`pulselab.analysis.light_yield`)**:
  - Single-cell calibration via **consecutive peak differences / linear finger fit** (`calibrate_single_cell_from_peaks`) or **direct single-cell area / average waveform integral** (`calibrate_single_cell_from_area`);
  - Photoelectron conversion ($N_{\text{p.e.}} = \text{Area}_{\text{tot}} / A_{\text{cell}}$) and crystal light yield ($\text{p.e./MeV}$ and optional PDE-corrected $\text{ph/MeV}$) with full uncertainty propagation.
- **Interactive Plotly Visuals (`pulselab.plotting`)**: Separate histograms, multi-run overlaid histograms and average waveforms, cross-metric scatter/density plots (e.g., Area vs Amplitude), persistence maps, and single-cell calibration diagnostics.
- **Code Generation & Colab Export (`pulselab.codegen`)**: Readable variable names (no hashes/UUIDs), `.py` script generation, Colab-ready `.ipynb` export with automatic Markdown sections per plot, and controlled execution (`CodeRunner`).

## Documentation

- **[User & API Guide (`docs/API_GUIDE.md`)](docs/API_GUIDE.md)**: Human-friendly handbook with end-to-end physics recipes (including folder-level multi-run comparisons on Google Colab) and practical usage instructions for every public function and class in `pulselab`.
- **[PulseLab Studio Guide (`docs/STUDIO_GUIDE.md`)](docs/STUDIO_GUIDE.md)**: Human-first handbook for `pulselab-studio`, covering the 3-zone workbench, logical structures (Shared Data Pool, Run Metadata, typed variables, pinning, scopes, visual preview/apply), every addable block, worked end-to-end examples with outputs, and Colab/Python export.
- **Maintenance policy**:
  - Whenever a new public symbol is added to `pulselab.__all__`, it must be documented in `docs/API_GUIDE.md` (enforced automatically by `tests/test_api_guide_coverage.py`).
  - Whenever a block category, addable block, block label, built-in Compute preset, or Fit Function model is added, renamed, or removed in `pulselab-studio`, `docs/STUDIO_GUIDE.md` must be updated accordingly (enforced automatically by `tests/test_studio_guide_coverage.py`).

## Quick Installation

### Local / GitHub Codespaces
```bash
pip install -e ".[dev]"
pip install -e "./studio"
pytest

# Launch the interactive local GUI (PulseLab Studio)
pulselab-studio --port 8050
```

### Google Colab (core library only)
```python
!pip install -q git+https://github.com/Pavarotty/PulseLab.git
import pulselab as pl
```

## Quick Example

```python
import pulselab as pl

# 1. Load an oscilloscope run (format auto-detected via ParserRegistry)
raw = pl.load_waveforms("CTC_50.1V_802Ohm_Na.csv")
corrected = pl.subtract_baseline(raw, window_start_s=-1.4e-7, window_end_s=-2.0e-8)

# 2. Extract amplitudes, areas, and charge
features = pl.extract_standard_features(
    corrected,
    baseline_window_s=(-1.4e-7, -2.0e-8),
    integration_gate_s=(-1.0e-8, 2.0e-7),
)

# 3. Separate histograms & Area vs Amplitude scatter
hist_amp = pl.compute_feature_histogram(features, "peak_amplitude_v", bins=120)
hist_area = pl.compute_feature_histogram(features, "area_vs", bins=120)
pl.plot_separate_histograms({"Amplitude": hist_amp, "Area": hist_area}).show()
pl.plot_metric_scatter(features, x_column="peak_amplitude_v", y_column="area_vs").show()
```
