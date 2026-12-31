# PulseLab

**PulseLab** is a modular scientific Python library for oscilloscope waveform analysis, multi-run comparisons, arbitrary function fitting, and SiPM / crystal light-yield characterization, paired with a strictly decoupled visual workbench (**PulseLab Studio**, `pulselab-studio`).

> **New here?** Choose the version you need in the table below — you can install just the lightweight Python library (`pulselab`), or add the visual workbench (`pulselab-studio`) in **Browser / App mode** or **Native Desktop Window mode**.

---

## Which Version Should I Install?

| Edition | Best for | Extra deps | Approx. disk* | Works on |
| :--- | :--- | :--- | :--- | :--- |
| **Core only (`pulselab`)** | Python scripts, Jupyter, Google Colab | None (NumPy, SciPy, Pandas, Plotly, nbformat) | ~340 MB | Linux, Windows, macOS, Colab |
| **Core + Studio (Web/App)** | Visual analysis in browser **or** dedicated frameless window (`--app`, zero extra WebView deps) | Dash, dash-mantine-components | ~420 MB | Linux, Windows, macOS |
| **Core + Studio (Desktop)** | Visual analysis in a native OS window (`--desktop`) + Web/App mode | + `pywebview` (`[qt]` on Linux) | ~960 MB (Linux) / ~430 MB (Win/macOS) | Linux, Windows, macOS |
| **Everything (`all`)** | Full suite + Google Drive URL/OAuth + static figure/parquet export | + `gdown`, Drive API, `kaleido`, `pyarrow` | ~1.3 GB (Linux) / ~760 MB (Win/macOS) | Linux, Windows, macOS |

*\*Measured from an installed Linux `.venv` (excluding dev tools like `pytest`/`ruff`). On Linux, `--desktop` bundles `PyQt6` + `PyQt6-WebEngine` (~540 MB); on Windows and macOS, `pywebview` reuses the OS-native WebView2/WKWebView.\
The weight of the package itself is approximately 50 MB*

---

## Easy Installation (Recommended)

Requires **Python 3.10+** (and `git` when installing directly from GitHub).

### Linux (and macOS) — [`install.sh`](install.sh)

Clone the repository and run the installer (it asks interactively which edition to install, creates `.venv`, and adds a `~/.local/bin/pulselab-studio` symlink + Linux application menu shortcuts):

```bash
git clone https://github.com/Pavarotty/PulseLab.git
cd PulseLab
./install.sh
```

Or skip the prompt by passing a mode directly:

```bash
./install.sh --core      # Python library only (no GUI)
./install.sh --studio    # Core + Studio (Browser & --app window)
./install.sh --desktop   # Core + Studio + Native desktop window (pywebview)
./install.sh --all       # Everything (adds [export,gdrive] + [desktop])
```

<details>
<summary>Standalone install without cloning (one-liner)</summary>

```bash
curl -fsSL https://raw.githubusercontent.com/Pavarotty/PulseLab/main/install.sh | bash -s -- --studio
# Replace --studio with --core, --desktop, or --all
# Add --no-shortcut to skip menu entries, or --venv /path/to/venv for a custom location.
```
</details>

---

### Windows (PowerShell) — [`install.ps1`](install.ps1)

Clone the repository and run the installer in PowerShell (it creates `.venv` and adds Desktop shortcuts for Studio App and, if installed, Studio Desktop):

```powershell
git clone https://github.com/Pavarotty/PulseLab.git
cd PulseLab
.\install.ps1
```

Or pass a mode directly:

```powershell
.\install.ps1 -Mode core      # Python library only (no GUI)
.\install.ps1 -Mode studio    # Core + Studio (Browser & --app window)
.\install.ps1 -Mode desktop   # Core + Studio + Native desktop window (pywebview)
.\install.ps1 -Mode all       # Everything (adds [export,gdrive] + [desktop])
```

<details>
<summary>Standalone install without cloning (or if execution policy blocks scripts)</summary>

```powershell
powershell -ExecutionPolicy Bypass -File .\install.ps1 -Mode studio

# Or directly from GitHub (installs into %LOCALAPPDATA%\PulseLab\.venv):
irm https://raw.githubusercontent.com/Pavarotty/PulseLab/main/install.ps1 | iex
```
</details>

---

### Manual Installation (`pip`)

If you prefer managing your own virtual environment:

#### Google Colab (Core only)
```python
!pip install -q git+https://github.com/Pavarotty/PulseLab.git
import pulselab as pl
```

#### Core only (from GitHub)
```bash
pip install git+https://github.com/Pavarotty/PulseLab.git
# Optional extras: [export] (kaleido, pyarrow), [gdrive] (gdown, Google Drive API), [dev] (pytest, ruff)
pip install "pulselab[export,gdrive] @ git+https://github.com/Pavarotty/PulseLab.git"
```

#### Core + Studio (from GitHub)
```bash
# Browser + dedicated --app window
pip install "git+https://github.com/Pavarotty/PulseLab.git" \
            "pulselab-studio @ git+https://github.com/Pavarotty/PulseLab.git#subdirectory=studio"

# With native --desktop window (pywebview)
pip install "git+https://github.com/Pavarotty/PulseLab.git" \
            "pulselab-studio[desktop] @ git+https://github.com/Pavarotty/PulseLab.git#subdirectory=studio"
```

#### Developer setup (local clone)
```bash
pip install -e ".[dev]"
pip install -e "./studio[desktop]"   # omit [desktop] if you don't need pywebview
pytest
```

---

## Launching PulseLab Studio

After installing Studio (activate `.venv` first, or invoke `.venv/bin/pulselab-studio` / `.venv\Scripts\pulselab-studio.exe`):

```bash
# 1. Standard browser server mode
pulselab-studio --port 8050

# 2. Dedicated frameless browser window (Chrome / Edge / Chromium; falls back to default browser)
pulselab-studio --app

# 3. Native OS desktop window (requires the [desktop] extra / pywebview)
pulselab-studio --desktop
```

Useful optional flags:
- `--data-dir /path/to/runs`: pre-fills the **Data** folder browser on startup.
- `--project /path/to/work.pulselab`: reopens a saved `.pulselab` project immediately on startup.
- `--port 0`: automatically picks any free local port.
- `--host 127.0.0.1`: bind address (default `127.0.0.1`).
- `--debug`: enables Dash hot-reloading (standard server mode only).

> **Note on Windows / Linux desktop shortcuts:** Running `install.sh` or `install.ps1` with Studio mode automatically creates shortcuts (**PulseLab Studio (App)** and, when installed, **PulseLab Studio (Desktop)**) so colleagues can launch Studio with a click.

---

## Updating & Uninstalling

Use [`install.sh`](install.sh) to update an existing installation (automatically pulls latest commits when inside a git clone and remembers your installed edition) or uninstall cleanly:

```bash
# Update existing installation (auto-detects --core / --studio / --desktop / --all)
./install.sh --update

# Update and switch edition (e.g., upgrade to desktop mode)
./install.sh --update --desktop

# Uninstall PulseLab (removes venv, ~/.local/bin symlink, and .desktop shortcuts; keeps your data/projects)
./install.sh --uninstall
```

If you installed directly from GitHub without cloning, simply re-run:

```bash
curl -fsSL https://raw.githubusercontent.com/Pavarotty/PulseLab/main/install.sh | bash -s -- --update
```

---

## Key Features

### `pulselab` Core Library (`src/pulselab/`)
Zero UI dependencies — works identically in local scripts, Jupyter, and Google Colab:
- **Extensible Oscilloscope I/O (`pulselab.io`)**: `ParserRegistry` with built-in **Rohde & Schwarz** `.csv` + `.Wfm.csv` loader, metadata-only inspection, flexible folder layouts, Google Drive sync (`rclone` / `gdown` / API), and fast binary `.npz` caching.
- **Composable Processing & Features (`pulselab.processing`, `pulselab.features`)**: baseline estimation/subtraction, moving-average / Butterworth low-pass / Savitzky-Golay filtering, time alignment, window cropping, peak amplitudes, areas, charges ($Q = \text{Area}/R$), timing metrics (rise time, FWHM, ToT), and dataset merging (`merge_datasets`).
- **Arbitrary Function Fitting (`pulselab.analysis.fitting`)**: fit any Python callable `f(x, *params)` with automatic parameter names, bounds, weighted errors, $\chi^2/\text{ndf}$, `p_value`, and $R^2$, plus built-in linear, Gaussian, Gaussian + linear background, multi-Gaussian, and single/double exponential models.
- **Single-Cell Calibration & Crystal Light Yield (`pulselab.analysis.light_yield`)**: finger-spectrum peak calibration, direct single-cell area / average waveform integral calibration, photoelectron conversion, and PDE-corrected light yield with uncertainty propagation.
- **Interactive Plotly Visuals (`pulselab.plotting`)**: overlaid waveforms, average waveforms, persistence maps, separate/multi-run histograms, 2D scatter/density plots, calibration diagnostics, and XY trend fits.
- **Code Generation (`pulselab.codegen`)**: clean, readable `.py` scripts, Colab-ready `.ipynb` notebooks, and controlled execution (`CodeRunner`).

### `pulselab-studio` Visual Workbench (`studio/`)
Strictly decoupled Plotly Dash GUI built on top of `pulselab`:
- **3-Zone Multi-Tab Workbench**: Shared Data Pool, automatic filename metadata parsing, 19 plug-and-play blocks across 5 categories, inline visual range/cut pickers, and sortable variable inspection tables.
- **Dedicated Launch Modes**: standard browser server, frameless `--app` window, and native `--desktop` window (`pywebview`).
- **Save & Reopen Projects (`.pulselab`)**: compact gzipped project files preserving tabs, blocks, metadata, and lightweight interactive plot/table previews without embedding raw waveforms.
- **Multi-Tab & Live Export**: pin variables across tabs, merge runs (`Merge Runs`), run custom Python (`Compute` with Run Metadata sync), and export clean **one-cell-per-block** Google Colab `.ipynb` notebooks, `.py` scripts, or `.csv` feature tables.
- **Responsive UX**: non-intrusive top-left activity spinner during heavy imports or computations and per-block incremental caching.

---

## Documentation

- **[User & API Guide (`docs/API_GUIDE.md`)](docs/API_GUIDE.md)**: Human-first handbook with end-to-end physics recipes (including multi-run folder comparisons on Google Colab) and usage instructions for every public symbol in `pulselab`.
- **[PulseLab Studio Guide (`docs/STUDIO_GUIDE.md`)](docs/STUDIO_GUIDE.md)**: Complete guide to the Studio workbench, logical structures, all 19 addable blocks, worked examples with outputs, `.pulselab` project files, and Colab export.
- **[Figure Composer Guide (`docs/FIGURE_COMPOSER_GUIDE.md`)](docs/FIGURE_COMPOSER_GUIDE.md)**: Human-first handbook for creating publication-quality multi-panel Matplotlib figures inside PulseLab Studio (dynamic GridSpec composer, persistent multi-panel bar, fit-focused data & auto-zoom, series colors & legend manager, unit scaling, diverging colorbars, typography presets, inline-editable annotations, and vector export).
- **Maintenance policy**:
  - Every public symbol in `pulselab.__all__` must be documented in `docs/API_GUIDE.md` (enforced by `tests/test_api_guide_coverage.py`).
  - Every category, block, label, Compute preset, Fit model, Output mode, and Figure Composer tab/template/style/colormap/annotation in `pulselab-studio` must be documented in `docs/STUDIO_GUIDE.md` and `docs/FIGURE_COMPOSER_GUIDE.md` (enforced by `tests/test_studio_guide_coverage.py`).

## Repository Layout

```text
PulseLab/
├── src/pulselab/         # Standalone scientific backend (zero UI deps)
├── studio/               # PulseLab Studio (Plotly Dash visual wrapper)
├── docs/                 # API_GUIDE.md & STUDIO_GUIDE.md
├── tests/                # Unit, integration & documentation-coverage tests
├── install.sh            # Linux / macOS installer (--core | --studio | --desktop | --all)
├── install.ps1           # Windows PowerShell installer (-Mode core|studio|desktop|all)
└── pyproject.toml        # Core package metadata & optional extras
```

## Quick Python Example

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
