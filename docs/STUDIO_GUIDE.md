# PulseLab Studio (v3.8) — User Guide

> **A human-first handbook for `pulselab-studio`**: how the visual workbench is organized, how data and variables flow across blocks and tabs, a practical guide to every addable block, worked end-to-end physics examples with concrete outputs, and how to turn your interactive session into a clean Python script or Google Colab notebook.
>
> *Maintenance guarantee:* every block category, addable block, built-in Compute preset, Fit Function model, and Output mode in `pulselab-studio` is automatically verified against this guide by `tests/test_studio_guide_coverage.py`. Whenever Studio changes, this guide is kept in sync alongside [docs/API_GUIDE.md](API_GUIDE.md).

---

## Table of Contents

1. [What PulseLab Studio Is (and When to Use It)](#1-what-pulselab-studio-is-and-when-to-use-it)
2. [Launching Studio & Tour of the 3-Zone Workbench](#2-launching-studio--tour-of-the-3-zone-workbench)
3. [Core Logical Structures & How Studio Thinks](#3-core-logical-structures--how-studio-thinks)
   - [3.1 Shared Data Pool & Active Tab Run Filter](#31-shared-data-pool--active-tab-run-filter)
   - [3.2 Run Metadata & Automatic Filename Parsing](#32-run-metadata--automatic-filename-parsing)
   - [3.3 Typed Variables, Auto-Chaining & Branching](#33-typed-variables-auto-chaining--branching)
   - [3.4 Execution Scopes: Batch vs Single / Subset](#34-execution-scopes-batch-vs-single--subset)
   - [3.5 Multi-Tab Workspaces & Pinning Variables](#35-multi-tab-workspaces--pinning-variables)
   - [3.6 Visual Preview → Explicit Apply Protocol](#36-visual-preview--explicit-apply-protocol)
   - [3.7 Instant vs Deferred Settings & the Status Indicator](#37-instant-vs-deferred-settings--the-status-indicator)
   - [3.8 Incremental Caching & Fast `.npz` Reloads](#38-incremental-caching--fast-npz-reloads)
   - [3.9 Saving & Reopening Projects (`.pulselab`)](#39-saving--reopening-projects-pulselab)
4. [Complete Catalog of Addable Blocks](#4-complete-catalog-of-addable-blocks)
   - [4.1 Processing](#41-processing)
   - [4.2 Features & Transforms](#42-features--transforms)
   - [4.3 Plots & Output](#43-plots--output)
   - [4.4 Fitting & Calibration](#44-fitting--calibration)
   - [4.5 Organization](#45-organization)
5. [End-to-End Working Examples & Outputs](#5-end-to-end-working-examples--outputs)
   - [Example 1 — First-Look Cleaning, 2D Cut & Synced Waveforms](#example-1--first-look-cleaning-2d-cut--synced-waveforms)
   - [Example 2 — Temperature / Bias Scan: PT1000 Conversion, Batch Fits, Trend Plot & Linear Fit](#example-2--temperature--bias-scan-pt1000-conversion-batch-fits-trend-plot--linear-fit)
   - [Example 3 — Multi-Tab SiPM Single-Cell Calibration & Crystal Light Yield](#example-3--multi-tab-sipm-single-cell-calibration--crystal-light-yield)
   - [Example 4 — Exporting Reproducible Python, Colab Notebooks & CSV](#example-4--exporting-reproducible-python-colab-notebooks--csv)
6. [Tips, Troubleshooting & Quick Reference](#6-tips-troubleshooting--quick-reference)

---

## 1. What PulseLab Studio Is (and When to Use It)

**PulseLab Studio** (`pulselab-studio`) is an interactive, browser-based visual workbench built strictly on top of `pulselab` core. Instead of writing boilerplate scripts just to inspect waveforms, tune baseline windows, draw 2D selection cuts, or compare a folder of temperature/bias runs, you assemble a Colab-style pipeline of visual cells, adjust ranges directly on interactive Plotly plots, and inspect every intermediate result as a sortable table or figure.

Because every Studio block maps 1-to-1 to standard `pulselab` functions:
- **Zero lock-in**: at any moment you can click **`</> Code & Export`** to inspect, run, or download a clean, readable Python script (`.py`) or Google Colab notebook (`.ipynb`) that reproduces your entire multi-tab analysis without needing Studio installed.
- **Non-destructive by design**: raw oscilloscope files are loaded once into RAM and never overwritten; processing blocks produce new variables, and cuts apply boolean masks rather than deleting events.

---

## 2. Launching Studio & Tour of the 3-Zone Workbench

Start Studio locally from your terminal inside the project's virtual environment (or run `./install.sh` / `.\install.ps1` once to create shortcuts automatically):

```bash
# Option A: activate the virtual environment first
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pulselab-studio --port 8050

# Option B: invoke the venv launcher directly without activating
.venv/bin/pulselab-studio --port 8050

# Dedicated frameless browser window (Chrome / Edge / Chromium; falls back to default browser)
pulselab-studio --app

# Native OS desktop window (requires the optional [desktop] extra / pywebview)
pulselab-studio --desktop
```

> *Tip:* Running `./install.sh --studio` (or `--desktop`) on Linux creates the `~/.local/bin/pulselab-studio` symlink and application menu entries automatically; on Windows, `.\install.ps1 -Mode studio` (or `desktop`) adds Desktop shortcuts.

Useful launch flags:
- `--app`: opens Studio in a dedicated frameless browser window (`--app=<url>`) with zero extra WebView dependencies.
- `--desktop`: opens Studio in a native OS window via `pywebview` (install with `pip install "pulselab-studio[desktop]"`), with native Save As dialogs for all `.pulselab`, `.ipynb`, `.py`, and `.csv` downloads.
- `--theme soft_dark|warm_dark|light|/path/to/theme.json`: selects the startup theme (defaults to `soft_dark`, a low-eye-strain soft charcoal palette; also configurable via `PULSELAB_STUDIO_THEME` or automatic user overrides in `~/.config/pulselab/studio_theme.json`).
- `--data-dir /path/to/your/runs`: pre-fills the folder browser in the **Data** tab on startup.
- `--project /path/to/work.pulselab`: immediately reopens a saved `.pulselab` project on startup.
- `--host 127.0.0.1` / `--port 8050`: bind address and port (use `--port 0` to pick any free port; `--app` and `--desktop` automatically fall back to a free port if `8050` is busy).
- `--debug`: enables Dash hot-reloading during development (standard server mode only).

Then open `http://127.0.0.1:8050` in your browser. Studio opens on a clean, empty workspace divided into a top bar and three collapsible vertical zones:

```text
┌───────────────────────────────────────────────────────────────────────────────────┐
│ ☰ | ● PulseLab Studio [N runs] | [ 1. Analysis 1 (0) | +Tab Dup ‹ › × | Rename ]  │
│                                | [ 1Col|2Col | Theme ] [ Project | </>Code ] | ☰  │
├─────────────────────┬───────────────────────────────────────┬─────────────────────┤
│   LEFT SIDEBAR      │            CENTER CANVAS              │    RIGHT SIDEBAR    │
│                     │                                       │                     │
│  [Data]             │  Sequential Colab-style cells:        │  [Settings]         │
│   • Folder browser  │   • Optional Saved Project Preview    │   • Dynamic form    │
│   • Load options    │     banner (when reopened)            │     for selected    │
│   • Loaded Data     │   • Section / Note cards (full width) │     cell            │
│   • Run Metadata    │   • Operation cards (full width,      │   • Apply Settings  │
│   • Tab run filter  │     with optional inline picker or    │   • Status bar:     │
│   • Drive sync      │     sortable result table)            │     green/orange/   │
│                     │   • Plot & Output cards (arranged in  │     red indicator   │
│  [Add Block]        │     a 1-col or 2-col grid)            │                     │
│   • 5 categories,   │                                       │  [Variables]        │
│     20 blocks       │  Every card shows:                    │   • Inspect any     │
│                     │   Cell #, Label, Scope badge,         │     variable as a   │
│  [Pipeline]         │   In → Out badges, quick actions,     │     sortable table  │
│   • Reorder / OnOff │   and a fixed-height interactive      │   • Full scope      │
│   • Quick dropdowns │   footer for Apply / Discard edits.   │     overview table  │
└─────────────────────┴───────────────────────────────────────┴─────────────────────┘
```

### Top Header Bar Controls
- **`☰ Left` / `Right ☰`**: collapse or expand either sidebar to maximize plot space. You can also **drag the inner edge** of either sidebar left/right to resize it smoothly (double-click the edge to reset to its default width).
- **Pipeline Drag-and-Drop**: inside **Left Sidebar → Pipeline**, drag any block row by its `⋮⋮` grip (or anywhere on the row) to reorder cells smoothly without having to click `↑` / `↓` repeatedly. The drop indicator always snaps to the nearest slot anywhere inside the Pipeline panel; press **`Esc`** or release outside the Pipeline menu to cancel.
- **Global Run Badge (`N runs`)**: sits directly next to the PulseLab Studio title and shows how many runs are currently loaded in the shared Data Pool.
- **Activity Indicator (`Working…`)**: a small, non-intrusive spinner pill placed to the right of the run count badge that lights up automatically whenever any background callback runs (such as loading a large folder, saving `.npz` caches, or running heavy fits) without shifting the run badge or dimming the page.
- **Tab Strip & Tab Actions**: click any tab to switch; use **`+ New`** to open a blank tab, **`Dup`** to clone the active tab (including its blocks and settings), **`◀` / `▶`** to reorder tabs (left-to-right order matters when exporting cross-tab dependencies), **`×`** to close a tab, and **`Rename`** to give it a descriptive physics name (e.g. `SPE 50V`, `T-Scan`).
- **`Project`**: opens the **Save & Open Project (`.pulselab`)** modal to save your entire workspace or reopen a previous session.
- **`</> Code & Export`**: opens the multi-tab code preview, live runner, and `.ipynb` / `.py` / `.csv` download modal.
- **`1 Col` / `2 Col`**: toggles whether consecutive plot cards in the center canvas sit side-by-side (2 columns on wide screens) or stack full-width (1 column).
- **Theme Switcher (`Soft Dark` / `Warm Dusk` / `Light`)**: switches the entire workbench and every Plotly chart instantaneously (without recomputing any physics) between the default low-glare **Soft Dark** slate palette, **Warm Dusk**, and **Light**. To tweak any color permanently (background, surface, border, accent, or plot colors), drop a small JSON file at `~/.config/pulselab/studio_theme.json` (e.g. `{"base": "soft_dark", "bg_app": "#20242c", "primary_color": "teal"}`) or pass `--theme /path/to/my_theme.json`.

---

## 3. Core Logical Structures & How Studio Thinks

Understanding eight simple concepts will make every Studio workflow predictable and effortless.

### 3.1 Shared Data Pool & Active Tab Run Filter

All oscilloscope runs you load live in a single **Shared Data Pool** in RAM, managed from **Left Sidebar → Data**:

1. **Browse & Load Data**:
   - Type or navigate to a folder with **`↑ Up`** and the **`Jump to subfolder...`** selector (safe and non-recursive on mounted network/FUSE drives).
   - Click **`Load Folder`** to load every recognized oscilloscope run at once, or click **`Scan Catalog`** to open the **Folder Catalog** popup modal — a header-only table listing every run's name, type, PT/bias metadata, acquisition count, record duration, sampling interval (`dt`), pre-trigger, vertical unit, and mismatch warnings **without loading waveforms into RAM**. Use **`Edit Metadata`** to fix run names or metadata before importing, **`Override Status / Rules`** to group checks by run type (`SC` vs `normal`), toggle individual checks, specify allowed durations/`dt`/units, or override any row's status (`Mark OK` / `Flag` / `Reset`), and click **`Load Selected`** directly from the modal.
   - Expand **Load Options** to choose:
     - **Folder structure**: `Auto` (flat folder or 1 subfolder per run), `Flat folder`, `Subfolder per run` (`waveforms/<run>/<run>.csv`), or `All subfolders (recursive)`.
     - **Processed (`.npz`) cache folder** & **`Auto-load matching .npz if available`**: checks for pre-saved `.npz` caches before parsing slow raw text files.
     - **File pattern** (glob filter, e.g. `*_50V*`) and **Max acq / run** (cap acquisitions while prototyping on huge files).
2. **Loaded Data Menu**:
   - Lists every loaded run with acquisition count, record length, and sampling rate, sortable by name, acquisition count, or any Run Metadata column (`↑` / `↓`). If loaded runs have mixed durations, sampling rates (`dt`), or vertical units, a non-intrusive orange banner alerts you and recommends adaptive baseline/gate modes or the explicit **`Resample / Standardize Grid`** block.
   - Per-run **`.npz`** button saves a fast binary cache (automatically falling back to `~/.cache/pulselab/npz/...` if the source drive is mounted read-only); **`×`** removes one run; **`Save All .npz`** caches the whole pool; **`Clear All`** empties the session.
3. **Active Tab Input Runs**:
   - Each analysis tab receives its own starting variable called **`raw_runs`**.
   - Leave **Active tab input runs** empty to feed *all* loaded runs into the tab, or pick specific runs so that tab focuses only on a subset (e.g., keeping Single-Cell calibration runs in Tab 1 and Crystal runs in Tab 2).
4. **Remote Drive Sync (optional)**:
   - Collapsed at the bottom of the **Data** tab. Syncs a Google Drive folder locally via **`rclone`**, shared folder URL (**`gdown`**), or **Google Drive API OAuth**, loads the runs automatically, and pre-fills the suggested `/content/drive/MyDrive/...` path for Colab export.

### 3.2 Run Metadata & Automatic Filename Parsing

Experiments almost always sweep physical parameters across runs (bias voltage, PT1000 sensor resistance, temperature, radioactive source, crystal sample). Studio tracks these per-run values in **Run Metadata** (inside the **Data** tab):

- **Automatic filename parsing**: whenever you load runs (or click **`Auto-parse from filenames`**), Studio extracts structured parameters from both modern lab naming and legacy naming:

| Filename Example | Extracted Metadata Columns |
| :--- | :--- |
| `2026-12-17_CTC_PT802_50.1V_241Am_22Na_1` | `date="2026-12-17"`, `sample="CTC"`, `resistance_ohm=802.0`, `voltage_v=50.1`, `sources="241Am, 22Na"`, `run_type="normal"` |
| `2026-12-16_CTC_PT1040_53.9V_241Am_SC` | `date="2026-12-16"`, `sample="CTC"`, `resistance_ohm=1040.0`, `voltage_v=53.9`, `sources="241Am"`, `run_type="SC"` |
| `CTC_52.9V_1001Ohm_25.5C_SC` | `sample="CTC"`, `voltage_v=52.9`, `resistance_ohm=1001.0`, `temperature_c=25.5`, `run_type="SC"` |

  Recognized numeric unit patterns also include `mV` (converted to `voltage_v`), `kOhm`/`kΩ` (`resistance_ohm`), `K` (`temperature_k`), `°C`/`degC`/`C` (`temperature_c`), `keV`/`MeV` (`energy_kev`), and `MHz` (`freq_mhz`).

- **Manual editing & custom columns**: add any column (e.g. `temperature_c`, `crystal_id`) via **`+ Add`** and edit values directly in the 2-column grid.
- **Built-in editable PT1000 → Temperature converter**: expand **`PT1000 → Temperature (°C, K)`** inside Run Metadata to convert `resistance_ohm` (or any chosen column) into `temperature_c` and `temperature_k` directly using either **IEC 60751 (Callendar–Van Dusen)** (with editable $R_0, A, B, C$) or **Linear** ($T = \text{slope}\cdot R + \text{offset}$) calibration. Parameters persist in `.pulselab` projects.
- **Live sync from `Compute` blocks**: when a **Compute** block has **`Sync computed columns to Run Metadata`** enabled, those columns appear automatically in Run Metadata with a teal **`(fx)`** badge, become selectable on the X-axis of **Output** Trend Plots, and stay clean with zero duplicates if you edit, disable, or delete that Compute block.

### 3.3 Typed Variables, Auto-Chaining & Branching

Every cell in a tab operates on named **typed variables**, which you can inspect at any time in **Right Sidebar → Variables** (every table in Studio supports click-to-sort headers with physics-aware numeric sorting — values like `4.9e-8 ± 2e-11` sort by their leading number, and missing `—` values sink to the bottom):

| Variable Kind | Underlying `pulselab` Object | Typical Producers | Typical Consumers |
| :--- | :--- | :--- | :--- |
| `runs` | `RunCollection` (multi-run raw or processed waveforms) | `raw_runs`, Processing blocks, `Split Runs`, `Visual Cut`, `Compute` | Processing, `Compute Average Waveform`, `Extract Features`, `Visual Cut`, `Waveform View`, `Fit Function`, `Single-Cell Calibration`, `Output` |
| `features` | `FeatureCollection` (per-event pulse metrics per run) | `Extract Features` (from `runs`), `Split Runs`, `Visual Cut`, `Compute` | `Visual Cut`, `1D Histogram`, `2D Scatter / Density`, `Fit Function`, `Single-Cell Calibration`, `Light Yield (WIP)`, `Extract Features` (summary), `Output` |
| `average_waveforms` | `dict[str, AverageWaveform]` (mean ± std/SEM curves) | `Compute Average Waveform`, `Split Runs`, `Visual Cut`, `Compute` | `Waveform View`, `Extract Features`, `Visual Cut`, `Fit Function`, `Output` |
| `fit` | `FitResult` (single curve/histogram/table fit) | `Fit Function` (single run or table), `Compute` | `Extract Features`, `Output`, `Compute` |
| `fit_collection` | `dict[str, FitResult]` (batch multi-run fits) | `Fit Function` (batch multi-run), `Split Runs`, `Compute` | `Extract Features`, `Fit Function` (trend), `Output`, `Compute` |
| `calibration` | `SingleCellCalibration` (1 p.e. response) | `Single-Cell Calibration`, `Compute` | `Light Yield (WIP)`, `Output`, `Compute` |
| `light_yield` | `LightYieldResult` (p.e., p.e./MeV, ph/MeV) | `Light Yield (WIP)`, `Compute` | `Output`, `Compute` |
| `table` | `pandas.DataFrame` (per-run or arbitrary numeric table) | `Extract Features` (from avg/features/fit), `Compute`, `Output`, `Split Runs` | `Fit Function`, `Output`, `Compute`, `Split Runs` |

#### Auto-Chaining vs Explicit Wiring
- **Auto (default)**: leaving a block's **Input variable** on *`Auto (latest compatible upstream)`* automatically connects it to the most recent upstream cell whose output matches the block's accepted input types. For linear pipelines, you never have to wire inputs manually.
- **Branching**: to build parallel branches inside the same tab (for example, fitting two different cut regions or comparing smoothed vs unsmoothed waveforms), simply pick any earlier upstream variable from **Input variable** in Settings.
- **Safe renaming**: editing a block's **Output variable name** automatically renames the variable (and companion variables like `<out>_runs` or `<out>_excluded`) and updates every downstream block referencing it across *all* tabs, without invalidating cached computations.

### 3.4 Execution Scopes: Batch vs Single / Subset

Look at the badge on every block in the **Add Block** catalog and on every canvas card:
- **`B` (Batch-capable)**: runs over **all runs** in its input variable by default (`BATCH (N runs)`). In **Settings → Scope**, you can switch any batch-capable block to **`Single / Subset`** and select 1 or more **Target run(s)** — useful when you want a plot, cut, or fit to apply to just a subset without changing the tab's `raw_runs`.
- **`S` (Single-run focused)**: operates on one selected run at a time (e.g. `Waveform View` overlay/persistence, `Single-Cell Calibration`, `Light Yield (WIP)`).
- **`fx` (Compute)**: flexible Python block that can combine multiple variables and Run Metadata at once.
- **`O` (Output)**: multi-variable summary table, trend plot, or overlay card.
- **`MD` (Note)**: visual Markdown separator cell (no computation).

### 3.5 Multi-Tab Workspaces & Pinning Variables

You can split complex analyses into clean, independent tabs (for example: `1. SPE Calibration`, `2. Crystal Bias Scan`, `3. Final Comparison`):
- By default, variables produced inside a tab stay local to that tab so names stay uncluttered.
- Click **`Pin Var`** on any card (or enable **`Pin variable for other tabs`** in Settings) to promote a variable to the session's **Pinned** artifacts (violet badge). `Single-Cell Calibration` pins its output automatically by default.
- Any downstream tab can now select that pinned variable as an input (in `Light Yield (WIP)`, `Output`, `Compute`, or any compatible block).
- **Tab order rule**: tabs are exported strictly in their **top-bar left-to-right order**. If Tab B consumes a pinned variable from Tab A, keep Tab A to the left of Tab B (use `◀` / `▶` in the top bar if needed). The Export modal automatically checks for missing or misordered tab dependencies.

### 3.6 Visual Preview → Explicit Apply Protocol

Studio never surprises you with sudden layout jumps or heavy recomputations while you are still adjusting a line or drawing a box on a plot:

1. **Inline Visual Pickers** (`Baseline Subtraction`, `Crop Time Window`, `Extract Features`, `Visual Cut`):
   - Click **`Pick Range Visually`** (or **`Pick Cut Visually`**) on the operation card to open a fast interactive preview plot directly inside the card.
   - Switch between **`Compare All (N runs)`** (fast average overlay across all runs in scope) or any single run.
   - Drag any dashed vertical/horizontal line — it moves smoothly in place and turns solid with a `*` tag while the card footer shows the staged preview and **`Apply`** / **`Discard`** buttons.
2. **Hybrid Lines on `Waveform View`**:
   - If a **Waveform View** sits immediately after a range-picker block (`Baseline Subtraction`, `Crop Time Window`, `Extract Features`) and you select that upstream block, its draggable lines appear right on the Waveform View too.
3. **Interactive Box / Range Selection on Plots**:
   - Drag a selection box on **1D Histogram**, **2D Scatter / Density**, **Waveform View**, or the **Visual Cut** picker.
   - The card footer immediately offers **`Apply`** (inserts or updates a **Visual Cut** immediately after the source plot, at `idx + 1`), plus **`Fit Range`** on feature plots (inserting a **Fit Function** right after the plot) — or, once a downstream **Fit Function** already points to that plot, **`Update Fit`** and **`New Fit`** so you can either update the existing fit or spin off a brand-new fit for another peak — or **`Discard`** to clear.
4. **Draggable Fit Range Lines on `Fit Function`**:
   - Drag the vertical blue (shared range) or purple (per-run range) lines directly on a **Fit Function** plot, then click **`Apply`** in the card footer.

### 3.7 Instant vs Deferred Settings & the Status Indicator

In **Right Sidebar → Settings**, every block separates always-visible **Basic Settings** (the core controls you need 90% of the time) from a collapsible **`Advanced Settings`** accordion (closed by default, displaying an active badge whenever non-default expert options are set). Every non-Markdown block also includes a **`Comment`** field displayed in italics as *`Note: ...`* directly inside its canvas card and emitted as `# Note: ...` at the top of its exported code cell. Controls fall into two intuitive categories:
- **Instant controls** (switches, dropdowns, segmented toggles, `Input variable`, `Output variable name`): take effect immediately so the Settings form dynamically adapts (for instance, switching Fit model to *Custom Python* reveals the code editor; toggling a Visual Cut bound switch adds/removes its draggable line).
- **Deferred controls** (sliders, range sliders, numeric/text boxes, Python code editors, `Bins` slider + manual override): let you tweak multiple values freely without triggering intermediate recomputes. Click **`Apply Settings`** (or press **`Enter`** while editing any single-line field; **`Ctrl+Enter`** inside multiline code/note editors) when ready. When the active tab has no blocks, the **`Apply Settings`** button is hidden automatically.

Right below **`Apply Settings`**, the permanent **Settings Status Indicator** always tells you the exact state of the selected block:
- **`● All settings applied`** (teal): every control matches the last executed state.
- **`● Unapplied settings`** or **`● Unapplied visual edit on plot`** (orange): one or more sliders/inputs or dragged plot lines differ from the committed parameters — click **`Apply Settings`** (or **`Apply`** on the card footer).
- **`▲ Error: ...`** (red): the last execution of this block raised an error (for example, an empty cut or invalid number).

### 3.8 Incremental Caching & Fast `.npz` Reloads

- **Per-block incremental caching**: every block hashes its input variable version, scope, and parameters. When you tweak a downstream Fit or Output cell, every unchanged upstream block (`Baseline Subtraction`, `Extract Features`, etc.) completes in **0 ms** from cache.
- **`.npz` binary cache**: oscilloscope `.csv` + `.Wfm.csv` exports are text files that can take seconds to parse. Clicking **`Save All .npz`** (or per-run **`.npz`**) writes compressed binary archives into your configured **Processed (`.npz`) cache folder**; subsequent reloads are typically **10–50× faster** and preserve all metadata.

### 3.9 Saving & Reopening Projects (`.pulselab`)

Click **`Project`** in the top bar whenever you want to save your work and resume it later:

- **What gets saved in a `.pulselab` file**:
  - One portable, gzip-compressed JSON file (`.pulselab`) storing **all tabs** (in exact top-bar order), **all blocks** (types, labels, parameters, scopes, input/output names, pinning, collapse/sort state), **all Run Metadata** (auto-parsed, manual edits, and Compute-synced columns), and the **data manifest** (folder path, layout, cache folder, and loaded run filenames/caps).
  - **Raw waveform arrays are never embedded**, so project files never blow up to hundreds of megabytes.
  - **Lightweight notebook-style previews** (`Include interactive plot & table previews`, ON by default): every plot figure, embedded table, and variable summary is smartly decimated (capping oversized raw scatter/waveform traces while preserving visual fidelity), rounded, and gzip-compressed. A multi-tab analysis with interactive zoomable/hoverable plots and tables typically weighs only **40–250 KB**. Turn the switch OFF if you want a pure ~5 KB structure-only blueprint.
  - **Download or Save Directly to Disk**: click **`Download .pulselab`** (in `--desktop` mode this opens a native OS Save As dialog), or enter a local path under **`or save directly to local path`** and click **`Save to Path`** to write the `.pulselab` file directly on disk.
- **Reopening a `.pulselab` file**:
  - Drag-and-drop (or browse) a `.pulselab` file inside **`Project`**, paste a local path and click **`Open`**, or launch directly from the terminal via `pulselab-studio --project my_work.pulselab`.
  - Studio restores every tab, block, variable summary, table, and interactive Plotly figure immediately so you can inspect results right away like a saved notebook (and even export `.ipynb` / `.py` immediately!).
  - **Re-import Notification & Cross-Machine Portability**: a clear orange banner at the top of the canvas (and in the **Data** tab) notifies you that you are viewing saved previews and must **re-import the underlying data** before editing parameters or recomputing the pipeline.
    - When opening a collaborator's `.pulselab` file whose saved **Processed (`.npz`) cache folder** does not exist on your machine, Studio preserves your own local default cache (e.g. `~/.cache/pulselab/npz`) instead of overwriting it with an invalid remote path.
    - Click **`Re-import Original Data`** to reload the saved runs automatically: Studio checks your current **Folder / Drive path** and **Processed (`.npz`) cache** fields in the **Data** tab *first* (so collaborators on a different machine can simply point to their local data or `.npz` cache folder and click **`Re-import Original Data`**), while respecting saved `max_acquisitions` limits, Folder Catalog exclusions, Catalog metadata overrides, and manual Run Metadata edits.

---

## 4. Complete Catalog of Addable Blocks

Open **Left Sidebar → Add Block** to browse all **20 blocks** grouped into **5 categories**. Clicking any block appends it to the active tab and selects it in the Settings panel.

### 4.1 Processing

All Processing blocks take a `runs` variable (`RunCollection`), return a new non-destructive `runs` variable, and support **Batch / Subset** scope.

#### Baseline Subtraction (`baseline_subtraction`)
- **Badge**: `SIG` · **Input**: `runs` · **Output**: `runs` (`runs_bl_*`) · **Visual Picker**: Yes (blue vertical lines)
- **What it does**: Estimates and subtracts a per-acquisition pre-trigger baseline using `pl.subtract_baseline`, and monitors per-run baseline stability via `pl.detect_anomalous_baselines`.
- **Basic Settings**:
  - `Window mode`: `Fixed Time [ns]` (range slider or draggable blue lines `BL start`/`BL end`) or `Leading Fraction` (e.g., first 5% of each waveform — automatically adapts across runs with different acquisition windows!).
  - `Method`: `Median` (default, robust against pre-trigger spikes) or `Mean`.
- **Advanced Settings**: `Clamp time window to each run's axis` (`clamp_to_axis`) and `Anomalous BL threshold [mV]` for pile-up diagnostics.
- **Output / Card feedback**: Shows average DC offset removed in mV and `% anomalous baseline` (with a non-intrusive orange warning badge when pile-up exceeds 5%). Any downstream `Extract Features` block automatically inherits this baseline mode/window.

#### Invert Polarity (`invert_polarity`)
- **Badge**: `SIG` · **Input**: `runs` · **Output**: `runs` (`runs_inv_*`)
- **What it does**: Flips waveform voltage sign (`V → -V`) via `pl.invert_polarity`. Place this right after **Baseline Subtraction** when working with negative-going SiPM/PMT pulses so downstream peak finding and area integration work on positive pulses.

#### Smoothing Filter (`smoothing_filter`)
- **Badge**: `SIG` · **Input**: `runs` · **Output**: `runs` (`runs_filt_*`)
- **What it does**: Reduces high-frequency electronic noise on every waveform.
- **Settings**:
  - `Filter type`:
    - `Moving Avg` (`pl.apply_moving_average`) — `Window [samples]` (3–51, odd).
    - `Low-Pass` (`pl.apply_lowpass_filter`, zero-phase Butterworth) — `Low-Pass Cutoff [MHz]` (5–500 MHz).
    - `SavGol` (`pl.apply_savgol_filter`, Savitzky-Golay polynomial smoothing) — `Window [samples]` (odd, ≥ 5) and `polyorder` (default 3).

#### Time Alignment (`time_alignment`)
- **Badge**: `SIG` · **Input**: `runs` · **Output**: `runs` (`runs_aligned_*`)
- **What it does**: Shifts each acquisition along the time axis via `pl.align_waveforms` to remove trigger jitter before averaging or pulse-shape fitting.
- **Basic Settings**: `Method` (`Leading Edge` or `Peak`), `Polarity` (`positive`/`negative`), `Threshold fraction` (`0.10`–`0.90`, default `0.50`).
- **Advanced Settings**: **`Set t = 0 at crossing`** (`set_zero_at_crossing`), **`Sub-sample interpolation`** (`subsample_interpolation`), and `Pre-trigger fraction` (`pre_trigger_fraction`).

#### Crop Time Window (`crop_time_window`)
- **Badge**: `SIG` · **Input**: `runs` · **Output**: `runs` (`runs_crop_*`) · **Visual Picker**: Yes (purple vertical lines)
- **What it does**: Trims every waveform's time axis to the inclusive interval `[start_ns, end_ns]` via `pl.crop_time_window`, speeding up downstream steps and removing uninteresting pre-/post-trigger tails.
- **Advanced Settings**: `Clamp bounds to each run's axis` (`clamp_to_axis`) for mixed-window folders.
- **Output / Card feedback**: Reports the cropped range and resulting sample count per waveform.

#### Resample / Standardize Grid (`resample_grid`)
- **Badge**: `SIG` · **Input**: `runs` · **Output**: `runs` (`runs_std_*`)
- **What it does**: Explicitly standardizes heterogeneous runs (acquired with different sampling intervals `dt`, record durations, or vertical units) onto a single shared time grid and uniform volt scale via `pl.standardize_run_grid` — with zero hidden or silent interpolation.
- **Basic Settings**:
  - `Sampling step (dt)`: `Coarsest run`, `Finest run`, or `Explicit [ns]` (`target_dt_ns`).
  - `Time range`: `Common overlap (intersection)`, `Full span (union)`, or `Explicit [ns]` (`range_start_ns`, `range_end_ns`).
- **Advanced Settings**: `Fill value [V]` (for `union`/`explicit` outside a run's native range), `Normalize vertical units to V` (`normalize_units`), and `Vertical scale multiplier` (`scale_factor`, e.g., attenuator correction).

---

### 4.2 Features & Transforms

#### Compute Average Waveform (`compute_average_waveform`)
- **Badge**: `TRF` · **Input**: `runs` · **Output**: `average_waveforms` (`avg_wfm_*`)
- **What it does**: Computes the sample-wise mean, standard deviation (`std`), and standard error of the mean (`SEM`) across all active waveforms in each run (`pl.compute_multi_run_average_waveforms` / `pl.compute_average_waveform`).
- **Settings**: `Quick run filter` (`All runs in scope` or a single run — also accessible right inside the **Pipeline** list).
- **Output**: An `average_waveforms` map that can be plotted in **Waveform View**, sliced/filtered in **Visual Cut**, measured in **Extract Features**, or fitted (with SEM error weighting!) in **Fit Function**.

#### Extract Features (`extract_features`)
- **Badge**: `TRF` · **Input**: `runs`, `average_waveforms`, `features`, `fit_collection`, `fit`, `calibration_collection`, `calibration`, `light_yield_collection`, `light_yield` · **Output**: adaptive (`features` or `table`, `features_*`) · **Visual Picker**: Yes (for `runs` and `average_waveforms`)
- **What it does**: Adapts automatically to whatever upstream variable you connect:
  1. **From `runs` → `FeatureCollection` (`features`)**: extracts per-acquisition metrics (`peak_amplitude_v`, `area_vs`, `charge_c`, `peak_time_s`, baseline stats, and optional rise time / FWHM / ToT / `baseline_deviation_v`). Uses two draggable visual windows in the inline picker: **Peak Window** (amber) and **Integration Gate** (green).
     - Basic Settings: `Window / Gate mode` (`Fixed Window [ns]` or `Full Record (per run)` for heterogeneous acquisition windows), `Polarity` (`positive`/`negative`), `Peak Window [ns]`, `Integration Gate [ns]`.
     - Advanced Settings: `Integration method` (`trapezoid`/`sum`), `Impedance [Ω]` override, `Clamp windows to each run's axis`, `Include Rise Time & FWHM`, and `Include baseline_deviation_v diagnostic`.
  2. **From `average_waveforms` → `DataTable` (`table`)**: measures the exact same pulse metrics directly on each run's averaged waveform (with propagated `± SEM` uncertainties) and displays a sortable table right inside the cell.
  3. **From `features` → `DataTable` (`table`)**: aggregates every feature column into per-run summary statistics (`num_active`, `<col>_mean`, `<col>_mean_err`, `<col>_std`, `<col>_median`) ready for **Compute**, **Output**, or **Fit Function**.
  4. **From `fit` / `fit_collection` / calibrations / light yield → `DataTable` (`table`)**: flattens fitted parameters (`<param>`, `<param>_err`), `p_value`, `reduced_chi2`, and `ndf` into a clean numeric table.

#### Split Runs (`split_runs`)
- **Badge**: `TRF` · **Input**: `runs`, `features`, `average_waveforms`, `fit_collection`, `calibration_collection`, `light_yield_collection`, `table` · **Output**: same kind as input (`subset_*`, plus optional secondary variable)
- **What it does**: Separates a collection into a chosen subset of runs — ideal when a single folder mixes calibration runs (`*_SC*`) and crystal measurements, or multiple radioactive sources (`*22Na*`, `*241Am*`).
- **Settings**:
  - `Select mode`:
    - `Name Pattern`: comma-separated glob patterns (e.g. `*_SC*, *22Na*`), with optional **`Regex`** and **`Case sensitive`** switches.
    - `Manual Pick`: multi-select checklist of run names.
  - `Invert match (keep non-matching runs)`: flips matched vs excluded runs.
  - `Also save excluded runs as variable` (`emit_excluded`): emits the complementary runs into a second variable (`<output>_excluded` or your custom **Excluded variable name**), shown as an orange `+ <name>` badge on the card.

#### Merge Runs (`merge_runs`)
- **Badge**: `TRF` · **Input**: `runs` or `features` · **Output**: same kind as input (`runs_merged_*`, plus optional standalone variable and `.npz` cache)
- **What it does**: Combines selected runs into one or more merged runs and inserts them directly into the input collection:
  - **On `runs` (`RunCollection`)**: concatenates waveforms via `pl.merge_datasets`. If runs have mismatched time axes, expand **Advanced Settings** to choose explicit resampling (`Coarsest` / `Finest`, `Intersection` / `Union`, `Fill value`). Also supports single-run renaming/duplication and `.npz` caching.
  - **On `features` (`FeatureCollection`)**: pools extracted event feature tables via `pl.merge_features` **even when source runs had different waveform windows** (for example, pooling multiple single-cell runs before calibration!).
- **Two Modes**:
  - **`Single Merge`** (default): pick `Runs to merge / pool` and set a single `Merged run name`.
  - **`Multi-Group / Auto`**: click the opt-in **`Auto-detect similar`** button to automatically detect replicate runs sharing the same base name with trailing numbers (e.g. `..._long_n`, `..._long_n2`, `..._long_n3` or `run_1`, `run_2` — while keeping distinct physical tags like `PT842` / `PT843` or `Ch1` / `Ch2` separate). Every detected group appears as an editable review card before anything is merged: you can **enable/disable** individual groups, **edit every output run name**, **add/remove/reassign runs**, click **`+ Add group`** for custom groups, and review ungrouped singletons or overlap alerts before clicking **`Apply Settings`**.
- **Settings**:
  - `Mode` (`Single Merge` / `Multi-Group / Auto`), `Auto-detect similar`, `Replace original runs in collection` (`replace_originals`).
  - **Advanced Settings**: `Grid resampling (for mismatched runs)`, `Save merged run as .npz cache` (`save_npz`), and `Export merged run as separate variable` (`emit_standalone_var`).

#### Visual Cut (`visual_cut`)
- **Badge**: `CUT` · **Input**: `runs`, `features`, `average_waveforms` · **Output**: same kind as input (`cut_*`, plus optional `<cut>_runs` when cutting `features`) · **Visual Picker**: Yes (1–4 independent draggable lines + Box Select)
- **What it does**: Unified, adaptive event/waveform/run filter. Enable only the threshold switches you need (`V min`, `V max`, `T min`, `T max` or `X min`, `X max`, `Y min`, `Y max`) — each switch maps 1-to-1 to a draggable line on the inline picker with a green (**Keep Inside**) or red (**Exclude Inside**) shaded zone. Runs left with 0 surviving events are dropped automatically (and listed in the card description) so downstream histograms and fits never crash.
- **Adaptive modes by input type**:
  - **On `runs` (waveforms)**:
    - `Peak`: keeps/excludes waveforms whose peak voltage inside `[T min, T max]` lies within `[V min, V max]`.
    - `Trigger`: keeps/excludes waveforms where *any* sample inside the time window enters `[V min, V max]`.
    - `Stay Inside`: keeps/excludes waveforms where *all* samples inside the time window stay within `[V min, V max]` — the go-to mode for **anti-saturation cuts** (`V max = 0.45 V`) or **pre-trigger pile-up rejection** (`T = [-140, -20] ns`, `V max = 0.01 V`).
  - **On `features` (event tables)**:
    - `Cut mode`: **`In Region`** (masks individual events inside/outside the bounds) or **`Trigger (Whole Run)`** (keeps/excludes an *entire* run depending on whether at least one event enters the region).
    - `Bounds mode`: **`Absolute`** (1D X, 1D Y, or 2D Box), or **Fit-Guided Relative Cut** (**`× μ (Fit Multiplier)`**, e.g. `[0.7, 1.3] × μ_run`, or **`μ ± k·σ (Fit Sigma)`**) linked to any upstream `fit` or `fit_collection` via `pl.filter_by_relative_reference` — ideal for selecting each run's photopeak window before computing clean averaged pulse shapes!
    - **`Also emit synced masked waveforms (_runs)`** (default ON): automatically applies the exact same event mask to the latest upstream `RunCollection` and publishes it as `<output>_runs`!
  - **On `average_waveforms`**:
    - `Peak`, `Trigger`, `Stay Inside`: filters which averaged runs survive.
    - `Crop`: slices points along each average waveform curve (keeping or excluding samples inside the T/V box).
- **Resetting**: click **`Clear Cut Bounds`** in Settings to clear all thresholds cleanly.

#### Compute (`compute_fn`)
- **Badge**: `fx` · **Input**: 0, 1, or more variables of any kind + Run Metadata · **Output**: auto-inferred (`calc_*`)
- **What it does**: A flexible Python calculation cell when you need custom physics formulas, unit conversions, cross-variable ratios, or derived feature columns without leaving Studio.
- **Execution environment**:
  - Pre-imported: `np` (NumPy), `pd` (Pandas), `pl` (PulseLab), `math`.
  - Metadata always available: `meta` (`DataFrame` of active tab runs + current Run Metadata) and `run_metadata` (`dict[run_name, dict]`).
  - Selected **Input variable(s)**: available both directly by their variable name (e.g. `fit_area`) and inside the `inputs` dictionary (`inputs["fit_area"]`).
  - Assign your output to **`result`** — Studio automatically infers its variable kind (`runs`, `features`, `average_waveforms`, `fit`, `fit_collection`, `calibration`, `light_yield`, or `table`). If `result` is a `DataFrame`, a sortable preview table renders directly inside the card.
- **`Sync computed columns to Run Metadata`**: when enabled and `result` is a `DataFrame` containing a `run_name` column, every newly added or modified column (excluding `_err` columns) is synced atomically into Run Metadata for use in **Output** Trend Plots and downstream cells.
- **Built-in Starter Templates (`COMPUTE_PRESETS`)**:
  1. **Custom Python (`custom`)**: minimal boilerplate starting from `result = meta.copy()`.
  2. **PT1000 Resistance → Temperature (°C, K) (`pt1000_temp`)**: exact IEC 60751 / Callendar–Van Dusen inversion (accurate both above and below 0 °C) converting `resistance_ohm` into `temperature_c` and `temperature_k`, with `Sync to Run Metadata` pre-enabled.
  3. **Peak / Single-Cell → Photoelectrons & LY (`ly_ratio`)**: divides a photopeak fit variable by a single-cell fit/calibration variable with full error propagation (`photoelectrons`, `photoelectrons_err`, `light_yield_pe_per_mev`, `light_yield_pe_per_mev_err`).
  4. **Add Derived Feature Column (`feature_col`)**: computes a new per-event column across a `FeatureCollection` (starter example: effective pulse width `eff_width_s = area_vs / peak_amplitude_v`).

---

### 4.3 Plots & Output

All plot and output blocks render interactive Plotly figures and/or sortable tables in the center canvas and can be collapsed (`▾` / `▸`) to keep long notebooks tidy.

#### Waveform View (`waveform_view`)
- **Badge**: `PLT` · **Input**: `runs` or `average_waveforms` · **Output**: plot only
- **What it does**: Visualizes oscilloscope traces or averaged pulse shapes.
- **Modes (adapt to input)**:
  - From `runs`: **`Overlay Waveforms`** (`max_traces` 5–150; legend auto-hides above 8 traces so titles never collide; optional **`Highlight anomalous baselines (dashed)`** in Advanced Settings flags pile-up traces directly on screen) or **`2D Persistence Map`** (oscilloscope-style heatmap revealing rare pile-up or afterpulses).
  - From `average_waveforms`: **`Multi-Run Average`** (optional **`Normalize peak`** to compare shapes across bias/gain) or **`Single Average (±1σ)`** (optional **`Show ±1σ band`**).
- **Settings**: `Plot mode`, `Run`, `Time unit` (`ns`, `us`, `s`), plus mode-specific options. Quick `Run` and trace count dropdowns are also available in the **Pipeline** list.
- **Interactions**: Drag Box Select to stage a Waveform Visual Cut, or select an immediately preceding range-picker block to drag its window lines directly on this plot.

#### 1D Histogram (`histogram_view`)
- **Badge**: `PLT` · **Input**: `features` · **Output**: plot only
- **What it does**: Plots 1D pulse feature distributions (e.g., charge/area spectra, peak amplitude spectra, timing distributions).
- **Modes**:
  - **`Multi-Run Overlay`**: overlays the same metric across all runs in scope (step histograms, with optional **`Normalize area`**).
  - **`Single Run`**: single histogram for one chosen run.
  - **`Side-by-Side Metrics`**: multi-panel figure comparing several metrics (e.g. `peak_amplitude_v` and `area_vs`) for one run.
- **Settings**: `Histogram mode`, `Run`, `Metric` / `Metrics`, `Log Y axis`, `Normalize area`, `Bins` (synced `10–1000` slider, default `200`, paired with a manual numeric input for exact counts or values above `1000` — when manually set above `1000`, the slider visually dims to signal manual override while staying interactive to drag back anytime).
- **Interactions**: Drag an X-range selection to stage a 1D **Visual Cut** (`Apply`), or send the range straight into a **Fit Function** (`Fit Range` — or **`Update Fit`** / **`New Fit`** once a fit already targets this plot)!

#### 2D Scatter / Density (`scatter_view`)
- **Badge**: `PLT` · **Input**: `features` · **Output**: plot only
- **What it does**: Visualizes 2D correlations between any two extracted metrics (such as `area_vs` vs `peak_amplitude_v` to spot saturation, pile-up, or dark counts).
- **Modes**: **`Multi-Run`** (WebGL scatter across all runs in scope), **`Single`** (one run), or **`2D Density`** (2D heatmap for high-statistics single runs).
- **Settings**: `Mode`, `Run`, `X metric`, `Y metric` (also quick-selectable in the **Pipeline** list).
- **Interactions**: Drag a 2D Box Select to stage a 2D **Visual Cut** (`Apply`) — or send the X range to `Fit Range` (`Update Fit` / `New Fit`).

#### Output (`output_view`)
- **Badge**: `OUT` · **Input**: 1 or more variables of *any* kind (local or pinned) · **Output**: `table` (`out_*`) + optional interactive figure
- **What it does**: Your Swiss-army-knife summary, publication-style trend plotter, and cross-variable comparison cell. It automatically joins every selected variable by `run_name` together with all **Run Metadata** columns (including Compute-synced columns like `temperature_c`).
- **Three Modes**:
  1. **`Table`**: compiles a unified sortable numeric table (Run Metadata + all extracted parameters and `±` uncertainties) directly inside the card, with no wasted empty plot area.
  2. **`Trend Plot`**: plots one or more parameter series (`Y series`, left axis) — and optionally a second set of series on a **secondary right Y axis (`dual_y` + `Y2 series`)** — against your choice of **X axis** (`Run Index`, `Run Name`, `Metadata · <col>`, `Param · <var::param>`, or `Manual X values`). Automatically sorts numeric X values monotonically, attaches vertical **`± uncertainty` error bars**, and publishes its plotted data as a `table` variable ready for a downstream **Fit Function**.
  3. **`Overlay`**: overlays curves or distributions from multiple variables on the same axes (`features` histograms up to **5000 bins** in `Step` / `Filled` / `Bars` styles, `fit` / `fit_collection` curves, `average_waveforms`, or `runs` averages).
     - **Automatic Fit-to-Histogram Scale Matching**: whenever a fitted curve is overlaid on top of a histogram (even with a completely different bin count or under `Raw`, `Density (Area = 1)`, or `Peak = 1` normalization), Studio analytically adapts the vertical scale of the fit curve to match the plotted histogram's bin width and normalization without altering or refitting the model!
- **Collapsible Customization Sections** (only shown when relevant to the selected mode and data):
  - **Histogram & Scaling**: normalization (`Raw` / `Density (Area = 1)` / `Peak = 1`), histogram bins (synced `10–1000` slider, default `200`, with manual numeric override up to `50000` — values above `1000` visually dim the slider while keeping it clickable/draggable), histogram style (`Step` / `Filled` / `Bars`), `Auto-match fit scale to histogram`, and `Show raw fit data markers`.
  - **Axes, Ranges & Labels**: `X min` / `X max` and `Y min` / `Y max` (trim plot edges and focus histogram bins), **`Log X`** / **`Log Y`** switches, and custom title & axis labels.
  - **Colors & Style**: extensible color palettes — including **`Temperature (Cold Blue → Hot Red)`** (automatically mapped to `temperature_c` / `resistance_ohm` metadata when available), **`Paper Colorblind-Safe (Okabe–Ito)`**, `Viridis`, `Plasma`, and `Grayscale` — plus line width, opacity, legend position, grid toggle, and **`Boxed frame`** (publication-style axes).
- **Figure Composer**:
  - Click **`Figure Composer`** on any Output card (or **`Open Figure Composer`** in Settings) to open a large centered popup composer powered by PulseLab's modular Matplotlib figure engine (`pl.build_matplotlib_figure`):
    - **Dynamic GridSpec composer & persistent panel switcher**: switch active panels (`P1`, `P2`, …) from **any tab**, interactively add/duplicate/delete/reorder panels across rows and columns (`+ Panel (Same Row)`, `+ Panel (New Row)`, `←`/`→`, `↑R`/`↓R`, per-panel width weights, per-row height weights, `Row/Col spacing`), or start from quick templates (`1×1`, `1×2`, `2×1`, `1 + 2 Zoom`, `1 + 3 Zoom`, `2×2`, `Auto Multiples`) with unified collision-free spacing.
    - **Style presets & typography**: `Paper Serif (Physics / LaTeX)`, `APS Single-Column (3.4 in)`, `Clean Sans (Nature / Slides)`, `Thesis Wide (8.4 × 5.4 in)`, plus custom dimensions [in], font sizes, boxed 4-spine frames, inward/outward ticks, minor ticks, and grid styles.
    - **Physics-ready overlays, Fit Auto-Zoom & Manual Colors**: analysis-aware panel run filter, **Fit Display & Auto-Zoom** (plot a fit's own binned data `Pts ± √N`/`Step`/`Filled`, auto-zoom tightly/contextually around fit ranges, match spectrum runs to fits), **Series Colors & Legend Manager** (custom legend title, entry reordering `↑`/`↓`, selective legend checkboxes, custom labels, per-series manual hex color pickers), Style Palette vs Colormap Gradient coloring + diverging colorbars (`vmin / vcenter / vmax`), axis unit scaling (`V·s → mV·ns`, `s → µs/ns`, `V → mV`), and inline-editable annotations (`hline`, `vline`, `hband`, `vband`, `point_labels`, `textbox`).
    - **Export & reproducibility**: one-click **`PNG 300 DPI`**, **`PNG 600 DPI`**, **`PDF (Vector)`**, and **`SVG (Vector)`** downloads; optional live Figure Composer preview right on the Output card; full `.pulselab` project persistence; and clean standalone `pl.build_matplotlib_figure(...)` code in **`</> Code & Export`**.
  - For a complete, tab-by-tab walkthrough with physics figure recipes, see the dedicated **[Figure Composer Guide](FIGURE_COMPOSER_GUIDE.md)**.

---

### 4.4 Fitting & Calibration

#### Fit Function (`curve_fit`)
- **Badge**: `FIT` · **Input**: `features`, `average_waveforms`, `runs`, `table`, `fit_collection` · **Output**: `fit` (single) or `fit_collection` (batch multi-run) (`fit_*`)
- **What it does**: Universal curve-fitting powerhouse supporting both single-run and batch multi-run fitting, with draggable vertical fit-range lines and an inline sortable parameter table (`Value ± err`, `p-value`, `χ²/ndf`).
- **Supported Input Targets**:
  - **`features` → `1D Histogram`**: fits the binned histogram of `metric` (synced `10–1000` slider, default `200`, with manual numeric override for fine precision or >1000 bins, and Poisson $\sqrt{N}$ error weighting when `Use errors` is on). In batch mode, fits every run in scope and produces a `fit_collection`. Includes **`Rebin histogram to Fit Range`** (ON by default): whenever a `Fit min`/`Fit max` range (global or per-run) is active, the histogram automatically re-bins sharply around the fit range so narrow peaks (e.g., SiPM single-cell fingers) get full bin resolution even when rare high-amplitude outliers exist!
  - **`features` → `2D XY Scatter`**: fits `y_column` vs `x_column` directly on active events (single or batch).
  - **`average_waveforms` / `runs`**: fits Voltage vs Time [s] (fit range entered/dragged in **ns**!) using SEM error bars when available.
  - **`table` / `fit_collection`**: fits any numeric `Y column` vs `X column` (with automatic `<Y>_err` or custom `Y error column` weighting) — ideal for fitting a trend exported by **Output** or **Compute** (e.g., photopeak area vs temperature)!
- **Built-in Models (`FIT_MODEL_OPTIONS`)**:
  1. **Linear (`linear`)**: `slope · x + intercept` (`pl.linear_model`).
  2. **Gaussian peak (`gaussian`)**: `amplitude`, `mean`, `sigma` (`pl.gaussian_model`).
  3. **Gaussian + linear background (`gaussian_linear`)**: Gaussian peak + `background_slope`, `background_intercept` (`pl.gaussian_plus_linear_model`).
  4. **Gaussian + exponential background (`gaussian_exp`)**: Gaussian peak + `bg_amplitude · exp(-bg_rate · x)` (`pl.gaussian_plus_exponential_model`), with separable dotted background curve and automatic peak significance ($\sigma$) readout.
  5. **Multi-Gaussian peaks (`multi_gaussian`)**: sum of `Peaks` (2–10) Gaussians (`amp_k`, `mean_k`, `sigma_k`), optional **`Add linear background`** and **`Show individual Gaussian components`** (`pl.make_multi_gaussian_model`).
  6. **Exponential decay (`exponential`)**: `amplitude · exp(-x / tau) + offset` (`pl.exponential_decay_model`).
  7. **Double exponential decay (`double_exponential`)**: fast + slow decay components + `offset` (`pl.double_exponential_decay_model`) with automatic multi-start initialization (`pl.estimate_double_exponential_guess`).
  8. **Custom Python function (`custom`)**: write any NumPy function `def custom_model(x, ...): ...` and provide comma-separated `Initial guess` pairs (`amp=0.04, tau=2.5e-8`).
- **Range, Guesses & Batch Controls**:
  - `Auto guess` + optional `Initial guess` override (`mean=2e-8, sigma=3e-9`) and `Bounds` (`tau=1e-9:1e-6, amplitude=0:inf`).
  - `Fit min` / `Fit max` (or drag the blue vertical lines on the plot) + **`Reset Fit Range (Full)`**.
  - For average-waveform decay fits: optional **Peak-relative start** (`start_after_peak_samples` or `start_after_peak_s` in Advanced Settings) starts the tail fit at a fixed offset after each run's peak automatically.
  - For batch multi-run fits: enable **`Per-run fit ranges`** to give each run its own fit window (select **`Edit range for run`** and drag the purple lines on the plot!), and toggle **`All Runs Overlaid`** vs **`Inspect Single Run`** to examine individual fits closely.

#### Single-Cell Calibration (`single_cell_calibration`)
- **Badge**: `CAL` · **Input**: `features` or `runs` · **Output**: `calibration` (single run) or `calibration_collection` (batch multi-run) (`calib_spe_*`, **pinned automatically by default**)
- **What it does**: Determines the single-photoelectron (1 p.e.) signal response and pedestal offset for a single run or across an entire batch (e.g. temperature or bias scans). In single-run mode it displays a two-panel diagnostic plot (fitted spectrum + peak positions vs index $k$); in batch mode it renders an inline sortable table alongside either an **All Runs Summary** chart (`1-Cell Value ± err` vs run) or **Inspect Single Run** diagnostic view. If some runs in a batch fail to fit (e.g. too few finger peaks) or produce a low-confidence fit (high relative uncertainty or poor goodness-of-fit), Studio keeps all successful runs and displays a lightweight warning naming the affected run(s) so you can inspect them directly via **Inspect Single Run**.
- **Methods**:
  - `Finger peaks (linear fit)` (`peaks_linear`): fits multi-Gaussian photoelectron peaks and extracts the slope of peak center vs $k$.
  - `Finger peaks (consecutive mean)` (`peaks_consecutive`): weighted mean of consecutive peak differences.
  - `Direct area mean` (`feature_mean`): mean area of an isolated single-cell population.
  - `Direct 1-cell Gaussian` (`gaussian_fit`): single Gaussian fit to the 1-cell distribution.
  - `Average waveform integral` (`average_waveform_integral`): integrates the average single-cell waveform (works directly on `runs`, inheriting the upstream `Extract Features` gate if present).
- **Settings**: `Scope` (`Batch` or `Single / Subset`), `Method`, `Metric`, `Peaks` (2–8), `Bins` (40–600), optional comma-separated `peak_centers` hints, and batch display mode (`All Runs Summary` / `Inspect Single Run`).

#### Light Yield (WIP) (`light_yield`)
- **Badge**: `CAL` · **Input**: `features`, `fit`, or `fit_collection` · **Output**: `light_yield` (single run) or `light_yield_collection` (batch multi-run) (`ly_*`)
- **What it does**: *(Work-in-progress physics wrapper — pending future SiPM non-linearity correction)* Computes photoelectrons, crystal light yield ($\text{p.e./MeV}$), and optional intrinsic yield ($\text{ph/MeV}$) either by fitting a photopeak from `features` OR directly from an already-fitted `fit`/`fit_collection` variable (zero hidden re-fits!), pairing each run with a single `calibration` or batch `calibration_collection`. Every conversion factor is exposed explicitly in Settings:
- **Basic Settings**: `Scope`, `1 p.e. calibration (single or batch)`, `Gamma energy [keV]` (default `511.0`), `Compute PDE-corrected ph/MeV` + `SiPM PDE`, and `Fit parameter` (when reading from `fit`/`fit_collection`) or `Photopeak fit range` + background model (`linear` or `exponential`).
- **Advanced Settings**: `Geometric / light-collection factor` (`geometric_factor`), `SiPM temperature factor` (either a Run Metadata column or a constant multiplier), and `Systematic rel. uncertainty [%]` (propagated cleanly alongside statistical uncertainty).

---

### 4.5 Organization

#### Section / Note (`section_note`)
- **Badge**: `MD` · **Input**: none · **Output**: none
- **What it does**: Inserts a full-width Markdown heading and note card into the center canvas to document physical assumptions, setup notes, or divide a long analysis into logical phases (body is collapsible via `▾` / `▸`). Newly added `Section / Note` blocks automatically focus and highlight the **Section title** input in Settings so you can start typing immediately and press `Enter` to apply.
- **Export behavior**: Exports as a native **Markdown cell** in `.ipynb` notebooks and a clean `# %% [markdown]` commented section in `.py` scripts.

---

## 5. End-to-End Working Examples & Outputs

Below are four realistic workflows showing the exact sequence of blocks, key settings, and what Studio produces on screen and in exported variables.

### Example 1 — First-Look Cleaning, 2D Cut & Synced Waveforms

**Goal**: Load a folder of oscilloscope runs, subtract the baseline, reject saturated pulses, isolate the main signal band in Area vs Amplitude, and inspect the clean averaged pulse shape of only the selected events.

#### Pipeline Sequence
```text
raw_runs
  └─ Cell 1 [Section / Note]           "1. Waveform Cleaning"
  └─ Cell 2 [Baseline Subtraction]     raw_runs       → runs_bl_1       ([-140, -20] ns, median)
  └─ Cell 3 [Visual Cut]               runs_bl_1      → cut_1           (Stay Inside, V max = 0.45 V, Keep Inside)
  └─ Cell 4 [Extract Features]         cut_1          → features_1      (Peak [-10, 80] ns, Gate [-10, 200] ns)
  └─ Cell 5 [2D Scatter / Density]     in: features_1                   (X = peak_amplitude_v, Y = area_vs)
  └─ Cell 6 [Visual Cut]               features_1     → cut_2 (+ cut_2_runs)   [inserted via Box Select + Apply!]
  └─ Cell 7 [Compute Average Waveform] cut_2_runs     → avg_wfm_1
  └─ Cell 8 [Waveform View]            in: avg_wfm_1                    (Multi-Run Average)
```

#### Step-by-Step Walkthrough
1. In **Data**, browse to your run folder and click **`Load Folder`**.
2. Add **Baseline Subtraction** (`runs_bl_1`). Click **`Pick Range Visually`**, drag the blue `BL start` / `BL end` lines over the flat pre-trigger region (`-140` to `-20 ns`), and click **`Apply`**.
3. Add **Visual Cut** (`cut_1`). In Settings, keep `Keep Inside`, select **`Stay Inside`**, turn **`V max`** ON, enter `0.45`, and click **`Apply Settings`**. Any waveform clipping above `0.45 V` is masked out.
4. Add **Extract Features** (`features_1`). Open **`Pick Range Visually`**, verify the amber **Peak Window** and green **Integration Gate** lines cover the pulse, and click **`Apply`**.
5. Add **2D Scatter / Density** (`area_vs` vs `peak_amplitude_v`). Use Plotly's **Box Select** tool to draw a rectangle around the main signal band, then click **`Apply`** in the card footer.
   - Studio automatically inserts **Visual Cut** (`cut_2`) right after the scatter plot with **`2D Box`** configured AND emits **`cut_2_runs`** (the synced masked waveforms!).
6. Add **Compute Average Waveform**, set **Input variable** to `cut_2_runs`, and add **Waveform View** to display the clean average pulses.

#### What You See (Outputs)
- **Card descriptions**:
  - Cell 2: `[BATCH (3 runs)] Subtracted per-event median baseline in [-140.0, -20.0] ns (avg offset removed: -1.77 mV).`
  - Cell 3: `[BATCH (3 runs)] Keep · Stay Inside · V=[-∞, 0.45] V → kept 1482/1500 (98.8%) across 3 run(s).`
  - Cell 6: `[BATCH (3 runs)] Keep · In Region (2D_BOX) on peak_amplitude_v × area_vs → kept 1045/1482 (70.5%) across 3 run(s).` (with badges `Out: cut_2` and `+ cut_2_runs`).
- **Variables tab (`avg_wfm_1`)**:

| Run | N Averaged | Peak [V] | Min [V] | Mean SEM [V] |
| :--- | :--- | :--- | :--- | :--- |
| `CTC_50.0V_1000Ohm` | 351 | 4.82 | -0.0021 | 0.00038 |
| `CTC_51.0V_1050Ohm` | 348 | 5.79 | -0.0024 | 0.00044 |
| `CTC_52.0V_1100Ohm` | 346 | 6.74 | -0.0028 | 0.00051 |

---

### Example 2 — Temperature / Bias Scan: PT1000 Conversion, Batch Fits, Trend Plot & Linear Fit

**Goal**: You have a folder mixing single-cell runs (`*_SC*`) and crystal runs taken at different PT1000 temperatures (`CTC_PT1000_50.0V`, `CTC_PT1050_51.0V`, `CTC_PT1100_52.0V`). Convert PT1000 resistance to temperature in °C, separate the crystal runs, batch-fit the photopeak Area and Amplitude histograms with per-run fit ranges, plot both trends with error bars vs temperature on dual Y axes, and fit a straight line to Area vs Temperature.

#### Pipeline Sequence
```text
raw_runs  (auto-parsed metadata: resistance_ohm, voltage_v, sample, run_type)
  └─ Cell 1 [Compute]              meta           → calc_1     (Preset: PT1000 → °C, K; Sync to Metadata ON)
  └─ Cell 2 [Split Runs]           raw_runs       → runs_sc    (Pattern: *_SC*, Emit Excluded ON → runs_crystal)
  └─ Cell 3 [Baseline Subtraction] runs_crystal   → runs_bl_1
  └─ Cell 4 [Extract Features]     runs_bl_1      → features_1
  └─ Cell 5 [Fit Function]         features_1     → fit_area   (Batch Gaussian on area_vs, per-run fit ranges)
  └─ Cell 6 [Fit Function]         features_1     → fit_amp    (Batch Gaussian on peak_amplitude_v)
  └─ Cell 7 [Output]               fit_area, fit_amp → trend_t (Trend Plot, X=meta:temperature_c, Dual-Y ± err)
  └─ Cell 8 [Fit Function]         trend_t        → fit_slope  (Linear fit of fit_area__mean vs x, weighted by _err)
```

#### Step-by-Step Walkthrough
1. **Load Folder**: Studio parses `resistance_ohm` (`1000`, `1050`, `1100`) and `voltage_v` automatically into **Run Metadata**.
2. Add **Compute** (`calc_1`), select Starter template **`PT1000 Resistance → Temperature (°C, K)`**, verify **`Sync computed columns to Run Metadata`** is ON, and click **`Apply Settings`**.
   - In **Data → Run Metadata**, `temperature_c (fx)` and `temperature_k (fx)` immediately appear for every run!
3. Add **Split Runs** (`runs_sc`), keep Pattern `*_SC*`, enable **`Also save excluded runs as variable`**, set Excluded variable name to `runs_crystal`, and click **`Apply Settings`**.
4. Add **Baseline Subtraction** with **Input variable** = `runs_crystal`, followed by **Extract Features** (`features_1`).
5. Add **Fit Function** (`fit_area`), keep `1D Histogram`, `Metric = area_vs`, `Fit model = Gaussian peak`. Turn **`Per-run fit ranges`** ON, pick each run in **`Edit range for run`**, drag the purple vertical lines around its photopeak, and click **`Apply`**.
6. Add a second **Fit Function** (`fit_amp`) with **Input variable** = `features_1` and `Metric = peak_amplitude_v`.
7. Add **Output** (`trend_t`):
   - `Mode`: **`Trend Plot`**.
   - `Source variable(s)`: `fit_area`, `fit_amp`.
   - `X axis`: **`Metadata · temperature_c`**.
   - `Y series (Left axis)`: `fit_area · mean`.
   - Enable **`secondary Y axis (right)`** and set `Y2 series (Right axis)` to `fit_amp · mean`.
   - Keep **`Show ± uncertainty error bars`** ON.
8. Add a final **Fit Function** (`fit_slope`), set **Input variable** = `trend_t`, `X column` = `x` (Temperature [°C]), `Y column` = `fit_area__mean`, `Y error column` = `Auto (<Y>_err)`, `Fit model` = **`Linear`**, `Use errors` = ON.

#### What You See (Outputs)
- **Cell 5 (`fit_area`) embedded table** (batch `fit_collection`):

| Run | amplitude (± err) | mean (± err) | sigma (± err) | p-value | χ²/ndf |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `CTC_50.0V_1000Ohm` | 48.2 ± 3.1 | 2.001e-7 ± 5.8e-10 | 9.95e-9 ± 4.9e-10 | 0.6142 | 0.912 |
| `CTC_51.0V_1050Ohm` | 46.5 ± 3.0 | 2.398e-7 ± 6.9e-10 | 1.18e-8 ± 5.7e-10 | 0.5418 | 0.974 |
| `CTC_52.0V_1100Ohm` | 44.9 ± 2.9 | 2.804e-7 ± 8.2e-10 | 1.41e-8 ± 6.8e-10 | 0.7205 | 0.841 |

- **Cell 7 (`trend_t`) canvas card**: interactive dual-Y Plotly figure with `Temperature [°C]` on X, `fit_area · mean` ± error bars on left Y, `fit_amp · mean` ± error bars on right Y, plus a sortable data table underneath.
- **Cell 8 (`fit_slope`) output table** (`FitResult`):

| Parameter | Value | ± Uncertainty |
| :--- | :--- | :--- |
| `slope` | 3.112e-9 | 4.12e-11 |
| `intercept` | 2.001e-7 | 5.20e-10 |
| `p-value` | 0.8931 | — |
| `χ² / ndf` | 0.018 | (0.02/1) |

---

### Example 3 — Multi-Tab SiPM Single-Cell Calibration & Crystal Light Yield

**Goal**: Calibrate 1 p.e. from a low-light SiPM finger spectrum in Tab 1, share the calibration cleanly into Tab 2, and measure the crystal photoelectron yield on a Na-22 (511 keV) run.

#### Tab 1 — `SPE 50V`
1. In **Data → Active tab input runs**, select only `SiPM_SPE_50.0V`.
2. Add **Baseline Subtraction** (`runs_bl_1`) → **Extract Features** (`feats_spe`).
3. Add **Single-Cell Calibration** (`calib_spe_50v`):
   - `Method`: `Finger peaks (linear fit)`, `Metric`: `area_vs`, `Peaks`: `4`.
   - Notice **`Pinned`** is already active by default (violet badge).
4. **Output**: Two-panel figure (finger spectrum with individual Gaussian components + linear peak-spacing fit) and summary block:
   ```text
   Single-Cell Calibration (peaks_linear):
     1-Cell Value : 2.50e-10 ± 1.4e-12 V·s
     Pedestal     : 1.20e-12 ± 2.1e-12 V·s
   ```

#### Tab 2 — `Crystal LY`
1. Click **`+ New`** in the top bar and rename the tab to `Crystal LY`.
2. In **Data → Active tab input runs**, select `CTC_50.0V_1000Ohm`.
3. Add **Baseline Subtraction** → **Extract Features** → **1D Histogram** (`area_vs`).
4. Add a **Light Yield** block (or drag a range on the histogram and click **`Fit Range`** to verify the 511 keV photopeak window first, then enter that fit range in **Light Yield**)!
   - Studio inserts **Light Yield (WIP)** right after the histogram, pre-populated with your photopeak range and your pinned `calib_spe_50v` calibration.
   - *(Alternatively, for multi-run workflows or custom formulas, add a **Fit Function** on the photopeak followed by a **Compute** cell using the `Peak / Single-Cell → Photoelectrons & LY` template and selecting both your photopeak fit and `calib_spe_50v`.)*
5. **Output**: Fitted photopeak histogram + summary block showing `Photoelectrons` (e.g. `800.4 ± 5.2 p.e.`), `Light Yield (@511 keV)` (`1566.3 ± 10.2 p.e./MeV`), and `Intrinsic Yield (PDE=0.40)` (`3915.8 ± 25.5 ph/MeV`).

---

### Example 4 — Exporting Reproducible Python, Colab Notebooks & CSV

Click **`</> Code & Export`** in the top bar whenever you want to save, share, or scale your analysis on Google Colab.

1. **Tab Selection & Dependency Validation**:
   - Choose which tabs to export under **Select Tabs to Export (in top-bar order)**.
   - If you select `Crystal LY` without `SPE 50V`, Studio displays an orange **Dependency Check** alert and a one-click **`Include Missing Dependency Tabs`** button.
   - If a consumer tab sits to the left of its producer tab, a red alert instructs you to move the producer tab left with `◀` / `▶`.
2. **Target Environment & Optional `PROCESSED_DIR`**:
   - **`Google Colab + Google Drive`**: emits automatic `!pip install -q "git+..."` (when `Auto-install on Colab` is ON), `drive.mount("/content/drive")` (when `Mount Drive` is ON), and sets `DATA_DIR` (pre-filled automatically if you loaded from a Google Drive mount or `rclone` sync!). Relative raw `.csv` paths (e.g. `<run>/<run>.csv`) are always preserved even if Studio used local `.npz` caches during interactive work, and local Linux `PROCESSED_DIR` paths are **never** leaked into Colab exports. If you also keep `.npz` caches on Google Drive, explicitly enter their Drive path in **`PROCESSED_DIR path (optional .npz cache)`**.
   - **`Local Python / Jupyter`**: omits Colab install/mount commands and auto-populates `DATA_DIR` and `PROCESSED_DIR` from your local session folders (editable or clearable anytime).
3. **Live Editable Code & In-Place Runner**:
   - The right pane displays the complete, clean Python script — including `run_metadata`, optional `.npz` cache checks (when `PROCESSED_DIR` is specified), `# %% [markdown]` blocks for every **Section / Note**, and readable variable names matching your Studio variables.
   - You can tweak the code directly in the editor and click **`Run Code in Active Tab`** to execute it inside Studio's sandboxed `CodeRunner` (with your current session variables already loaded), viewing stdout, errors, and generated Plotly figures right below the editor.
4. **Downloads (Compartmentalized Per-Block Cells)**:
   - **`Download Colab (.ipynb)`**: structured Jupyter/Colab notebook where **every enabled Studio block is placed in its own dedicated cell** (native Markdown cells for **Section / Note** blocks, and separate runnable Code cells for every processing, transform, plot, fit, and output block).
   - **`Download (.py)`**: standalone Python script delimited with per-block `# %%` cells (runnable cell-by-cell in VS Code, Spyder, or any terminal).
   - **`Features CSV`**: exports the active tab's latest active `FeatureCollection` (or falls back to another selected tab's features or tabular variable from `Extract Features` / `Compute` / `Output`) as a flat `.csv` table ready for spreadsheets or external tools.

---

## 6. Tips, Troubleshooting & Quick Reference

### Common Questions & Fixes
- **"Why didn't my slider change update the plot yet?"**
  - Sliders and text inputs are *deferred* so you can adjust several parameters at once without triggering slow recomputations. Check the orange **`● Unapplied settings`** bar below **`Apply Settings`** and click **`Apply Settings`** (or **`Apply`** on the card footer for dragged plot lines).
- **"Why did a run disappear after a Visual Cut?"**
  - If a cut leaves a run with `0` surviving events, Studio intentionally drops that empty run from the cut output (and notes `dropped empty: <run_name>` on the card) so downstream histograms and curve fits don't fail on empty arrays. Widen your bounds or switch between `Keep Inside` and `Exclude Inside` to bring it back.
- **"A block says `No upstream variable of type [...] available`."**
  - Check the block's expected input types in [Section 4](#4-complete-catalog-of-addable-blocks) (for example, `1D Histogram` and `2D Scatter / Density` require `features` from an upstream **Extract Features** block, not raw `runs`).
- **"My folder has huge `.Wfm.csv` files and takes a while to load."**
  - On first load, set **Max acq / run** (e.g. `2000`) inside **Data → Load Options** to tune your pipeline quickly, OR load the full folder once and click **`Save All .npz`**. With **`Auto-load matching .npz if available`** enabled, every future session loads in a fraction of a second.
- **"I want to inspect raw numbers behind any plot or fit."**
  - Open **Right Sidebar → Variables** and choose any variable from the dropdown (or read the inline sortable table on **Fit Function**, **Compute**, **Extract Features**, and **Output** cards).

### Badge Legend

| Badge | Meaning |
| :---: | :--- |
| `SIG` | **Signal Processing**: waveform-level transformations (`Baseline Subtraction`, `Invert Polarity`, `Smoothing Filter`, `Time Alignment`, `Crop Time Window`, `Resample / Standardize Grid`). |
| `TRF` | **Transforms & Collections**: feature extraction, averaging, splitting, and merging (`Compute Average Waveform`, `Extract Features`, `Split Runs`, `Merge Runs`). |
| `CUT` | **Visual Cut**: interactive threshold / region filtering on waveforms, features, or average waveforms. |
| `fx` | **Compute**: custom Python calculation cell with optional Run Metadata sync. |
| `PLT` | **Plot**: interactive data visualization (`Waveform View`, `1D Histogram`, `2D Scatter / Density`). |
| `OUT` | **Output**: multi-variable Table, Trend Plot (with error bars / dual-Y), or customizable Overlay card. |
| `FIT` | **Fit Function**: single-run or batch curve fitting across histograms, scatter plots, waveforms, and tables. |
| `CAL` | **Calibration / Yield**: single-run or batch `Single-Cell Calibration` and `Light Yield (WIP)`. |
| `MD` | **Section / Note**: Markdown divider card (exports as native Markdown cell in `.ipynb`). |

> *Settings Scope Indicator*: at the top of the right-hand **Settings** panel, Studio displays a clean scope pill — **`SINGLE RUN`** (1 run), **`N RUNS`** (subset selection of $N$ runs), or **`BATCH`** (entire batch) — without cluttering the header with full filenames. The colored badge legend is tucked into a compact collapsible **`Legend`** footer in the bottom-left corner of the left sidebar.
