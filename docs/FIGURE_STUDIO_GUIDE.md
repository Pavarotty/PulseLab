# PulseLab Figure Studio (v1.1) — Complete User Guide

**Figure Studio** is the publication-grade Matplotlib figure composer built directly into PulseLab Studio's **Output** block. While standard Output charts use Plotly for fast interactive exploration (panning, hovering, inspecting outliers), Figure Studio lets you compose multi-panel, journal-ready figures with LaTeX typography, exact physical dimensions, unit conversions, shared diverging colorbars, annotations, and crisp vector export (`PDF`, `SVG`, or high-DPI `PNG`) — without writing a single line of boilerplate plotting code.

Everything you configure in Figure Studio is:
- **Saved inside `.pulselab` projects**, so reopening a project restores your exact multi-panel layout, axes, annotations, and preview.
- **Exported as clean, standalone Python code** in **`</> Code & Export`** (using `pl.build_matplotlib_figure(...)`), so collaborators or scripts can regenerate the exact same figure offline.
- **Backed by open, extensible registries** (`pulselab.plotting`), so custom layouts, journal styles, unit conversions, and plot layers can be registered without modifying PulseLab core.

---

## Table of Contents

1. [Launching & Workspace Anatomy](#1-launching--workspace-anatomy)
2. [How Data Reaches Figure Studio](#2-how-data-reaches-figure-studio)
3. [Tab 1: Layout — Dynamic GridSpec Composer](#3-tab-1-layout--dynamic-gridspec-composer)
4. [Tab 2: Series — Data Display, Units & Legends](#4-tab-2-series--data-display-units--legends)
5. [Tab 3: Axes — Limits, Log Scales & Shared Colorbar](#5-tab-3-axes--limits-log-scales--shared-colorbar)
6. [Tab 4: Style — Presets, Dimensions & Typography](#6-tab-4-style--presets-dimensions--typography)
7. [Tab 5: Notes — Reference Lines, Bands & Annotations](#7-tab-5-notes--reference-lines-bands--annotations)
8. [Exporting, Card Preview & Reproducibility](#8-exporting-card-preview--reproducibility)
9. [Worked Paper Figure Recipes](#9-worked-paper-figure-recipes)
10. [Extending Figure Studio in Python](#10-extending-figure-studio-in-python)

---

## 1. Launching & Workspace Anatomy

1. Add an **Output** (`output_view`) block to your pipeline and select all variables you want available for the figure (for example: a `features` collection, one or more `fit` / `fit_collection` results, `average_waveforms`, `light_yield_collection`, or a `table`).
2. Click **`Figure Studio`** in the Output card header (or **`Open Figure Studio`** inside the block's **Settings** panel).
3. A large centered popup opens with two columns:
   - **Left column — Live Preview & Exports**:
     - Shows the live rendered Matplotlib figure on a white paper canvas. Every change you make in the right-hand controls immediately refreshes the preview.
     - Export buttons at the top-right: **`PNG 300 DPI`**, **`PNG 600 DPI`**, **`PDF (Vector)`**, and **`SVG (Vector)`**.
   - **Right column — 5 Control Tabs & Footer**:
     - Five modular tabs: **`Layout`**, **`Series`**, **`Axes`**, **`Style`**, and **`Notes`**.
     - Footer controls:
       - **`Display Figure Studio on Output card`**: when ON, the Output card in the main workbench displays your Figure Studio image directly instead of the interactive Plotly chart. Toggle OFF at any time to switch back to the interactive Plotly view (your Figure Studio configuration is preserved either way).
       - **`Reset Spec`**: resets the Figure Studio configuration of this Output block back to a fresh default inferred from its current inputs.
       - **`Apply & Close`**: saves the latest preview onto the Output block and closes the modal.

---

## 2. How Data Reaches Figure Studio

Figure Studio can draw from **all variables currently connected to its parent Output block** (including pinned variables from other tabs). You do **not** need to put everything into a single panel:

- In a **single-panel figure**, leaving `Panel 1 source variable(s)` empty automatically plots all variables connected to the Output block.
- In a **multi-panel figure**, each panel has its own independent **`source variable(s)`** selector, **`Filter specific run(s)`** selector, **`panel kind`** (`Overlay / Spectrum / Wfm` vs `XY Trend / Scatter`), axes, unit scaling, and legend.
  - For instance, connect `feats_cut`, `fit_am241`, `fit_na22`, and `ly_vs_temp` to one Output block, then put the full spectrum in Panel 1, the $^{241}\text{Am}$ zoom + fit in Panel 2, the $^{22}\text{Na}$ zoom + fit in Panel 3, and the Light Yield trend in Panel 4!

Supported variable types:
| Variable Kind | Best Panel Kind | What Figure Studio Renders |
| :--- | :--- | :--- |
| `features` (`FeatureCollection`) | Overlay / Spectrum | 1D histograms (`Filled`, `Step`, `Pts ± √N`, `Bars`) with optional `Raw` / `Density` / `Peak = 1` normalization. |
| `fit` / `fit_collection` (`FitResult`) | Overlay / Spectrum or XY Trend | Smooth fit curves automatically scaled to match paired histograms, optional dotted background component, vertical peak markers, and peak $\sigma$ significance in legends; in Trend mode, every fitted parameter + `±` uncertainty becomes a plottable Y column. |
| `average_waveforms` / `runs` | Overlay / Spectrum or Auto Multiples | Mean waveform curves with optional shaded **`±1σ wfm band`** (or SEM), peak/area normalization, and stacked small-multiples. |
| `calibration` / `calibration_collection` | XY Trend | Single-cell response (`single_cell_value ± err`) joined with Run Metadata. |
| `light_yield` / `light_yield_collection` | XY Trend | Photoelectrons, Light Yield (`pe/MeV`), and PDE-corrected `photons/MeV` with propagated error bars. |
| `table` (`DataFrame`) | XY Trend | Any custom columns produced by **Compute** or upstream **Output** blocks, joined with Run Metadata. |

---

## 3. Tab 1: Layout — Dynamic GridSpec Composer

The **`Layout`** tab controls how many panels your figure has, how they are arranged into rows and columns, and which data each panel displays.

### Quick Templates

At the top of the tab, one-click **Quick Templates** seed a starting grid without ever locking you in — you can immediately add, remove, or rearrange panels afterward:

| Template Button | Key | Starting Arrangement |
| :--- | :--- | :--- |
| **`1×1`** | `single` | Single full-width panel. |
| **`1×2`** | `side_by_side` | Two panels side-by-side on Row 1. |
| **`2×1`** | `stacked` | Two panels stacked vertically across Row 1 and Row 2. |
| **`1 + 2 Zoom`** | `overview_zoom_2` | Wide overview panel on Row 1 (`height 1.15`) + two zoomed panels on Row 2 (`height 1.0`), pre-configured with `Pts ± √N` errorbars, dotted fit backgrounds, and peak lines. |
| **`2×2`** | `grid_2x2` | Four panels in a 2-row × 2-column grid. |
| **`Auto Multiples`** | `small_multiples` | Automatically stacks one subplot per run sharing the horizontal X axis (ideal for comparing average waveforms across a temperature sweep without overlap). |

> **Tip:** Clicking **`+ Panel (Same Row)`** or **`+ Panel (New Row)`** from `Auto Multiples` seamlessly converts the figure into a custom Dynamic Grid.

### Interactive Dynamic Grid Composer

Beneath the quick templates sits the **Dynamic Grid Composer** (backed by Matplotlib's nested `GridSpec` / `GridSpecFromSubplotSpec`, so each row can have a *different* number of columns!):

- **`+ Panel (Same Row)`**: clones the currently selected panel and places the new panel beside it in the same row.
- **`+ Panel (New Row)`**: clones the currently selected panel and appends it on a brand-new row underneath.
- **Row cards (`Row 1`, `Row 2`, …)**:
  - Each row shows all panels belonging to that row, with visual widths proportional to each panel's **`Width wt`**.
  - When you have 2 or more rows, each row displays a **`Height`** weight box (default `1.0`). For example, setting Row 1 to `1.5` and Row 2 to `1.0` gives the top overview 60% of the vertical height and the bottom row 40%.
- **Panel chips (`P1`, `P2`, …)** inside each row:
  - **Click the panel name** to select it as the active panel (highlighted in blue). The **`Series`**, **`Axes`**, **`Panel Data & Title`**, and **`Notes`** controls all edit the currently selected panel.
  - **`←` / `→`**: reorder the panel earlier or later in the sequence (annotations automatically travel with their panel!).
  - **`↑R` / `↓R`**: move the panel up to the previous row or down to the next/new row.
  - **`Dup`**: duplicate this panel in place on the same row.
  - **`×`**: delete this panel (disabled when only 1 panel remains; annotations attached to the removed panel are cleanly discarded and remaining panel indices are remapped).
- **`Figure super-title (optional, supports $LaTeX$)`**: centered figure-wide heading above all rows (e.g., `CsI(Tl) + SiPM Temperature Characterization ($-40\,^\circ\mathrm{C}$ to $+20\,^\circ\mathrm{C}$)`).

### Panel Data & Title (Active Panel)

- **Panel kind**:
  - **`Overlay / Spectrum / Wfm`**: histograms, fit curves, and/or waveforms overlaid on the same axes.
  - **`XY Trend / Scatter`**: per-run scatter/line plots with X/Y error bars from tables, fit collections, calibrations, or light yield results.
- **`Width wt`**: relative horizontal width weight of the active panel within its row (e.g. set Panel 1 to `2.0` and Panel 2 to `1.0` on the same row for a 2:1 split).
- **`Panel N source variable(s)`**: pick which connected Output variables appear in *this* panel (empty = all connected Output variables).
- **`Filter specific run(s) (empty = all)`**: restrict this panel to one or more runs (great for showing all runs in Panel 1 and zooming into a single reference run in Panel 2).
- **`Panel N title (supports $LaTeX$)`**: per-panel title supporting full Matplotlib mathtext (e.g., `$59.5\ \mathrm{keV}$ photopeak`).

---

## 4. Tab 2: Series — Data Display, Units & Legends

The **`Series`** tab edits how data is rendered inside the currently selected panel. Controls are **contextual** — Figure Studio only shows options that apply to the data types actually active in that panel so you never see dead switches.

### When Panel Kind is `Overlay / Spectrum / Wfm`

- **Histogram controls** *(shown only when a `features` source is active)*:
  - **`Histogram metric`**: which feature column to bin (e.g., `area_vs`, `peak_amplitude_v`, `charge_c`).
  - **`Bins`**: number of bins (`10`–`5000`). If `X min` / `X max` are set in the **`Axes`** tab, bins automatically focus on that exact range!
  - **Histogram style**:
    - **`Filled`**: filled stepped histogram (great for overview spectra).
    - **`Step`**: clean outline step histogram (best for multi-run overlays).
    - **`Pts ± √N`**: bin centers plotted as markers with Poisson $\sqrt{N}$ error bars (classic nuclear/particle physics zoom style).
    - **`Bars`**: solid vertical bars.
- **Normalization** *(shown when `features`, `runs`, or `average_waveforms` are active)*:
  - **`Raw`**: raw counts (histograms) or raw voltage (waveforms). Fit curves automatically adapt to the plotted histogram's bin width!
  - **`Density`**: normalized to unit area ($\int y\,dx = 1$).
  - **`Peak = 1`**: normalized so each curve's maximum equals `1.0` (ideal for comparing pulse shapes across temperatures or bias voltages).
- **Fit switches** *(shown only when a `fit` or `fit_collection` source is active)*:
  - **`Dotted fit bg`**: draws the separable background component (linear or exponential background from `gaussian_linear` / `gaussian_exp` fits) as a dotted line underneath the peak.
  - **`Peak v-lines`**: draws a vertical line at each fitted peak center $\mu$.
  - **`Show σ signif.`**: appends the peak's statistical significance (e.g. `[14.2σ]`) to the fit legend entry.
- **Waveform switch** *(shown only when `runs` or `average_waveforms` are active)*:
  - **`±1σ wfm band`**: shades the $\pm 1\sigma$ spread band around each average waveform. Hidden automatically when no waveform source is selected in the panel.
- **Line width & Opacity**: controls stroke thickness (`0.4`–`5.0 pt`) and alpha transparency (`0.1`–`1.0`).

### When Panel Kind is `XY Trend / Scatter`

- **`X column`**: numeric column for the horizontal axis (Run Metadata columns such as `temperature_c`, `resistance_ohm`, `voltage_v`, or any numeric table/fit column). Rows are automatically sorted monotonically by X.
- **`Y series column(s)`**: one or more numeric series to plot. Matching `<col>_err` columns are automatically paired as error bars.
- **`Y error bars`** / **`X error bars`**: toggle vertical and horizontal error bars independently.
- **`Connect lines`**: connect consecutive sorted points with a line segment.
- **`Hollow alt. series`**: renders alternating series (`2nd`, `4th`, …) with hollow markers (`mfc="none"`) so overlapping datasets (e.g. $^{241}\text{Am}$ vs $^{22}\text{Na}$) remain visually distinct even in black-and-white print.
- **`Marker size [pt]`**: scatter marker size (`2.0`–`16.0 pt`).

### Axis Unit Scaling

Convert raw SI values on the fly **without modifying your underlying data or refitting**! All histograms, fit curves, peak centers $\mu$, error bars, and waveforms in the panel are scaled consistently together:

| Option Key | Display Label | Scale Factor | Unit Suffix |
| :--- | :--- | :--- | :--- |
| `native` | Native (×1) | `1` | *(unchanged)* |
| `mv_ns` | V·s → mV·ns (×10¹²) | `10¹²` | `mV·ns` |
| `nv_s` | V·s → nV·s (×10⁹) | `10⁹` | `nV·s` |
| `pc` | C → pC (×10¹²) | `10¹²` | `pC` |
| `fc` | C → fC (×10¹⁵) | `10¹⁵` | `fC` |
| `ns` | s → ns (×10⁹) | `10⁹` | `ns` |
| `us` | s → µs (×10⁶) | `10⁶` | `µs` |
| `ms` | s → ms (×10³) | `10³` | `ms` |
| `mv` | V → mV (×10³) | `10³` | `mV` |
| `custom` | Custom factor | *(user-defined)* | *(custom)* |

> **Important:** When you apply an axis unit conversion (e.g. `X unit conversion = V·s → mV·ns`), enter `X min` / `X max` and vertical line/band annotation values in the **converted display units** (e.g. `0` to `250` mV·ns, not `2.5e-10`).

### Legend Controls

- **`Position`**: `Best (auto inside)`, `Upper right`, `Upper left`, `Upper center`, `Lower right`, `Lower left`, `Outside right`, `Outside bottom`, or `Hidden`.
- **`Cols`**: number of legend columns (`1`–`6`).
- **`Legend label format`**: controls how each run/trace is named in the legend:
  - **`Auto`**: sensible default (run name, or variable + run for fits).
  - **`Run Name`**: exact run identifier.
  - **`Temperature (e.g. -40.2 °C)`**: automatically formats each run's temperature in °C! Resolves in order from:
    1. `temperature_c` in Run Metadata,
    2. `temperature_k` in Run Metadata (converted via $T_\text{C} = T_\text{K} - 273.15$),
    3. `resistance_ohm` in Run Metadata (inverted via standard IEC 60751 PT1000 Callendar–Van Dusen curve),
    4. `PT<value>` or `<value>Ohm` parsed directly from the run filename if metadata hasn't been converted yet!
  - **`Temperature number (-40.2)`**: compact numeric temperature without the `°C` suffix (clean for dense multi-curve legends or `Auto Multiples`).
  - **`PT & Voltage (PT842 51.2 V)`**: compact hardware label from metadata or filename.
  - **`Variable Name`**: labels traces by their PulseLab variable name instead of run name.

---

## 5. Tab 3: Axes — Limits, Log Scales & Shared Colorbar

### Per-Panel Axes & Limits

All axis settings below apply to the currently selected panel and operate in **converted display units**:
- **`X axis label`** / **`Y axis label`**: custom axis titles supporting full `$LaTeX$` math (e.g., `Area $[\mathrm{mV}\cdot\mathrm{ns}]$` or `Light Yield $[\mathrm{ph}/\mathrm{MeV}]$`). Leave blank for automatic labels with converted unit suffixes.
- **`X min` / `X max`** and **`Y min` / `Y max`**: leave blank for auto-ranging, or type explicit limits to zoom into a spectral peak or align Y scales across sibling panels.
  - For histograms, setting `X min` / `X max` also focuses the bin edges directly onto `[X min, X max]` so zoomed panels keep crisp resolution.
- **`Log X`** / **`Log Y`**: toggle logarithmic axis scaling.

### Continuous Colorbar (Shared Across the Figure)

Color curves, histograms, waveforms, or scatter points continuously by a physical metadata quantity (such as temperature) and attach a clean shared colorbar on the right edge of the figure:

- **`Color runs by metadata + show colorbar`**: master toggle.
- **`Color metadata column`**: `Auto (Temperature / Resistance)` or any numeric column from **Run Metadata** (including PT1000 auto-converted temperatures).
- **`Colormap`** (`FIGURE_COLORMAPS`):
  - `coolwarm` — **Coolwarm (Cold Blue → Hot Red)** *(default; ideal for cryogenic-to-room temperature sweeps)*
  - `coolwarm_r` — **Coolwarm Reversed (Hot Red → Cold Blue)**
  - `RdBu_r` — **RdBu Reversed (Blue → White → Red)**
  - `seismic` — **Seismic (Deep Blue → White → Deep Red)**
  - `viridis` — **Viridis (Perceptual)**
  - `plasma` — **Plasma (Perceptual)**
  - `cividis` — **Cividis (Colorblind-Safe)**
  - `Greys` — **Grayscale (Print)**
- **`Colorbar label`**: text alongside the colorbar (default `Temperature [°C]`, supports `$LaTeX$`).
- **`vmin` / `vcenter` / `vmax`**:
  - Leave blank for automatic min/max normalization.
  - Set **`vcenter`** (e.g. `0` for `0 °C`, with `vmin = -60` and `vmax = +25`) to switch automatically to Matplotlib's **`TwoSlopeNorm`**, placing the neutral white midpoint of diverging colormaps (`coolwarm`, `RdBu_r`, `seismic`) exactly at your chosen physical zero!

---

## 6. Tab 4: Style — Presets, Dimensions & Typography

The **`Style`** tab controls global publication aesthetics across the entire figure.

### Built-In Style Presets (`FIGURE_STYLE_PRESETS`)

Selecting a preset immediately updates dimensions, fonts, spines, ticks, grid, and DPI — and you can fine-tune any individual parameter afterward:

| Preset Key | Display Name | Default Size | Font & Math | Frame & Ticks | Default DPI |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `paper_serif` | **Paper Serif (Physics / LaTeX)** | `7.4 × 4.9 in` | Serif (`cm` Computer Modern) | Boxed 4-spine, ticks in, minor ticks ON, dashed grid | `300` |
| `aps_single` | **APS Single-Column (3.4 in)** | `3.4 × 2.65 in` | Serif (`stix`) | Boxed 4-spine, ticks in, minor ticks ON, dotted grid | `600` |
| `nature_sans` | **Clean Sans (Nature / Slides)** | `7.2 × 4.6 in` | Sans-Serif (`dejavusans`) | Open top/right spines, ticks out, minor ticks OFF | `300` |
| `thesis_wide` | **Thesis Wide (8.4 × 5.4 in)** | `8.4 × 5.4 in` | Serif (`cm` Computer Modern) | Boxed 4-spine, ticks in, minor ticks ON, dashed grid | `300` |

### Fine-Tuning Controls

- **`Width [in]`**, **`Height [in]`**, **`Export DPI`**: exact physical dimensions in inches (so `10 pt` text matches your LaTeX document 1:1 when included at `\includegraphics[width=\textwidth]{...}` without rescaling!) and default export resolution (`100`–`1200 DPI`).
- **Font family**: `Serif (LaTeX)`, `Sans-Serif`, or `Monospace`.
- **Font sizes**: independent **`Title [pt]`**, **`Axes [pt]`**, and **`Ticks [pt]`** inputs.
- **`Boxed 4-spine frame`**: toggle top & right axes spines + mirrored ticks.
- **`Minor ticks`**: toggle auto-spaced minor ticks on both axes.
- **`Ticks In` / `Ticks Out`** and **`Grid`** (`Dashed`, `Dotted`, `Solid`, `None`).

---

## 7. Tab 5: Notes — Reference Lines, Bands & Annotations

The **`Notes`** tab lets you layer reference lines, tolerance bands, per-point labels, and LaTeX callout boxes onto the currently selected panel. Every annotation is listed at the bottom with its panel badge (`P1`, `P2`, …) and a **`×`** button to remove it.

All six built-in annotation types (`ANNOTATION_RENDERERS`):

| Annotation Kind | UI Label | How to Configure |
| :--- | :--- | :--- |
| **`hline`** | Horizontal line (`y` or auto mean) | Put a Y value in **Value / Min / Center**, or leave it **blank** to draw an automatic horizontal line at the **mean** of all Y points in a Trend panel. |
| **`vline`** | Vertical line (`x`) | Put an X coordinate (in converted display units) in **Value / Min / Center** and an optional legend label. |
| **`hband`** | Horizontal band (`min/max` or `mean ± %`) | Three ways to use it: (1) enter both **Min** and **Max** (`val1`, `val2`) for an explicit `[y0, y1]` shaded band; (2) leave **Value** blank and enter a percentage in **Max / ±%** (e.g. `5`) to shade **`auto mean ± 5%`** automatically; (3) enter an explicit center + `±%` via the Python spec. |
| **`vband`** | Vertical shaded band (`x0, x1`) | Enter start `x0` in **Value / Min / Center** and end `x1` in **Max / ±%** (great for highlighting an integration gate or baseline window on a waveform). |
| **`point_labels`** | Per-point metadata labels | Annotates every point in a Trend panel with metadata tags (e.g., enter `resistance_ohm,voltage_v` in **Legend label / Text box / Metadata cols** to print `PT842` / `51.2 V` next to each data point, or `temperature_c` for `-40.2 °C`). |
| **`textbox`** | LaTeX text box | Enter any text or `$LaTeX$` expression in **Legend label / Text box / Metadata cols** and pick **Box corner** (`Upper left`, `Upper right`, `Lower left`, `Lower right`). |

> **Tip:** You can also choose a custom hex **`Color`** (e.g. `#111827`, `#c0392b`, `#2563eb`) for any line, band, label, or text box.

---

## 8. Exporting, Card Preview & Reproducibility

- **Direct Downloads** (top of Preview pane):
  - **`PNG 300 DPI`** / **`PNG 600 DPI`**: crisp high-resolution raster images ready for slides, Word/Docs, or journal submissions.
  - **`PDF (Vector)`**: lossless vector graphic ideal for `pdflatex` / Overleaf (`\includegraphics{...}`).
  - **`SVG (Vector)`**: editable vector graphic for Inkscape / Illustrator / web.
- **Output Card Preview**: keeping **`Display Figure Studio on Output card`** checked displays the rendered Matplotlib figure directly on the Output card in your workspace, and saves a lightweight compressed preview inside `.pulselab` project files.
- **Standalone Python Code (`</> Code & Export`)**: whenever an Output block has a Figure Studio specification configured, **`</> Code & Export`** automatically emits clean, self-contained code calling `pl.build_matplotlib_figure(figure_spec, data_sources, run_metadata=...)` and `pl.export_matplotlib_figure(...)` so anyone can reproduce or batch-script your exact figure outside the GUI.

---

## 9. Worked Paper Figure Recipes

### Recipe A — Full Gamma Spectrum + Two Photopeak Zooms (`1 + 2 Zoom`)
1. Connect your cut `features` variable and two `fit` variables (e.g. `fit_am241` and `fit_na22`) to an **Output** block and open **Figure Studio**.
2. In **`Layout`**, click the **`1 + 2 Zoom`** quick template (creates Row 1 with `P1`, Row 2 with `P2` and `P3`).
3. Select **`P1`** (Overview):
   - **`Series`**: `Histogram style = Filled`, `X unit conversion = V·s → mV·ns`.
   - **`Axes`**: enable **`Log Y`**, set `X label = Area $[\mathrm{mV}\cdot\mathrm{ns}]$`, `Y label = Counts`.
4. Select **`P2`** ($^{241}\text{Am}$ zoom):
   - **`Layout`**: set `source variable(s)` to `[feats, fit_am241]`, `title = $59.5\ \mathrm{keV}\ (^{241}\mathrm{Am})$`.
   - **`Series`**: `Pts ± √N`, **`Dotted fit bg`** ON, **`Peak v-lines`** ON, **`Show σ signif.`** ON, `X unit conversion = V·s → mV·ns`.
   - **`Axes`**: set `X min` / `X max` tightly around the peak (in `mV·ns`), **`Log Y`** OFF.
5. Repeat for **`P3`** ($^{22}\text{Na}$ $511\ \mathrm{keV}$ zoom), then click **`PDF (Vector)`**.

### Recipe B — Temperature-Colored Average Waveforms with Diverging Colorbar
1. Connect your `average_waveforms` collection to an **Output** block and open **Figure Studio**.
2. In **`Layout`**, start with **`1×1`** (overlaid) or **`Auto Multiples`** (stacked one subplot per temperature).
3. In **`Series`**:
   - Toggle **`Peak = 1`** to compare pulse decay times independent of gain, keep **`±1σ wfm band`** ON, set `X unit conversion = s → ns`, and set **`Legend label format = Temperature (e.g. -40.2 °C)`**.
4. In **`Axes`**:
   - Enable **`Color runs by metadata + show colorbar`**, set `Color metadata column = Auto (Temperature / Resistance)`, `Colormap = Coolwarm (Cold Blue → Hot Red)`, and enter `vcenter = 0` so `0 °C` sits right at neutral white.

### Recipe C — Light Yield vs Temperature with Global Mean ±5% Band
1. Connect your `light_yield_collection` (or `table`) to an **Output** block and open **Figure Studio**.
2. In **`Layout`**, choose **`XY Trend / Scatter`** for Panel 1.
3. In **`Series`**, set `X column = temperature_c`, pick your Y series (e.g. `ly__photons_per_mev`), keep **`Y error bars`** ON, and enable **`Hollow alt. series`** if overlaying two isotopes.
4. In **`Notes`**:
   - Add an **`hline`** with **Value** left blank (`auto mean`) and label `Global mean`.
   - Add an **`hband`** with **Value** left blank and **Max / ±%** set to `5` (`global ±5%`), color `#9ca3af`.
   - Optionally add **`point_labels`** with `resistance_ohm,voltage_v` to tag each measurement point.

---

## 10. Extending Figure Studio in Python

Because Figure Studio is built on five open registries in `pulselab.plotting`, you can register your own journal templates, unit conversions, GridSpec builders, panel renderers, or annotation layers in any Python script or plugin:

```python
import pulselab as pl

# 1. Register a custom journal style preset
pl.register_figure_style("nim_a", {
    "label": "NIM-A Single Column",
    "width_in": 3.54,
    "height_in": 2.7,
    "font_family": "serif",
    "dpi": 600,
})

# 2. Register a custom axis unit conversion
pl.register_axis_unit("uv_ns", label="V·s → µV·ns (×10¹⁵)", factor=1e15, unit="µV·ns")

# 3. Build a dynamic multi-panel GridSpec figure directly in Python
spec = pl.default_figure_spec(layout="dynamic_grid", style_preset="nim_a")
spec["layout_opts"] = {"row_ratios": [1.3, 1.0]}
spec["panels"] = [
    pl.default_panel_spec(row=0, width_ratio=1.0, title="Full Spectrum", log_y=True, x_unit="mv_ns"),
    pl.default_panel_spec(row=1, width_ratio=1.2, title="Zoom A", hist_style="errorbars", x_unit="mv_ns"),
    pl.default_panel_spec(row=1, width_ratio=0.8, title="Trend", panel_kind="trend"),
]
fig = pl.build_matplotlib_figure(spec, data_sources=..., run_metadata=...)
pl.export_matplotlib_figure(fig, "nim_a_figure.pdf")
```

See **[API Guide (`docs/API_GUIDE.md`)](API_GUIDE.md#paper-ready-matplotlib-figure-engine-pulselabplottingfigures)** for the complete signature reference of `register_figure_style`, `register_axis_unit`, `register_figure_layout`, `register_panel_renderer`, and `register_annotation_renderer`.
