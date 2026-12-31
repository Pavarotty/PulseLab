# PulseLab Figure Composer (v1.2) — Complete User Guide

**Figure Composer** is the publication-grade Matplotlib figure builder integrated directly into PulseLab Studio's **Output** block. While standard Output charts use Plotly for fast interactive exploration (panning, hovering, inspecting outliers), Figure Composer lets you assemble multi-panel, journal-ready figures with LaTeX typography, exact physical dimensions, unit conversions, fit-focused zoom panels, full legend and manual color control, shared diverging colorbars, inline-editable annotations, and crisp vector export (`PDF`, `SVG`, or high-DPI `PNG`) — without writing a single line of boilerplate plotting code.

Everything you configure in Figure Composer is:
- **Saved inside `.pulselab` projects**, so reopening a project restores your exact multi-panel layout, axes, manual colors, legend entries, annotations, and preview.
- **Exported as clean, standalone Python code** in **`</> Code & Export`** (using `pl.build_matplotlib_figure(...)`), so collaborators or scripts can regenerate the exact same figure offline.
- **Backed by open, extensible registries** (`pulselab.plotting`), so custom layouts, journal styles, unit conversions, and plot layers can be registered without modifying PulseLab core.

---

## Table of Contents

1. [Launching & Workspace Anatomy](#1-launching--workspace-anatomy)
2. [How Data Reaches Figure Composer](#2-how-data-reaches-figure-composer)
3. [Tab 1: Layout — Dynamic GridSpec Composer & Analysis-Aware Run Filter](#3-tab-1-layout--dynamic-gridspec-composer--analysis-aware-run-filter)
4. [Tab 2: Series — Fit Data & Auto-Zoom, Units, Legends & Manual Colors](#4-tab-2-series--fit-data--auto-zoom-units-legends--manual-colors)
5. [Tab 3: Axes — Limits, Log Scales, Coloring Mode & Shared Colorbar](#5-tab-3-axes--limits-log-scales-coloring-mode--shared-colorbar)
6. [Tab 4: Style — Presets, Dimensions & Typography](#6-tab-4-style--presets-dimensions--typography)
7. [Tab 5: Notes — Inline-Editable Reference Lines, Bands & Annotations](#7-tab-5-notes--inline-editable-reference-lines-bands--annotations)
8. [Exporting, Card Preview & Reproducibility](#8-exporting-card-preview--reproducibility)
9. [Worked Paper Figure Recipes](#9-worked-paper-figure-recipes)
10. [Extending Figure Composer in Python](#10-extending-figure-composer-in-python)

---

## 1. Launching & Workspace Anatomy

1. Add an **Output** (`output_view`) block to your pipeline and select all variables you want available for the figure (for example: a `features` collection, one or more `fit` / `fit_collection` results, `average_waveforms`, `light_yield_collection`, or a `table`).
2. Click **`Figure Composer`** in the Output card header (or **`Open Figure Composer`** inside the block's **Settings** panel).
3. A large centered popup opens with two columns:
   - **Left column — Live Preview & Exports**:
     - Shows the live rendered Matplotlib figure on a white paper canvas. Every change you make in the right-hand controls immediately refreshes the preview.
     - Export buttons at the top-right: **`PNG 300 DPI`**, **`PNG 600 DPI`**, **`PDF (Vector)`**, and **`SVG (Vector)`**.
   - **Right column — Persistent Active Panel Bar, 5 Control Tabs & Footer**:
     - **Persistent Active Panel Bar** pinned above the tabs: shows clickable pills for every panel (`P1`, `P2`, `P3`, …) plus a quick **`+`** button. You can switch which panel you are editing from **any tab** (`Layout`, `Series`, `Axes`, `Style`, or `Notes`) without ever losing your place!
     - Five modular tabs: **`Layout`**, **`Series`**, **`Axes`**, **`Style`**, and **`Notes`**.
     - Footer controls:
       - **`Display Figure Composer on Output card`**: when ON, the Output card in the main workbench displays your Figure Composer image directly instead of the interactive Plotly chart. Toggle OFF at any time to switch back to the interactive Plotly view (your Figure Composer configuration is preserved either way).
       - **`Reset Spec`**: resets the Figure Composer configuration of this Output block back to a fresh default inferred from its current inputs.
       - **`Apply & Close`**: saves the latest preview onto the Output block and closes the modal.

---

## 2. How Data Reaches Figure Composer

Figure Composer can draw from **all variables currently connected to its parent Output block** (including pinned variables from other tabs). You do **not** need to put everything into a single panel:

- In a **single-panel figure**, leaving `Panel 1 source variable(s)` empty automatically plots all variables connected to the Output block.
- In a **multi-panel figure**, each panel has its own independent **`source variable(s)`** selector, **analysis-aware run filter**, **`panel kind`** (`Overlay / Spectrum / Wfm` vs `XY Trend / Scatter`), axes, unit scaling, legend, and manual series colors.
  - For instance, connect `feats_cut`, `fit_am241`, `fit_na22`, and `ly_vs_temp` to one Output block, then put the full spectrum in Panel 1, the $^{241}\text{Am}$ fit + data zoom in Panel 2, the $^{22}\text{Na}$ fit + data zoom in Panel 3, and the Light Yield trend in Panel 4!

Supported variable types:
| Variable Kind | Best Panel Kind | What Figure Composer Renders |
| :--- | :--- | :--- |
| `features` (`FeatureCollection`) | Overlay / Spectrum | 1D histograms (`Filled`, `Step`, `Pts ± √N`, `Bars`) with optional `Raw` / `Density` / `Peak = 1` normalization. |
| `fit` / `fit_collection` (`FitResult`) | Overlay / Spectrum or XY Trend | Smooth fit curves automatically scaled to match paired histograms, optional **fitted data points** (`Pts ± √N`, `Step`, or `Filled` directly from the fit's own bins), **auto-zoom around fit range**, dotted background component, vertical peak markers, and peak $\sigma$ significance in legends; in Trend mode, every fitted parameter + `±` uncertainty becomes a plottable Y column. |
| `average_waveforms` / `runs` | Overlay / Spectrum or Auto Multiples | Mean waveform curves with optional shaded **`±1σ wfm band`** (or SEM), peak/area normalization, and stacked small-multiples. |
| `calibration` / `calibration_collection` | XY Trend | Single-cell response (`single_cell_value ± err`) joined with Run Metadata. |
| `light_yield` / `light_yield_collection` | XY Trend | Photoelectrons, Light Yield (`pe/MeV`), and PDE-corrected `photons/MeV` with propagated error bars. |
| `table` (`DataFrame`) | XY Trend | Any custom columns produced by **Compute** or upstream **Output** blocks, joined with Run Metadata. |

---

## 3. Tab 1: Layout — Dynamic GridSpec Composer & Analysis-Aware Run Filter

The **`Layout`** tab controls how many panels your figure has, how they are arranged into rows and columns, spacing between panels, and which data each panel displays.

### Quick Templates

At the top of the tab, one-click **Quick Templates** seed a starting grid without ever locking you in — you can immediately add, remove, or rearrange panels afterward:

| Template Button | Key | Starting Arrangement |
| :--- | :--- | :--- |
| **`1×1`** | `single` | Single full-width panel. |
| **`1×2`** | `side_by_side` | Two panels side-by-side on Row 1. |
| **`2×1`** | `stacked` | Two panels stacked vertically across Row 1 and Row 2. |
| **`1 + 2 Zoom`** | `overview_zoom_2` | Wide overview panel on Row 1 (`height 1.15`) + two zoomed panels on Row 2 (`height 1.0`), pre-configured with fitted data errorbars, contextual auto-zoom, dotted fit backgrounds, and peak lines. |
| **`1 + 3 Zoom`** | `overview_zoom_3` | Wide overview panel on Row 1 (`height 1.15`) + three zoomed panels on Row 2 (`height 1.0`), pre-configured for multi-peak fit inspection. |
| **`2×2`** | `grid_2x2` | Four panels in a 2-row × 2-column grid. |
| **`Auto Multiples`** | `small_multiples` | Automatically stacks one subplot per run sharing the horizontal X axis (ideal for comparing average waveforms across a temperature sweep without overlap). |

> **Tip:** Clicking **`+ Panel (Same Row)`** or **`+ Panel (New Row)`** from `Auto Multiples` seamlessly converts the figure into a custom Dynamic Grid.

### Interactive Dynamic Grid Composer & Collision-Free Spacing

Beneath the quick templates sits the **Dynamic Grid Composer**, backed by a **unified flat Matplotlib `GridSpec` + `constrained_layout` engine** so heterogeneous rows (such as 1 wide overview panel above 3 zoom panels) accurately reserve space for upper X-axis labels, scientific offset text (`×10⁻⁸`), and lower panel titles without overlapping:

- **`+ Panel (Same Row)`**: clones the currently selected panel and places the new panel beside it in the same row.
- **`+ Panel (New Row)`**: clones the currently selected panel and appends it on a brand-new row underneath.
- **Row cards (`Row 1`, `Row 2`, …)**:
  - Each row shows all panels belonging to that row, with visual widths proportional to each panel's **`Width wt`**.
  - When you have 2 or more rows, each row displays a **`Height`** weight box (default `1.0`).
- **Panel chips (`P1`, `P2`, …)** inside each row:
  - Click the panel name (or use the persistent **Active Panel** bar at the top from any tab) to select it.
  - **`←` / `→`**: reorder the panel earlier or later in the sequence (annotations travel with their panel automatically).
  - **`↑R` / `↓R`**: move the panel up to the previous row or down to the next/new row.
  - **`Dup`**: duplicate this panel in place on the same row.
  - **`×`**: delete this panel (disabled when only 1 panel remains; annotations attached to the removed panel are removed and remaining panel indices are remapped).
- **`Row spacing (hspace)`** & **`Col spacing (wspace)`**: fine-tune vertical and horizontal breathing room between subplots (`0.00`–`0.60`, defaults `0.10` / `0.06`).
- **`Figure super-title (optional, supports $LaTeX$)`**: centered figure-wide heading above all rows.

### Panel Data, Analysis-Aware Run Filter & Title

- **Panel kind**: **`Overlay / Spectrum / Wfm`** vs **`XY Trend / Scatter`**.
- **`Width wt`**: relative horizontal width weight of the active panel within its row.
- **`Panel N source variable(s)`**: pick which connected Output variables appear in *this* panel (empty = all connected Output variables).
- **`Panel N run filter`** *(analysis-aware)*: dynamically populated from the actual runs present inside the panel's **selected variables** (reflecting `Merge Runs`, `Split Runs`, and filtered pipeline collections rather than stale raw filenames). Leave empty to plot all runs in the selected variables.
- **`Panel N title (supports $LaTeX$)`**: per-panel title supporting full Matplotlib mathtext (e.g., `$59.5\ \mathrm{keV}$ photopeak`).

---

## 4. Tab 2: Series — Fit Data & Auto-Zoom, Units, Legends & Manual Colors

The **`Series`** tab edits how data is rendered inside the currently selected panel. Controls are **contextual** — Figure Composer only shows options that apply to the data types actually active in that panel.

### When Panel Kind is `Overlay / Spectrum / Wfm`

- **Histogram controls** *(shown only when a `features` source is active)*:
  - **`Histogram metric`**: which feature column to bin (e.g., `area_vs`, `peak_amplitude_v`, `charge_c`).
  - **`Bins`**: number of bins (`10`–`50000`, step `1` arrows). Whenever `X min` / `X max` or **Auto-zoom to fit** is active, bins automatically focus on that exact zoomed window!
  - **Histogram style**: **`Filled`**, **`Step`**, **`Pts ± √N`**, or **`Bars`**.
- **Normalization** *(shown when `features`, `runs`, or `average_waveforms` are active)*:
  - **`Raw`**, **`Density`** ($\int y\,dx = 1$), or **`Peak = 1`**. Fit curves automatically adapt to the plotted histogram's bin width and normalization!
- **Fit Display & Auto-Zoom** *(shown only when a `fit` or `fit_collection` source is active)*:
  - **`Plot fitted data (fit's own bins)`** (`Off` | `Pts ± √N` | `Step` | `Filled`): draws the exact `x_fit` / `y_fit` data stored inside each `FitResult` directly underneath the fit curve. This means a zoom panel with **only a `fit` variable** immediately displays the fitted peak overlaid on its own data without needing to connect the full spectrum or manually compute axis limits!
  - **`Auto-zoom around fit range`** (`Full` | `Tight ±10%` | `Context ±35%` | `Wide ±75%`): automatically sets the X window around the panel's fit range(s) with the chosen margin, re-bins any overlaid `features` histogram inside that zoomed window, and auto-scales Y to the visible peak! Explicit manual `X min` / `X max` / `Y min` / `Y max` in the **`Axes`** tab always take precedence if entered.
  - **`Match spectrum runs to fits`** *(shown when both fits and spectra/waveforms are selected)*: restricts the overlaid spectra to only the run(s) covered by the panel's selected fit(s), preventing unrelated runs from cluttering a zoomed panel.
  - **`Dotted fit bg`**: draws separable linear/exponential backgrounds (`gaussian_linear` / `gaussian_exp`) as a dotted line.
  - **`Peak v-lines`**: draws a vertical line at each fitted peak center $\mu$.
  - **`Show σ signif.`**: appends the peak's statistical significance (e.g. `[14.2σ]`) to the fit legend entry.
- **Waveform switch** *(shown only when `runs` or `average_waveforms` are active)*:
  - **`±1σ wfm band`**: shades the $\pm 1\sigma$ spread band around each average waveform.
- **Line width & Opacity**: controls stroke thickness (`0.4`–`5.0 pt`) and alpha transparency (`0.1`–`1.0`).

### When Panel Kind is `XY Trend / Scatter`

- **`X column`** & **`Y series column(s)`**: numeric columns from Run Metadata or tables/fits/calibrations/light yield (automatically sorted monotonically by X, with matching `<col>_err` error bars).
- **`Y error bars`**, **`X error bars`**, **`Connect lines`**, **`Hollow alt. series`**, and **`Marker size [pt]`**.

### Axis Unit Scaling

Convert raw SI values on the fly **without modifying your underlying data or refitting**:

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

### Legend & Series Colors Manager

- **`Position`**: `Best (auto inside)`, `Upper right`, `Upper left`, `Upper center`, `Lower right`, `Lower left`, `Outside right`, `Outside bottom`, or `Hidden`.
- **`Cols`**: exact number of legend columns (`1`–`6`) honored in every panel and every legend position (including `Outside bottom` and `Auto Multiples`).
- **`Legend title (optional, $LaTeX$)`**: custom heading printed above the legend entries.
- **`Auto label format`**: `Auto`, `Run Name`, `Temperature (e.g. -40.2 °C)` (with automatic IEC 60751 PT1000 fallback from `resistance_ohm` or `PT<val>` run names), `Temperature number (-40.2)`, `PT & Voltage (PT842 51.2 V)`, or `Variable Name`.
- **Series Colors & Legend Entries**: lists every plotted series in the active panel (histograms, waveforms, fit curves, dotted backgrounds, fitted data points, and trend series) with full manual control:
  - **`↑` / `↓`**: reorder legend entries cleanly.
  - **`Leg` checkbox**: selectively include or omit individual entries from the legend (for example, hide `"background"` or keep only the main peak entries).
  - **Manual color picker**: pick any custom hex color (or quick swatch) for **any** individual series, overriding the global palette or colormap.
  - **Custom label input**: override the auto-generated legend label with custom text or `$LaTeX$` (leave blank to follow `Auto label format`).
  - **`Reset`**: restore default colors, labels, visibility, and order for the active panel.

---

## 5. Tab 3: Axes — Limits, Log Scales, Coloring Mode & Shared Colorbar

### Per-Panel Axes & Limits

All axis settings apply to the currently selected panel in **converted display units**:
- **`X axis label`** / **`Y axis label`**: custom axis titles supporting `$LaTeX$`.
- **`X min` / `X max`** and **`Y min` / `Y max`**: explicit limits (always override auto-ranging and Fit Auto-Zoom when filled).
- **`Log X`** / **`Log Y`**: toggle logarithmic scaling.

### Coloring & Shared Colorbar

- **Coloring Mode**:
  - **`Style Palette`**: uses the active style preset's distinct discrete color cycle.
  - **`Colormap Gradient`**: samples the chosen Matplotlib colormap continuously — mapped to a numeric metadata column (`Auto (Temperature / Resistance)` or any column in **Run Metadata**) when available, or evenly distributed across series order (`Series order (even gradient)`) so switching colormaps **always visibly recolors your series and fits** even without temperature metadata!
- **`Colormap`** (`FIGURE_COLORMAPS`):
  - `coolwarm` — **Coolwarm (Cold Blue → Hot Red)**
  - `coolwarm_r` — **Coolwarm Reversed (Hot Red → Cold Blue)**
  - `RdBu_r` — **RdBu Reversed (Blue → White → Red)**
  - `seismic` — **Seismic (Deep Blue → White → Deep Red)**
  - `viridis` — **Viridis (Perceptual)**
  - `plasma` — **Plasma (Perceptual)**
  - `cividis` — **Cividis (Colorblind-Safe)**
  - `Greys` — **Grayscale (Print)**
- **`Show shared colorbar`**: attaches a shared colorbar on the right edge of the figure whenever numeric metadata is mapped, with **`Colorbar label`** and optional **`vmin` / `vcenter` / `vmax`** (`vcenter` activates Matplotlib's `TwoSlopeNorm` for diverging colormaps).

---

## 6. Tab 4: Style — Presets, Dimensions & Typography

The **`Style`** tab controls global publication aesthetics across the entire figure.

### Built-In Style Presets (`FIGURE_STYLE_PRESETS`)

| Preset Key | Display Name | Default Size | Font & Math | Frame & Ticks | Default DPI |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `paper_serif` | **Paper Serif (Physics / LaTeX)** | `7.4 × 4.9 in` | Serif (`cm` Computer Modern) | Boxed 4-spine, ticks in, minor ticks ON, dashed grid | `300` |
| `aps_single` | **APS Single-Column (3.4 in)** | `3.4 × 2.65 in` | Serif (`stix`) | Boxed 4-spine, ticks in, minor ticks ON, dotted grid | `600` |
| `nature_sans` | **Clean Sans (Nature / Slides)** | `7.2 × 4.6 in` | Sans-Serif (`dejavusans`) | Open top/right spines, ticks out, minor ticks OFF | `300` |
| `thesis_wide` | **Thesis Wide (8.4 × 5.4 in)** | `8.4 × 5.4 in` | Serif (`cm` Computer Modern) | Boxed 4-spine, ticks in, minor ticks ON, dashed grid | `300` |

### Fine-Tuning Controls

- **`Width [in]`**, **`Height [in]`**, **`Export DPI`** (`100`–`1200 DPI`).
- **Font family**: `Serif (LaTeX)`, `Sans-Serif`, or `Monospace`, plus independent **`Title [pt]`**, **`Axes [pt]`**, and **`Ticks [pt]`**.
- **`Boxed 4-spine frame`**, **`Minor ticks`**, **`Ticks In` / `Ticks Out`**, and **`Grid`** (`Dashed`, `Dotted`, `Solid`, `None`).

---

## 7. Tab 5: Notes — Inline-Editable Reference Lines, Bands & Annotations

The **`Notes`** tab provides one-click quick-add buttons and **live inline-editable cards** so you can adjust coordinates, styles, colors, text, visibility, or target panel at any time without deleting and recreating annotations:

- **Quick-Add bar**: click **`+ H-Line`**, **`+ V-Line`**, **`+ H-Band`**, **`+ V-Band`**, **`+ Text Box`**, or **`+ Point Labels`** to append a ready-to-edit annotation card targeting the active panel.
- **Scope filter**: view **`Panel N`** annotations only, or **`All Panels`** at once.
- **Every annotation card** has an **enable/disable toggle**, **`Target panel`** selector (when multi-panel), **`Dup`** (duplicate), **`×`** (delete), and **tailored fields** for its type:

| Annotation Kind | Editable Fields |
| :--- | :--- |
| **`hline`** | `Fixed Y` vs `Auto Mean`, `Y value`, `Legend label`, `Color` picker, `Style` (`--`, `-`, `:`, `-.`), `Width`. |
| **`vline`** | `X value`, `Legend label`, `Color` picker, `Style`, `Width`. |
| **`hband`** | `Min / Max` (`Y min`, `Y max`) vs `Center ± %` (`Center Y`, `Half-width [%]`) vs `Mean ± %`, `Legend label`, `Color` picker, `Alpha`. |
| **`vband`** | `X min`, `X max`, `Legend label`, `Color` picker, `Alpha`. |
| **`point_labels`** | `Metadata columns` multi-select (from actual Run Metadata columns), `Font [pt]`, `dx [pt]`, `dy [pt]`, `Color` picker. |
| **`textbox`** | `Text ($LaTeX$)`, `Position` (`Upper left` / `Upper right` / `Lower left` / `Lower right` / `Custom X, Y` with optional `Data coords`), `Font [pt]`, `Color` picker, `Rounded background box` switch. |

---

## 8. Exporting, Card Preview & Reproducibility

- **Direct Downloads** (top of Preview pane): **`PNG 300 DPI`**, **`PNG 600 DPI`**, **`PDF (Vector)`**, and **`SVG (Vector)`**.
- **Output Card Preview & Sizing**: keeping **`Display Figure Composer on Output card`** checked displays the rendered Matplotlib figure directly on the Output card and embeds a lightweight preview in `.pulselab` project files. Inside the Output block's **Settings** panel (under **Figure Composer Card Display**), you can instantly switch card preview sizing between **`Fit Width`** (default — fills the entire card width and expands card height naturally so wide multi-panel figures remain crisp and readable), **`Fit Height`** (capped at `460px`), **`Compact`** (`300px`), and **`Actual`** (natural pixel width up to card width), plus toggle **`Span full canvas width (in 2-Col view)`**.
- **Standalone Python Code (`</> Code & Export`)**: emits clean, self-contained code calling `pl.build_matplotlib_figure(figure_spec, data_sources, run_metadata=...)` and `pl.export_matplotlib_figure(...)`.

---

## 9. Worked Paper Figure Recipes

### Recipe A — Full Gamma Spectrum + Three Photopeak Zooms (`1 + 3 Zoom`)
1. Connect your cut `features` variable and your `fit` variables (`fit_peak1`, `fit_peak2`, `fit_peak3`) to an **Output** block and open **Figure Composer**.
2. In **`Layout`**, click **`1 + 3 Zoom`** (creates Row 1 with `P1`, Row 2 with `P2`, `P3`, `P4` on a unified collision-free GridSpec).
3. On **`P1`** (Overview): choose `features` in `source variable(s)`, **`Series`** → `Filled`, `X unit = V·s → mV·ns`, **`Axes`** → `Log Y` ON.
4. Click **`P2`** directly in the persistent **Active Panel** bar at the top:
   - In **`Layout`**, select `[fit_peak1]` (or `[features, fit_peak1]`).
   - In **`Series`**, keep `Plot fitted data = Pts ± √N` and `Auto-zoom = Context ±35%` (plus `Match spectrum runs to fits` if `features` is included) — the zoomed peak + data render immediately with zero manual axis math!
   - Pick custom hex colors for the data points and fit curve right in **Series Colors & Legend Entries**, uncheck `"background"` from the legend if desired, and set `Cols = 1`.
5. Repeat for **`P3`** and **`P4`**, adjust **`Row spacing (hspace)`** if you want extra breathing room, and click **`PDF (Vector)`**.

### Recipe B — Temperature-Colored Average Waveforms with Diverging Colorbar
1. Connect `average_waveforms` to **Output** → **Figure Composer**.
2. Choose **`1×1`** (overlaid) or **`Auto Multiples`** (stacked per run).
3. In **`Series`**, toggle **`Peak = 1`**, keep **`±1σ wfm band`** ON, set `X unit = s → ns`, and `Auto label format = Temperature (e.g. -40.2 °C)`.
4. In **`Axes`**, switch Coloring Mode to **`Colormap Gradient`**, choose **`Coolwarm (Cold Blue → Hot Red)`**, turn **`Show shared colorbar`** ON, and set `vcenter = 0`.

### Recipe C — Light Yield vs Temperature with Inline-Editable Reference Band
1. Set Panel 1 to **`XY Trend / Scatter`**, `X column = temperature_c`, `Y series = ly__photons_per_mev`.
2. In **`Notes`**, click **`+ H-Line`** (defaults to `Auto Mean`), click **`+ H-Band`** (defaults to `Mean ± 5%`), and click **`+ Point Labels`** — edit every label, color, offset, and font size live right inside its card!

---

## 10. Extending Figure Composer in Python

Because Figure Composer is built on five open registries in `pulselab.plotting`, you can register your own journal templates, unit conversions, GridSpec builders, panel renderers, or annotation layers in any Python script or plugin:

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
spec["layout_opts"] = {"row_ratios": [1.3, 1.0], "hspace": 0.12, "wspace": 0.08}
spec["panels"] = [
    pl.default_panel_spec(row=0, width_ratio=1.0, title="Full Spectrum", log_y=True, x_unit="mv_ns"),
    pl.default_panel_spec(row=1, width_ratio=1.2, title="Zoom A", fit_data_style="errorbars", fit_zoom_mode="context", x_unit="mv_ns"),
    pl.default_panel_spec(row=1, width_ratio=0.8, title="Trend", panel_kind="trend"),
]
fig = pl.build_matplotlib_figure(spec, data_sources=..., run_metadata=...)
pl.export_matplotlib_figure(fig, "nim_a_figure.pdf")
```

See **[API Guide (`docs/API_GUIDE.md`)](API_GUIDE.md#paper-ready-matplotlib-figure-engine-pulselabplottingfigures)** for the complete signature reference of `register_figure_style`, `register_axis_unit`, `register_figure_layout`, `register_panel_renderer`, and `register_annotation_renderer`.
