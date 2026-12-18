"""Dash Mantine Components layout for PulseLab Studio (English UI)."""

from __future__ import annotations

import uuid
from pathlib import Path

import dash_mantine_components as dmc
import plotly.graph_objects as go
from dash import dcc, html


def empty_figure(message: str = "Load a run or click 'Load Demo Multi-Run Set' in Data & Runs.") -> go.Figure:
    """Return a clean placeholder Plotly figure with an instructional annotation."""
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font={"size": 14, "color": "#6c757d"},
    )
    fig.update_layout(
        template="plotly_white",
        xaxis={"visible": False},
        yaxis={"visible": False},
        height=420,
        margin={"l": 20, "r": 20, "t": 30, "b": 20},
    )
    return fig


def build_layout(default_data_dir: str | None = None) -> dmc.MantineProvider:
    """Construct the complete PulseLab Studio Mantine application layout."""
    initial_dir = default_data_dir or str(Path.cwd())
    initial_session = str(uuid.uuid4())

    header = dmc.AppShellHeader(
        dmc.Group(
            [
                dmc.Group(
                    [
                        dmc.Title("PulseLab Studio", order=3, c="blue.7"),
                        dmc.Text(
                            "Interactive Oscilloscope Analysis & Colab Notebook Generator",
                            size="sm",
                            c="dimmed",
                        ),
                    ],
                    gap="sm",
                ),
                dmc.Group(
                    [
                        dmc.Badge("0 runs loaded", id="header-runs-badge", color="gray", variant="light"),
                        dmc.Badge("No features", id="header-features-badge", color="gray", variant="light"),
                        dmc.Button(
                            "Export Colab (.ipynb)",
                            id="btn-quick-export-ipynb",
                            size="xs",
                            variant="filled",
                            color="blue",
                        ),
                    ],
                    gap="xs",
                ),
            ],
            justify="space-between",
            align="center",
            h="100%",
            px="md",
        )
    )

    # ------------------------------------------------------------------
    # Tab 1: Data & Runs
    # ------------------------------------------------------------------
    tab_data = dmc.TabsPanel(
        value="tab-data",
        pt="md",
        children=dmc.Stack(
            [
                dmc.Grid(
                    gap="md",
                    children=[
                        dmc.GridCol(
                            span={"base": 12, "md": 6},
                            children=dmc.Paper(
                                withBorder=True,
                                p="md",
                                radius="md",
                                children=dmc.Stack(
                                    [
                                        dmc.Title("Load Folder or Local Files", order=5),
                                        dmc.Text(
                                            "Scan a local folder for supported oscilloscope exports (via ParserRegistry) "
                                            "or PulseLab (.npz) caches, load the whole folder for multi-run "
                                            "comparison, or start instantly with the synthetic demo dataset.",
                                            size="xs",
                                            c="dimmed",
                                        ),
                                        dmc.TextInput(
                                            id="input-folder-path",
                                            label="Local folder path",
                                            value=initial_dir,
                                            placeholder="/path/to/oscilloscope_runs",
                                        ),
                                        dmc.Group(
                                            [
                                                dmc.TextInput(
                                                    id="input-folder-pattern",
                                                    label="Glob pattern",
                                                    value="*",
                                                    style={"flex": 1},
                                                ),
                                                dmc.NumberInput(
                                                    id="input-max-acquisitions",
                                                    label="Max acquisitions (optional)",
                                                    placeholder="All",
                                                    min=1,
                                                    step=500,
                                                    style={"flex": 1},
                                                ),
                                                dmc.Switch(
                                                    id="switch-folder-recursive",
                                                    label="Recursive",
                                                    checked=False,
                                                    mt="lg",
                                                ),
                                            ],
                                            align="end",
                                        ),
                                        dmc.Group(
                                            [
                                                dmc.Button("Scan Folder", id="btn-scan-folder", variant="light"),
                                                dmc.Button(
                                                    "Load Entire Folder",
                                                    id="btn-load-folder",
                                                    color="blue",
                                                ),
                                                dmc.Button(
                                                    "Load Demo Multi-Run Set",
                                                    id="btn-load-demo",
                                                    color="teal",
                                                    variant="light",
                                                ),
                                                dmc.Button(
                                                    "Clear All",
                                                    id="btn-clear-runs",
                                                    color="red",
                                                    variant="subtle",
                                                ),
                                            ],
                                            gap="xs",
                                        ),
                                        dmc.Divider(label="Single File Inspection & Loading", labelPosition="left"),
                                        dmc.Select(
                                            id="select-discovered-file",
                                            label="Discovered file",
                                            placeholder="Click 'Scan Folder' to list files",
                                            data=[],
                                            searchable=True,
                                        ),
                                        dmc.Group(
                                            [
                                                dmc.TextInput(
                                                    id="input-custom-run-name",
                                                    label="Custom run name (optional)",
                                                    placeholder="Defaults to filename stem",
                                                    style={"flex": 1},
                                                ),
                                                dmc.Button(
                                                    "Inspect Metadata",
                                                    id="btn-inspect-meta",
                                                    variant="outline",
                                                ),
                                                dmc.Button(
                                                    "Load File",
                                                    id="btn-load-single",
                                                    color="blue",
                                                ),
                                            ],
                                            align="end",
                                        ),
                                    ],
                                    gap="sm",
                                ),
                            ),
                        ),
                        dmc.GridCol(
                            span={"base": 12, "md": 6},
                            children=dmc.Stack(
                                [
                                    html.Div(id="data-status-alert"),
                                    dmc.Paper(
                                        withBorder=True,
                                        p="md",
                                        radius="md",
                                        children=dmc.Stack(
                                            [
                                                dmc.Title("Metadata Inspector", order=5),
                                                dmc.Code(
                                                    "Select a file and click 'Inspect Metadata' to preview "
                                                    "sampling rate, record length, acquisitions, and impedance "
                                                    "without loading waveforms into RAM.",
                                                    id="metadata-preview-code",
                                                    block=True,
                                                ),
                                            ],
                                            gap="xs",
                                        ),
                                    ),
                                    dmc.Paper(
                                        withBorder=True,
                                        p="md",
                                        radius="md",
                                        children=dmc.Stack(
                                            [
                                                dmc.Title("Manage Loaded Runs & Binary .npz Cache", order=5),
                                                dmc.Group(
                                                    [
                                                        dmc.Select(
                                                            id="select-manage-run",
                                                            label="Select run",
                                                            data=[],
                                                            style={"flex": 1},
                                                        ),
                                                        dmc.TextInput(
                                                            id="input-cache-dir",
                                                            label="Cache output folder",
                                                            value=str(Path(initial_dir) / "cache"),
                                                            style={"flex": 1},
                                                        ),
                                                    ],
                                                    align="end",
                                                ),
                                                dmc.Group(
                                                    [
                                                        dmc.Button(
                                                            "Save .npz Cache",
                                                            id="btn-save-cache",
                                                            variant="light",
                                                        ),
                                                        dmc.Button(
                                                            "Remove Run",
                                                            id="btn-remove-run",
                                                            color="red",
                                                            variant="outline",
                                                        ),
                                                    ],
                                                    gap="xs",
                                                ),
                                            ],
                                            gap="xs",
                                        ),
                                    ),
                                ],
                                gap="md",
                            ),
                        ),
                    ],
                ),
                dmc.Paper(
                    withBorder=True,
                    p="md",
                    radius="md",
                    children=dmc.Stack(
                        [
                            dmc.Title("Loaded Runs", order=5),
                            html.Div(id="loaded-runs-table"),
                        ],
                        gap="xs",
                    ),
                ),
            ],
            gap="md",
        ),
    )

    # ------------------------------------------------------------------
    # Tab 2: Waveforms & Pre-Processing
    # ------------------------------------------------------------------
    tab_waveforms = dmc.TabsPanel(
        value="tab-waveforms",
        pt="md",
        children=dmc.Grid(
            gap="md",
            children=[
                dmc.GridCol(
                    span={"base": 12, "md": 4},
                    children=dmc.Paper(
                        withBorder=True,
                        p="md",
                        radius="md",
                        children=dmc.Stack(
                            [
                                dmc.Title("Shared Pre-Processing Pipeline", order=5),
                                dmc.Switch(
                                    id="switch-invert-polarity",
                                    label="Invert polarity (V -> -V)",
                                    checked=False,
                                ),
                                dmc.Switch(
                                    id="switch-subtract-baseline",
                                    label="Subtract pre-trigger baseline",
                                    checked=True,
                                ),
                                dmc.Group(
                                    [
                                        dmc.NumberInput(
                                            id="input-bl-start-ns",
                                            label="Baseline start [ns]",
                                            value=-140.0,
                                            step=5.0,
                                            decimalScale=2,
                                            style={"flex": 1},
                                        ),
                                        dmc.NumberInput(
                                            id="input-bl-end-ns",
                                            label="Baseline end [ns]",
                                            value=-20.0,
                                            step=5.0,
                                            decimalScale=2,
                                            style={"flex": 1},
                                        ),
                                    ]
                                ),
                                dmc.Select(
                                    id="select-bl-method",
                                    label="Baseline estimator",
                                    value="median",
                                    data=[
                                        {"value": "median", "label": "Median (robust to dark pulses)"},
                                        {"value": "mean", "label": "Mean"},
                                    ],
                                ),
                                dmc.Divider(),
                                dmc.Group(
                                    [
                                        dmc.Select(
                                            id="select-filter-type",
                                            label="Smoothing filter",
                                            value="none",
                                            data=[
                                                {"value": "none", "label": "None"},
                                                {"value": "moving_average", "label": "Moving average (samples)"},
                                                {"value": "lowpass", "label": "Butterworth low-pass (MHz)"},
                                                {"value": "savgol", "label": "Savitzky-Golay (odd samples)"},
                                            ],
                                            style={"flex": 1.3},
                                        ),
                                        dmc.NumberInput(
                                            id="input-filter-param",
                                            label="Param",
                                            value=5.0,
                                            min=1.0,
                                            step=1.0,
                                            decimalScale=2,
                                            style={"flex": 0.7},
                                        ),
                                    ]
                                ),
                                dmc.Select(
                                    id="select-align-method",
                                    label="Time alignment",
                                    value="none",
                                    data=[
                                        {"value": "none", "label": "None"},
                                        {"value": "peak", "label": "Align on peak"},
                                        {"value": "leading_edge", "label": "Align on 50% leading edge"},
                                    ],
                                ),
                                dmc.Group(
                                    [
                                        dmc.NumberInput(
                                            id="input-sat-min-v",
                                            label="Min V cut (optional)",
                                            placeholder="None",
                                            decimalScale=4,
                                            style={"flex": 1},
                                        ),
                                        dmc.NumberInput(
                                            id="input-sat-max-v",
                                            label="Max V cut (optional)",
                                            placeholder="None",
                                            decimalScale=4,
                                            style={"flex": 1},
                                        ),
                                    ]
                                ),
                                dmc.Button(
                                    "Apply Pre-Processing to All Runs",
                                    id="btn-apply-preprocessing",
                                    color="blue",
                                    fullWidth=True,
                                ),
                                html.Div(id="preprocessing-status-alert"),
                            ],
                            gap="xs",
                        ),
                    ),
                ),
                dmc.GridCol(
                    span={"base": 12, "md": 8},
                    children=dmc.Paper(
                        withBorder=True,
                        p="md",
                        radius="md",
                        children=dmc.Stack(
                            [
                                dmc.Group(
                                    [
                                        dmc.SegmentedControl(
                                            id="wfm-view-mode",
                                            value="overlay",
                                            data=[
                                                {"value": "overlay", "label": "Overlay"},
                                                {"value": "average", "label": "Average"},
                                                {"value": "multi_average", "label": "Multi-Run Avg"},
                                                {"value": "persistence", "label": "Persistence"},
                                            ],
                                        ),
                                        dmc.Select(
                                            id="select-wfm-run",
                                            placeholder="Select run",
                                            data=[],
                                            style={"minWidth": "180px"},
                                        ),
                                        dmc.NumberInput(
                                            id="input-max-traces",
                                            value=25,
                                            min=1,
                                            max=200,
                                            step=5,
                                            style={"width": "90px"},
                                        ),
                                        dmc.Select(
                                            id="select-time-unit",
                                            value="ns",
                                            data=["ns", "us", "s"],
                                            style={"width": "80px"},
                                        ),
                                    ],
                                    justify="space-between",
                                    wrap="wrap",
                                ),
                                dmc.Group(
                                    [
                                        dmc.Switch(
                                            id="switch-show-gates",
                                            label="Show baseline & integration gates",
                                            checked=True,
                                        ),
                                        dmc.Switch(
                                            id="switch-norm-peak",
                                            label="Normalize peak (Multi-Run Avg)",
                                            checked=False,
                                        ),
                                    ]
                                ),
                                dcc.Graph(
                                    id="graph-waveforms",
                                    figure=empty_figure(),
                                    style={"height": "520px"},
                                ),
                            ],
                            gap="sm",
                        ),
                    ),
                ),
            ],
        ),
    )

    # ------------------------------------------------------------------
    # Tab 3: Distributions & Selection
    # ------------------------------------------------------------------
    tab_distributions = dmc.TabsPanel(
        value="tab-distributions",
        pt="md",
        children=dmc.Stack(
            [
                dmc.Paper(
                    withBorder=True,
                    p="md",
                    radius="md",
                    children=dmc.Stack(
                        [
                            dmc.Title("Feature Extraction Settings", order=5),
                            dmc.SimpleGrid(
                                cols={"base": 2, "sm": 4, "lg": 6},
                                spacing="xs",
                                children=[
                                    dmc.NumberInput(
                                        id="input-peak-start-ns",
                                        label="Peak start [ns]",
                                        value=-10.0,
                                        decimalScale=2,
                                    ),
                                    dmc.NumberInput(
                                        id="input-peak-end-ns",
                                        label="Peak end [ns]",
                                        value=80.0,
                                        decimalScale=2,
                                    ),
                                    dmc.NumberInput(
                                        id="input-gate-start-ns",
                                        label="Gate start [ns]",
                                        value=-10.0,
                                        decimalScale=2,
                                    ),
                                    dmc.NumberInput(
                                        id="input-gate-end-ns",
                                        label="Gate end [ns]",
                                        value=200.0,
                                        decimalScale=2,
                                    ),
                                    dmc.Select(
                                        id="select-feat-polarity",
                                        label="Polarity",
                                        value="positive",
                                        data=["positive", "negative"],
                                    ),
                                    dmc.Select(
                                        id="select-int-method",
                                        label="Integration",
                                        value="trapezoid",
                                        data=["trapezoid", "sum"],
                                    ),
                                    dmc.NumberInput(
                                        id="input-impedance-ohm",
                                        label="Impedance [Ω]",
                                        placeholder="From header",
                                        decimalScale=2,
                                    ),
                                    dmc.NumberInput(
                                        id="input-tot-threshold-v",
                                        label="ToT threshold [V]",
                                        placeholder="Optional",
                                        decimalScale=5,
                                    ),
                                    dmc.Switch(
                                        id="switch-include-timing",
                                        label="Include Rise Time & FWHM",
                                        checked=False,
                                        mt="lg",
                                    ),
                                ],
                            ),
                            dmc.Group(
                                [
                                    dmc.Button(
                                        "Extract Features for All Runs",
                                        id="btn-extract-features",
                                        color="blue",
                                    ),
                                    dmc.Button(
                                        "Export Features CSV",
                                        id="btn-export-features-csv",
                                        variant="light",
                                    ),
                                ]
                            ),
                            html.Div(id="features-status-alert"),
                            html.Div(id="features-summary-table"),
                        ],
                        gap="xs",
                    ),
                ),
                dmc.Grid(
                    gap="md",
                    children=[
                        dmc.GridCol(
                            span={"base": 12, "lg": 6},
                            children=dmc.Paper(
                                withBorder=True,
                                p="md",
                                radius="md",
                                children=dmc.Stack(
                                    [
                                        dmc.Group(
                                            [
                                                dmc.Title("1D Histograms", order=5),
                                                dmc.Button(
                                                    "Pin to Notebook",
                                                    id="btn-pin-hist",
                                                    size="xs",
                                                    variant="light",
                                                ),
                                            ],
                                            justify="space-between",
                                        ),
                                        dmc.SegmentedControl(
                                            id="dist-mode",
                                            value="multi_hist",
                                            data=[
                                                {"value": "multi_hist", "label": "Multi-Run Overlay"},
                                                {"value": "single_hist", "label": "Single Run"},
                                                {"value": "separate_hist", "label": "Side-by-Side Metrics"},
                                            ],
                                        ),
                                        dmc.Group(
                                            [
                                                dmc.Select(
                                                    id="select-dist-run",
                                                    label="Run",
                                                    data=[],
                                                    style={"flex": 1},
                                                ),
                                                dmc.Select(
                                                    id="select-dist-metric",
                                                    label="Metric",
                                                    value="area_vs",
                                                    data=["area_vs", "peak_amplitude_v", "charge_c"],
                                                    style={"flex": 1},
                                                ),
                                                dmc.NumberInput(
                                                    id="input-hist-bins",
                                                    label="Bins",
                                                    value=100,
                                                    min=10,
                                                    max=500,
                                                    step=10,
                                                    style={"width": "90px"},
                                                ),
                                            ]
                                        ),
                                        dmc.MultiSelect(
                                            id="multiselect-dist-metrics",
                                            label="Metrics for side-by-side mode",
                                            value=["peak_amplitude_v", "area_vs"],
                                            data=["peak_amplitude_v", "area_vs", "charge_c", "peak_time_s"],
                                        ),
                                        dmc.Group(
                                            [
                                                dmc.Switch(id="switch-log-y", label="Log Y", checked=False),
                                                dmc.Switch(
                                                    id="switch-norm-area",
                                                    label="Normalize area (Multi-Run)",
                                                    checked=True,
                                                ),
                                            ]
                                        ),
                                        dcc.Graph(
                                            id="graph-histogram",
                                            figure=empty_figure("Extract features to inspect histograms."),
                                            style={"height": "420px"},
                                        ),
                                    ],
                                    gap="xs",
                                ),
                            ),
                        ),
                        dmc.GridCol(
                            span={"base": 12, "lg": 6},
                            children=dmc.Paper(
                                withBorder=True,
                                p="md",
                                radius="md",
                                children=dmc.Stack(
                                    [
                                        dmc.Group(
                                            [
                                                dmc.Title("2D Correlation & Interactive Cuts", order=5),
                                                dmc.Button(
                                                    "Pin to Notebook",
                                                    id="btn-pin-scatter",
                                                    size="xs",
                                                    variant="light",
                                                ),
                                            ],
                                            justify="space-between",
                                        ),
                                        dmc.SegmentedControl(
                                            id="scatter-mode",
                                            value="multi_scatter",
                                            data=[
                                                {"value": "multi_scatter", "label": "Multi-Run Scatter"},
                                                {"value": "single_scatter", "label": "Single Scatter"},
                                                {"value": "density", "label": "2D Density"},
                                            ],
                                        ),
                                        dmc.Group(
                                            [
                                                dmc.Select(
                                                    id="select-scatter-x",
                                                    label="X metric",
                                                    value="peak_amplitude_v",
                                                    data=["peak_amplitude_v", "area_vs", "charge_c"],
                                                    style={"flex": 1},
                                                ),
                                                dmc.Select(
                                                    id="select-scatter-y",
                                                    label="Y metric",
                                                    value="area_vs",
                                                    data=["area_vs", "peak_amplitude_v", "charge_c"],
                                                    style={"flex": 1},
                                                ),
                                            ]
                                        ),
                                        dcc.Graph(
                                            id="graph-scatter",
                                            figure=empty_figure("Extract features to inspect 2D correlations."),
                                            config={"modeBarButtonsToAdd": ["select2d"]},
                                            style={"height": "360px"},
                                        ),
                                        dmc.Divider(label="Selection Cut (drag Box Select on plot or type bounds)", labelPosition="left"),
                                        dmc.SimpleGrid(
                                            cols={"base": 2, "sm": 5},
                                            spacing="xs",
                                            children=[
                                                dmc.Select(id="select-cut-run", label="Target run", data=[]),
                                                dmc.TextInput(id="input-cut-xmin", label="X min", placeholder="e.g. 0.01"),
                                                dmc.TextInput(id="input-cut-xmax", label="X max", placeholder="e.g. 0.10"),
                                                dmc.TextInput(id="input-cut-ymin", label="Y min", placeholder="Optional"),
                                                dmc.TextInput(id="input-cut-ymax", label="Y max", placeholder="Optional"),
                                            ],
                                        ),
                                        dmc.Group(
                                            [
                                                dmc.Button("Apply Cut Mask", id="btn-apply-cut", size="xs", color="orange"),
                                                dmc.Button("Reset Mask", id="btn-reset-cut", size="xs", variant="outline"),
                                            ]
                                        ),
                                        html.Div(id="cut-status-alert"),
                                    ],
                                    gap="xs",
                                ),
                            ),
                        ),
                    ],
                ),
            ],
            gap="md",
        ),
    )

    # ------------------------------------------------------------------
    # Tab 4: Fitting & Light Yield
    # ------------------------------------------------------------------
    tab_fitting = dmc.TabsPanel(
        value="tab-fitting",
        pt="md",
        children=dmc.Stack(
            [
                # Panel A: General & Custom Fitting
                dmc.Paper(
                    withBorder=True,
                    p="md",
                    radius="md",
                    children=dmc.Grid(
                        gap="md",
                        children=[
                            dmc.GridCol(
                                span={"base": 12, "md": 4},
                                children=dmc.Stack(
                                    [
                                        dmc.Title("Curve & Arbitrary Function Fitting", order=5),
                                        dmc.Select(id="select-fit-run", label="Run", data=[]),
                                        dmc.SegmentedControl(
                                            id="select-fit-target",
                                            value="histogram",
                                            data=[
                                                {"value": "histogram", "label": "Feature Histogram"},
                                                {"value": "average_waveform", "label": "Average Waveform"},
                                            ],
                                        ),
                                        dmc.Group(
                                            [
                                                dmc.Select(
                                                    id="select-fit-metric",
                                                    label="Histogram metric",
                                                    value="area_vs",
                                                    data=["area_vs", "peak_amplitude_v", "charge_c"],
                                                    style={"flex": 1},
                                                ),
                                                dmc.NumberInput(
                                                    id="input-fit-bins",
                                                    label="Bins",
                                                    value=120,
                                                    min=10,
                                                    max=400,
                                                    style={"width": "90px"},
                                                ),
                                            ]
                                        ),
                                        dmc.Select(
                                            id="select-fit-model",
                                            label="Model",
                                            value="gaussian",
                                            data=[
                                                {"value": "gaussian", "label": "Gaussian peak (histogram)"},
                                                {"value": "gaussian_linear", "label": "Gaussian + linear bg (histogram)"},
                                                {"value": "multi_gaussian", "label": "Multi-Gaussian finger (histogram)"},
                                                {"value": "exponential", "label": "Exponential decay (avg waveform)"},
                                                {"value": "double_exponential", "label": "Double exponential (avg waveform)"},
                                                {"value": "custom", "label": "Custom Python function"},
                                            ],
                                        ),
                                        dmc.Group(
                                            [
                                                dmc.TextInput(
                                                    id="input-fit-min",
                                                    label="Fit min (SI or ns for wfm)",
                                                    placeholder="Auto",
                                                    style={"flex": 1},
                                                ),
                                                dmc.TextInput(
                                                    id="input-fit-max",
                                                    label="Fit max (SI or ns for wfm)",
                                                    placeholder="Auto",
                                                    style={"flex": 1},
                                                ),
                                                dmc.NumberInput(
                                                    id="input-fit-npeaks",
                                                    label="Peaks",
                                                    value=4,
                                                    min=2,
                                                    max=12,
                                                    style={"width": "80px"},
                                                ),
                                            ]
                                        ),
                                        dmc.Textarea(
                                            id="textarea-custom-model",
                                            label="Custom model code (when 'Custom Python function' is selected)",
                                            value="def custom_model(x, amp, mean, sigma):\n    return amp * np.exp(-0.5 * ((x - mean) / sigma) ** 2)",
                                            minRows=3,
                                            autosize=True,
                                            styles={"input": {"fontFamily": "monospace", "fontSize": "12px"}},
                                        ),
                                        dmc.TextInput(
                                            id="input-fit-guess",
                                            label="Initial guess (optional: param=val, ...)",
                                            placeholder="e.g. amp=150, mean=2e-7, sigma=1e-8",
                                        ),
                                        dmc.Button("Run Fit", id="btn-run-fit", color="blue", fullWidth=True),
                                        html.Div(id="fit-status-alert"),
                                        dmc.Code("Fit summary will appear here.", id="fit-summary-code", block=True),
                                    ],
                                    gap="xs",
                                ),
                            ),
                            dmc.GridCol(
                                span={"base": 12, "md": 8},
                                children=dcc.Graph(
                                    id="graph-fit",
                                    figure=empty_figure("Configure a fit and click 'Run Fit'."),
                                    style={"height": "540px"},
                                ),
                            ),
                        ],
                    ),
                ),
                # Panel B: Single-Cell Calibration & Crystal Light Yield
                dmc.Grid(
                    gap="md",
                    children=[
                        dmc.GridCol(
                            span={"base": 12, "lg": 6},
                            children=dmc.Paper(
                                withBorder=True,
                                p="md",
                                radius="md",
                                children=dmc.Stack(
                                    [
                                        dmc.Title("1. SiPM Single-Cell (1 p.e.) Calibration", order=5),
                                        dmc.Group(
                                            [
                                                dmc.Select(id="select-spe-run", label="Single-cell run", data=[], style={"flex": 1}),
                                                dmc.TextInput(
                                                    id="input-calib-name",
                                                    label="Calibration name",
                                                    value="spe_50V",
                                                    style={"flex": 1},
                                                ),
                                            ]
                                        ),
                                        dmc.Group(
                                            [
                                                dmc.Select(
                                                    id="select-spe-mode",
                                                    label="Calibration method",
                                                    value="peaks_linear",
                                                    data=[
                                                        {"value": "peaks_linear", "label": "Finger peaks (linear fit)"},
                                                        {"value": "peaks_consecutive", "label": "Finger peaks (consecutive mean)"},
                                                        {"value": "feature_mean", "label": "Direct area mean"},
                                                        {"value": "gaussian_fit", "label": "Direct 1-cell Gaussian fit"},
                                                        {"value": "average_waveform_integral", "label": "Average waveform integral"},
                                                    ],
                                                    style={"flex": 1.3},
                                                ),
                                                dmc.Select(
                                                    id="select-spe-metric",
                                                    label="Metric",
                                                    value="area_vs",
                                                    data=["area_vs", "charge_c", "peak_amplitude_v"],
                                                    style={"flex": 0.7},
                                                ),
                                            ]
                                        ),
                                        dmc.Group(
                                            [
                                                dmc.NumberInput(id="input-spe-bins", label="Bins", value=120, min=20, max=400, style={"width": "90px"}),
                                                dmc.NumberInput(id="input-spe-npeaks", label="Peaks", value=4, min=2, max=10, style={"width": "85px"}),
                                                dmc.TextInput(
                                                    id="input-spe-centers",
                                                    label="Optional peak centers (comma-separated)",
                                                    placeholder="Auto-detect",
                                                    style={"flex": 1},
                                                ),
                                            ]
                                        ),
                                        dmc.Button("Calibrate Single Cell", id="btn-run-spe", color="teal"),
                                        html.Div(id="spe-status-alert"),
                                        dmc.Code("Single-cell calibration results will appear here.", id="spe-summary-code", block=True),
                                        dcc.Graph(
                                            id="graph-spe",
                                            figure=empty_figure("Run Single-Cell Calibration to inspect the finger fit."),
                                            style={"height": "380px"},
                                        ),
                                    ],
                                    gap="xs",
                                ),
                            ),
                        ),
                        dmc.GridCol(
                            span={"base": 12, "lg": 6},
                            children=dmc.Paper(
                                withBorder=True,
                                p="md",
                                radius="md",
                                children=dmc.Stack(
                                    [
                                        dmc.Title("2. Crystal Light Yield Characterization", order=5),
                                        dmc.Group(
                                            [
                                                dmc.Select(id="select-ly-run", label="Crystal run", data=[], style={"flex": 1}),
                                                dmc.Select(
                                                    id="select-ly-calib",
                                                    label="Saved 1 p.e. calibration",
                                                    placeholder="Run calibration first",
                                                    data=[],
                                                    style={"flex": 1},
                                                ),
                                            ]
                                        ),
                                        dmc.SimpleGrid(
                                            cols=4,
                                            spacing="xs",
                                            children=[
                                                dmc.NumberInput(
                                                    id="input-ly-energy-kev",
                                                    label="Gamma E [keV]",
                                                    value=511.0,
                                                    min=1.0,
                                                    decimalScale=1,
                                                ),
                                                dmc.NumberInput(
                                                    id="input-ly-pde",
                                                    label="SiPM PDE (0–1)",
                                                    placeholder="Optional",
                                                    min=0.01,
                                                    max=1.0,
                                                    step=0.05,
                                                    decimalScale=3,
                                                ),
                                                dmc.TextInput(id="input-ly-fit-min", label="Photopeak min", placeholder="Auto"),
                                                dmc.TextInput(id="input-ly-fit-max", label="Photopeak max", placeholder="Auto"),
                                            ],
                                        ),
                                        dmc.Switch(
                                            id="switch-ly-linear-bg",
                                            label="Include linear background under photopeak",
                                            checked=True,
                                        ),
                                        dmc.Group(
                                            [
                                                dmc.Button(
                                                    "Add 'photoelectrons' Column",
                                                    id="btn-add-pe-col",
                                                    variant="light",
                                                ),
                                                dmc.Button(
                                                    "Compute Light Yield",
                                                    id="btn-run-ly",
                                                    color="indigo",
                                                ),
                                            ]
                                        ),
                                        html.Div(id="ly-status-alert"),
                                        dmc.Code("Light yield results will appear here.", id="ly-summary-code", block=True),
                                        dcc.Graph(
                                            id="graph-ly",
                                            figure=empty_figure("Select a crystal run and saved 1 p.e. calibration."),
                                            style={"height": "380px"},
                                        ),
                                    ],
                                    gap="xs",
                                ),
                            ),
                        ),
                    ],
                ),
            ],
            gap="md",
        ),
    )

    # ------------------------------------------------------------------
    # Tab 5: Live Code & Colab Export
    # ------------------------------------------------------------------
    tab_code = dmc.TabsPanel(
        value="tab-code",
        pt="md",
        children=dmc.Grid(
            gap="md",
            children=[
                dmc.GridCol(
                    span={"base": 12, "md": 4},
                    children=dmc.Paper(
                        withBorder=True,
                        p="md",
                        radius="md",
                        children=dmc.Stack(
                            [
                                dmc.Title("Colab & Script Export Settings", order=5),
                                dmc.TextInput(
                                    id="input-proj-title",
                                    label="Notebook / Project title",
                                    value="PulseLab Multi-Run Analysis",
                                ),
                                dmc.Textarea(
                                    id="input-proj-desc",
                                    label="Description",
                                    value="Reproducible oscilloscope waveform analysis generated with PulseLab Studio.",
                                    minRows=2,
                                ),
                                dmc.Select(
                                    id="select-exec-mode",
                                    label="Execution mode",
                                    value="colab_drive",
                                    data=[
                                        {"value": "colab_drive", "label": "Google Colab + Google Drive"},
                                        {"value": "local", "label": "Local Python / Jupyter"},
                                    ],
                                ),
                                dmc.TextInput(
                                    id="input-colab-data-dir",
                                    label="Data folder path (Drive or local)",
                                    value="/content/drive/MyDrive/PulseLabData",
                                ),
                                dmc.TextInput(
                                    id="input-github-url",
                                    label="PulseLab GitHub repo URL",
                                    value="https://github.com/Pavarotty/PulseLab.git",
                                ),
                                dmc.Switch(
                                    id="switch-auto-install",
                                    label="Auto-install pulselab on Colab",
                                    checked=True,
                                ),
                                dmc.Switch(
                                    id="switch-mount-drive",
                                    label="Mount Google Drive on Colab",
                                    checked=True,
                                ),
                                dmc.Divider(),
                                dmc.Group(
                                    [
                                        dmc.Button("Sync Code from UI", id="btn-sync-code", variant="light"),
                                        dmc.Button("Clear Pinned Plots", id="btn-clear-pinned", variant="subtle", color="red"),
                                    ]
                                ),
                                dmc.Group(
                                    [
                                        dmc.Button("Download Colab (.ipynb)", id="btn-download-ipynb", color="blue"),
                                        dmc.Button("Download Script (.py)", id="btn-download-py", variant="outline"),
                                    ]
                                ),
                            ],
                            gap="xs",
                        ),
                    ),
                ),
                dmc.GridCol(
                    span={"base": 12, "md": 8},
                    children=dmc.Paper(
                        withBorder=True,
                        p="md",
                        radius="md",
                        children=dmc.Stack(
                            [
                                dmc.Group(
                                    [
                                        dmc.Title("Live Editable Python Code & Runner", order=5),
                                        dmc.Button("Run Code in Session", id="btn-run-code", color="teal"),
                                    ],
                                    justify="space-between",
                                ),
                                dmc.Text(
                                    "You can edit this code freely and execute it against your currently loaded "
                                    "`runs`, `corrected_runs`, and `features` session variables, or download "
                                    "the clean notebook directly for Google Colab.",
                                    size="xs",
                                    c="dimmed",
                                ),
                                dmc.Textarea(
                                    id="textarea-live-code",
                                    value="# Load data or click 'Sync Code from UI' to generate a clean PulseLab script.",
                                    minRows=16,
                                    maxRows=28,
                                    autosize=True,
                                    styles={"input": {"fontFamily": "monospace", "fontSize": "12px"}},
                                ),
                                html.Div(id="code-runner-status"),
                                dmc.Code("Runner stdout / errors will appear here.", id="code-runner-output", block=True),
                                html.Div(id="code-runner-figures"),
                            ],
                            gap="xs",
                        ),
                    ),
                ),
            ],
        ),
    )

    main = dmc.AppShellMain(
        dmc.Tabs(
            id="main-tabs",
            value="tab-data",
            children=[
                dmc.TabsList(
                    [
                        dmc.TabsTab("1. Data & Runs", value="tab-data"),
                        dmc.TabsTab("2. Waveforms & Pre-Processing", value="tab-waveforms"),
                        dmc.TabsTab("3. Distributions & Selection", value="tab-distributions"),
                        dmc.TabsTab("4. Fitting & Light Yield", value="tab-fitting"),
                        dmc.TabsTab("5. Live Code & Colab Export", value="tab-code"),
                    ]
                ),
                tab_data,
                tab_waveforms,
                tab_distributions,
                tab_fitting,
                tab_code,
            ],
        )
    )

    return dmc.MantineProvider(
        theme={"primaryColor": "blue"},
        children=[
            dcc.Store(id="session-id-store", data=initial_session),
            dcc.Store(id="workspace-rev-store", data={"rev": 0}),
            dcc.Download(id="download-ipynb"),
            dcc.Download(id="download-py"),
            dcc.Download(id="download-csv"),
            dmc.AppShell(
                header={"height": 58},
                padding="md",
                children=[header, main],
            ),
        ],
    )
