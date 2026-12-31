"""Public exports for pulselab Plotly and Matplotlib visualizations."""

from pulselab.plotting.distributions import (
    plot_histogram,
    plot_metric_scatter,
    plot_multi_run_histograms,
    plot_multi_run_scatter,
    plot_separate_histograms,
    plot_single_cell_calibration,
    plot_xy_fit,
)
from pulselab.plotting.figures import (
    FIGURE_COMPOSER_VERSION,
    FIGURE_STUDIO_VERSION,
    build_matplotlib_figure,
    default_figure_spec,
    default_panel_spec,
    export_matplotlib_figure,
    figure_to_base64_data_uri,
    figure_to_bytes,
)
from pulselab.plotting.layers import (
    ANNOTATION_RENDERERS,
    PANEL_RENDERERS,
    describe_panel_series,
    register_annotation_renderer,
    register_panel_renderer,
)
from pulselab.plotting.layouts import (
    FIGURE_LAYOUT_REGISTRY,
    register_figure_layout,
)
from pulselab.plotting.styles import (
    AXIS_UNIT_CONVERSIONS,
    FIGURE_COLORMAPS,
    FIGURE_STYLE_PRESETS,
    get_figure_style,
    register_axis_unit,
    register_figure_style,
    resolve_axis_unit,
)
from pulselab.plotting.waveforms import (
    plot_average_waveform,
    plot_multi_run_average_waveforms,
    plot_persistence_map,
    plot_waveforms_overlay,
)

__all__ = [
    "ANNOTATION_RENDERERS",
    "AXIS_UNIT_CONVERSIONS",
    "FIGURE_COLORMAPS",
    "FIGURE_COMPOSER_VERSION",
    "FIGURE_LAYOUT_REGISTRY",
    "FIGURE_STUDIO_VERSION",
    "FIGURE_STYLE_PRESETS",
    "PANEL_RENDERERS",
    "build_matplotlib_figure",
    "default_figure_spec",
    "default_panel_spec",
    "describe_panel_series",
    "export_matplotlib_figure",
    "figure_to_base64_data_uri",
    "figure_to_bytes",
    "get_figure_style",
    "plot_average_waveform",
    "plot_histogram",
    "plot_metric_scatter",
    "plot_multi_run_average_waveforms",
    "plot_multi_run_histograms",
    "plot_multi_run_scatter",
    "plot_persistence_map",
    "plot_separate_histograms",
    "plot_single_cell_calibration",
    "plot_waveforms_overlay",
    "plot_xy_fit",
    "register_annotation_renderer",
    "register_axis_unit",
    "register_figure_layout",
    "register_figure_style",
    "register_panel_renderer",
    "resolve_axis_unit",
]
