"""Modular Figure Studio package for PulseLab Studio."""

from pulselab.plotting.figures import FIGURE_STUDIO_VERSION
from pulselab_studio.figure_studio.callbacks import register_figure_studio_callbacks
from pulselab_studio.figure_studio.controls import render_figure_studio_controls
from pulselab_studio.figure_studio.modal import (
    build_figure_studio_modal,
    export_figure_studio_bytes,
    render_figure_studio_preview,
)
from pulselab_studio.figure_studio.spec import (
    GRID_QUICK_TEMPLATES,
    add_panel_to_spec,
    apply_grid_template,
    apply_style_preset_to_spec,
    available_trend_columns,
    collect_figure_data_sources,
    ensure_paper_spec,
    move_panel_in_spec,
    normalize_panel_rows,
    promote_to_dynamic_grid,
    remove_panel_from_spec,
    shift_panel_row_in_spec,
)

__all__ = [
    "FIGURE_STUDIO_VERSION",
    "GRID_QUICK_TEMPLATES",
    "add_panel_to_spec",
    "apply_grid_template",
    "apply_style_preset_to_spec",
    "available_trend_columns",
    "build_figure_studio_modal",
    "collect_figure_data_sources",
    "ensure_paper_spec",
    "export_figure_studio_bytes",
    "move_panel_in_spec",
    "normalize_panel_rows",
    "promote_to_dynamic_grid",
    "register_figure_studio_callbacks",
    "remove_panel_from_spec",
    "render_figure_studio_controls",
    "render_figure_studio_preview",
    "shift_panel_row_in_spec",
]
