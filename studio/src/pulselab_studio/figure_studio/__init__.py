"""Modular Figure Composer package for PulseLab Studio."""

from pulselab.plotting.figures import FIGURE_COMPOSER_VERSION, FIGURE_STUDIO_VERSION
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
    available_panel_runs,
    available_trend_columns,
    collect_figure_data_sources,
    create_default_annotation,
    duplicate_annotation,
    ensure_paper_spec,
    move_panel_in_spec,
    move_series_in_panel,
    normalize_panel_rows,
    promote_to_dynamic_grid,
    remove_panel_from_spec,
    reset_panel_series_style,
    shift_panel_row_in_spec,
    update_series_override,
)

__all__ = [
    "FIGURE_COMPOSER_VERSION",
    "FIGURE_STUDIO_VERSION",
    "GRID_QUICK_TEMPLATES",
    "add_panel_to_spec",
    "apply_grid_template",
    "apply_style_preset_to_spec",
    "available_panel_runs",
    "available_trend_columns",
    "build_figure_studio_modal",
    "collect_figure_data_sources",
    "create_default_annotation",
    "duplicate_annotation",
    "ensure_paper_spec",
    "export_figure_studio_bytes",
    "move_panel_in_spec",
    "move_series_in_panel",
    "normalize_panel_rows",
    "promote_to_dynamic_grid",
    "register_figure_studio_callbacks",
    "remove_panel_from_spec",
    "render_figure_studio_controls",
    "render_figure_studio_preview",
    "reset_panel_series_style",
    "shift_panel_row_in_spec",
    "update_series_override",
]
