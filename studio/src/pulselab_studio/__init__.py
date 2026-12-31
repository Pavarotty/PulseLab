"""PulseLab Studio: Colab-like 3-zone Plotly Dash workbench built strictly on top of pulselab."""

from pulselab import CORE_VERSION, FIGURE_COMPOSER_VERSION, FIGURE_STUDIO_VERSION

__version__ = "3.8.0"
STUDIO_VERSION = "v3.8"

from pulselab_studio.app import create_app, main
from pulselab_studio.codegen_export import build_multi_tab_export
from pulselab_studio.models import (
    BLOCK_CATALOG,
    COMPUTE_PRESETS,
    AnalysisTab,
    ExportValidationResult,
    PendingVisualEdit,
    PipelineBlock,
    SessionStore,
    StudioSession,
    TabVariable,
    detect_similar_run_groups,
    parse_metadata_from_run_name,
)
from pulselab_studio.pipeline import (
    execute_tab_pipeline,
    parse_line_drag,
    parse_plot_box_selection,
)
from pulselab_studio.project_io import (
    is_directory_writable,
    load_project_bytes,
    load_project_file,
    reimport_project_data,
    resolve_writable_project_dir,
    save_project_file,
    serialize_session_to_project_bytes,
)
from pulselab_studio.theme import (
    DEFAULT_THEME_NAME,
    STUDIO_THEMES,
    USER_THEME_PATH,
    apply_theme_to_figure,
    resolve_theme,
)

__all__ = [
    "BLOCK_CATALOG",
    "COMPUTE_PRESETS",
    "CORE_VERSION",
    "DEFAULT_THEME_NAME",
    "FIGURE_COMPOSER_VERSION",
    "FIGURE_STUDIO_VERSION",
    "STUDIO_THEMES",
    "STUDIO_VERSION",
    "USER_THEME_PATH",
    "AnalysisTab",
    "ExportValidationResult",
    "PendingVisualEdit",
    "PipelineBlock",
    "SessionStore",
    "StudioSession",
    "TabVariable",
    "apply_theme_to_figure",
    "build_multi_tab_export",
    "create_app",
    "detect_similar_run_groups",
    "execute_tab_pipeline",
    "is_directory_writable",
    "load_project_bytes",
    "load_project_file",
    "main",
    "parse_line_drag",
    "parse_metadata_from_run_name",
    "parse_plot_box_selection",
    "reimport_project_data",
    "resolve_theme",
    "resolve_writable_project_dir",
    "save_project_file",
    "serialize_session_to_project_bytes",
]
