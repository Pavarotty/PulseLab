"""Public exports for pulselab code-generation, Colab notebook export, and execution."""

from pulselab.codegen.naming import ReadableNameRegistry, slugify_identifier
from pulselab.codegen.notebook_emitter import emit_colab_notebook, save_colab_notebook
from pulselab.codegen.project import (
    AnalysisProject,
    AnalysisStep,
    CodeReference,
    EnvironmentConfig,
    PlotSection,
    RunSourceSpec,
)
from pulselab.codegen.python_emitter import (
    emit_data_loading_block,
    emit_plot_section_block,
    emit_python_script,
    emit_setup_block,
    emit_shared_steps_block,
    emit_step_code,
)
from pulselab.codegen.runner import CodeRunner, ExecutionOutcome

__all__ = [
    "AnalysisProject",
    "AnalysisStep",
    "CodeReference",
    "CodeRunner",
    "EnvironmentConfig",
    "ExecutionOutcome",
    "PlotSection",
    "ReadableNameRegistry",
    "RunSourceSpec",
    "emit_colab_notebook",
    "emit_data_loading_block",
    "emit_plot_section_block",
    "emit_python_script",
    "emit_setup_block",
    "emit_shared_steps_block",
    "emit_step_code",
    "save_colab_notebook",
    "slugify_identifier",
]
