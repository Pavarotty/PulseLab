"""Emitter converting an AnalysisProject into clean, commented Python source code."""

from __future__ import annotations

from typing import Any

from pulselab.codegen.project import AnalysisProject, AnalysisStep, CodeReference, PlotSection


def _format_value(value: Any) -> str:
    if isinstance(value, CodeReference):
        return value.expression
    if isinstance(value, dict):
        items = ", ".join(f"{_format_value(k)}: {_format_value(v)}" for k, v in value.items())
        return "{" + items + "}"
    if isinstance(value, tuple):
        if len(value) == 1:
            return f"({_format_value(value[0])},)"
        return "(" + ", ".join(_format_value(v) for v in value) + ")"
    if isinstance(value, list):
        return "[" + ", ".join(_format_value(v) for v in value) + "]"
    return repr(value)


def emit_step_code(step: AnalysisStep) -> str:
    """Render one AnalysisStep as readable, commented Python code."""
    if step.raw_code_override is not None:
        return step.raw_code_override.rstrip()

    lines: list[str] = []
    if step.comment:
        lines.append(f"# {step.comment}")

    if not step.arguments:
        call = f"{step.function_name}()"
    elif len(step.arguments) <= 2:
        args_str = ", ".join(f"{k}={_format_value(v)}" for k, v in step.arguments.items())
        call = f"{step.function_name}({args_str})"
    else:
        formatted_args = [f"    {k}={_format_value(v)}," for k, v in step.arguments.items()]
        call = f"{step.function_name}(\n" + "\n".join(formatted_args) + "\n)"

    if step.output_variable:
        lines.append(f"{step.output_variable} = {call}")
    else:
        lines.append(call)
    return "\n".join(lines)


def emit_setup_block(project: AnalysisProject, for_notebook: bool = False) -> str:
    """Emit the environment/Colab setup and imports block."""
    env = project.environment
    lines: list[str] = [
        "import sys",
        "from pathlib import Path",
        "",
        'IN_COLAB = "google.colab" in sys.modules',
    ]

    if env.execution_mode == "colab_drive":
        if env.auto_install_on_colab:
            if for_notebook:
                lines.extend(
                    [
                        "if IN_COLAB:",
                        f'    !pip install -q "git+{env.github_repo_url}"',
                    ]
                )
            else:
                lines.extend(
                    [
                        "if IN_COLAB:",
                        "    import subprocess",
                        f'    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "git+{env.github_repo_url}"])',
                    ]
                )
        if env.mount_google_drive:
            lines.extend(
                [
                    "if IN_COLAB:",
                    "    from google.colab import drive",
                    '    drive.mount("/content/drive")',
                ]
            )

    lines.extend(
        [
            "",
            "import numpy as np",
            "import pandas as pd",
            "import pulselab as pl",
            "",
            f'DATA_DIR = Path({env.data_dir!r})',
        ]
    )
    return "\n".join(lines)


def emit_data_loading_block(project: AnalysisProject) -> str:
    """Emit code loading all declared oscilloscope runs into readable variables."""
    if not project.run_sources:
        return "# No runs configured yet.\nruns = pl.RunCollection()"

    lines: list[str] = ["# Load oscilloscope runs"]
    for src in project.run_sources:
        kwargs = [
            f'DATA_DIR / {src.filename!r}',
            f"run_name={src.run_name!r}",
        ]
        if src.format_name != "auto":
            kwargs.append(f"format_name={src.format_name!r}")
        if src.max_acquisitions is not None:
            kwargs.append(f"max_acquisitions={src.max_acquisitions}")
        lines.append(f"{src.variable_name} = pl.load_waveforms({', '.join(kwargs)})")

    if len(project.run_sources) > 1:
        mapping = ", ".join(
            f"{src.run_name!r}: {src.variable_name}" for src in project.run_sources
        )
        lines.append("")
        lines.append("# Group runs for multi-run comparison")
        lines.append(f"runs = pl.RunCollection({{{mapping}}})")
    else:
        only = project.run_sources[0]
        lines.append("")
        lines.append(f"runs = pl.RunCollection({{{only.run_name!r}: {only.variable_name}}})")

    return "\n".join(lines)


def emit_shared_steps_block(project: AnalysisProject) -> str:
    """Emit shared preprocessing and feature extraction steps."""
    if not project.shared_steps:
        return "# No shared processing steps configured."
    return "\n\n".join(emit_step_code(step) for step in project.shared_steps)


def emit_plot_section_block(section: PlotSection, show_figure: bool = True) -> str:
    """Emit the Python code for one plot section (respecting custom user overrides)."""
    if section.custom_code_override is not None:
        return section.custom_code_override.rstrip()

    blocks = [emit_step_code(step) for step in section.steps]
    if show_figure and section.figure_variable:
        blocks.append(f"{section.figure_variable}.show()")
    return "\n\n".join(blocks) if blocks else "# Empty plot section"


def emit_python_script(project: AnalysisProject, show_figures: bool = True) -> str:
    """Generate a complete, standalone, cell-delimited Python (.py) script."""
    sections: list[str] = [
        f'"""{project.title}\n\n{project.description}\n"""',
        "# %% Environment & Imports\n" + emit_setup_block(project, for_notebook=False),
        "# %% Load Oscilloscope Data\n" + emit_data_loading_block(project),
    ]

    if project.shared_steps:
        sections.append("# %% Shared Processing & Feature Extraction\n" + emit_shared_steps_block(project))

    for idx, plot_section in enumerate(project.plot_sections, start=1):
        header = f"# %% Plot {idx}: {plot_section.title}"
        if plot_section.description:
            header += f"\n# {plot_section.description}"
        sections.append(header + "\n" + emit_plot_section_block(plot_section, show_figure=show_figures))

    return "\n\n".join(sections) + "\n"
