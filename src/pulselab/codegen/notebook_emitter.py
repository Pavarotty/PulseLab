"""Colab-ready Jupyter Notebook (.ipynb) generator with automatic Markdown organization."""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

from pulselab.codegen.project import AnalysisProject
from pulselab.codegen.python_emitter import (
    emit_data_loading_block,
    emit_plot_section_block,
    emit_setup_block,
    emit_shared_steps_block,
)


def emit_colab_notebook(project: AnalysisProject) -> nbformat.NotebookNode:
    """Convert an AnalysisProject into a ready-to-run Google Colab notebook (.ipynb).

    Automatically inserts structured Markdown cells separating setup, data loading,
    shared preprocessing/feature extraction, and each individual plot section.
    """
    cells = []

    # 1. Title & overview Markdown cell
    overview_lines = [
        f"# {project.title}",
        "",
        project.description,
    ]
    if project.run_sources:
        overview_lines.extend(["", "**Configured runs:**"])
        for src in project.run_sources:
            overview_lines.append(f"- `{src.run_name}` (`{src.filename}`)")
    cells.append(new_markdown_cell("\n".join(overview_lines)))

    # 2. Setup cell
    cells.append(
        new_markdown_cell(
            "## 1. Environment Setup\n"
            "Installs the lightweight `pulselab` core library automatically when running on Google Colab "
            "and configures the data directory."
        )
    )
    cells.append(new_code_cell(emit_setup_block(project, for_notebook=True)))

    # 3. Data loading cell
    cells.append(
        new_markdown_cell(
            "## 2. Load Oscilloscope Runs\n"
            "Ingests raw oscilloscope files into standardized `WaveformDataset` containers."
        )
    )
    cells.append(new_code_cell(emit_data_loading_block(project)))

    # 4. Shared processing & feature extraction
    if project.shared_steps:
        cells.append(
            new_markdown_cell(
                "## 3. Shared Pre-Processing & Feature Extraction\n"
                "Computes baseline correction, amplitudes, integrated areas, and derived quantities."
            )
        )
        cells.append(new_code_cell(emit_shared_steps_block(project)))

    # 5. Individual plot & analysis sections with automatic Markdown headings
    base_section_num = 4 if project.shared_steps else 3
    for offset, plot_section in enumerate(project.plot_sections):
        sec_num = base_section_num + offset
        md_lines = [f"## {sec_num}. {plot_section.title}"]
        if plot_section.description:
            md_lines.extend(["", plot_section.description])
        cells.append(new_markdown_cell("\n".join(md_lines)))
        cells.append(new_code_cell(emit_plot_section_block(plot_section, show_figure=True)))

    notebook = new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11",
            },
            "colab": {
                "name": f"{project.title}.ipynb",
                "provenance": [],
            },
        },
    )
    return notebook


def save_colab_notebook(project: AnalysisProject, output_path: str | Path) -> Path:
    """Write a Colab-ready .ipynb notebook to disk."""
    path = Path(output_path)
    if path.suffix.lower() != ".ipynb":
        path = path.with_suffix(".ipynb")
    path.parent.mkdir(parents=True, exist_ok=True)
    notebook = emit_colab_notebook(project)
    with path.open("w", encoding="utf-8") as handle:
        nbformat.write(notebook, handle)
    return path
