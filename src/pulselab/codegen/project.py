"""Declarative analysis project model shared between backend codegen and future UI."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from pulselab.codegen.naming import ReadableNameRegistry, slugify_identifier


@dataclass
class EnvironmentConfig:
    """Execution environment configuration for generated scripts and Colab notebooks."""

    execution_mode: Literal["colab_drive", "local"] = "colab_drive"
    data_dir: str = "/content/drive/MyDrive/PulseLabData"
    github_repo_url: str = "https://github.com/Pavarotty/PulseLab.git"
    auto_install_on_colab: bool = True
    mount_google_drive: bool = True


@dataclass
class RunSourceSpec:
    """Declarative specification for one loaded oscilloscope run."""

    run_name: str
    filename: str
    format_name: str = "auto"
    max_acquisitions: int | None = None
    variable_name: str = ""

    def __post_init__(self) -> None:
        if not self.variable_name:
            self.variable_name = f"waveforms_{slugify_identifier(self.run_name, default='run')}"


@dataclass
class AnalysisStep:
    """Single atomic operation in the shared pipeline or inside a plot section."""

    function_name: str
    output_variable: str
    arguments: dict[str, Any] = field(default_factory=dict)
    comment: str = ""
    raw_code_override: str | None = None


@dataclass
class PlotSection:
    """Logical section representing one interactive plot and its local analysis steps."""

    title: str
    description: str = ""
    slug: str = ""
    steps: list[AnalysisStep] = field(default_factory=list)
    figure_variable: str = ""
    custom_code_override: str | None = None

    def __post_init__(self) -> None:
        if not self.slug:
            self.slug = slugify_identifier(self.title, default="plot")
        if not self.figure_variable:
            self.figure_variable = f"fig_{self.slug}"


@dataclass
class AnalysisProject:
    """Complete declarative analysis workspace convertible to Python (.py) or Colab (.ipynb)."""

    title: str = "PulseLab Waveform Analysis"
    description: str = "Interactive oscilloscope waveform analysis generated with PulseLab."
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    run_sources: list[RunSourceSpec] = field(default_factory=list)
    shared_steps: list[AnalysisStep] = field(default_factory=list)
    plot_sections: list[PlotSection] = field(default_factory=list)
    _name_registry: ReadableNameRegistry = field(default_factory=ReadableNameRegistry, repr=False)

    def add_run(
        self,
        run_name: str,
        filename: str,
        format_name: str = "auto",
        max_acquisitions: int | None = None,
    ) -> RunSourceSpec:
        var_name = self._name_registry.allocate(f"waveforms_{run_name}", default="waveforms")
        spec = RunSourceSpec(
            run_name=run_name,
            filename=filename,
            format_name=format_name,
            max_acquisitions=max_acquisitions,
            variable_name=var_name,
        )
        self.run_sources.append(spec)
        return spec

    def add_shared_step(
        self,
        function_name: str,
        desired_output: str,
        arguments: dict[str, Any] | None = None,
        comment: str = "",
    ) -> AnalysisStep:
        var_name = self._name_registry.allocate(desired_output, default="result")
        step = AnalysisStep(
            function_name=function_name,
            output_variable=var_name,
            arguments=dict(arguments or {}),
            comment=comment,
        )
        self.shared_steps.append(step)
        return step

    def add_plot_section(
        self,
        title: str,
        description: str = "",
        steps: list[AnalysisStep] | None = None,
    ) -> PlotSection:
        slug = self._name_registry.allocate(title, default="plot")
        section = PlotSection(
            title=title,
            description=description,
            slug=slug,
            steps=list(steps or []),
            figure_variable=f"fig_{slug}",
        )
        self.plot_sections.append(section)
        return section


class CodeReference:
    """Explicit wrapper representing a Python variable/expression reference inside step arguments."""

    def __init__(self, expression: str) -> None:
        self.expression = expression

    def __repr__(self) -> str:
        return self.expression
