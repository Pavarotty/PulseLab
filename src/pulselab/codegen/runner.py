"""Controlled execution engine for running generated or user-edited PulseLab code."""

from __future__ import annotations

import contextlib
import io
import traceback
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go


@dataclass
class ExecutionOutcome:
    """Captured result of running a Python code block inside CodeRunner."""

    success: bool
    stdout: str = ""
    stderr: str = ""
    error_traceback: str | None = None
    figures: dict[str, go.Figure] = field(default_factory=dict)
    variables: dict[str, Any] = field(default_factory=dict)


class CodeRunner:
    """Executes generated or user-modified analysis code in an isolated namespace."""

    def __init__(self, initial_namespace: dict[str, Any] | None = None) -> None:
        import pulselab as pl

        self._namespace: dict[str, Any] = {
            "__name__": "__pulselab_session__",
            "np": np,
            "pd": pd,
            "go": go,
            "pl": pl,
            "pulselab": pl,
        }
        if initial_namespace:
            self._namespace.update(initial_namespace)

    @property
    def namespace(self) -> dict[str, Any]:
        return self._namespace

    def execute(self, code: str, extra_variables: dict[str, Any] | None = None) -> ExecutionOutcome:
        """Execute a Python snippet, capturing stdout, stderr, Plotly figures, and errors."""
        if extra_variables:
            self._namespace.update(extra_variables)

        stdout_buffer = io.StringIO()
        stderr_buffer = io.StringIO()

        orig_show = go.Figure.show
        go.Figure.show = lambda self, *args, **kwargs: None  # type: ignore[method-assign]
        try:
            compiled = compile(code, "<pulselab_user_code>", "exec")
            with contextlib.redirect_stdout(stdout_buffer), contextlib.redirect_stderr(stderr_buffer):
                exec(compiled, self._namespace, self._namespace)
        except Exception:
            return ExecutionOutcome(
                success=False,
                stdout=stdout_buffer.getvalue(),
                stderr=stderr_buffer.getvalue(),
                error_traceback=traceback.format_exc(),
                figures=self._extract_figures(),
                variables=self._public_variables(),
            )
        finally:
            go.Figure.show = orig_show  # type: ignore[method-assign]

        return ExecutionOutcome(
            success=True,
            stdout=stdout_buffer.getvalue(),
            stderr=stderr_buffer.getvalue(),
            figures=self._extract_figures(),
            variables=self._public_variables(),
        )

    def _extract_figures(self) -> dict[str, go.Figure]:
        return {
            name: value
            for name, value in self._namespace.items()
            if not name.startswith("_") and isinstance(value, go.Figure)
        }

    def _public_variables(self) -> dict[str, Any]:
        reserved = {"np", "pd", "go", "pl", "pulselab"}
        return {
            name: value
            for name, value in self._namespace.items()
            if not name.startswith("_") and name not in reserved
        }
