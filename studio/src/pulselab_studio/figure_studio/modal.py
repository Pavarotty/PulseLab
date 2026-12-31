"""Centered popup Modal shell, live preview renderer, and export helpers for Figure Composer."""

from __future__ import annotations

from typing import Any

import dash_mantine_components as dmc
from dash import html

import pulselab as pl
from pulselab.plotting.figures import figure_to_base64_data_uri, figure_to_bytes
from pulselab_studio.figure_studio.spec import collect_figure_data_sources, ensure_paper_spec
from pulselab_studio.models import AnalysisTab, PipelineBlock, StudioSession, TabVariable


def render_figure_studio_preview(
    session: StudioSession,
    tab: AnalysisTab,
    blk: PipelineBlock,
    src_vars: list[TabVariable],
    *,
    dpi: int = 150,
    fmt: str = "png",
) -> tuple[str | None, str | None]:
    """Build preview image data-URI for ``blk``'s Figure Composer specification."""
    try:
        spec = ensure_paper_spec(blk, src_vars, session)
        data_sources = collect_figure_data_sources(session, tab, blk, src_vars)
        if not data_sources:
            return None, "No data variables are available yet. Connect source variables in Output first."
        fig = pl.build_matplotlib_figure(spec, data_sources, run_metadata=session.run_metadata)
        uri = figure_to_base64_data_uri(fig, fmt=fmt, dpi=dpi)
        return uri, None
    except Exception as exc:
        return None, str(exc)


def export_figure_studio_bytes(
    session: StudioSession,
    tab: AnalysisTab,
    blk: PipelineBlock,
    src_vars: list[TabVariable],
    *,
    fmt: str = "png",
    dpi: int | None = None,
) -> tuple[bytes, str]:
    """Render high-DPI PNG or vector PDF/SVG bytes for download."""
    spec = ensure_paper_spec(blk, src_vars, session)
    data_sources = collect_figure_data_sources(session, tab, blk, src_vars)
    fig = pl.build_matplotlib_figure(spec, data_sources, run_metadata=session.run_metadata)
    eff_dpi = int(dpi or (spec.get("style_overrides") or {}).get("dpi") or 300)
    raw = figure_to_bytes(fig, fmt=fmt, dpi=eff_dpi)
    stem = blk.output_var or blk.label.lower().replace(" ", "_") or "pulselab_figure"
    ext = fmt.lower().lstrip(".")
    return raw, f"{stem}_{eff_dpi}dpi.{ext}" if ext == "png" else f"{stem}.{ext}"


def build_figure_studio_modal() -> dmc.Modal:
    """Build the large centered Figure Composer popup modal."""
    return dmc.Modal(
        id="modal-figure-studio",
        title="Figure Composer",
        opened=False,
        size="94%",
        centered=True,
        children=dmc.Grid(
            gap="md",
            children=[
                dmc.GridCol(
                    span={"base": 12, "lg": 7},
                    children=dmc.Stack(
                        [
                            dmc.Group(
                                [
                                    dmc.Text("Live Preview", size="xs", fw=700),
                                    dmc.Group(
                                        [
                                            dmc.Button("PNG 300 DPI", id="fs-btn-dl-png300", size="compact-xs", color="blue", variant="light"),
                                            dmc.Button("PNG 600 DPI", id="fs-btn-dl-png600", size="compact-xs", color="blue", variant="outline"),
                                            dmc.Button("PDF (Vector)", id="fs-btn-dl-pdf", size="compact-xs", color="indigo", variant="filled"),
                                            dmc.Button("SVG (Vector)", id="fs-btn-dl-svg", size="compact-xs", color="indigo", variant="light"),
                                        ],
                                        gap=4,
                                    ),
                                ],
                                justify="space-between",
                                align="center",
                                wrap="wrap",
                            ),
                            dmc.Paper(
                                withBorder=True,
                                radius="sm",
                                p="sm",
                                style={
                                    "backgroundColor": "#ffffff",
                                    "minHeight": "540px",
                                    "maxHeight": "72vh",
                                    "display": "flex",
                                    "alignItems": "center",
                                    "justifyContent": "center",
                                    "overflow": "auto",
                                },
                                children=html.Div(
                                    id="fs-preview-container",
                                    style={"width": "100%", "textAlign": "center"},
                                    children=dmc.Text("Open Figure Composer from an Output card to preview.", size="xs", c="dimmed"),
                                ),
                            ),
                            html.Div(id="fs-status-alert"),
                        ],
                        gap="xs",
                    ),
                ),
                dmc.GridCol(
                    span={"base": 12, "lg": 5},
                    children=dmc.Stack(
                        [
                            html.Div(
                                id="fs-controls-container",
                                style={"maxHeight": "66vh", "overflowY": "auto", "overflowX": "hidden", "paddingRight": "4px"},
                            ),
                            dmc.Divider(),
                            dmc.Group(
                                [
                                    dmc.Switch(
                                        id="fs-switch-show-on-card",
                                        label="Display Figure Composer on Output card",
                                        checked=True,
                                        size="xs",
                                    ),
                                    dmc.Group(
                                        [
                                            dmc.Button("Reset Spec", id="fs-btn-reset", size="xs", variant="subtle", color="gray"),
                                            dmc.Button("Apply & Close", id="fs-btn-apply-close", size="xs", color="teal"),
                                        ],
                                        gap="xs",
                                    ),
                                ],
                                justify="space-between",
                                align="center",
                                wrap="wrap",
                            ),
                        ],
                        gap="xs",
                    ),
                ),
            ],
        ),
    )
