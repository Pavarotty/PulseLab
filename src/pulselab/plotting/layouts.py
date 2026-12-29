"""Extensible GridSpec multi-panel layout registry for Matplotlib figures."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec

LayoutBuilder = Callable[[Figure, dict[str, Any]], list[Any]]


@dataclass(frozen=True)
class LayoutDefinition:
    """Descriptor for one registered multi-panel Matplotlib layout."""

    key: str
    label: str
    default_panel_count: int
    description: str
    builder: LayoutBuilder
    is_dynamic_multiples: bool = False


FIGURE_LAYOUT_REGISTRY: dict[str, LayoutDefinition] = {}


def register_figure_layout(
    key: str,
    label: str,
    default_panel_count: int,
    description: str,
    builder: LayoutBuilder,
    *,
    is_dynamic_multiples: bool = False,
) -> None:
    """Register a new multi-panel layout builder usable by both Python API and Figure Studio."""
    FIGURE_LAYOUT_REGISTRY[str(key)] = LayoutDefinition(
        key=str(key),
        label=str(label),
        default_panel_count=int(default_panel_count),
        description=str(description),
        builder=builder,
        is_dynamic_multiples=is_dynamic_multiples,
    )


def _build_single(fig: Figure, opts: dict[str, Any]) -> list[Any]:
    gs = GridSpec(1, 1, figure=fig)
    return [fig.add_subplot(gs[0, 0])]


def _build_side_by_side(fig: Figure, opts: dict[str, Any]) -> list[Any]:
    ratios = opts.get("col_ratios") or [1.0, 1.0]
    if len(ratios) != 2:
        ratios = [1.0, 1.0]
    gs = GridSpec(1, 2, figure=fig, width_ratios=ratios)
    ax0 = fig.add_subplot(gs[0, 0])
    share_y = ax0 if bool(opts.get("share_y", False)) else None
    ax1 = fig.add_subplot(gs[0, 1], sharey=share_y)
    return [ax0, ax1]


def _build_stacked(fig: Figure, opts: dict[str, Any]) -> list[Any]:
    ratios = opts.get("row_ratios") or [1.0, 1.0]
    if len(ratios) != 2:
        ratios = [1.0, 1.0]
    share_x = bool(opts.get("share_x", False))
    gs = GridSpec(2, 1, figure=fig, height_ratios=ratios)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[1, 0], sharex=ax0 if share_x else None)
    return [ax0, ax1]


def _build_overview_zoom_1(fig: Figure, opts: dict[str, Any]) -> list[Any]:
    ratios = opts.get("row_ratios") or [1.15, 1.0]
    if len(ratios) != 2:
        ratios = [1.15, 1.0]
    gs = GridSpec(2, 1, figure=fig, height_ratios=ratios)
    ax_top = fig.add_subplot(gs[0, 0])
    ax_bot = fig.add_subplot(gs[1, 0])
    return [ax_top, ax_bot]


def _build_overview_zoom_2(fig: Figure, opts: dict[str, Any]) -> list[Any]:
    ratios = opts.get("row_ratios") or [1.15, 1.0]
    if len(ratios) != 2:
        ratios = [1.15, 1.0]
    gs = GridSpec(2, 2, figure=fig, height_ratios=ratios)
    ax_top = fig.add_subplot(gs[0, :])
    ax_bl = fig.add_subplot(gs[1, 0])
    ax_br = fig.add_subplot(gs[1, 1])
    return [ax_top, ax_bl, ax_br]


def _build_small_multiples(fig: Figure, opts: dict[str, Any]) -> list[Any]:
    n_rows = max(1, min(32, int(opts.get("n_rows") or 1)))
    gs = GridSpec(n_rows, 1, figure=fig)
    axes: list[Any] = []
    ax0 = fig.add_subplot(gs[0, 0])
    axes.append(ax0)
    for r in range(1, n_rows):
        axes.append(fig.add_subplot(gs[r, 0], sharex=ax0))
    return axes


def _build_dynamic_grid(fig: Figure, opts: dict[str, Any]) -> list[Any]:
    """Build an arbitrary row-grouped GridSpec from ``opts['panel_layout']``.

    Each entry in ``panel_layout`` is ``{'row': int, 'width_ratio': float}``; optional
    ``opts['row_ratios']`` scales relative row heights. Uses nested ``GridSpecFromSubplotSpec``
    so each row can independently hold 1, 2, 3, ... panels of arbitrary width weights.
    """
    raw_items = list(opts.get("panel_layout") or [])
    if not raw_items:
        return _build_single(fig, opts)

    # Group panel indices by their assigned row while preserving declaration order
    rows_ordered: list[int] = []
    by_row: dict[int, list[tuple[int, float]]] = {}
    for p_idx, item in enumerate(raw_items):
        r_num = int((item or {}).get("row") or 0)
        w_rat = max(0.1, float((item or {}).get("width_ratio") or 1.0))
        if r_num not in by_row:
            rows_ordered.append(r_num)
            by_row[r_num] = []
        by_row[r_num].append((p_idx, w_rat))
    rows_ordered.sort()

    n_rows = len(rows_ordered)
    raw_rr = list(opts.get("row_ratios") or [])
    height_ratios = [
        max(0.1, float(raw_rr[i])) if i < len(raw_rr) and raw_rr[i] not in (None, "") else 1.0
        for i in range(n_rows)
    ]
    outer_gs = GridSpec(n_rows, 1, figure=fig, height_ratios=height_ratios)

    axes_by_idx: dict[int, Any] = {}
    share_x_global = bool(opts.get("share_x", False))
    share_y_global = bool(opts.get("share_y", False))
    first_ax: Any = None

    for r_pos, r_key in enumerate(rows_ordered):
        entries = by_row[r_key]
        col_ratios = [w for _, w in entries]
        inner_gs = GridSpecFromSubplotSpec(
            1,
            len(entries),
            subplot_spec=outer_gs[r_pos, 0],
            width_ratios=col_ratios,
        )
        for c_pos, (p_idx, _) in enumerate(entries):
            kwargs: dict[str, Any] = {}
            if first_ax is not None:
                if share_x_global:
                    kwargs["sharex"] = first_ax
                if share_y_global:
                    kwargs["sharey"] = first_ax
            ax = fig.add_subplot(inner_gs[0, c_pos], **kwargs)
            if first_ax is None:
                first_ax = ax
            axes_by_idx[p_idx] = ax

    return [axes_by_idx[i] for i in range(len(raw_items))]


# Register built-in layouts
register_figure_layout(
    "dynamic_grid",
    "Dynamic Grid (Custom Rows & Panels)",
    1,
    "Composable multi-row GridSpec with arbitrary panels per row and custom width/height ratios.",
    _build_dynamic_grid,
)
register_figure_layout("single", "Single Panel (1×1)", 1, "Single full-figure panel.", _build_single)
register_figure_layout(
    "side_by_side",
    "Side-by-Side (1×2)",
    2,
    "Two panels side-by-side (e.g. condition check + overlaid spectra).",
    _build_side_by_side,
)
register_figure_layout(
    "stacked",
    "Stacked (2×1)",
    2,
    "Two vertically stacked panels with optional shared X axis.",
    _build_stacked,
)
register_figure_layout(
    "overview_zoom_1",
    "Overview + 1 Zoom Panel",
    2,
    "Full-width overview on top and one zoomed fit panel below.",
    _build_overview_zoom_1,
)
register_figure_layout(
    "overview_zoom_2",
    "Overview + 2 Zoom Panels",
    3,
    "Full-width overview spanning the top row and two zoomed fit panels below.",
    _build_overview_zoom_2,
)
register_figure_layout(
    "small_multiples",
    "Small-Multiples (Stacked per Run)",
    1,
    "One stacked subplot per run sharing the horizontal axis.",
    _build_small_multiples,
    is_dynamic_multiples=True,
)


def build_layout_axes(
    fig: Figure,
    layout_key: str,
    opts: dict[str, Any] | None = None,
) -> list[Any]:
    """Instantiate Matplotlib axes for ``layout_key`` using ``FIGURE_LAYOUT_REGISTRY``."""
    defn = FIGURE_LAYOUT_REGISTRY.get(str(layout_key or "single"), FIGURE_LAYOUT_REGISTRY["single"])
    return defn.builder(fig, opts or {})
