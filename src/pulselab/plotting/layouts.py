"""Extensible GridSpec multi-panel layout registry for Matplotlib figures."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Any

from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec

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
    """Register a new multi-panel layout builder usable by both Python API and Figure Composer."""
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


def _row_minimal_int_weights(ratios: list[float], max_den: int = 6) -> list[int]:
    """Reduce a row's positive width weights to minimal small integers (e.g. [1,1,1] or [2,1])."""
    if len(ratios) <= 1:
        return [1]
    ws = [max(0.05, float(w)) for w in ratios]
    if max(ws) - min(ws) < 1e-6 * max(ws):
        return [1] * len(ws)
    w_sum = sum(ws)
    fracs = [Fraction(w / w_sum).limit_denominator(max_den) for w in ws]
    den = 1
    for f in fracs:
        den = math.lcm(den, f.denominator)
    ints = [max(1, int(round(f * den))) for f in fracs]
    g = math.gcd(*ints)
    return [v // g for v in ints]


def _ratios_to_int_spans(ratios: list[float], total_cols: int) -> list[int]:
    """Convert positive width weights into integer column spans summing exactly to ``total_cols``."""
    n = len(ratios)
    if n <= 0:
        return []
    if n == 1:
        return [total_cols]
    weights = [max(0.05, float(w)) for w in ratios]
    w_sum = sum(weights)
    exact = [w / w_sum * total_cols for w in weights]
    spans = [max(1, int(math.floor(x))) for x in exact]
    diff = total_cols - sum(spans)
    if diff > 0:
        remainders = sorted(range(n), key=lambda i: exact[i] - math.floor(exact[i]), reverse=True)
        for i in range(diff):
            spans[remainders[i % n]] += 1
    elif diff < 0:
        order = sorted(range(n), key=lambda i: spans[i], reverse=True)
        rem = -diff
        idx = 0
        while rem > 0 and idx < n * 4:
            k = order[idx % n]
            if spans[k] > 1:
                spans[k] -= 1
                rem -= 1
            idx += 1
    return spans


def _build_dynamic_grid(fig: Figure, opts: dict[str, Any]) -> list[Any]:
    """Build an arbitrary row-grouped GridSpec from ``opts['panel_layout']``.

    Maps all rows onto a single minimal-LCM unified ``GridSpec(n_rows, total_cols)``
    (e.g. ``GridSpec(2, 3)`` for 1 full-width overview above 3 zoom panels) instead of
    nested ``GridSpecFromSubplotSpec``, so Matplotlib's ``constrained_layout`` engine
    directly resolves titles, x-labels, scientific offset text, and shared colorbars
    across heterogeneous rows with zero overlap and zero column collapse.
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

    # Compute the minimal common column count across all rows (keeps inter-column gaps minimal!)
    row_ints = [_row_minimal_int_weights([w for _, w in by_row[r]]) for r in rows_ordered]
    total_cols = 1
    for ri in row_ints:
        total_cols = math.lcm(total_cols, sum(ri))
    max_panels_in_row = max(len(by_row[r]) for r in rows_ordered)
    if total_cols > 18:
        total_cols = max(12, max_panels_in_row * 2)

    # Scale constrained_layout wspace slightly if total_cols > max_panels_in_row so sub-columns stay roomy
    eng = fig.get_layout_engine()
    if eng is not None and hasattr(eng, "set") and total_cols > max_panels_in_row:
        raw_ws = opts.get("wspace")
        try:
            eff_ws = max(0.0, min(0.6, float(raw_ws))) if raw_ws not in (None, "") else 0.06
        except (TypeError, ValueError):
            eff_ws = 0.06
        eng.set(wspace=eff_ws / max(1.0, float(total_cols) / float(max_panels_in_row)))

    gs = GridSpec(n_rows, total_cols, figure=fig, height_ratios=height_ratios)

    axes_by_idx: dict[int, Any] = {}
    share_x_global = bool(opts.get("share_x", False))
    share_y_global = bool(opts.get("share_y", False))
    first_ax: Any = None

    for r_pos, r_key in enumerate(rows_ordered):
        entries = by_row[r_key]
        ints = row_ints[r_pos]
        if total_cols % sum(ints) == 0:
            scale = total_cols // sum(ints)
            spans = [v * scale for v in ints]
        else:
            spans = _ratios_to_int_spans([w for _, w in entries], total_cols)
        c_cursor = 0
        for (p_idx, _), span in zip(entries, spans):
            kwargs: dict[str, Any] = {}
            if first_ax is not None:
                if share_x_global:
                    kwargs["sharex"] = first_ax
                if share_y_global:
                    kwargs["sharey"] = first_ax
            ax = fig.add_subplot(gs[r_pos, c_cursor : c_cursor + span], **kwargs)
            c_cursor += span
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
