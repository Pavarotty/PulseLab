"""3-zone Colab-like workbench layout for PulseLab Studio v3.0.

Key v3.0 UX upgrades:
- Clean reorganized Data tab with dedicated Loaded Data menu & editable Run Metadata table
- Baseline Subtraction first, Invert Polarity second; unified Visual Cut; Fit Function; Output; Section / Note
- Foolproof compact permanent Settings status indicator (All settings applied / Unapplied settings / Error)
- Dynamic, clutter-free Settings per input type and model
"""

from __future__ import annotations

import math
import re
import uuid
from pathlib import Path
from typing import Any

import dash_mantine_components as dmc
import pandas as pd
from dash import dcc, html

import pulselab as pl
from pulselab import CORE_VERSION, FIGURE_COMPOSER_VERSION
from pulselab_studio.figure_studio import build_figure_studio_modal
from pulselab_studio.project_io import resolve_writable_project_dir
from pulselab_studio.models import (
    BLOCK_CATALOG,
    CATALOG_CATEGORIES,
    COMPUTE_PRESETS,
    AnalysisTab,
    PendingVisualEdit,
    PipelineBlock,
    StudioSession,
)
from pulselab_studio.output_builder import (
    BINS_DEFAULT,
    build_bins_control,
    build_output_inspector_controls,
)
from pulselab_studio.pipeline import (
    FIT_MODEL_OPTIONS,
    available_output_param_options,
    collect_output_source_vars,
    empty_figure,
    ensure_variable_table,
    pretty_axis_label,
    resolve_visual_cut_axes,
    resolve_visual_cut_mode,
)
from pulselab_studio.theme import (
    STUDIO_THEMES,
    apply_theme_to_figure,
    build_mantine_theme,
    build_theme_css_vars,
    resolve_theme,
    theme_select_options,
)
from pulselab_studio.ui_prefabs import prefab_advanced_section

# ---------------------------------------------------------------------------
# Universal Physics-Aware Table Sorting & Native Scrollable Table Component
# ---------------------------------------------------------------------------

_LEAD_NUM_RE = re.compile(
    r"^\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)"
    r"(?:\s*(?:±|/|p\.e\.|V|s|ns|mV|%|K|°C|Ohm|Ω|$))"
)
_NAT_SPLIT_RE = re.compile(r"(\d+)")


def _parse_leading_number(cell: Any) -> float | None:
    if cell is None or isinstance(cell, bool):
        return None
    if isinstance(cell, (int, float)):
        v = float(cell)
        return v if math.isfinite(v) else None
    s = str(cell).strip()
    if not s or s in ("—", "-", "nan", "NaN", "None"):
        return None
    m = _LEAD_NUM_RE.match(s)
    if not m:
        return None
    try:
        v = float(m.group(1))
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def _natural_str_key(cell: Any) -> tuple[Any, ...]:
    s = str(cell or "").strip().lower()
    return tuple((0, int(tok)) if tok.isdigit() else (1, tok) for tok in _NAT_SPLIT_RE.split(s) if tok)


def sort_table_rows(rows: list[list[Any]], sort_col: int | None, sort_asc: bool = True) -> list[list[Any]]:
    """Sort table rows numerically when values are numeric (e.g. '4.9e-8 ± 2e-11'), else naturally; missing values sink."""
    if sort_col is None or sort_col < 0 or not rows:
        return rows
    valid: list[tuple[list[Any], Any]] = []
    missing: list[list[Any]] = []
    all_numeric = True
    for r in rows:
        cell = r[sort_col] if sort_col < len(r) else None
        s = "" if cell is None else str(cell).strip()
        if not s or s in ("—", "nan", "NaN", "None"):
            missing.append(r)
            continue
        num = _parse_leading_number(cell)
        if num is None:
            all_numeric = False
        valid.append((r, num if num is not None else s))

    if all_numeric:
        valid.sort(key=lambda item: float(item[1]), reverse=not sort_asc)
    else:
        valid.sort(key=lambda item: _natural_str_key(item[0][sort_col] if sort_col < len(item[0]) else ""), reverse=not sort_asc)
    return [item[0] for item in valid] + missing


def _sort_run_names_by_meta(session: StudioSession, run_names: list[str]) -> list[str]:
    col = session.meta_sort_col or "run_name"
    asc = bool(session.meta_sort_asc)
    if col == "run_name":
        return sorted(run_names, key=_natural_str_key, reverse=not asc)
    if col == "__num_acq__":
        return sorted(
            run_names,
            key=lambda rn: session.raw_runs[rn].num_acquisitions if rn in session.raw_runs else 0,
            reverse=not asc,
        )
    present: list[tuple[str, Any]] = []
    missing: list[str] = []
    all_num = True
    for rn in run_names:
        v = session.run_metadata.get(rn, {}).get(col)
        if v is None or str(v).strip() == "":
            missing.append(rn)
            continue
        num = _parse_leading_number(v)
        if num is None:
            all_num = False
        present.append((rn, num if num is not None else v))
    if all_num:
        present.sort(key=lambda it: float(it[1]), reverse=not asc)
    else:
        present.sort(key=lambda it: _natural_str_key(it[1]), reverse=not asc)
    return [it[0] for it in present] + missing


def render_sortable_table(
    head: list[str],
    rows: list[list[Any]],
    table_scope: str,
    sort_col: int | None = None,
    sort_asc: bool = True,
    max_height: str = "240px",
) -> html.Div:
    """Native scrollable table (both X and Y) with sticky clickable column headers for sorting."""
    sorted_rows = sort_table_rows(rows, sort_col, sort_asc)
    th_cells = []
    for c_idx, col_name in enumerate(head):
        is_active = sort_col == c_idx
        arrow = (" ▲" if sort_asc else " ▼") if is_active else " ⇅"
        th_cells.append(
            dmc.TableTh(
                html.Div(
                    [
                        html.Span(str(col_name)),
                        html.Span(arrow, style={"color": "#228be6" if is_active else "#adb5bd", "fontSize": "10px"}),
                    ],
                    id={"type": "btn-sort-table", "scope": table_scope, "col": c_idx},
                    n_clicks=0,
                    title=f"Click to sort by {col_name}",
                    style={
                        "cursor": "pointer",
                        "userSelect": "none",
                        "display": "flex",
                        "alignItems": "center",
                        "justifyContent": "space-between",
                        "gap": "4px",
                        "whiteSpace": "nowrap",
                    },
                ),
                style={"backgroundColor": "var(--pl-bg-subtle-hover)" if is_active else "var(--pl-bg-subtle)", "position": "sticky", "top": 0, "zIndex": 2},
            )
        )
    body_trs = [
        dmc.TableTr(
            [dmc.TableTd(str(cell), style={"whiteSpace": "nowrap"}) for cell in r]
        )
        for r in sorted_rows
    ]
    return html.Div(
        style={
            "maxHeight": max_height,
            "overflow": "auto",
            "border": "1px solid var(--pl-border)",
            "borderRadius": "4px",
            "marginTop": "6px",
        },
        children=dmc.Table(
            striped=True,
            highlightOnHover=True,
            withColumnBorders=True,
            fz="xs",
            children=[
                dmc.TableThead(dmc.TableTr(th_cells)),
                dmc.TableTbody(body_trs),
            ],
        ),
    )


def list_immediate_subfolders(folder_path: str | Path) -> list[dict[str, str]]:
    """List immediate non-hidden child folders (non-recursive, safe on FUSE mounts)."""
    root = Path(folder_path).expanduser()
    if not root.exists() or not root.is_dir():
        return []
    try:
        dirs = sorted(
            (p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")),
            key=lambda p: p.name.lower(),
        )
    except OSError:
        return []
    return [{"value": str(p), "label": p.name} for p in dirs[:200]]


# ---------------------------------------------------------------------------
# Badges, Permanent Settings Status Indicator, and Add Block Catalog
# ---------------------------------------------------------------------------


def _scope_badge(tab: AnalysisTab, blk: PipelineBlock) -> dmc.Badge:
    scope_info = tab.resolved_scopes.get(blk.block_id)
    if blk.block_type == "section_note":
        label = "NOTE"
    elif blk.block_type == "output_view":
        label = "OUTPUT"
    elif blk.block_type == "compute_fn":
        label = "COMPUTE"
    elif scope_info:
        raw_lbl = str(scope_info[0] or "").upper()
        n_sel = len(scope_info[1])
        if raw_lbl.startswith("SINGLE"):
            label = "SINGLE RUN"
        elif raw_lbl.endswith("RUNS") or raw_lbl.startswith("SUBSET"):
            label = f"{n_sel} RUNS" if n_sel > 1 else ("SINGLE RUN" if n_sel == 1 else raw_lbl)
        elif raw_lbl.startswith("BATCH") or raw_lbl.startswith("SERIES") or raw_lbl.startswith("MERGE"):
            label = "BATCH"
        elif raw_lbl.startswith("TABLE"):
            label = "TABLE"
        else:
            label = "SINGLE RUN" if n_sel == 1 else ("BATCH" if blk.scope_mode == "batch" else f"{n_sel} RUNS")
    else:
        n_t = len(blk.target_runs)
        label = "BATCH" if (blk.supports_batch and blk.scope_mode == "batch") else (
            (f"{n_t} RUNS" if n_t > 1 else "SINGLE RUN") if blk.scope_mode == "subset" else "SINGLE RUN"
        )
    color = (
        "gray"
        if label == "NOTE"
        else "cyan"
        if label == "COMPUTE"
        else "violet"
        if label in ("OUTPUT", "TABLE")
        else "blue"
        if label == "BATCH"
        else "teal"
        if label.endswith("RUNS")
        else "orange"
    )
    return dmc.Badge(label, size="xs", color=color, variant="dot")


def render_settings_status_bar(state: str, color: str, message: str) -> dmc.Paper:
    """Compact permanent foolproof indicator bar below 'Apply Settings'."""
    bg_map = {
        "teal": "var(--mantine-color-teal-light)",
        "orange": "var(--mantine-color-orange-light)",
        "red": "var(--mantine-color-red-light)",
        "gray": "var(--pl-bg-subtle)",
    }
    txt_map = {
        "teal": "var(--mantine-color-teal-light-color)",
        "orange": "var(--mantine-color-orange-light-color)",
        "red": "var(--mantine-color-red-light-color)",
        "gray": "var(--pl-text-muted)",
    }
    dot_map = {"teal": "●", "orange": "●", "red": "▲", "gray": "○"}
    txt_color = txt_map.get(color, "var(--pl-text-muted)")
    return dmc.Paper(
        withBorder=True,
        radius="sm",
        px="xs",
        py=4,
        style={
            "backgroundColor": bg_map.get(color, "var(--pl-bg-subtle)"),
            "borderColor": f"var(--mantine-color-{color}-6)" if color != "gray" else "var(--pl-border)",
        },
        children=dmc.Group(
            [
                dmc.Text(dot_map.get(color, "●"), size="xs", fw=700, style={"color": txt_color}),
                dmc.Text(message, size="xs", fw=600, lineClamp=2, style={"flex": 1, "color": txt_color}),
            ],
            gap=6,
            wrap="nowrap",
            align="center",
        ),
    )


_BADGE_META: tuple[tuple[str, str, str], ...] = (
    ("SIG", "Signal", "blue"),
    ("TRF", "Transform", "teal"),
    ("CUT", "Cut", "orange"),
    ("fx", "Compute", "cyan"),
    ("PLT", "Plot", "indigo"),
    ("OUT", "Output", "violet"),
    ("FIT", "Fit", "grape"),
    ("CAL", "Calib", "pink"),
    ("MD", "Note", "gray"),
)


def _build_badge_legend_footer() -> html.Div:
    """Compact collapsible Legend pinned at the bottom-left corner (3 colored entries per row)."""
    cells = [
        html.Div(
            style={
                "display": "inline-flex",
                "alignItems": "center",
                "gap": "4px",
                "whiteSpace": "nowrap",
                "fontSize": "10px",
                "lineHeight": "1.2",
                "overflow": "hidden",
            },
            children=[
                html.Span(
                    code,
                    style={
                        "fontWeight": 700,
                        "color": f"var(--mantine-color-{color}-4)",
                    },
                ),
                html.Span(label, style={"color": "var(--pl-text-dim)"}),
            ],
        )
        for code, label, color in _BADGE_META
    ]
    return html.Div(
        id="left-badge-legend-footer",
        style={
            "flexShrink": 0,
            "borderTop": "1px solid var(--pl-border)",
            "paddingTop": "2px",
            "marginTop": "4px",
        },
        children=dmc.Accordion(
            id="accordion-badge-legend",
            variant="default",
            radius="xs",
            value=None,
            styles={
                "item": {"borderBottom": "none"},
                "control": {"padding": "4px 6px", "fontSize": "11px", "color": "var(--pl-text-dim)"},
                "content": {"padding": "4px 4px 2px 4px"},
            },
            children=[
                dmc.AccordionItem(
                    value="legend",
                    children=[
                        dmc.AccordionControl("Legend"),
                        dmc.AccordionPanel(
                            dmc.SimpleGrid(cols=3, spacing=4, verticalSpacing=4, children=cells)
                        ),
                    ],
                )
            ],
        ),
    )


def _build_add_block_catalog() -> dmc.Stack:
    sections: list[Any] = []
    cat_colors = {
        "Processing": "blue",
        "Features & Transforms": "teal",
        "Plots & Output": "indigo",
        "Fitting & Calibration": "grape",
        "Organization": "gray",
    }
    badge_colors = {code: col for code, _, col in _BADGE_META}

    for category in CATALOG_CATEGORIES:
        sections.append(dmc.Divider(label=category, labelPosition="left", my=4))
        for btype, spec in BLOCK_CATALOG.items():
            if spec["category"] != category:
                continue
            code = str(spec.get("badge_code", "TRF"))
            sections.append(
                dmc.Button(
                    f"+ {spec['label']}",
                    id={"type": "btn-add-block", "block_type": btype},
                    variant="light",
                    color=cat_colors.get(category, "blue"),
                    size="xs",
                    justify="space-between",
                    fullWidth=True,
                    rightSection=dmc.Badge(
                        code,
                        size="xs",
                        variant="outline",
                        color=badge_colors.get(code, "gray"),
                        style={"minWidth": "30px"},
                    ),
                )
            )
    return dmc.Stack(sections, gap=4)


def render_top_tab_strip(session: StudioSession) -> dmc.Group:
    items: list[Any] = []
    for idx, tid in enumerate(session.tab_order):
        tab = session.tabs[tid]
        is_active = tid == session.active_tab_id
        items.append(
            dmc.Button(
                [
                    html.Span(f"{idx + 1}. {tab.title}"),
                    html.Span(str(len(tab.blocks)), className="pl-tab-count"),
                ],
                id={"type": "btn-switch-tab", "tab_id": tid},
                size="compact-xs",
                h=26,
                px=9,
                radius="sm",
                variant="filled" if is_active else "subtle",
                color="blue" if is_active else "gray",
                className="pl-tab-btn-active" if is_active else "pl-tab-btn-inactive",
                styles={"label": {"display": "inline-flex", "alignItems": "center"}},
            )
        )
    return dmc.Group(items, gap=3, wrap="nowrap")


# ---------------------------------------------------------------------------
# Dedicated Loaded Data Menu & Editable Run Metadata (Left 'Data' Tab)
# ---------------------------------------------------------------------------


def render_loaded_data_panel(session: StudioSession, tab: AnalysisTab) -> dmc.Stack:
    """Dedicated clear overview of currently loaded runs, per-run actions, and physical Run Metadata."""
    run_names = _sort_run_names_by_meta(session, list(session.raw_runs.names))
    n_runs = len(run_names)

    if n_runs == 0:
        if session.needs_data_reimport:
            exp_names = list(session.run_records.keys())
            folder_txt = session.loaded_folder or "(not recorded)"
            preview_list = ", ".join(exp_names[:4]) + ("…" if len(exp_names) > 4 else "")
            return dmc.Paper(
                withBorder=True,
                p="xs",
                radius="sm",
                style={
                    "backgroundColor": "var(--mantine-color-orange-light)",
                    "borderColor": "var(--mantine-color-orange-6)",
                },
                children=dmc.Stack(
                    [
                        dmc.Group(
                            [
                                dmc.Text("Saved Project Data", size="xs", fw=700, style={"color": "var(--mantine-color-orange-light-color)"}),
                                dmc.Badge(f"{len(exp_names)} expected", size="xs", color="orange", variant="light"),
                            ],
                            justify="space-between",
                        ),
                        dmc.Text(
                            f"Project '{session.restored_project_name or 'project.pulselab'}' is showing saved previews. "
                            "Re-import the original data to edit parameters or recompute.",
                            size="xs",
                            style={"color": "var(--mantine-color-orange-light-color)"},
                        ),
                        dmc.Text(f"Folder: {folder_txt}", size="10px", c="dimmed", lineClamp=2),
                        dmc.Text(f"Runs: {preview_list or 'none'}", size="10px", c="dimmed", lineClamp=2),
                        dmc.Button(
                            "Re-import Original Data",
                            id={"type": "btn-reimport-project-data", "idx": 1},
                            size="xs",
                            color="orange",
                            fullWidth=True,
                        ),
                    ],
                    gap=4,
                ),
            )
        return dmc.Paper(
            withBorder=True,
            p="xs",
            radius="sm",
            style={"backgroundColor": "var(--pl-bg-subtle)"},
            children=dmc.Stack(
                [
                    dmc.Group(
                        [
                            dmc.Text("Loaded Data", size="xs", fw=700),
                            dmc.Badge("0 runs", size="xs", color="gray", variant="light"),
                        ],
                        justify="space-between",
                    ),
                    dmc.Text(
                        "No runs loaded yet. Pick a folder above and click Load Folder, or open a saved .pulselab project from the top bar.",
                        size="xs",
                        c="dimmed",
                    ),
                ],
                gap=4,
            ),
        )

    run_rows: list[Any] = []
    for rn in run_names:
        ds = session.raw_runs[rn]
        rate_gs = ds.metadata.sampling_rate_hz / 1e9
        run_rows.append(
            dmc.Paper(
                withBorder=True,
                px="xs",
                py=4,
                radius="xs",
                children=dmc.Group(
                    [
                        dmc.Stack(
                            [
                                dmc.Text(rn, size="xs", fw=600, lineClamp=1),
                                dmc.Text(
                                    f"{ds.num_active_acquisitions:,} acq · {ds.record_length} pts · {rate_gs:.2g} GS/s",
                                    size="10px",
                                    c="dimmed",
                                ),
                            ],
                            gap=0,
                            style={"flex": 1, "minWidth": 0},
                        ),
                        dmc.Group(
                            [
                                dmc.Button(
                                    ".npz",
                                    id={"type": "btn-run-cache", "run_name": rn},
                                    size="compact-xs",
                                    variant="light",
                                    color="blue",
                                ),
                                dmc.Button(
                                    "×",
                                    id={"type": "btn-run-remove", "run_name": rn},
                                    size="compact-xs",
                                    variant="subtle",
                                    color="red",
                                ),
                            ],
                            gap=2,
                            wrap="nowrap",
                        ),
                    ],
                    justify="space-between",
                    align="center",
                    gap=4,
                    wrap="nowrap",
                ),
            )
        )

    # Editable Run Metadata sub-section (2-column grid, non-overlapping labels, native scrolling, sortable!)
    meta_cols = list(session.run_metadata_columns)
    synced_set = session.compute_synced_column_set()
    sort_opts = [{"value": "run_name", "label": "Sort: Name"}, {"value": "__num_acq__", "label": "Sort: Acq count"}] + [
        {"value": c, "label": f"Sort: {c}"} for c in meta_cols
    ]
    cur_sort = session.meta_sort_col if any(o["value"] == session.meta_sort_col for o in sort_opts) else "run_name"

    meta_rows: list[Any] = []
    if meta_cols:
        col_badges = dmc.Group(
            [
                dmc.Button(
                    f"{c} {'(fx) ' if c in synced_set else ''}×",
                    id={"type": "btn-del-meta-col", "col": c},
                    size="compact-xs",
                    variant="light",
                    color="teal" if c in synced_set else "gray",
                )
                for c in meta_cols
            ],
            gap=4,
            wrap="wrap",
        )
        meta_rows.append(col_badges)
        for rn in run_names:
            entry = session.run_metadata.get(rn, {})
            inputs = [
                dmc.TextInput(
                    id={"type": "input-meta-val", "run_name": rn, "col": c},
                    label=c,
                    value="" if entry.get(c) is None else str(entry.get(c)),
                    debounce=True,
                    size="xs",
                    styles={
                        "root": {"minWidth": 0},
                        "label": {
                            "fontSize": "11px",
                            "overflow": "hidden",
                            "textOverflow": "ellipsis",
                            "whiteSpace": "nowrap",
                            "display": "block",
                        },
                    },
                )
                for c in meta_cols
            ]
            meta_rows.append(
                dmc.Paper(
                    withBorder=True,
                    p=6,
                    radius="xs",
                    style={"backgroundColor": "var(--pl-bg-subtle)"},
                    children=dmc.Stack(
                        [
                            html.Div(
                                rn,
                                title=rn,
                                style={
                                    "fontSize": "11px",
                                    "fontWeight": 600,
                                    "overflow": "hidden",
                                    "textOverflow": "ellipsis",
                                    "whiteSpace": "nowrap",
                                },
                            ),
                            dmc.SimpleGrid(cols=2, spacing=6, verticalSpacing=4, children=inputs),
                        ],
                        gap=4,
                    ),
                )
            )
    else:
        meta_rows.append(
            dmc.Text(
                "No physical parameters yet. Click 'Auto-parse' or add a column (e.g. temperature_c).",
                size="xs",
                c="dimmed",
            )
        )

    geom_warnings = session.get_loaded_geometry_warnings()
    geom_banner: list[Any] = []
    if geom_warnings:
        geom_banner.append(
            dmc.Paper(
                withBorder=True,
                px="xs",
                py=4,
                radius="xs",
                style={
                    "backgroundColor": "var(--mantine-color-yellow-light)",
                    "borderColor": "var(--mantine-color-yellow-6)",
                },
                children=dmc.Stack(
                    [
                        dmc.Text(
                            "⚠ Acquisition geometry differs across runs (use fractional baseline / full-record gate or Resample Grid):",
                            size="10px",
                            fw=700,
                            style={"color": "var(--mantine-color-yellow-light-color)"},
                        ),
                        *[
                            dmc.Text(
                                f"• {w}",
                                size="10px",
                                style={"color": "var(--mantine-color-yellow-light-color)"},
                            )
                            for w in geom_warnings
                        ],
                    ],
                    gap=1,
                ),
            )
        )

    pt_cfg = dict(session.pt1000_params or {})
    pt_mode = str(pt_cfg.get("mode") or "iec60751")
    pt_src_opts = list(dict.fromkeys(["resistance_ohm", *meta_cols]))

    return dmc.Stack(
        [
            dmc.Paper(
                withBorder=True,
                p="xs",
                radius="sm",
                children=dmc.Stack(
                    [
                        dmc.Group(
                            [
                                dmc.Group(
                                    [
                                        dmc.Text("Loaded Data", size="xs", fw=700),
                                        dmc.Badge(f"{n_runs} run{'s' if n_runs != 1 else ''}", size="xs", color="blue", variant="light"),
                                    ],
                                    gap=6,
                                ),
                                dmc.Group(
                                    [
                                        dmc.Button("Save All .npz", id={"type": "btn-save-all-cache", "idx": 0}, size="compact-xs", color="blue", variant="light"),
                                        dmc.Button("Clear All", id={"type": "btn-clear-runs", "idx": 0}, size="compact-xs", color="red", variant="subtle"),
                                    ],
                                    gap=4,
                                ),
                            ],
                            justify="space-between",
                        ),
                        *geom_banner,
                        dmc.Group(
                            [
                                dmc.Select(
                                    id={"type": "select-meta-sort", "idx": 0},
                                    value=cur_sort,
                                    data=sort_opts,
                                    size="xs",
                                    style={"flex": 1},
                                ),
                                dmc.Button(
                                    "↑" if session.meta_sort_asc else "↓",
                                    id={"type": "btn-meta-sort-dir", "idx": 0},
                                    size="compact-xs",
                                    variant="light",
                                    color="gray",
                                ),
                            ],
                            gap=4,
                        ),
                        html.Div(
                            style={"maxHeight": "210px", "overflowY": "auto", "overflowX": "hidden", "paddingRight": "2px"},
                            children=dmc.Stack(run_rows, gap=4),
                        ),
                    ],
                    gap=6,
                ),
            ),
            dmc.Accordion(
                variant="contained",
                radius="sm",
                value="run-metadata" if meta_cols else None,
                children=[
                    dmc.AccordionItem(
                        value="run-metadata",
                        children=[
                            dmc.AccordionControl(f"Run Metadata ({len(meta_cols)} param{'s' if len(meta_cols) != 1 else ''})"),
                            dmc.AccordionPanel(
                                dmc.Stack(
                                    [
                                        dmc.Group(
                                            [
                                                dmc.TextInput(
                                                    id={"type": "input-new-meta-col", "idx": 0},
                                                    placeholder="e.g. temperature_c",
                                                    size="xs",
                                                    style={"flex": 1},
                                                ),
                                                dmc.Button("+ Add", id={"type": "btn-add-meta-col", "idx": 0}, size="xs", variant="light"),
                                            ],
                                            gap=4,
                                        ),
                                        dmc.Button(
                                            "Auto-parse from filenames",
                                            id={"type": "btn-auto-parse-meta", "idx": 0},
                                            size="xs",
                                            variant="subtle",
                                            color="teal",
                                            fullWidth=True,
                                        ),
                                        dmc.Accordion(
                                            variant="separated",
                                            radius="xs",
                                            children=[
                                                dmc.AccordionItem(
                                                    value="pt1000-conv",
                                                    children=[
                                                        dmc.AccordionControl("PT1000 → Temperature (°C, K)", fz="xs"),
                                                        dmc.AccordionPanel(
                                                            dmc.Stack(
                                                                [
                                                                    dmc.Select(
                                                                        id={"type": "pt1000-param", "key": "source_col"},
                                                                        label="Resistance column",
                                                                        value=str(pt_cfg.get("source_col") or "resistance_ohm"),
                                                                        data=pt_src_opts,
                                                                        size="xs",
                                                                    ),
                                                                    dmc.SegmentedControl(
                                                                        id={"type": "pt1000-param", "key": "mode"},
                                                                        value=pt_mode,
                                                                        size="xs",
                                                                        data=[
                                                                            {"value": "iec60751", "label": "IEC 60751"},
                                                                            {"value": "linear", "label": "Linear"},
                                                                        ],
                                                                        fullWidth=True,
                                                                    ),
                                                                    *(
                                                                        [
                                                                            dmc.Group(
                                                                                [
                                                                                    dmc.TextInput(id={"type": "pt1000-param", "key": "r0"}, label="R0 [Ω]", value=str(pt_cfg.get("r0", 1000.0)), size="xs", style={"flex": 1}),
                                                                                    dmc.TextInput(id={"type": "pt1000-param", "key": "a"}, label="A", value=str(pt_cfg.get("a", 3.9083e-3)), size="xs", style={"flex": 1}),
                                                                                ],
                                                                                gap=4,
                                                                            ),
                                                                            dmc.Group(
                                                                                [
                                                                                    dmc.TextInput(id={"type": "pt1000-param", "key": "b"}, label="B", value=str(pt_cfg.get("b", -5.775e-7)), size="xs", style={"flex": 1}),
                                                                                    dmc.TextInput(id={"type": "pt1000-param", "key": "c"}, label="C (T<0)", value=str(pt_cfg.get("c", -4.183e-12)), size="xs", style={"flex": 1}),
                                                                                ],
                                                                                gap=4,
                                                                            ),
                                                                        ]
                                                                        if pt_mode == "iec60751"
                                                                        else [
                                                                            dmc.Group(
                                                                                [
                                                                                    dmc.TextInput(id={"type": "pt1000-param", "key": "linear_slope"}, label="Slope [°C/Ω]", value=str(pt_cfg.get("linear_slope", 0.2597)), size="xs", style={"flex": 1}),
                                                                                    dmc.TextInput(id={"type": "pt1000-param", "key": "linear_offset"}, label="Offset [°C]", value=str(pt_cfg.get("linear_offset", -259.7)), size="xs", style={"flex": 1}),
                                                                                ],
                                                                                gap=4,
                                                                            )
                                                                        ]
                                                                    ),
                                                                    dmc.Button(
                                                                        "Compute Temperature (°C, K)",
                                                                        id={"type": "btn-convert-pt1000", "idx": 0},
                                                                        size="xs",
                                                                        color="teal",
                                                                        variant="light",
                                                                        fullWidth=True,
                                                                    ),
                                                                ],
                                                                gap=4,
                                                            )
                                                        ),
                                                    ],
                                                )
                                            ],
                                        ),
                                        html.Div(
                                            style={"maxHeight": "280px", "overflowY": "auto", "overflowX": "hidden", "paddingRight": "2px"},
                                            children=dmc.Stack(meta_rows, gap=6),
                                        ),
                                    ],
                                    gap=6,
                                )
                            ),
                        ],
                    )
                ],
            ),
        ],
        gap="xs",
    )


def render_catalog_modal_body(session: StudioSession) -> Any:
    """Render header-only folder catalog table with metadata editing, configurable warning rules, and status overrides."""
    rows = session.evaluate_catalog_warnings() if session.folder_catalog else []
    if not rows:
        return dmc.Text("Click 'Scan Catalog' to inspect all run headers in this folder without loading waveforms into RAM.", size="xs", c="dimmed")

    excl = set(session.excluded_catalog_files or [])
    edit_mode = bool(session.catalog_edit_mode)
    rules_open = bool(session.catalog_override_open)
    rules = dict(session.catalog_warning_rules or {})

    n_total = len(rows)
    n_incl = sum(1 for r in rows if r["filename"] not in excl and r["status"] == "ok")
    n_warn = sum(1 for r in rows if r.get("warnings"))
    n_over = sum(1 for r in rows if r.get("status_override") in ("ok", "warn"))
    n_edited = len(session.catalog_metadata_overrides or {})

    tr_items: list[Any] = []
    for r in rows:
        fn = str(r["filename"])
        rn = str(r.get("run_name") or r.get("orig_run_name") or fn)
        is_ok = r.get("status") == "ok"
        is_checked = (fn not in excl) and is_ok
        warn_txt = str(r.get("warnings") or "")
        auto_w = str(r.get("auto_warnings") or "")
        st_ov = str(r.get("status_override") or "")
        rtype = str(r.get("run_type") or "")
        res_ohm = r.get("resistance_ohm")
        volt_v = r.get("voltage_v")

        dur_txt = f"{r['duration_ns']:.0f}" if r.get("duration_ns") is not None else "—"
        dt_txt = f"{r['sample_interval_ns']:.3g}" if r.get("sample_interval_ns") is not None else "—"
        pre_txt = f"{r['pretrigger_ns']:.0f}" if r.get("pretrigger_ns") is not None else "—"
        pt_txt = f"PT{res_ohm:g}" if res_ohm is not None else "—"
        v_txt = f"{volt_v:g} V" if volt_v is not None else "—"

        dim_style = {"opacity": 0.45} if not is_checked else {}
        if edit_mode:
            run_cell: Any = dmc.TextInput(
                id={"type": "cat-edit-field", "filename": fn, "field": "run_name"},
                value=rn,
                debounce=True,
                size="xs",
                style={"minWidth": "210px"},
            )
            type_cell: Any = dmc.TextInput(
                id={"type": "cat-edit-field", "filename": fn, "field": "run_type"},
                value=rtype,
                placeholder="normal / SC",
                debounce=True,
                size="xs",
                style={"width": "82px"},
            )
            pt_cell: Any = dmc.TextInput(
                id={"type": "cat-edit-field", "filename": fn, "field": "resistance_ohm"},
                value="" if res_ohm is None else f"{res_ohm:g}",
                placeholder="Ω",
                debounce=True,
                size="xs",
                style={"width": "74px"},
            )
            bias_cell: Any = dmc.TextInput(
                id={"type": "cat-edit-field", "filename": fn, "field": "voltage_v"},
                value="" if volt_v is None else f"{volt_v:g}",
                placeholder="V",
                debounce=True,
                size="xs",
                style={"width": "70px"},
            )
        else:
            run_cell = html.Span(
                rn,
                title=fn,
                style={"fontWeight": 600, "whiteSpace": "nowrap", **dim_style},
            )
            type_cell = html.Span(rtype or "—", style={"whiteSpace": "nowrap", **dim_style})
            pt_cell = html.Span(pt_txt, style={"whiteSpace": "nowrap", **dim_style})
            bias_cell = html.Span(v_txt, style={"whiteSpace": "nowrap", **dim_style})

        if not is_ok:
            status_cell: Any = dmc.Badge(warn_txt or "ERROR", size="xs", color="red", variant="light")
            override_cell: Any = html.Span("—", style={"opacity": 0.4})
        elif st_ov == "ok":
            status_cell = html.Span(
                title=f"Overridden auto warning: {auto_w}" if auto_w else "Manually marked OK",
                children=dmc.Badge("OK (override)", size="xs", color="cyan", variant="light"),
            )
            override_cell = dmc.Button(
                "Reset",
                id={"type": "btn-catalog-override", "filename": fn},
                size="compact-xs",
                variant="subtle",
                color="gray",
            )
        elif st_ov == "warn":
            status_cell = dmc.Badge(warn_txt or "FLAGGED", size="xs", color="orange", variant="light")
            override_cell = dmc.Button(
                "Reset",
                id={"type": "btn-catalog-override", "filename": fn},
                size="compact-xs",
                variant="subtle",
                color="gray",
            )
        elif warn_txt:
            status_cell = dmc.Badge(warn_txt, size="xs", color="orange", variant="light")
            override_cell = dmc.Button(
                "Mark OK",
                id={"type": "btn-catalog-override", "filename": fn},
                size="compact-xs",
                variant="light",
                color="teal",
            )
        else:
            status_cell = dmc.Badge("OK", size="xs", color="teal", variant="light")
            override_cell = dmc.Button(
                "Flag",
                id={"type": "btn-catalog-override", "filename": fn},
                size="compact-xs",
                variant="subtle",
                color="orange",
            )

        tr_items.append(
            dmc.TableTr(
                [
                    dmc.TableTd(
                        dmc.Checkbox(
                            id={"type": "chk-catalog-include", "filename": fn},
                            checked=is_checked,
                            disabled=not is_ok,
                            size="xs",
                        )
                    ),
                    dmc.TableTd(run_cell),
                    dmc.TableTd(type_cell),
                    dmc.TableTd(pt_cell),
                    dmc.TableTd(bias_cell),
                    dmc.TableTd(html.Span(f"{r['num_acquisitions']:,}" if is_ok else "0", style={"whiteSpace": "nowrap", **dim_style})),
                    dmc.TableTd(html.Span(dur_txt, style={"whiteSpace": "nowrap", **dim_style})),
                    dmc.TableTd(html.Span(dt_txt, style={"whiteSpace": "nowrap", **dim_style})),
                    dmc.TableTd(html.Span(pre_txt, style={"whiteSpace": "nowrap", **dim_style})),
                    dmc.TableTd(html.Span(r.get("vertical_unit") or "—", style={"whiteSpace": "nowrap", **dim_style})),
                    dmc.TableTd(status_cell),
                    dmc.TableTd(override_cell),
                ]
            )
        )

    top_badges: list[Any] = [
        dmc.Badge(f"{n_incl} / {n_total} selected", color="blue", variant="light"),
        dmc.Badge(f"{n_warn} with warnings", color="orange" if n_warn else "teal", variant="light"),
    ]
    if n_over:
        top_badges.append(dmc.Badge(f"{n_over} overridden", color="cyan", variant="light"))
    if n_edited:
        top_badges.append(dmc.Badge(f"{n_edited} edited", color="indigo", variant="light"))

    stack_children: list[Any] = [
        dmc.Group(
            [
                dmc.Group(top_badges, gap="xs"),
                dmc.Group(
                    [
                        dmc.Button(
                            "Done Editing" if edit_mode else "Edit Metadata",
                            id={"type": "btn-catalog-action", "action": "toggle_edit"},
                            size="compact-xs",
                            variant="filled" if edit_mode else "light",
                            color="indigo",
                        ),
                        dmc.Button(
                            "Override Status / Rules",
                            id={"type": "btn-catalog-action", "action": "toggle_rules"},
                            size="compact-xs",
                            variant="filled" if rules_open else "light",
                            color="grape",
                        ),
                        dmc.Button("Select All", id={"type": "btn-catalog-action", "action": "select_all"}, size="compact-xs", variant="light"),
                        dmc.Button("Exclude Flagged", id={"type": "btn-catalog-action", "action": "exclude_warn"}, size="compact-xs", variant="light", color="orange"),
                        dmc.Button(f"Load Selected ({n_incl})", id={"type": "btn-catalog-action", "action": "load_selected"}, size="xs", color="blue"),
                    ],
                    gap="xs",
                    wrap="wrap",
                ),
            ],
            justify="space-between",
            wrap="wrap",
        ),
    ]

    if rules_open:
        stack_children.append(
            dmc.Paper(
                withBorder=True,
                p="xs",
                radius="sm",
                style={"backgroundColor": "var(--pl-bg-subtle)"},
                children=dmc.Stack(
                    [
                        dmc.Group(
                            [
                                dmc.Text("Warning Rules & Allowed Defaults (comma-separated values override Auto mode)", size="xs", fw=600),
                                dmc.Group(
                                    [
                                        dmc.Button("Mark All Warnings OK", id={"type": "btn-catalog-action", "action": "ack_all_warn"}, size="compact-xs", variant="light", color="teal"),
                                        dmc.Button("Reset Overrides", id={"type": "btn-catalog-action", "action": "reset_overrides"}, size="compact-xs", variant="subtle", color="gray"),
                                    ],
                                    gap=4,
                                ),
                            ],
                            justify="space-between",
                            wrap="wrap",
                        ),
                        dmc.Group(
                            [
                                dmc.Switch(id={"type": "cat-rule-switch", "key": "group_by_type"}, label="Group by Type (SC vs normal)", checked=bool(rules.get("group_by_type", True)), size="xs"),
                                dmc.Switch(id={"type": "cat-rule-switch", "key": "check_duration"}, label="Check Duration", checked=bool(rules.get("check_duration", True)), size="xs"),
                                dmc.Switch(id={"type": "cat-rule-switch", "key": "check_dt"}, label="Check dt", checked=bool(rules.get("check_dt", True)), size="xs"),
                                dmc.Switch(id={"type": "cat-rule-switch", "key": "check_unit"}, label="Check Unit", checked=bool(rules.get("check_unit", True)), size="xs"),
                                dmc.Switch(id={"type": "cat-rule-switch", "key": "check_pretrigger"}, label="Check Pre-trigger", checked=bool(rules.get("check_pretrigger", True)), size="xs"),
                            ],
                            gap="md",
                            wrap="wrap",
                        ),
                        dmc.Group(
                            [
                                dmc.TextInput(
                                    id={"type": "cat-rule-input", "key": "expected_duration_ns"},
                                    label="Allowed Dur [ns] (blank = Auto)",
                                    placeholder="e.g. 4000, 10000, 20000",
                                    value=str(rules.get("expected_duration_ns") or ""),
                                    debounce=True,
                                    size="xs",
                                    style={"flex": 1.3},
                                ),
                                dmc.TextInput(
                                    id={"type": "cat-rule-input", "key": "expected_dt_ns"},
                                    label="Allowed dt [ns] (blank = Auto)",
                                    placeholder="e.g. 0.8, 2, 10",
                                    value=str(rules.get("expected_dt_ns") or ""),
                                    debounce=True,
                                    size="xs",
                                    style={"flex": 1.0},
                                ),
                                dmc.TextInput(
                                    id={"type": "cat-rule-input", "key": "expected_unit"},
                                    label="Allowed Unit (blank = Auto)",
                                    placeholder="e.g. V",
                                    value=str(rules.get("expected_unit") or ""),
                                    debounce=True,
                                    size="xs",
                                    style={"flex": 0.7},
                                ),
                            ],
                            gap="xs",
                            wrap="wrap",
                        ),
                    ],
                    gap=6,
                ),
            )
        )

    stack_children.append(
        html.Div(
            style={"maxHeight": "58vh", "overflow": "auto", "border": "1px solid var(--pl-border)", "borderRadius": "6px"},
            children=dmc.Table(
                striped=True,
                highlightOnHover=True,
                withColumnBorders=True,
                fz="xs",
                children=[
                    dmc.TableThead(
                        dmc.TableTr(
                            [
                                dmc.TableTh("Load"),
                                dmc.TableTh("Run"),
                                dmc.TableTh("Type"),
                                dmc.TableTh("PT"),
                                dmc.TableTh("Bias"),
                                dmc.TableTh("N acq"),
                                dmc.TableTh("Dur [ns]"),
                                dmc.TableTh("dt [ns]"),
                                dmc.TableTh("Pre [ns]"),
                                dmc.TableTh("Unit"),
                                dmc.TableTh("Status / Warnings"),
                                dmc.TableTh("Override"),
                            ]
                        )
                    ),
                    dmc.TableTbody(tr_items),
                ],
            ),
        )
    )
    return dmc.Stack(stack_children, gap="xs")


# ---------------------------------------------------------------------------
# Card Footers & Left Pipeline List
# ---------------------------------------------------------------------------


def render_card_footer(
    block_id: str,
    pending: PendingVisualEdit | None,
    idle_hint: str,
    tab: AnalysisTab | None = None,
) -> Any:
    """Fixed-height footer content for a card (zero vertical jitter)."""
    if pending is not None:
        buttons: list[Any] = [
            dmc.Button("Apply", id={"type": "btn-card-apply", "block_id": block_id}, size="compact-xs", color="orange")
        ]
        if pending.kind in ("selection_1d", "selection_2d") and pending.payload.get("input_kind", "features") == "features":
            has_fit = tab is not None and tab.find_downstream_fit_for_viewer(block_id) is not None
            if has_fit:
                buttons.extend(
                    [
                        dmc.Button("Update Fit", id={"type": "btn-card-apply-fit", "block_id": block_id}, size="compact-xs", color="blue", variant="light"),
                        dmc.Button("New Fit", id={"type": "btn-card-new-fit", "block_id": block_id}, size="compact-xs", color="teal", variant="light"),
                    ]
                )
            else:
                buttons.append(
                    dmc.Button("Fit Range", id={"type": "btn-card-apply-fit", "block_id": block_id}, size="compact-xs", color="blue", variant="light")
                )
        buttons.append(
            dmc.Button("Discard", id={"type": "btn-card-discard", "block_id": block_id}, size="compact-xs", color="gray", variant="subtle")
        )
        return dmc.Group(
            [
                dmc.Text(pending.summary, size="xs", fw=600, c="orange.8", lineClamp=1, style={"flex": 1}),
                dmc.Group(buttons, gap=4, wrap="nowrap"),
            ],
            justify="space-between",
            align="center",
            wrap="nowrap",
            style={"minHeight": "30px"},
        )

    return dmc.Group(
        [dmc.Text(idle_hint, size="xs", c="dimmed", lineClamp=1)],
        align="center",
        style={"minHeight": "30px"},
    )


def _metric_options(tab: AnalysisTab) -> list[str]:
    cols: list[str] = []
    for feat in tab.last_features.values():
        for c in feat.feature_columns:
            if c not in cols:
                cols.append(c)
    return cols or ["area_vs", "peak_amplitude_v", "charge_c", "peak_time_s"]


def render_pipeline_list(session: StudioSession, tab: AnalysisTab) -> dmc.Stack:
    """Render ordered Left Pipeline stack with DISTINCT btn-pipe-* IDs, scope badges, and quick dropdowns."""
    if not tab.blocks:
        return dmc.Stack([dmc.Text("Pipeline is empty. Add blocks from 'Add Block'.", size="xs", c="dimmed")])

    run_names = tab.last_processed_runs.names if len(tab.last_processed_runs) else session.resolve_tab_input_runs(tab).names
    run_opts = [{"value": "", "label": "Auto run"}] + [{"value": r, "label": r} for r in run_names]
    metric_opts = _metric_options(tab)

    rows: list[Any] = []
    for idx, blk in enumerate(tab.blocks):
        is_sel = blk.block_id == tab.selected_block_id
        border_style = {"borderColor": "#228be6", "borderWidth": "2px"} if is_sel else {}
        status_color = "red" if blk.last_error else ("teal" if blk.enabled else "gray")

        in_name = tab.resolved_inputs.get(blk.block_id, blk.input_var or "auto")
        if blk.block_type == "section_note":
            flow_label = "Markdown / Note"
        elif blk.output_var:
            flow_label = f"{in_name} → {blk.output_var}"
        else:
            flow_label = f"in: {in_name}"

        item_children: list[Any] = [
            dmc.Group(
                [
                    html.Span("⋮⋮", className="pl-pipe-grip", title="Drag to reorder"),
                    dmc.Button(
                        f"{idx + 1}. {blk.label}",
                        id={"type": "btn-pipe-select", "block_id": blk.block_id},
                        variant="light" if is_sel else "subtle",
                        color="blue" if is_sel else "dark",
                        size="compact-xs",
                        style={"flex": 1, "justifyContent": "flex-start"},
                    ),
                    dmc.Group(
                        [
                            dmc.Button(
                                "On" if blk.enabled else "Off",
                                id={"type": "btn-pipe-toggle", "block_id": blk.block_id},
                                size="compact-xs",
                                variant="light",
                                color="teal" if blk.enabled else "gray",
                            ),
                            dmc.Button("↑", id={"type": "btn-pipe-up", "block_id": blk.block_id}, size="compact-xs", variant="subtle", color="gray"),
                            dmc.Button("↓", id={"type": "btn-pipe-down", "block_id": blk.block_id}, size="compact-xs", variant="subtle", color="gray"),
                            dmc.Button("×", id={"type": "btn-pipe-del", "block_id": blk.block_id}, size="compact-xs", variant="subtle", color="red"),
                        ],
                        gap=2,
                        wrap="nowrap",
                    ),
                ],
                justify="space-between",
                gap=4,
                wrap="nowrap",
            ),
            dmc.Group(
                [
                    _scope_badge(tab, blk),
                    dmc.Badge(flow_label, size="xs", variant="outline", color="gray"),
                ],
                gap=4,
                wrap="wrap",
            ),
            dmc.Text(blk.last_summary or "", size="xs", c=status_color, lineClamp=1),
        ]

        if blk.block_type == "waveform_view":
            item_children.append(
                dmc.Group(
                    [
                        dmc.Select(
                            id={"type": "pipe-quick-select", "block_id": blk.block_id, "key": "run_name"},
                            value=blk.params.get("run_name", ""),
                            data=run_opts,
                            size="xs",
                            style={"flex": 1.3},
                        ),
                        dmc.Select(
                            id={"type": "pipe-quick-select", "block_id": blk.block_id, "key": "max_traces"},
                            value=str(int(blk.params.get("max_traces") or 25)),
                            data=[
                                {"value": "10", "label": "10 wfms"},
                                {"value": "25", "label": "25 wfms"},
                                {"value": "50", "label": "50 wfms"},
                                {"value": "100", "label": "100 wfms"},
                            ],
                            size="xs",
                            style={"flex": 0.9},
                        ),
                    ],
                    gap=4,
                    mt=2,
                )
            )
        elif blk.block_type == "histogram_view":
            item_children.append(
                dmc.Group(
                    [
                        dmc.Select(
                            id={"type": "pipe-quick-select", "block_id": blk.block_id, "key": "metric"},
                            value=blk.params.get("metric", "area_vs"),
                            data=metric_opts,
                            size="xs",
                            style={"flex": 1.2},
                        ),
                        dmc.Select(
                            id={"type": "pipe-quick-select", "block_id": blk.block_id, "key": "dist_mode"},
                            value=blk.params.get("dist_mode", "multi_hist"),
                            data=[
                                {"value": "multi_hist", "label": "Multi"},
                                {"value": "single_hist", "label": "Single"},
                                {"value": "separate_hist", "label": "Side-by-Side"},
                            ],
                            size="xs",
                            style={"flex": 0.8},
                        ),
                    ],
                    gap=4,
                    mt=2,
                )
            )
        elif blk.block_type == "scatter_view":
            item_children.append(
                dmc.Group(
                    [
                        dmc.Select(
                            id={"type": "pipe-quick-select", "block_id": blk.block_id, "key": "x_column"},
                            value=blk.params.get("x_column", "peak_amplitude_v"),
                            data=metric_opts,
                            size="xs",
                            style={"flex": 1},
                        ),
                        dmc.Select(
                            id={"type": "pipe-quick-select", "block_id": blk.block_id, "key": "y_column"},
                            value=blk.params.get("y_column", "area_vs"),
                            data=metric_opts,
                            size="xs",
                            style={"flex": 1},
                        ),
                    ],
                    gap=4,
                    mt=2,
                )
            )
        elif blk.block_type == "compute_average_waveform":
            avg_opts = [{"value": "__ALL__", "label": "All runs in scope"}] + [{"value": r, "label": r} for r in run_names]
            item_children.append(
                dmc.Select(
                    id={"type": "pipe-quick-select", "block_id": blk.block_id, "key": "run_filter"},
                    value=blk.params.get("run_filter", "__ALL__"),
                    data=avg_opts,
                    size="xs",
                    mt=2,
                )
            )

        rows.append(
            html.Div(
                className="pl-pipe-item",
                draggable="true",
                **{"data-block-id": blk.block_id, "data-block-idx": str(idx)},
                children=dmc.Paper(
                    withBorder=True,
                    p="xs",
                    radius="sm",
                    style=border_style,
                    children=dmc.Stack(item_children, gap=2),
                ),
            )
        )
    return dmc.Stack(rows, gap="xs")


# ---------------------------------------------------------------------------
# Center Sequential Cell Canvas (Notes, Operation Cards, Plot Cards, Output Cards)
# ---------------------------------------------------------------------------


def _render_note_card(idx: int, blk: PipelineBlock, tab: AnalysisTab) -> dmc.Paper:
    is_sel = blk.block_id == tab.selected_block_id
    border_style = (
        {"borderColor": "#228be6", "borderWidth": "2px", "borderLeft": "4px solid #228be6"}
        if is_sel
        else {
            "borderColor": "rgba(99, 102, 241, 0.36)",
            "borderLeft": "4px solid #6366f1",
            "backgroundColor": "rgba(99, 102, 241, 0.08)",
            "marginTop": "6px",
        }
    )
    if is_sel:
        border_style = {
            **border_style,
            "backgroundColor": "rgba(99, 102, 241, 0.13)",
            "marginTop": "6px",
        }
    title_txt = str(blk.params.get("title") or "").strip()
    body_txt = str(blk.params.get("text") or "").strip()
    header_left: list[Any] = []
    if body_txt:
        header_left.append(
            dmc.Button(
                "▸" if blk.collapsed else "▾",
                id={"type": "btn-card-collapse", "block_id": blk.block_id},
                size="compact-xs",
                variant="subtle",
                color="indigo",
                px=4,
            )
        )
    header_left.extend(
        [
            dmc.Badge(f"Cell {idx + 1}", size="xs", color="indigo", variant="light"),
            dmc.Badge("SECTION", size="xs", color="indigo", variant="outline"),
            dmc.Title(title_txt or "Section Note", order=5),
        ]
    )
    children: list[Any] = [
        dmc.Group(
            [
                dmc.Group(header_left, gap=6, align="center"),
                dmc.Group(
                    [
                        dmc.Button("Edit Note", id={"type": "btn-card-select", "block_id": blk.block_id}, size="compact-xs", color="indigo", variant="filled" if is_sel else "light"),
                        dmc.Button("×", id={"type": "btn-card-del", "block_id": blk.block_id}, size="compact-xs", variant="subtle", color="red"),
                    ],
                    gap=4,
                ),
            ],
            justify="space-between",
            wrap="wrap",
        )
    ]
    if body_txt and not blk.collapsed:
        children.append(
            dcc.Markdown(
                body_txt,
                className="pl-md-note",
                style={"fontSize": "13px", "marginTop": "6px", "marginBottom": "0px", "color": "var(--pl-text-primary)", "opacity": "0.88"},
            )
        )
    return dmc.Paper(
        id={"type": "cell-card", "block_id": blk.block_id},
        withBorder=True,
        px="sm",
        py="xs",
        radius="md",
        style=border_style,
        children=children,
    )


def _render_operation_card(
    idx: int, blk: PipelineBlock, tab: AnalysisTab, active_theme: dict[str, Any]
) -> dmc.Paper:
    is_sel = blk.block_id == tab.selected_block_id
    border_style = {"borderColor": "#228be6", "borderWidth": "2px"} if is_sel else {}
    in_name = tab.resolved_inputs.get(blk.block_id, blk.input_var or "auto")
    res = tab.block_results.get(blk.block_id)
    scoped_run_names = (tab.resolved_scopes.get(blk.block_id) or ("", []))[1]
    in_kind = (res.metadata.get("input_kind") if res else None) or "runs"
    has_table = bool(res and res.table_head and res.table_rows and not blk.last_error)
    can_show_picker = blk.has_range_picker and not (
        blk.block_type == "extract_features" and in_kind not in ("runs", "average_waveforms")
    )
    can_collapse_body = has_table or blk.block_type == "compute_fn"

    actions: list[Any] = []
    if can_show_picker:
        pick_lbl = (
            ("Hide Cut Picker" if blk.show_inline_picker else "Pick Cut Visually")
            if blk.block_type == "visual_cut"
            else ("Hide Range Picker" if blk.show_inline_picker else "Pick Range Visually")
        )
        actions.append(
            dmc.Button(
                pick_lbl,
                id={"type": "btn-card-picker", "block_id": blk.block_id},
                size="compact-xs",
                variant="filled" if blk.show_inline_picker else "light",
                color="teal",
            )
        )
    if blk.output_var:
        actions.append(
            dmc.Button(
                "Pinned" if blk.pin_output else "Pin Var",
                id={"type": "btn-card-pin", "block_id": blk.block_id},
                size="compact-xs",
                variant="filled" if blk.pin_output else "outline",
                color="violet",
            )
        )
    actions.extend(
        [
            dmc.Button(
                "Settings",
                id={"type": "btn-card-select", "block_id": blk.block_id},
                size="compact-xs",
                variant="filled" if is_sel else "light",
            ),
            dmc.Button("×", id={"type": "btn-card-del", "block_id": blk.block_id}, size="compact-xs", variant="subtle", color="red"),
        ]
    )

    out_badges: list[Any] = [
        dmc.Badge(
            f"Out: {blk.output_var}" if blk.output_var else "Out: —",
            size="xs",
            color="violet" if blk.pin_output else "teal",
            variant="light",
        )
    ]
    if blk.block_type == "visual_cut" and blk.output_var and f"{blk.output_var}_runs" in tab.variables:
        out_badges.append(dmc.Badge(f"+ {blk.output_var}_runs", size="xs", color="cyan", variant="outline"))
    elif blk.block_type == "split_runs" and blk.params.get("emit_excluded") and blk.output_var:
        ex_name = str(blk.params.get("excluded_var") or "").strip() or f"{blk.output_var}_excluded"
        if ex_name in tab.variables:
            out_badges.append(dmc.Badge(f"+ {ex_name}", size="xs", color="orange", variant="outline"))
    elif blk.block_type == "merge_runs":
        if res and res.metadata.get("standalone_var"):
            out_badges.append(dmc.Badge(f"+ {res.metadata['standalone_var']}", size="xs", color="cyan", variant="outline"))
        if res and res.metadata.get("npz_path"):
            out_badges.append(dmc.Badge(".npz saved", size="xs", color="blue", variant="outline"))

    left_header: list[Any] = []
    if can_collapse_body:
        left_header.append(
            dmc.Button(
                "▸" if blk.collapsed else "▾",
                id={"type": "btn-card-collapse", "block_id": blk.block_id},
                size="compact-xs",
                variant="subtle",
                color="gray",
                px=4,
            )
        )
    left_header.extend(
        [
            dmc.Badge(f"Cell {idx + 1}", size="xs", color="dark", variant="filled"),
            dmc.Text(blk.label, size="sm", fw=700),
            _scope_badge(tab, blk),
            dmc.Badge(f"In: {in_name}", size="xs", color="gray", variant="light"),
            dmc.Text("→", size="xs", c="dimmed"),
            *out_badges,
        ]
    )

    body: list[Any] = [
        dmc.Group(
            [
                dmc.Group(left_header, gap=6, align="center"),
                dmc.Group(actions, gap=4),
            ],
            justify="space-between",
            wrap="wrap",
        ),
    ]
    if blk.comment and blk.comment.strip():
        body.append(
            dmc.Text(
                f"Note: {blk.comment.strip()}",
                size="xs",
                fs="italic",
                c="dimmed",
                mt=2,
            )
        )
    body.append(
        dmc.Text(
            blk.last_operation_desc or blk.last_summary or BLOCK_CATALOG[blk.block_type]["description"],
            size="xs",
            c="red" if blk.last_error else "dimmed",
            mt=4,
        )
    )
    if res and res.warnings and not blk.last_error:
        body.append(
            dmc.Text(
                "⚠ " + " · ".join(res.warnings),
                size="11px",
                c="yellow.5",
                mt=3,
            )
        )

    if can_show_picker and blk.show_inline_picker:
        raw_picker_fig = (
            res.picker_figure
            if (res and res.picker_figure is not None)
            else empty_figure("Load data in the Data tab to pick range visually.", height=250)
        )
        picker_fig = apply_theme_to_figure(raw_picker_fig, active_theme)
        picker_opts = [{"value": "__COMPARE_AVG__", "label": f"Compare All ({len(scoped_run_names)} runs)"}] + [
            {"value": rn, "label": rn} for rn in scoped_run_names
        ]
        picker_toolbar: list[Any] = [
            dmc.Select(
                id={"type": "select-picker-run", "block_id": blk.block_id},
                value=blk.picker_run if (blk.picker_run == "__COMPARE_AVG__" or blk.picker_run in scoped_run_names) else "__COMPARE_AVG__",
                data=picker_opts,
                size="xs",
                style={"minWidth": "220px"},
            )
        ]
        if blk.block_type == "extract_features":
            picker_toolbar.append(
                dmc.SegmentedControl(
                    id={"type": "seg-card-range-target", "block_id": blk.block_id},
                    value=blk.active_range_target,
                    size="xs",
                    data=[
                        {"value": "peak", "label": "Peak Window (amber)"},
                        {"value": "gate", "label": "Integration Gate (green)"},
                    ],
                )
            )
        body.append(dmc.Group(picker_toolbar, gap="xs", mt=6, wrap="wrap"))
        body.append(
            dcc.Graph(
                id={"type": "picker-graph", "block_id": blk.block_id},
                figure=picker_fig,
                config={
                    "edits": {"shapePosition": True},
                    "modeBarButtonsToAdd": ["select2d"] if blk.block_type == "visual_cut" else [],
                    "displaylogo": False,
                },
                style={"height": "280px", "marginTop": "4px"},
            )
        )
        body.append(
            html.Div(
                id={"type": "card-footer", "block_id": blk.block_id},
                style={"minHeight": "34px", "marginTop": "4px"},
                children=render_card_footer(
                    blk.block_id,
                    tab.pending_edits.get(blk.block_id),
                    "Drag any enabled line (or Box Select on Visual Cut), then click Apply.",
                    tab=tab,
                ),
            )
        )

    if has_table and not blk.collapsed:
        assert res is not None
        body.append(
            render_sortable_table(
                res.table_head,
                res.table_rows,
                table_scope=blk.block_id,
                sort_col=blk.sort_col,
                sort_asc=blk.sort_asc,
                max_height="220px",
            )
        )

    return dmc.Paper(
        id={"type": "cell-card", "block_id": blk.block_id},
        withBorder=True,
        p="xs",
        radius="md",
        style={**border_style, "backgroundColor": "var(--pl-bg-error)" if blk.last_error else "var(--pl-bg-subtle)"},
        children=body,
    )


def _render_plot_card(
    idx: int, blk: PipelineBlock, tab: AnalysisTab, active_theme: dict[str, Any]
) -> dmc.Paper:
    is_sel = blk.block_id == tab.selected_block_id
    border_style = {"borderColor": "#228be6", "borderWidth": "2px"} if is_sel else {}
    in_name = tab.resolved_inputs.get(blk.block_id, blk.input_var or "auto")
    res = tab.block_results.get(blk.block_id)

    badges: list[Any] = [
        dmc.Button(
            "▸" if blk.collapsed else "▾",
            id={"type": "btn-card-collapse", "block_id": blk.block_id},
            size="compact-xs",
            variant="subtle",
            color="gray",
            px=4,
        ),
        dmc.Badge(f"Cell {idx + 1}", size="xs", color="violet" if blk.block_type == "output_view" else "blue", variant="filled"),
        dmc.Title(blk.label, order=6),
        _scope_badge(tab, blk),
        dmc.Badge(f"In: {in_name}", size="xs", color="gray", variant="light"),
    ]
    if blk.output_var:
        badges.append(
            dmc.Badge(
                f"Out: {blk.output_var}",
                size="xs",
                color="violet" if blk.pin_output else "teal",
                variant="light",
            )
        )
    if blk.collapsed and blk.last_summary:
        badges.append(dmc.Text(blk.last_summary, size="xs", c="dimmed"))

    actions: list[Any] = []
    if blk.block_type == "output_view":
        actions.append(
            dmc.Button(
                "Figure Composer",
                id={"type": "btn-open-figure-studio", "block_id": blk.block_id, "src": "card"},
                size="compact-xs",
                variant="filled" if blk.params.get("paper_mode_enabled") else "light",
                color="indigo",
            )
        )
    if blk.output_var:
        actions.append(
            dmc.Button(
                "Pinned" if blk.pin_output else "Pin Var",
                id={"type": "btn-card-pin", "block_id": blk.block_id},
                size="compact-xs",
                variant="filled" if blk.pin_output else "outline",
                color="violet",
            )
        )
    actions.extend(
        [
            dmc.Button("Settings", id={"type": "btn-card-select", "block_id": blk.block_id}, size="compact-xs", variant="filled" if is_sel else "light"),
            dmc.Button("×", id={"type": "btn-card-del", "block_id": blk.block_id}, size="compact-xs", variant="subtle", color="red"),
        ]
    )

    children: list[Any] = [
        dmc.Group([dmc.Group(badges, gap=6, align="center"), dmc.Group(actions, gap=4)], justify="space-between", mb=0 if blk.collapsed else 4, wrap="wrap"),
    ]
    if blk.comment and blk.comment.strip():
        children.append(
            dmc.Text(
                f"Note: {blk.comment.strip()}",
                size="xs",
                fs="italic",
                c="dimmed",
                mb=4 if not blk.collapsed else 0,
            )
        )

    if not blk.collapsed:
        is_paper_card = bool(
            blk.block_type == "output_view"
            and blk.params.get("paper_mode_enabled")
            and res is not None
            and res.paper_preview_uri
            and not res.error
        )
        is_table_only = (
            blk.block_type == "output_view"
            and (blk.params.get("output_mode") or "table") == "table"
            and not is_paper_card
            and not (res and res.error)
        )
        if is_paper_card:
            assert res is not None and res.paper_preview_uri is not None
            card_fit = str(blk.params.get("paper_card_fit") or "fit_width")
            if card_fit == "fit_height":
                img_style: dict[str, Any] = {
                    "maxWidth": "100%",
                    "maxHeight": "460px",
                    "objectFit": "contain",
                    "display": "block",
                    "margin": "0 auto",
                }
            elif card_fit == "compact":
                img_style = {
                    "maxWidth": "100%",
                    "maxHeight": "300px",
                    "objectFit": "contain",
                    "display": "block",
                    "margin": "0 auto",
                }
            elif card_fit == "actual":
                img_style = {
                    "maxWidth": "100%",
                    "height": "auto",
                    "display": "block",
                    "margin": "0 auto",
                }
            else:  # "fit_width" (default)
                img_style = {
                    "width": "100%",
                    "height": "auto",
                    "display": "block",
                }
            children.append(
                dmc.Paper(
                    withBorder=True,
                    p="xs",
                    radius="xs",
                    style={"backgroundColor": "#ffffff", "textAlign": "center", "overflow": "hidden"},
                    children=html.Img(
                        src=res.paper_preview_uri,
                        style=img_style,
                    ),
                )
            )
        elif not is_table_only:
            raw_fig = res.figure if (res and res.figure is not None) else empty_figure("Load data in the Data tab to render plot.")
            fig = apply_theme_to_figure(raw_fig, active_theme)
            can_drag_shapes = blk.block_type in ("waveform_view", "curve_fit")
            children.append(
                dcc.Graph(
                    id={"type": "canvas-graph", "block_id": blk.block_id},
                    figure=fig,
                    config={
                        "edits": {"shapePosition": can_drag_shapes},
                        "modeBarButtonsToAdd": ["select2d"],
                        "displaylogo": False,
                    },
                    style={"height": "380px"},
                )
            )

        if res and res.error:
            children.append(dmc.Alert(res.error, color="red", variant="light", p="xs", mt=4))
        else:
            if res and res.warnings:
                children.append(
                    dmc.Alert(
                        dmc.Stack([dmc.Text(w, size="xs") for w in res.warnings], gap=2),
                        color="yellow",
                        variant="light",
                        p="xs",
                        mt=6,
                    )
                )
            if res and res.table_head and res.table_rows:
                children.append(
                    html.Div(
                        style={"marginTop": "8px"},
                        children=render_sortable_table(
                            res.table_head,
                            res.table_rows,
                            table_scope=blk.block_id,
                            sort_col=blk.sort_col,
                            sort_asc=blk.sort_asc,
                            max_height="360px" if is_table_only else "240px",
                        ),
                    )
                )
            elif res and res.summary_text and blk.block_type in ("single_cell_calibration", "light_yield"):
                children.append(dmc.Code(res.summary_text, block=True, mt=6))

        idle_hint = (
            "Drag vertical Fit lines to adjust range, then click Apply."
            if blk.block_type == "curve_fit"
            else (res.summary_text if (res and res.summary_text and blk.block_type not in ("single_cell_calibration", "light_yield")) else blk.last_summary or "Ready")
        )
        children.append(
            html.Div(
                id={"type": "card-footer", "block_id": blk.block_id},
                style={"minHeight": "34px", "marginTop": "4px"},
                children=render_card_footer(blk.block_id, tab.pending_edits.get(blk.block_id), idle_hint, tab=tab),
            )
        )

    return dmc.Paper(
        id={"type": "cell-card", "block_id": blk.block_id},
        withBorder=True,
        p="xs" if blk.collapsed else "sm",
        radius="md",
        style=border_style,
        children=children,
    )


def render_center_canvas(tab: AnalysisTab, session: StudioSession | None = None) -> Any:
    active_theme = (
        session.active_theme
        if (session is not None and isinstance(session.active_theme, dict) and session.active_theme)
        else resolve_theme()
    )
    banner_nodes: list[Any] = []
    if session is not None and session.needs_data_reimport:
        n_exp = len(session.run_records)
        folder_note = f" from '{session.loaded_folder}'" if session.loaded_folder else ""
        banner_nodes.append(
            dmc.Alert(
                color="orange",
                variant="light",
                radius="md",
                title=f"Saved Project Preview — {session.restored_project_name or 'project.pulselab'}",
                children=dmc.Group(
                    [
                        dmc.Text(
                            f"Showing saved interactive plot and table previews ({n_exp} expected run(s){folder_note}). "
                            "To modify parameters, apply cuts/fits, or recompute the pipeline, re-import the underlying data.",
                            size="xs",
                            style={"flex": 1},
                        ),
                        dmc.Button(
                            "Re-import Original Data",
                            id={"type": "btn-reimport-project-data", "idx": 0},
                            size="xs",
                            color="orange",
                        ),
                    ],
                    justify="space-between",
                    align="center",
                    gap="sm",
                    wrap="wrap",
                ),
            )
        )

    enabled_blocks = [(i, b) for i, b in enumerate(tab.blocks) if b.enabled]
    if not enabled_blocks:
        empty_card = dmc.Paper(
            withBorder=True,
            p="xl",
            radius="md",
            children=dmc.Stack(
                [
                    dmc.Title(f"{tab.title} — Empty Workspace", order=4, c="dimmed"),
                    dmc.Text(
                        "1. Load a run folder or file in the Left 'Data' tab (or open a saved .pulselab project).  "
                        "2. Add processing, cut, plot, fit, or output blocks from 'Add Block'.",
                        size="sm",
                        c="dimmed",
                    ),
                ],
                align="center",
            ),
        )
        return dmc.Stack([*banner_nodes, empty_card], gap="sm") if banner_nodes else empty_card

    flow_elements: list[Any] = list(banner_nodes)
    plot_buffer: list[dmc.Paper] = []

    def _flush_plots() -> None:
        if not plot_buffer:
            return
        cols = 1 if len(plot_buffer) == 1 else max(1, min(2, int(tab.grid_columns or 2)))
        flow_elements.append(
            dmc.SimpleGrid(cols={"base": 1, "xl": cols} if cols == 2 else 1, spacing="sm", children=list(plot_buffer))
        )
        plot_buffer.clear()

    for idx, blk in enabled_blocks:
        if blk.block_type == "section_note":
            _flush_plots()
            flow_elements.append(_render_note_card(idx, blk, tab))
        elif blk.produces_plot:
            res = tab.block_results.get(blk.block_id)
            is_full_width_composer = bool(
                blk.block_type == "output_view"
                and blk.params.get("paper_mode_enabled")
                and bool(blk.params.get("paper_card_full_width", True))
                and not blk.collapsed
                and res is not None
                and res.paper_preview_uri
                and not res.error
            )
            if is_full_width_composer:
                _flush_plots()
                flow_elements.append(_render_plot_card(idx, blk, tab, active_theme))
            else:
                plot_buffer.append(_render_plot_card(idx, blk, tab, active_theme))
        else:
            _flush_plots()
            flow_elements.append(_render_operation_card(idx, blk, tab, active_theme))
    _flush_plots()

    return dmc.Stack(flow_elements, gap="sm")


# ---------------------------------------------------------------------------
# Right Sidebar: Dynamic Settings Inspector & Tabular Variables Explorer
# ---------------------------------------------------------------------------


def _scoped_runs_for_inspector(
    session: StudioSession, tab: AnalysisTab, blk: PipelineBlock | None
) -> list[pl.WaveformDataset]:
    runs: pl.RunCollection | None = None
    if blk is not None:
        in_name = tab.resolved_inputs.get(blk.block_id, "")
        in_var_obj = tab.variables.get(in_name) or session.shared_artifacts.get(in_name)
        if in_var_obj and in_var_obj.kind == "runs" and not in_var_obj.is_preview and in_var_obj.value is not None:
            runs = in_var_obj.value
    if runs is None or len(runs) == 0:
        runs = tab.last_processed_runs if len(tab.last_processed_runs) else session.resolve_tab_input_runs(tab)
    if len(runs) == 0:
        return []
    if blk is not None:
        scoped_names = (tab.resolved_scopes.get(blk.block_id) or ("", []))[1]
        selected = [runs[rn] for rn in scoped_names if rn in runs]
        if selected:
            return selected
    return list(runs.values())


def _time_bounds_ns(session: StudioSession, tab: AnalysisTab, blk: PipelineBlock | None = None) -> tuple[float, float]:
    datasets = _scoped_runs_for_inspector(session, tab, blk)
    if not datasets:
        return (-200.0, 400.0)
    stats = [session.get_dataset_stats(ds) for ds in datasets]
    return (round(min(s[0] for s in stats), 1), round(max(s[1] for s in stats), 1))


def _voltage_bounds(session: StudioSession, tab: AnalysisTab, blk: PipelineBlock | None = None) -> tuple[float, float]:
    datasets = _scoped_runs_for_inspector(session, tab, blk)
    if not datasets:
        return (-1.0, 1.0)
    stats = [session.get_dataset_stats(ds) for ds in datasets]
    vmin = min(s[2] for s in stats)
    vmax = max(s[3] for s in stats)
    pad = max(abs(vmax - vmin) * 0.1, 0.01)
    return (round(vmin - pad, 4), round(vmax + pad, 4))


def render_settings_inspector(session: StudioSession, tab: AnalysisTab) -> dmc.Stack:
    """Render clean, dynamic Settings controls tailored to the selected cell's type & active input."""
    blk = tab.get_block(tab.selected_block_id)
    if blk is None:
        return dmc.Stack([dmc.Text("Select a cell in the Pipeline or click 'Settings' on any card.", size="xs", c="dimmed")])

    p = blk.params
    btype = blk.block_type

    # Section / Note has ultra-clean text-only settings
    if btype == "section_note":
        should_autofocus = session._autofocus_block_id == blk.block_id
        if should_autofocus:
            session._autofocus_block_id = None
        title_cls = f"pl-autofocus-title pl-af-{blk.block_id}" if should_autofocus else None
        return dmc.Stack(
            [
                dmc.Group([dmc.Title("Section / Note", order=5), _scope_badge(tab, blk)], justify="space-between"),
                dmc.Text(BLOCK_CATALOG[btype]["description"], size="xs", c="dimmed"),
                dmc.TextInput(
                    id={"type": "param-deferred", "key": "title"},
                    label="Section title",
                    value=str(p.get("title") or ""),
                    size="xs",
                    className=title_cls,
                ),
                dmc.Textarea(
                    id={"type": "param-deferred", "key": "text"},
                    label="Note / Markdown text",
                    placeholder="Add notes, physical assumptions, or section headers here.",
                    value=str(p.get("text") or ""),
                    minRows=4,
                    autosize=True,
                    size="xs",
                ),
            ],
            gap="xs",
        )

    t_min, t_max = _time_bounds_ns(session, tab, blk)
    t_step = max(round((t_max - t_min) / 200.0, 2), 0.1)

    in_name = tab.resolved_inputs.get(blk.block_id, "")
    in_var_obj = tab.variables.get(in_name) or session.shared_artifacts.get(in_name)
    in_kind = in_var_obj.kind if in_var_obj else (blk.input_kinds[0] if blk.input_kinds else "runs")

    if in_var_obj and not in_var_obj.is_preview and in_var_obj.value is not None and in_var_obj.kind in ("runs", "features"):
        avail_run_names = in_var_obj.value.names
    elif in_var_obj and not in_var_obj.is_preview and in_var_obj.value is not None and in_var_obj.kind in ("average_waveforms", "fit_collection"):
        avail_run_names = list(in_var_obj.value.keys())
    else:
        avail_run_names = (
            tab.last_processed_runs.names
            if len(tab.last_processed_runs)
            else session.resolve_tab_input_runs(tab).names
            or list(session.run_records.keys())
        )

    run_opts = [{"value": "", "label": "Auto (first run)"}] + [{"value": r, "label": r} for r in avail_run_names]
    metric_opts = _metric_options(tab)

    avail_vars = session.available_variables_for_block(tab, blk.block_id)
    in_opts = [{"value": "", "label": "Auto (latest compatible upstream)"}] + [
        {
            "value": v.name,
            "label": f"{v.name} [{v.kind}]" + (f" ({session.tabs[v.producer_tab_id].title})" if v.producer_tab_id != tab.tab_id and v.producer_tab_id in session.tabs else ""),
        }
        for v in avail_vars
    ]

    controls: list[Any] = [
        dmc.Group([dmc.Title(blk.label, order=5), _scope_badge(tab, blk)], justify="space-between"),
        dmc.Text(BLOCK_CATALOG[btype]["description"], size="xs", c="dimmed"),
    ]

    if btype not in ("output_view", "compute_fn"):
        controls.append(
            dmc.Select(
                id={"type": "param-instant", "key": "__input_var__"},
                label="Input variable",
                value=blk.input_var,
                data=in_opts,
                size="xs",
            )
        )

    # Batch vs Subset Scope toggle (for batch-capable blocks whose input has multiple runs)
    if blk.supports_batch and in_kind in ("runs", "features", "average_waveforms"):
        controls.extend(
            [
                dmc.Text("Scope", size="xs", fw=600, mt=2),
                dmc.SegmentedControl(
                    id={"type": "param-instant", "key": "__scope_mode__"},
                    value=blk.scope_mode if blk.scope_mode in ("batch", "subset") else "batch",
                    size="xs",
                    data=[
                        {"value": "batch", "label": f"Batch ({len(avail_run_names)})"},
                        {"value": "subset", "label": "Single / Subset"},
                    ],
                ),
            ]
        )
        if blk.scope_mode == "subset":
            controls.append(
                dmc.MultiSelect(
                    id={"type": "param-instant", "key": "__target_runs__"},
                    label="Target run(s)",
                    placeholder="Pick 1 or more runs",
                    value=[r for r in blk.target_runs if r in avail_run_names],
                    data=avail_run_names,
                    size="xs",
                )
            )

    if blk.output_kind is not None:
        controls.extend(
            [
                dmc.TextInput(
                    id={"type": "param-instant", "key": "__output_var__"},
                    label="Output variable name",
                    value=blk.output_var,
                    debounce=True,
                    size="xs",
                ),
                dmc.Switch(
                    id={"type": "param-switch-instant", "key": "__pin_output__"},
                    label="Pin variable for other tabs",
                    checked=bool(blk.pin_output),
                    size="xs",
                ),
            ]
        )

    controls.append(dmc.Divider())

    # ---------------- Block-specific dynamic controls (Basic + Collapsible Advanced UX!) ----------------
    def _clamped_pair(lo_v: float, hi_v: float) -> list[float]:
        a = max(t_min, min(t_max, lo_v))
        b = max(t_min, min(t_max, hi_v))
        return [min(a, b), max(a, b)]

    def _adv_section(adv_controls: list[Any], active_count: int = 0) -> Any:
        return prefab_advanced_section(
            adv_controls,
            active_count=active_count,
            cid={"type": "adv-accordion", "block_id": blk.block_id},
        )

    if btype == "baseline_subtraction":
        wmode = str(p.get("window_mode") or "time")
        s_val = float(p.get("window_start_ns", t_min))
        e_val = float(p.get("window_end_ns", min(t_max, t_min + 0.25 * (t_max - t_min))))
        frac_val = float(p.get("fraction") or 0.05)
        controls.extend(
            [
                dmc.SegmentedControl(
                    id={"type": "param-instant", "key": "window_mode"},
                    value=wmode,
                    size="xs",
                    data=[{"value": "time", "label": "Time [ns]"}, {"value": "fraction", "label": "Leading Fraction (%)"}],
                ),
                dmc.SegmentedControl(
                    id={"type": "param-instant", "key": "method"},
                    value=p.get("method", "median"),
                    data=[{"value": "median", "label": "Median"}, {"value": "mean", "label": "Mean"}],
                ),
            ]
        )
        if wmode == "fraction":
            controls.extend(
                [
                    dmc.Text(f"Leading record fraction: {frac_val * 100:.1f}%", id={"type": "slider-readout", "key": "fraction"}, size="xs", fw=600, mt=4),
                    dmc.Slider(
                        id={"type": "param-deferred", "key": "fraction"},
                        min=0.01,
                        max=0.35,
                        step=0.01,
                        value=frac_val,
                        updatemode="drag",
                        labelAlwaysOn=False,
                        color="blue",
                        mt=4,
                        mb=6,
                    ),
                ]
            )
        else:
            controls.extend(
                [
                    dmc.Text(
                        f"Baseline Window [ns]: [{s_val:.1f}, {e_val:.1f}]",
                        id={"type": "slider-readout", "key": "range:window_start_ns:window_end_ns"},
                        size="xs",
                        fw=600,
                        mt=4,
                    ),
                    dmc.RangeSlider(
                        id={"type": "param-deferred", "key": "range:window_start_ns:window_end_ns"},
                        min=t_min,
                        max=t_max,
                        step=t_step,
                        value=_clamped_pair(s_val, e_val),
                        updatemode="drag",
                        labelAlwaysOn=False,
                        color="blue",
                        mt=4,
                        mb=6,
                    ),
                ]
            )
        adv_n = int(bool(p.get("clamp_to_axis", False))) + int(
            not math.isclose(float(p.get("anomaly_threshold_mv") if p.get("anomaly_threshold_mv") not in (None, "") else 5.0), 5.0)
        )
        controls.append(
            _adv_section(
                [
                    dmc.Switch(
                        id={"type": "param-switch-instant", "key": "clamp_to_axis"},
                        label="Clamp window to each run's time axis",
                        checked=bool(p.get("clamp_to_axis", False)),
                        size="xs",
                    ),
                    dmc.NumberInput(
                        id={"type": "param-deferred", "key": "anomaly_threshold_mv"},
                        label="Anomalous baseline threshold [mV] (0 = off)",
                        value=float(p.get("anomaly_threshold_mv") if p.get("anomaly_threshold_mv") not in (None, "") else 5.0),
                        min=0.0,
                        step=0.05,
                        decimalScale=6,
                        size="xs",
                    ),
                ],
                active_count=adv_n,
            )
        )

    elif btype == "invert_polarity":
        controls.append(dmc.Text("Flips voltage sign (V → -V) on the scoped input runs.", size="xs"))

    elif btype == "smoothing_filter":
        ftype = p.get("filter_type", "moving_average")
        controls.append(
            dmc.SegmentedControl(
                id={"type": "param-instant", "key": "filter_type"},
                value=ftype,
                data=[
                    {"value": "moving_average", "label": "Moving Avg"},
                    {"value": "lowpass", "label": "Low-Pass"},
                    {"value": "savgol", "label": "SavGol"},
                ],
            )
        )
        if ftype in ("moving_average", "savgol"):
            controls.extend(
                [
                    dmc.Text(f"Window [samples]: {p.get('window_samples', 5)}", id={"type": "slider-readout", "key": "window_samples"}, size="xs", fw=600, mt=4),
                    dmc.Slider(
                        id={"type": "param-deferred", "key": "window_samples"},
                        min=3,
                        max=51,
                        step=2,
                        value=int(p.get("window_samples") or 5),
                        updatemode="drag",
                        labelAlwaysOn=False,
                        mt=4,
                        mb=6,
                    ),
                ]
            )
        if ftype == "savgol":
            controls.append(
                _adv_section(
                    [
                        dmc.NumberInput(
                            id={"type": "param-deferred", "key": "polyorder"},
                            label="Savitzky-Golay polynomial order",
                            value=int(p.get("polyorder") or 3),
                            min=1,
                            max=7,
                            step=1,
                            size="xs",
                        )
                    ],
                    active_count=int(int(p.get("polyorder") or 3) != 3),
                )
            )
        if ftype == "lowpass":
            controls.extend(
                [
                    dmc.Text(f"Low-Pass Cutoff [MHz]: {p.get('cutoff_mhz', 80.0)}", id={"type": "slider-readout", "key": "cutoff_mhz"}, size="xs", fw=600, mt=4),
                    dmc.Slider(
                        id={"type": "param-deferred", "key": "cutoff_mhz"},
                        min=5,
                        max=500,
                        step=5,
                        value=float(p.get("cutoff_mhz") or 80.0),
                        updatemode="drag",
                        labelAlwaysOn=False,
                        mt=4,
                        mb=6,
                    ),
                ]
            )

    elif btype == "time_alignment":
        controls.extend(
            [
                dmc.SegmentedControl(
                    id={"type": "param-instant", "key": "method"},
                    value=p.get("method", "leading_edge"),
                    data=[{"value": "leading_edge", "label": "Leading Edge"}, {"value": "peak", "label": "Peak"}],
                ),
                dmc.SegmentedControl(id={"type": "param-instant", "key": "polarity"}, value=p.get("polarity", "positive"), data=["positive", "negative"]),
                dmc.Text(f"Threshold fraction: {p.get('threshold_fraction', 0.5):.2f}", id={"type": "slider-readout", "key": "threshold_fraction"}, size="xs", fw=600, mt=4),
                dmc.Slider(
                    id={"type": "param-deferred", "key": "threshold_fraction"},
                    min=0.1,
                    max=0.9,
                    step=0.05,
                    value=float(p.get("threshold_fraction") or 0.5),
                    updatemode="drag",
                    labelAlwaysOn=False,
                    mt=4,
                    mb=6,
                ),
            ]
        )
        adv_n = int(bool(p.get("set_zero_at_crossing", False))) + int(bool(p.get("subsample_interpolation", False)))
        controls.append(
            _adv_section(
                [
                    dmc.Switch(
                        id={"type": "param-switch-instant", "key": "set_zero_at_crossing"},
                        label="Set t = 0 at crossing (interpolated)",
                        checked=bool(p.get("set_zero_at_crossing", False)),
                        size="xs",
                    ),
                    dmc.Switch(
                        id={"type": "param-switch-instant", "key": "subsample_interpolation"},
                        label="Sub-sample linear interpolation",
                        checked=bool(p.get("subsample_interpolation", False)),
                        size="xs",
                    ),
                    dmc.NumberInput(
                        id={"type": "param-deferred", "key": "pre_trigger_fraction"},
                        label="Pre-trigger fraction before t=0",
                        value=float(p.get("pre_trigger_fraction") or 0.10),
                        min=0.02,
                        max=0.80,
                        step=0.02,
                        decimalScale=2,
                        size="xs",
                    ),
                ],
                active_count=adv_n,
            )
        )

    elif btype == "crop_time_window":
        s_val, e_val = float(p.get("start_ns", t_min)), float(p.get("end_ns", t_max))
        controls.extend(
            [
                dmc.Text(f"Crop Window [ns]: [{s_val:.1f}, {e_val:.1f}]", id={"type": "slider-readout", "key": "range:start_ns:end_ns"}, size="xs", fw=600),
                dmc.RangeSlider(
                    id={"type": "param-deferred", "key": "range:start_ns:end_ns"},
                    min=t_min,
                    max=t_max,
                    step=t_step,
                    value=_clamped_pair(s_val, e_val),
                    updatemode="drag",
                    labelAlwaysOn=False,
                    color="violet",
                    mt=4,
                    mb=6,
                ),
                _adv_section(
                    [
                        dmc.Switch(
                            id={"type": "param-switch-instant", "key": "clamp_to_axis"},
                            label="Clamp window to each run's axis",
                            checked=bool(p.get("clamp_to_axis", False)),
                            size="xs",
                        )
                    ],
                    active_count=int(bool(p.get("clamp_to_axis", False))),
                ),
            ]
        )

    elif btype == "resample_grid":
        dt_mode = str(p.get("dt_mode") or "coarsest")
        rng_mode = str(p.get("range_mode") or "intersection")
        controls.extend(
            [
                dmc.Text("Sampling step (dt)", size="xs", fw=600),
                dmc.SegmentedControl(
                    id={"type": "param-instant", "key": "dt_mode"},
                    value=dt_mode,
                    size="xs",
                    data=[
                        {"value": "coarsest", "label": "Coarsest"},
                        {"value": "finest", "label": "Finest"},
                        {"value": "explicit", "label": "Explicit [ns]"},
                    ],
                ),
            ]
        )
        if dt_mode == "explicit":
            controls.append(
                dmc.NumberInput(
                    id={"type": "param-deferred", "key": "target_dt_ns"},
                    label="Target dt [ns]",
                    value=float(p.get("target_dt_ns") or 1.0),
                    min=1e-6,
                    step=0.1,
                    decimalScale=6,
                    size="xs",
                )
            )
        controls.extend(
            [
                dmc.Text("Time window policy", size="xs", fw=600, mt=2),
                dmc.SegmentedControl(
                    id={"type": "param-instant", "key": "range_mode"},
                    value=rng_mode,
                    size="xs",
                    data=[
                        {"value": "intersection", "label": "Intersection"},
                        {"value": "union", "label": "Union"},
                        {"value": "explicit", "label": "Explicit [ns]"},
                    ],
                ),
            ]
        )
        if rng_mode == "explicit":
            controls.append(
                dmc.Group(
                    [
                        dmc.TextInput(id={"type": "param-deferred", "key": "range_start_ns"}, label="Start [ns]", placeholder="Auto", value="" if p.get("range_start_ns") is None else str(p["range_start_ns"]), size="xs", style={"flex": 1}),
                        dmc.TextInput(id={"type": "param-deferred", "key": "range_end_ns"}, label="End [ns]", placeholder="Auto", value="" if p.get("range_end_ns") is None else str(p["range_end_ns"]), size="xs", style={"flex": 1}),
                    ],
                    gap="xs",
                )
            )
        adv_n = int(not bool(p.get("normalize_units", True))) + int(not math.isclose(float(p.get("scale_factor") or 1.0), 1.0)) + int(not math.isclose(float(p.get("fill_value") or 0.0), 0.0))
        controls.append(
            _adv_section(
                [
                    dmc.Switch(
                        id={"type": "param-switch-instant", "key": "normalize_units"},
                        label="Normalize vertical units to Volts (mV → V)",
                        checked=bool(p.get("normalize_units", True)),
                        size="xs",
                    ),
                    dmc.NumberInput(
                        id={"type": "param-deferred", "key": "scale_factor"},
                        label="Vertical scale multiplier (e.g. attenuator)",
                        value=float(p.get("scale_factor") if p.get("scale_factor") not in (None, "") else 1.0),
                        step=0.1,
                        decimalScale=6,
                        size="xs",
                    ),
                    dmc.NumberInput(
                        id={"type": "param-deferred", "key": "fill_value"},
                        label="Out-of-range fill value [V]",
                        value=float(p.get("fill_value") if p.get("fill_value") is not None else 0.0),
                        step=0.001,
                        decimalScale=6,
                        size="xs",
                    ),
                ],
                active_count=adv_n,
            )
        )

    elif btype == "compute_average_waveform":
        avg_opts = [{"value": "__ALL__", "label": "All runs in scope"}] + [{"value": r, "label": r} for r in avail_run_names]
        controls.append(
            dmc.Select(
                id={"type": "param-instant", "key": "run_filter"},
                label="Quick run filter",
                value=p.get("run_filter", "__ALL__"),
                data=avg_opts,
                size="xs",
            )
        )

    elif btype == "extract_features":
        if in_kind in ("runs", "average_waveforms"):
            gmode = str(p.get("gate_mode") or "window")
            ps, pe = float(p.get("peak_start_ns", -10.0)), float(p.get("peak_end_ns", 80.0))
            gs, ge = float(p.get("gate_start_ns", -10.0)), float(p.get("gate_end_ns", 200.0))
            controls.extend(
                [
                    dmc.Text(
                        "Output: per-run scalar table (± SEM)" if in_kind == "average_waveforms" else "Output: per-acquisition FeatureCollection",
                        size="xs",
                        c="dimmed",
                    ),
                    dmc.SegmentedControl(
                        id={"type": "param-instant", "key": "gate_mode"},
                        value=gmode,
                        size="xs",
                        data=[{"value": "window", "label": "Fixed Window [ns]"}, {"value": "full_record", "label": "Full Record (per run)"}],
                    ),
                    dmc.SegmentedControl(id={"type": "param-instant", "key": "polarity"}, value=p.get("polarity", "positive"), data=["positive", "negative"]),
                ]
            )
            if gmode == "window":
                controls.extend(
                    [
                        dmc.Text("Active lines on visual picker:", size="xs", fw=500),
                        dmc.SegmentedControl(
                            id={"type": "param-instant", "key": "__active_range_target__"},
                            value=blk.active_range_target,
                            size="xs",
                            data=[{"value": "peak", "label": "Peak Window"}, {"value": "gate", "label": "Integration Gate"}],
                        ),
                        dmc.Text(f"Peak Window [ns]: [{ps:.1f}, {pe:.1f}]", id={"type": "slider-readout", "key": "range:peak_start_ns:peak_end_ns"}, size="xs", fw=600, mt=4),
                        dmc.RangeSlider(
                            id={"type": "param-deferred", "key": "range:peak_start_ns:peak_end_ns"},
                            min=t_min,
                            max=t_max,
                            step=t_step,
                            value=_clamped_pair(ps, pe),
                            updatemode="drag",
                            labelAlwaysOn=False,
                            color="yellow",
                            mt=4,
                            mb=6,
                        ),
                        dmc.Text(f"Integration Gate [ns]: [{gs:.1f}, {ge:.1f}]", id={"type": "slider-readout", "key": "range:gate_start_ns:gate_end_ns"}, size="xs", fw=600),
                        dmc.RangeSlider(
                            id={"type": "param-deferred", "key": "range:gate_start_ns:gate_end_ns"},
                            min=t_min,
                            max=t_max,
                            step=t_step,
                            value=_clamped_pair(gs, ge),
                            updatemode="drag",
                            labelAlwaysOn=False,
                            color="teal",
                            mt=4,
                            mb=6,
                        ),
                    ]
                )
            adv_ef = [
                dmc.SegmentedControl(id={"type": "param-instant", "key": "integration_method"}, value=p.get("integration_method", "trapezoid"), data=["trapezoid", "sum"]),
                dmc.Switch(id={"type": "param-switch-instant", "key": "include_timing"}, label="Include Rise Time & FWHM", checked=bool(p.get("include_timing", False)), size="xs"),
                dmc.Switch(id={"type": "param-switch-instant", "key": "clamp_windows"}, label="Clamp windows to shorter runs", checked=bool(p.get("clamp_windows", True)), size="xs"),
                dmc.Switch(id={"type": "param-switch-instant", "key": "include_baseline_deviation"}, label="Add baseline_deviation_v column", checked=bool(p.get("include_baseline_deviation", False)), size="xs"),
                dmc.TextInput(id={"type": "param-deferred", "key": "impedance_ohm"}, label="Impedance override [Ω]", placeholder="From header", value="" if p.get("impedance_ohm") is None else str(p["impedance_ohm"]), size="xs"),
            ]
            adv_n = int(bool(p.get("include_timing", False))) + int(bool(p.get("include_baseline_deviation", False))) + int(p.get("integration_method", "trapezoid") != "trapezoid") + int(p.get("impedance_ohm") not in (None, ""))
            controls.append(_adv_section(adv_ef, active_count=adv_n))
        elif in_kind == "features":
            controls.append(
                dmc.Text(
                    "Input is a FeatureCollection: extracts a per-run summary table (mean ± SEM, std, median) ready for Compute, Output, or Fit Function.",
                    size="xs",
                    c="dimmed",
                )
            )
        else:
            controls.append(
                dmc.Text(
                    "Input is a Fit result: extracts a numeric table of fitted parameters (± err), p-value, and χ²/ndf.",
                    size="xs",
                    c="dimmed",
                )
            )

    elif btype == "split_runs":
        smode = str(p.get("select_mode") or "pattern")
        controls.append(
            dmc.SegmentedControl(
                id={"type": "param-instant", "key": "select_mode"},
                value=smode,
                size="xs",
                data=[{"value": "pattern", "label": "Name Pattern"}, {"value": "manual", "label": "Manual Pick"}],
            )
        )
        if smode == "manual":
            if in_var_obj and not in_var_obj.is_preview and in_var_obj.value is not None and in_var_obj.kind == "table" and "run_name" in in_var_obj.value.columns:
                split_opts = [str(v) for v in in_var_obj.value["run_name"].tolist()]
            else:
                split_opts = list(avail_run_names)
            controls.append(
                dmc.MultiSelect(
                    id={"type": "param-instant", "key": "selected_names"},
                    label="Select runs to keep",
                    placeholder="Pick 1 or more runs",
                    value=[r for r in (p.get("selected_names") or []) if r in split_opts],
                    data=split_opts,
                    size="xs",
                )
            )
        else:
            controls.extend(
                [
                    dmc.TextInput(
                        id={"type": "param-deferred", "key": "pattern"},
                        label="Name pattern (comma-separated globs)",
                        placeholder="e.g. *_SC*, *22Na*",
                        value=str(p.get("pattern") or ""),
                        size="xs",
                    ),
                    dmc.Group(
                        [
                            dmc.Switch(id={"type": "param-switch-instant", "key": "use_regex"}, label="Regex", checked=bool(p.get("use_regex", False)), size="xs"),
                            dmc.Switch(id={"type": "param-switch-instant", "key": "case_sensitive"}, label="Case sensitive", checked=bool(p.get("case_sensitive", False)), size="xs"),
                        ],
                        gap="md",
                    ),
                ]
            )
        controls.extend(
            [
                dmc.Switch(
                    id={"type": "param-switch-instant", "key": "invert"},
                    label="Invert match (keep non-matching runs)",
                    checked=bool(p.get("invert", False)),
                    size="xs",
                ),
                dmc.Divider(label="Secondary output", labelPosition="left"),
                dmc.Switch(
                    id={"type": "param-switch-instant", "key": "emit_excluded"},
                    label="Also save excluded runs as variable",
                    checked=bool(p.get("emit_excluded", False)),
                    size="xs",
                ),
            ]
        )
        if p.get("emit_excluded"):
            controls.append(
                dmc.TextInput(
                    id={"type": "param-deferred", "key": "excluded_var"},
                    label="Excluded variable name",
                    placeholder=f"{blk.output_var}_excluded",
                    value=str(p.get("excluded_var") or ""),
                    size="xs",
                )
            )

    elif btype == "merge_runs":
        is_feat_m = in_kind == "features"
        merge_mode = str(p.get("merge_mode") or "single")
        controls.extend(
            [
                dmc.Text(
                    "Input: FeatureCollection (pools event tables across runs regardless of waveform length)."
                    if is_feat_m
                    else "Input: RunCollection (merges waveform matrices).",
                    size="xs",
                    c="dimmed",
                ),
                dmc.SegmentedControl(
                    id={"type": "param-instant", "key": "merge_mode"},
                    value=merge_mode,
                    size="xs",
                    data=[
                        {"value": "single", "label": "Single Merge"},
                        {"value": "groups", "label": "Multi-Group / Auto"},
                    ],
                ),
            ]
        )
        if merge_mode == "groups":
            raw_groups = [g for g in (p.get("merge_groups") or []) if isinstance(g, dict)]
            action_btns: list[Any] = [
                dmc.Button(
                    "Auto-detect similar",
                    id={"type": "btn-merge-action", "action": "autodetect"},
                    size="compact-xs",
                    variant="light",
                    color="cyan",
                ),
                dmc.Button(
                    "+ Add group",
                    id={"type": "btn-merge-action", "action": "add_group"},
                    size="compact-xs",
                    variant="light",
                    color="gray",
                ),
            ]
            if raw_groups:
                action_btns.append(
                    dmc.Button(
                        "Clear",
                        id={"type": "btn-merge-action", "action": "clear_groups"},
                        size="compact-xs",
                        variant="subtle",
                        color="red",
                    )
                )
            controls.append(dmc.Group(action_btns, gap=6, wrap="wrap"))

            if not raw_groups:
                controls.append(
                    dmc.Alert(
                        "Click 'Auto-detect similar' to group runs with matching names & trailing numbers "
                        "(e.g. ..._n, ..._n2, ..._n3), or '+ Add group' to define groups manually. "
                        "You can edit every output name and run membership before applying.",
                        color="blue",
                        variant="light",
                        p="xs",
                    )
                )
            else:
                assigned_counts: dict[str, int] = {}
                out_name_counts: dict[str, int] = {}
                assigned_set: set[str] = set()
                has_self_name_collision = False
                replace_flag = bool(p.get("replace_originals", False))

                for gi, grp in enumerate(raw_groups):
                    gid = str(grp.get("id") or f"grp_{gi + 1}")
                    g_en = bool(grp.get("enabled", True))
                    g_name = str(grp.get("output_name") or f"merged_group_{gi + 1}")
                    g_runs = [r for r in (grp.get("source_runs") or []) if r in avail_run_names]
                    if g_en:
                        for rn in g_runs:
                            assigned_counts[rn] = assigned_counts.get(rn, 0) + 1
                            assigned_set.add(rn)
                        if g_name.strip():
                            out_name_counts[g_name.strip()] = out_name_counts.get(g_name.strip(), 0) + 1
                        if not replace_flag and g_name.strip() in g_runs:
                            has_self_name_collision = True

                    controls.append(
                        dmc.Paper(
                            dmc.Stack(
                                [
                                    dmc.Group(
                                        [
                                            dmc.Switch(
                                                id={"type": "chk-merge-group-en", "gid": gid},
                                                label=f"Group {gi + 1}",
                                                checked=g_en,
                                                size="xs",
                                            ),
                                            dmc.Group(
                                                [
                                                    dmc.Badge(
                                                        f"{len(g_runs)} run(s)",
                                                        size="xs",
                                                        color="teal" if (g_en and len(g_runs) >= 2) else "gray",
                                                        variant="light",
                                                    ),
                                                    dmc.Button(
                                                        "×",
                                                        id={"type": "btn-merge-group-del", "gid": gid},
                                                        size="compact-xs",
                                                        variant="subtle",
                                                        color="red",
                                                        px=6,
                                                    ),
                                                ],
                                                gap=4,
                                            ),
                                        ],
                                        justify="space-between",
                                        align="center",
                                    ),
                                    dmc.TextInput(
                                        id={"type": "param-deferred", "key": f"mgrp_name:{gid}"},
                                        label="Output run name",
                                        placeholder="Merged output name",
                                        value=g_name,
                                        size="xs",
                                    ),
                                    dmc.MultiSelect(
                                        id={"type": "param-deferred", "key": f"mgrp_runs:{gid}"},
                                        label="Runs in group",
                                        placeholder="Add or remove runs",
                                        value=g_runs,
                                        data=avail_run_names,
                                        searchable=True,
                                        size="xs",
                                    ),
                                ],
                                gap=4,
                            ),
                            withBorder=True,
                            p="xs",
                            radius="sm",
                            style={"opacity": 1.0 if g_en else 0.55},
                        )
                    )

                dup_runs = [rn for rn, cnt in assigned_counts.items() if cnt > 1]
                dup_outs = [nm for nm, cnt in out_name_counts.items() if cnt > 1]
                if dup_outs:
                    controls.append(
                        dmc.Alert(
                            f"Duplicate output run name(s): {', '.join(dup_outs[:3])}. Rename to keep outputs unique.",
                            color="red",
                            variant="light",
                            p="xs",
                        )
                    )
                if dup_runs:
                    controls.append(
                        dmc.Alert(
                            f"Run(s) assigned to multiple groups: {', '.join(dup_runs[:3])}.",
                            color="yellow",
                            variant="light",
                            p="xs",
                        )
                    )
                if has_self_name_collision:
                    controls.append(
                        dmc.Text(
                            "Tip: enable 'Replace original runs in collection' below (or rename output) "
                            "if you want clean 1-to-1 replacement without leaving unmerged siblings.",
                            size="xs",
                            c="dimmed",
                        )
                    )
                ungrouped = [rn for rn in avail_run_names if rn not in assigned_set]
                if ungrouped:
                    preview_u = ", ".join(ungrouped[:3]) + ("…" if len(ungrouped) > 3 else "")
                    controls.append(
                        dmc.Text(
                            f"{len(ungrouped)} ungrouped run(s) kept as-is: {preview_u}",
                            size="xs",
                            c="dimmed",
                        )
                    )
        else:
            controls.extend(
                [
                    dmc.Button(
                        "Auto-detect similar runs (multi-group)",
                        id={"type": "btn-merge-action", "action": "autodetect"},
                        size="compact-xs",
                        variant="light",
                        color="cyan",
                    ),
                    dmc.MultiSelect(
                        id={"type": "param-instant", "key": "source_runs"},
                        label="Runs to merge / pool",
                        placeholder="Select runs from input collection",
                        value=[r for r in (p.get("source_runs") or []) if r in avail_run_names],
                        data=avail_run_names,
                        searchable=True,
                        size="xs",
                    ),
                    dmc.TextInput(
                        id={"type": "param-deferred", "key": "merged_run_name"},
                        label="Merged run name",
                        placeholder="e.g. merged_run or SC_pooled",
                        value=str(p.get("merged_run_name") or "merged_run"),
                        size="xs",
                    ),
                ]
            )
        controls.append(
            dmc.Switch(
                id={"type": "param-switch-instant", "key": "replace_originals"},
                label="Replace original runs in collection",
                checked=bool(p.get("replace_originals", False)),
                size="xs",
            )
        )
        adv_m: list[Any] = []
        if not is_feat_m:
            adv_m.extend(
                [
                    dmc.Select(
                        id={"type": "param-instant", "key": "resample_mode"},
                        label="Resample if grids differ",
                        value=str(p.get("resample_mode") or "none"),
                        data=[
                            {"value": "none", "label": "Strict (require matching grid)"},
                            {"value": "coarsest", "label": "Resample to coarsest dt"},
                            {"value": "finest", "label": "Resample to finest dt"},
                        ],
                        size="xs",
                    ),
                    dmc.SegmentedControl(
                        id={"type": "param-instant", "key": "range_mode"},
                        value=str(p.get("range_mode") or "intersection"),
                        size="xs",
                        data=[{"value": "intersection", "label": "Intersection"}, {"value": "union", "label": "Union"}],
                    ),
                    dmc.Switch(
                        id={"type": "param-switch-instant", "key": "save_npz"},
                        label="Save merged run as .npz cache",
                        checked=bool(p.get("save_npz", False)),
                        size="xs",
                    ),
                ]
            )
        adv_m.append(
            dmc.Switch(
                id={"type": "param-switch-instant", "key": "emit_standalone_var"},
                label="Export merged run as separate variable",
                checked=bool(p.get("emit_standalone_var", False)),
                size="xs",
            )
        )
        if p.get("emit_standalone_var"):
            adv_m.append(
                dmc.TextInput(
                    id={"type": "param-deferred", "key": "standalone_var"},
                    label="Standalone variable name",
                    placeholder=str(p.get("merged_run_name") or "merged_run"),
                    value=str(p.get("standalone_var") or ""),
                    size="xs",
                )
            )
        adv_mn = int(str(p.get("resample_mode") or "none") != "none") + int(bool(p.get("save_npz", False))) + int(bool(p.get("emit_standalone_var", False)))
        controls.append(_adv_section(adv_m, active_count=adv_mn))

    elif btype == "visual_cut":
        cmode = resolve_visual_cut_mode(in_kind, p.get("cut_mode"))
        controls.append(
            dmc.SegmentedControl(
                id={"type": "param-instant", "key": "keep_inside"},
                value="keep" if bool(p.get("keep_inside", True)) else "exclude",
                size="xs",
                data=[{"value": "keep", "label": "Keep Inside"}, {"value": "exclude", "label": "Exclude Inside"}],
            )
        )
        if in_kind in ("runs", "average_waveforms"):
            vmin, vmax = _voltage_bounds(session, tab, blk)
            mode_opts = (
                [
                    {"value": "peak", "label": "Peak"},
                    {"value": "trigger", "label": "Trigger"},
                    {"value": "stay_inside", "label": "Stay Inside"},
                    {"value": "crop", "label": "Crop"},
                ]
                if in_kind == "average_waveforms"
                else [
                    {"value": "peak", "label": "Peak"},
                    {"value": "trigger", "label": "Trigger"},
                    {"value": "stay_inside", "label": "Stay Inside"},
                ]
            )
            controls.extend(
                [
                    dmc.SegmentedControl(
                        id={"type": "param-instant", "key": "cut_mode"},
                        value=cmode,
                        size="xs",
                        data=mode_opts,
                    ),
                    dmc.Group(
                        [
                            dmc.Switch(id={"type": "param-switch-instant", "key": "use_y_min"}, label="V min", checked=bool(p.get("use_y_min", False)), size="xs"),
                            dmc.Switch(id={"type": "param-switch-instant", "key": "use_y_max"}, label="V max", checked=bool(p.get("use_y_max", True)), size="xs"),
                        ],
                        gap="md",
                    ),
                    dmc.Group(
                        [
                            dmc.TextInput(id={"type": "param-deferred", "key": "y_min"}, label="V min [V]", placeholder=f"{vmin:.4g}", value="" if p.get("y_min") is None else f"{p['y_min']:.8g}", size="xs", style={"flex": 1}),
                            dmc.TextInput(id={"type": "param-deferred", "key": "y_max"}, label="V max [V]", placeholder=f"{vmax:.4g}", value="" if p.get("y_max") is None else f"{p['y_max']:.8g}", size="xs", style={"flex": 1}),
                        ],
                        gap="xs",
                    ),
                    dmc.Group(
                        [
                            dmc.Switch(id={"type": "param-switch-instant", "key": "use_x_min"}, label="T min", checked=bool(p.get("use_x_min", False)), size="xs"),
                            dmc.Switch(id={"type": "param-switch-instant", "key": "use_x_max"}, label="T max", checked=bool(p.get("use_x_max", False)), size="xs"),
                        ],
                        gap="md",
                    ),
                    dmc.Group(
                        [
                            dmc.TextInput(id={"type": "param-deferred", "key": "x_min"}, label="T min [ns]", placeholder=f"{t_min:.1f}", value="" if p.get("x_min") is None else f"{p['x_min']:.8g}", size="xs", style={"flex": 1}),
                            dmc.TextInput(id={"type": "param-deferred", "key": "x_max"}, label="T max [ns]", placeholder=f"{t_max:.1f}", value="" if p.get("x_max") is None else f"{p['x_max']:.8g}", size="xs", style={"flex": 1}),
                        ],
                        gap="xs",
                    ),
                ]
            )
        else:  # features
            faxes = resolve_visual_cut_axes(p.get("feature_axes"), p.get("cut_mode"))
            rel_mode = str(p.get("relative_mode") or "absolute")
            fit_var_opts = [
                {"value": v.name, "label": f"{v.name} [{v.kind}]"}
                for v in avail_vars
                if v.kind in ("fit", "fit_collection")
            ]
            controls.extend(
                [
                    dmc.SegmentedControl(
                        id={"type": "param-instant", "key": "relative_mode"},
                        value=rel_mode,
                        size="xs",
                        data=[
                            {"value": "absolute", "label": "Absolute"},
                            {"value": "fit_multiplier", "label": "× Fit μ"},
                            {"value": "fit_sigma", "label": "Fit μ ± kσ"},
                        ],
                    ),
                ]
            )
            if rel_mode in ("fit_multiplier", "fit_sigma"):
                controls.extend(
                    [
                        dmc.Select(
                            id={"type": "param-instant", "key": "x_column"},
                            label="Feature column",
                            value=p.get("x_column", "area_vs"),
                            data=metric_opts,
                            size="xs",
                        ),
                        dmc.Select(
                            id={"type": "param-instant", "key": "ref_fit_var"},
                            label="Reference Fit (single or batch)",
                            placeholder="Select upstream Fit / FitCollection",
                            value=p.get("ref_fit_var", ""),
                            data=fit_var_opts,
                            size="xs",
                        ),
                        dmc.Group(
                            [
                                dmc.NumberInput(
                                    id={"type": "param-deferred", "key": "rel_lo"},
                                    label="Low × μ" if rel_mode == "fit_multiplier" else "-k σ",
                                    value=float(p.get("rel_lo") if p.get("rel_lo") is not None else (0.98 if rel_mode == "fit_multiplier" else 1.5)),
                                    step=0.05,
                                    decimalScale=3,
                                    size="xs",
                                    style={"flex": 1},
                                ),
                                dmc.NumberInput(
                                    id={"type": "param-deferred", "key": "rel_hi"},
                                    label="High × μ" if rel_mode == "fit_multiplier" else "+k σ",
                                    value=float(p.get("rel_hi") if p.get("rel_hi") is not None else (1.10 if rel_mode == "fit_multiplier" else 1.5)),
                                    step=0.05,
                                    decimalScale=3,
                                    size="xs",
                                    style={"flex": 1},
                                ),
                            ],
                            gap="xs",
                        ),
                    ]
                )
            else:
                controls.extend(
                    [
                        dmc.SegmentedControl(
                            id={"type": "param-instant", "key": "cut_mode"},
                            value=cmode,
                            size="xs",
                            data=[
                                {"value": "in_region", "label": "In Region"},
                                {"value": "trigger_run", "label": "Trigger (Whole Run)"},
                            ],
                        ),
                        dmc.SegmentedControl(
                            id={"type": "param-instant", "key": "feature_axes"},
                            value=faxes,
                            size="xs",
                            data=[{"value": "1d_x", "label": "1D X"}, {"value": "1d_y", "label": "1D Y"}, {"value": "2d_box", "label": "2D Box"}],
                        ),
                    ]
                )
                if faxes in ("1d_x", "2d_box"):
                    controls.extend(
                        [
                            dmc.Select(id={"type": "param-instant", "key": "x_column"}, label="X column", value=p.get("x_column", "area_vs"), data=metric_opts, size="xs"),
                            dmc.Group(
                                [
                                    dmc.Switch(id={"type": "param-switch-instant", "key": "use_x_min"}, label="X min", checked=bool(p.get("use_x_min", False)), size="xs"),
                                    dmc.Switch(id={"type": "param-switch-instant", "key": "use_x_max"}, label="X max", checked=bool(p.get("use_x_max", False)), size="xs"),
                                ],
                                gap="md",
                            ),
                            dmc.Group(
                                [
                                    dmc.TextInput(id={"type": "param-deferred", "key": "x_min"}, label="X min", value="" if p.get("x_min") is None else f"{p['x_min']:.8g}", size="xs", style={"flex": 1}),
                                    dmc.TextInput(id={"type": "param-deferred", "key": "x_max"}, label="X max", value="" if p.get("x_max") is None else f"{p['x_max']:.8g}", size="xs", style={"flex": 1}),
                                ],
                                gap="xs",
                            ),
                        ]
                    )
                if faxes in ("1d_y", "2d_box"):
                    controls.extend(
                        [
                            dmc.Select(id={"type": "param-instant", "key": "y_column"}, label="Y column", value=p.get("y_column", "peak_amplitude_v"), data=metric_opts, size="xs"),
                            dmc.Group(
                                [
                                    dmc.Switch(id={"type": "param-switch-instant", "key": "use_y_min"}, label="Y min", checked=bool(p.get("use_y_min", False)), size="xs"),
                                    dmc.Switch(id={"type": "param-switch-instant", "key": "use_y_max"}, label="Y max", checked=bool(p.get("use_y_max", False)), size="xs"),
                                ],
                                gap="md",
                            ),
                            dmc.Group(
                                [
                                    dmc.TextInput(id={"type": "param-deferred", "key": "y_min"}, label="Y min", value="" if p.get("y_min") is None else f"{p['y_min']:.8g}", size="xs", style={"flex": 1}),
                                    dmc.TextInput(id={"type": "param-deferred", "key": "y_max"}, label="Y max", value="" if p.get("y_max") is None else f"{p['y_max']:.8g}", size="xs", style={"flex": 1}),
                                ],
                                gap="xs",
                            ),
                        ]
                    )
            adv_vc = [
                dmc.Switch(
                    id={"type": "param-switch-instant", "key": "sync_masked_runs"},
                    label="Also emit synced masked waveforms (_runs)",
                    checked=bool(p.get("sync_masked_runs", True)),
                    size="xs",
                )
            ]
            if rel_mode in ("fit_multiplier", "fit_sigma"):
                adv_vc.append(
                    dmc.TextInput(
                        id={"type": "param-deferred", "key": "ref_param"},
                        label="Reference fit parameter name",
                        value=str(p.get("ref_param") or "mean"),
                        size="xs",
                    )
                )
            controls.append(_adv_section(adv_vc, active_count=int(not bool(p.get("sync_masked_runs", True)))))

        controls.append(
            dmc.Button("Clear Cut Bounds", id={"type": "btn-clear-cut", "block_id": blk.block_id}, color="orange", variant="light", size="xs")
        )

    elif btype == "compute_fn":
        all_var_opts = [
            {
                "value": v.name,
                "label": f"{v.name} [{v.kind}]" + (f" ({session.tabs[v.producer_tab_id].title})" if v.producer_tab_id != tab.tab_id and v.producer_tab_id in session.tabs else ""),
            }
            for v in avail_vars
        ]
        preset_opts = [{"value": k, "label": spec["label"]} for k, spec in COMPUTE_PRESETS.items()]
        controls.extend(
            [
                dmc.Select(
                    id={"type": "param-instant", "key": "preset"},
                    label="Starter template",
                    value=p.get("preset", "custom"),
                    data=preset_opts,
                    size="xs",
                ),
                dmc.MultiSelect(
                    id={"type": "param-instant", "key": "source_vars"},
                    label="Input variable(s) (also injected by name)",
                    placeholder="Optional (meta & run_metadata always available)",
                    value=[v for v in (p.get("source_vars") or []) if any(o["value"] == v for o in all_var_opts)],
                    data=all_var_opts,
                    size="xs",
                ),
                dmc.Switch(
                    id={"type": "param-switch-instant", "key": "sync_to_metadata"},
                    label="Sync computed columns to Run Metadata",
                    checked=bool(p.get("sync_to_metadata", False)),
                    size="xs",
                ),
                dmc.Textarea(
                    id={"type": "param-deferred", "key": "code"},
                    label="Python calculation (assign to `result`)",
                    value=str(p.get("code") or ""),
                    minRows=7,
                    autosize=True,
                    spellCheck=False,
                    styles={"input": {"fontFamily": "monospace", "fontSize": "11px"}},
                ),
            ]
        )

    elif btype == "waveform_view":
        is_avg = in_kind == "average_waveforms"
        mode_opts = (
            [{"value": "multi_average", "label": "Multi-Run Average"}, {"value": "average", "label": "Single Average (±1σ)"}]
            if is_avg
            else [{"value": "overlay", "label": "Overlay Waveforms"}, {"value": "persistence", "label": "2D Persistence Map"}]
        )
        cur_mode = p.get("view_mode", mode_opts[0]["value"])
        if cur_mode not in [o["value"] for o in mode_opts]:
            cur_mode = mode_opts[0]["value"]
        controls.extend(
            [
                dmc.Select(id={"type": "param-instant", "key": "view_mode"}, label="Plot mode", value=cur_mode, data=mode_opts, size="xs"),
                dmc.Select(id={"type": "param-instant", "key": "run_name"}, label="Run", value=p.get("run_name", ""), data=run_opts, size="xs"),
                dmc.SegmentedControl(id={"type": "param-instant", "key": "time_unit"}, value=p.get("time_unit", "ns"), data=["ns", "us", "s"]),
            ]
        )
        if is_avg:
            controls.extend(
                [
                    dmc.Switch(id={"type": "param-switch-instant", "key": "normalize_peak"}, label="Normalize peak", checked=bool(p.get("normalize_peak", False))),
                    dmc.Switch(id={"type": "param-switch-instant", "key": "show_std_band"}, label="Show ±1σ band (Single)", checked=bool(p.get("show_std_band", True))),
                ]
            )
        elif cur_mode == "overlay":
            controls.extend(
                [
                    dmc.Text(f"Max overlay traces: {p.get('max_traces', 25)}", id={"type": "slider-readout", "key": "max_traces"}, size="xs", fw=600, mt=4),
                    dmc.Slider(id={"type": "param-deferred", "key": "max_traces"}, min=5, max=150, step=5, value=int(p.get("max_traces") or 25), updatemode="drag", labelAlwaysOn=False, mt=4, mb=6),
                    _adv_section(
                        [
                            dmc.Switch(
                                id={"type": "param-switch-instant", "key": "highlight_anomalous_baseline"},
                                label="Dash traces with anomalous baseline",
                                checked=bool(p.get("highlight_anomalous_baseline", False)),
                                size="xs",
                            ),
                            dmc.NumberInput(
                                id={"type": "param-deferred", "key": "anomaly_threshold_mv"},
                                label="Baseline deviation threshold [mV] (0 = off)",
                                value=float(p.get("anomaly_threshold_mv") if p.get("anomaly_threshold_mv") not in (None, "") else 5.0),
                                min=0.0,
                                step=0.05,
                                decimalScale=6,
                                size="xs",
                            ),
                        ],
                        active_count=int(bool(p.get("highlight_anomalous_baseline", False))),
                    ),
                ]
            )

    elif btype == "histogram_view":
        dmode = p.get("dist_mode", "multi_hist")
        controls.append(
            dmc.Select(
                id={"type": "param-instant", "key": "dist_mode"},
                label="Histogram mode",
                value=dmode,
                data=[
                    {"value": "multi_hist", "label": "Multi-Run Overlay"},
                    {"value": "single_hist", "label": "Single Run"},
                    {"value": "separate_hist", "label": "Side-by-Side Metrics"},
                ],
                size="xs",
            )
        )
        if dmode != "multi_hist":
            controls.append(dmc.Select(id={"type": "param-instant", "key": "run_name"}, label="Run", value=p.get("run_name", ""), data=run_opts, size="xs"))
        if dmode == "separate_hist":
            controls.append(dmc.MultiSelect(id={"type": "param-instant", "key": "metrics"}, label="Metrics", value=p.get("metrics", ["peak_amplitude_v", "area_vs"]), data=metric_opts, size="xs"))
        else:
            controls.append(dmc.Select(id={"type": "param-instant", "key": "metric"}, label="Metric", value=p.get("metric", "area_vs"), data=metric_opts, size="xs"))
        controls.extend(
            [
                dmc.Switch(id={"type": "param-switch-instant", "key": "log_y"}, label="Log Y axis", checked=bool(p.get("log_y", False))),
                dmc.Switch(id={"type": "param-switch-instant", "key": "normalize_area"}, label="Normalize area", checked=bool(p.get("normalize_area", True))),
                build_bins_control("bins", p.get("bins"), label="Bins", default_val=BINS_DEFAULT),
            ]
        )

    elif btype == "scatter_view":
        smode = p.get("scatter_mode", "multi_scatter")
        controls.append(
            dmc.SegmentedControl(
                id={"type": "param-instant", "key": "scatter_mode"},
                value=smode,
                data=[{"value": "multi_scatter", "label": "Multi-Run"}, {"value": "single_scatter", "label": "Single"}, {"value": "density", "label": "2D Density"}],
            )
        )
        if smode != "multi_scatter":
            controls.append(dmc.Select(id={"type": "param-instant", "key": "run_name"}, label="Run", value=p.get("run_name", ""), data=run_opts, size="xs"))
        controls.extend(
            [
                dmc.Select(id={"type": "param-instant", "key": "x_column"}, label="X metric", value=p.get("x_column", "peak_amplitude_v"), data=metric_opts, size="xs"),
                dmc.Select(id={"type": "param-instant", "key": "y_column"}, label="Y metric", value=p.get("y_column", "area_vs"), data=metric_opts, size="xs"),
            ]
        )

    elif btype == "output_view":
        src_vars = collect_output_source_vars(session, tab, blk, tab.variables)
        param_opts = available_output_param_options(src_vars)
        controls.extend(
            build_output_inspector_controls(
                session=session,
                tab=tab,
                blk=blk,
                avail_vars=avail_vars,
                src_vars=src_vars,
                param_opts=param_opts,
                metric_opts=metric_opts,
            )
        )

    elif btype == "curve_fit":
        mchoice = p.get("model_choice", "gaussian")
        ftarget = p.get("features_target", "histogram")

        # Section 1: Data Target (strictly tailored to input kind!)
        if in_kind == "features":
            controls.append(
                dmc.SegmentedControl(
                    id={"type": "param-instant", "key": "features_target"},
                    value=ftarget,
                    size="xs",
                    data=[{"value": "histogram", "label": "1D Histogram"}, {"value": "scatter", "label": "2D XY Scatter"}],
                )
            )
            if ftarget == "histogram":
                controls.extend(
                    [
                        dmc.Select(id={"type": "param-instant", "key": "metric"}, label="Histogram metric", value=p.get("metric", "area_vs"), data=metric_opts, size="xs"),
                        build_bins_control("bins", p.get("bins"), label="Histogram bins", default_val=BINS_DEFAULT),
                        dmc.Switch(
                            id={"type": "param-switch-instant", "key": "rebin_to_fit_range"},
                            label="Rebin histogram to Fit Range",
                            checked=bool(p.get("rebin_to_fit_range", True)),
                            size="xs",
                        ),
                    ]
                )
            else:
                controls.extend(
                    [
                        dmc.Select(id={"type": "param-instant", "key": "x_column"}, label="X column", value=p.get("x_column") or "peak_amplitude_v", data=metric_opts, size="xs"),
                        dmc.Select(id={"type": "param-instant", "key": "y_column"}, label="Y column", value=p.get("y_column") or "area_vs", data=metric_opts, size="xs"),
                    ]
                )
        elif in_kind in ("table", "fit_collection") and in_var_obj is not None and not in_var_obj.is_preview and in_var_obj.value is not None:
            col_labels = in_var_obj.metadata.get("column_labels") if isinstance(in_var_obj.metadata, dict) else {}
            if in_kind == "table":
                df_t: pd.DataFrame = in_var_obj.value
                tcols = [str(c) for c in df_t.columns if c != "run_name" and not str(c).endswith("_err")]
                ecols = [{"value": "", "label": "Auto (<Y>_err)"}] + [{"value": str(c), "label": str(c)} for c in df_t.columns if str(c).endswith("_err")]
            else:
                first_fr = next(iter(in_var_obj.value.values())) if in_var_obj.value else None
                tcols = ["run_index"] + list(session.run_metadata_columns) + (list(first_fr.parameter_names) if first_fr else [])
                ecols = [{"value": "", "label": "Auto (<Y>_err)"}]
            tcol_opts = [
                {
                    "value": c,
                    "label": f"{pretty_axis_label(c, col_labels)} ({c})" if (col_labels and c in col_labels and col_labels[c] != c) else c,
                }
                for c in tcols
            ]
            controls.extend(
                [
                    dmc.Select(id={"type": "param-instant", "key": "x_column"}, label="X column", value=p.get("x_column") or (tcols[0] if tcols else ""), data=tcol_opts, size="xs"),
                    dmc.Select(id={"type": "param-instant", "key": "y_column"}, label="Y column", value=p.get("y_column") or (tcols[1] if len(tcols) > 1 else ""), data=tcol_opts, size="xs"),
                    dmc.Select(id={"type": "param-instant", "key": "y_err_column"}, label="Y error column", value=p.get("y_err_column", ""), data=ecols, size="xs"),
                ]
            )
        else:
            controls.append(dmc.Text("Target: Average Waveform (Voltage vs Time [s], range in ns).", size="xs", c="dimmed"))

        # Section 2: Model & Parameters (strictly tailored to chosen model!)
        controls.extend(
            [
                dmc.Divider(label="Model", labelPosition="left"),
                dmc.Select(id={"type": "param-instant", "key": "model_choice"}, label="Fit model", value=mchoice, data=FIT_MODEL_OPTIONS, size="xs"),
            ]
        )
        if mchoice == "multi_gaussian":
            controls.extend(
                [
                    dmc.Text(f"Peaks: {p.get('num_peaks', 4)}", id={"type": "slider-readout", "key": "num_peaks"}, size="xs", fw=600, mt=2),
                    dmc.Slider(id={"type": "param-deferred", "key": "num_peaks"}, min=2, max=10, step=1, value=int(p.get("num_peaks") or 4), updatemode="drag", labelAlwaysOn=False, mb=4),
                    dmc.Switch(id={"type": "param-switch-instant", "key": "with_linear_bg"}, label="Add linear background", checked=bool(p.get("with_linear_bg", False)), size="xs"),
                    dmc.Switch(id={"type": "param-switch-instant", "key": "show_components"}, label="Show individual Gaussian components", checked=bool(p.get("show_components", True)), size="xs"),
                ]
            )
        elif mchoice == "custom":
            controls.append(
                dmc.Textarea(
                    id={"type": "param-deferred", "key": "custom_code"},
                    label="Custom Python function",
                    value=p.get("custom_code", ""),
                    minRows=3,
                    autosize=True,
                    spellCheck=False,
                    styles={"input": {"fontFamily": "monospace", "fontSize": "11px"}},
                )
            )

        # Section 3: Fit Range (Basic) & Advanced Fit Options
        controls.append(dmc.Divider(label="Fit Range & Display", labelPosition="left"))
        range_unit = " [ns]" if in_kind in ("average_waveforms", "runs") else ""
        controls.append(
            dmc.Group(
                [
                    dmc.TextInput(id={"type": "param-deferred", "key": "fit_min"}, label=f"Fit min{range_unit}", placeholder="Full", value="" if p.get("fit_min") is None else f"{p['fit_min']:.8g}", size="xs", style={"flex": 1}),
                    dmc.TextInput(id={"type": "param-deferred", "key": "fit_max"}, label=f"Fit max{range_unit}", placeholder="Full", value="" if p.get("fit_max") is None else f"{p['fit_max']:.8g}", size="xs", style={"flex": 1}),
                ],
                gap="xs",
            )
        )
        scoped_runs_fit = (tab.resolved_scopes.get(blk.block_id) or ("", avail_run_names))[1]
        if len(scoped_runs_fit) > 1 and in_kind not in ("table", "fit_collection"):
            controls.append(
                dmc.SegmentedControl(
                    id={"type": "param-instant", "key": "display_mode"},
                    value=p.get("display_mode", "overlay"),
                    size="xs",
                    data=[{"value": "overlay", "label": "All Runs Overlaid"}, {"value": "single", "label": "Inspect Single Run"}],
                )
            )
            if p.get("display_mode") == "single":
                controls.append(
                    dmc.Select(
                        id={"type": "param-instant", "key": "inspect_run"},
                        label="Inspect run",
                        value=p.get("inspect_run") if p.get("inspect_run") in scoped_runs_fit else scoped_runs_fit[0],
                        data=scoped_runs_fit,
                        size="xs",
                    )
                )

        adv_fit: list[Any] = [
            dmc.Group(
                [
                    dmc.Switch(id={"type": "param-switch-instant", "key": "auto_guess"}, label="Auto guess", checked=bool(p.get("auto_guess", True)), size="xs"),
                    dmc.Switch(id={"type": "param-switch-instant", "key": "use_errors"}, label="Use errors", checked=bool(p.get("use_errors", True)), size="xs"),
                ],
                gap="md",
            ),
            dmc.TextInput(
                id={"type": "param-deferred", "key": "initial_guess"},
                label="Initial guess (optional override)",
                placeholder="e.g. mean=2e-8, sigma=3e-9",
                value=str(p.get("initial_guess") or ""),
                size="xs",
            ),
            dmc.TextInput(
                id={"type": "param-deferred", "key": "bounds_text"},
                label="Bounds (optional)",
                placeholder="e.g. tau=1e-9:1e-6, amplitude=0:inf",
                value=str(p.get("bounds_text") or ""),
                size="xs",
            ),
        ]
        if mchoice in ("gaussian_linear", "gaussian_exp"):
            adv_fit.append(
                dmc.Switch(
                    id={"type": "param-switch-instant", "key": "show_background"},
                    label="Show dotted background curve",
                    checked=bool(p.get("show_background", True)),
                    size="xs",
                )
            )
        if mchoice == "double_exponential":
            adv_fit.append(
                dmc.Switch(
                    id={"type": "param-switch-instant", "key": "multi_start"},
                    label="Multi-start initialization (fast+slow)",
                    checked=bool(p.get("multi_start", True)),
                    size="xs",
                )
            )
        if in_kind in ("average_waveforms", "runs"):
            adv_fit.extend(
                [
                    dmc.Switch(
                        id={"type": "param-switch-instant", "key": "peak_relative_start"},
                        label="Start fit at peak + offset (tail fits)",
                        checked=bool(p.get("peak_relative_start", False)),
                        size="xs",
                    ),
                    dmc.Group(
                        [
                            dmc.SegmentedControl(
                                id={"type": "param-instant", "key": "peak_offset_mode"},
                                value=str(p.get("peak_offset_mode") or "samples"),
                                size="xs",
                                data=[{"value": "samples", "label": "Samples"}, {"value": "ns", "label": "ns"}],
                                style={"flex": 1},
                            ),
                            dmc.NumberInput(
                                id={"type": "param-deferred", "key": "peak_offset_val"},
                                value=float(p.get("peak_offset_val") if p.get("peak_offset_val") not in (None, "") else 5.0),
                                step=1.0,
                                decimalScale=2,
                                size="xs",
                                style={"flex": 0.9},
                            ),
                        ],
                        gap="xs",
                    ),
                ]
            )
        if len(scoped_runs_fit) > 1 and in_kind not in ("table", "fit_collection"):
            adv_fit.append(
                dmc.Switch(
                    id={"type": "param-switch-instant", "key": "per_run_ranges"},
                    label="Per-run fit ranges (optional override)",
                    checked=bool(p.get("per_run_ranges", False)),
                    size="xs",
                )
            )
            if p.get("per_run_ranges"):
                edit_rn = p.get("active_edit_run") if p.get("active_edit_run") in scoped_runs_fit else scoped_runs_fit[0]
                rr = (p.get("run_ranges") or {}).get(edit_rn)
                r0_s = f"{rr[0]:.8g}" if (rr and rr[0] is not None) else ""
                r1_s = f"{rr[1]:.8g}" if (rr and rr[1] is not None) else ""
                adv_fit.extend(
                    [
                        dmc.Select(
                            id={"type": "param-instant", "key": "active_edit_run"},
                            label="Edit range for run (drags purple lines)",
                            value=edit_rn,
                            data=scoped_runs_fit,
                            size="xs",
                        ),
                        dmc.Group(
                            [
                                dmc.TextInput(id={"type": "param-deferred", "key": f"per_run_fit:min:{edit_rn}"}, label=f"{edit_rn[:12]} min", placeholder="Shared", value=r0_s, size="xs", style={"flex": 1}),
                                dmc.TextInput(id={"type": "param-deferred", "key": f"per_run_fit:max:{edit_rn}"}, label=f"{edit_rn[:12]} max", placeholder="Shared", value=r1_s, size="xs", style={"flex": 1}),
                            ],
                            gap="xs",
                        ),
                    ]
                )
        adv_fit_n = (
            int(bool(str(p.get("initial_guess") or "").strip()))
            + int(bool(str(p.get("bounds_text") or "").strip()))
            + int(bool(p.get("peak_relative_start", False)))
            + int(bool(p.get("per_run_ranges", False)))
        )
        controls.append(_adv_section(adv_fit, active_count=adv_fit_n))
        controls.append(
            dmc.Button("Reset Fit Range (Full)", id={"type": "btn-clear-cut", "block_id": blk.block_id}, color="gray", variant="light", size="xs")
        )

    elif btype == "single_cell_calibration":
        scoped_runs_scc = (tab.resolved_scopes.get(blk.block_id) or ("", avail_run_names))[1]
        controls.extend(
            [
                dmc.Select(
                    id={"type": "param-instant", "key": "mode"},
                    label="Method",
                    value=p.get("mode", "peaks_linear"),
                    data=[
                        {"value": "peaks_linear", "label": "Finger peaks (linear fit)"},
                        {"value": "peaks_consecutive", "label": "Finger peaks (consecutive mean)"},
                        {"value": "feature_mean", "label": "Direct area mean"},
                        {"value": "gaussian_fit", "label": "Direct 1-cell Gaussian"},
                        {"value": "average_waveform_integral", "label": "Average waveform integral"},
                    ],
                    size="xs",
                ),
                dmc.Select(id={"type": "param-instant", "key": "metric"}, label="Metric", value=p.get("metric", "area_vs"), data=metric_opts, size="xs"),
                dmc.Text(f"Peaks: {p.get('num_peaks', 4)}", id={"type": "slider-readout", "key": "num_peaks"}, size="xs", fw=600, mt=4),
                dmc.Slider(id={"type": "param-deferred", "key": "num_peaks"}, min=2, max=8, step=1, value=int(p.get("num_peaks") or 4), updatemode="drag", labelAlwaysOn=False, mt=4, mb=6),
                build_bins_control("bins", p.get("bins"), label="Bins", default_val=120),
                dmc.TextInput(id={"type": "param-deferred", "key": "peak_centers"}, label="Optional peak centers (comma-separated)", value=p.get("peak_centers", ""), size="xs"),
            ]
        )
        if len(scoped_runs_scc) > 1:
            controls.append(
                dmc.SegmentedControl(
                    id={"type": "param-instant", "key": "display_mode"},
                    value=p.get("display_mode", "overlay"),
                    size="xs",
                    data=[{"value": "overlay", "label": "All Runs Summary"}, {"value": "single", "label": "Inspect Single Run"}],
                )
            )
            if p.get("display_mode") == "single":
                controls.append(
                    dmc.Select(
                        id={"type": "param-instant", "key": "inspect_run"},
                        label="Inspect run",
                        value=p.get("inspect_run") if p.get("inspect_run") in scoped_runs_scc else scoped_runs_scc[0],
                        data=scoped_runs_scc,
                        size="xs",
                    )
                )

    elif btype == "light_yield":
        scoped_runs_ly = (tab.resolved_scopes.get(blk.block_id) or ("", avail_run_names))[1]
        calib_opts = [{"value": cname, "label": cname} for cname in session.available_calibrations(tab.tab_id)]
        meta_col_opts = [{"value": "", "label": "None (use constant below)"}] + [
            {"value": c, "label": f"Metadata · {c}"} for c in session.run_metadata_columns
        ]
        is_fit_input = in_kind in ("fit", "fit_collection")
        fr = f"[{p.get('fit_min'):.4g}, {p.get('fit_max'):.4g}]" if (p.get("fit_min") is not None and p.get("fit_max") is not None) else "Auto (X-Select Histogram)"
        controls.extend(
            [
                dmc.Alert(
                    "WIP: all current scaling factors are explicit below (SiPM non-linearity curve planned for a future update).",
                    color="yellow",
                    variant="light",
                    p="xs",
                ),
                dmc.Select(id={"type": "param-instant", "key": "calib_name"}, label="1 p.e. calibration (single or batch)", value=p.get("calib_name", ""), data=calib_opts, placeholder="Run Single-Cell Calibration first", size="xs"),
                dmc.NumberInput(id={"type": "param-deferred", "key": "energy_kev"}, label="Gamma / radiation energy [keV]", value=float(p.get("energy_kev") or 511.0), min=1e-4, decimalScale=4, size="xs"),
                dmc.Switch(id={"type": "param-switch-instant", "key": "use_pde"}, label="Compute intrinsic ph/MeV (PDE & factors)", checked=bool(p.get("use_pde", True)), size="xs"),
                dmc.Text(f"SiPM PDE: {float(p.get('pde') or 0.4):.2f}", id={"type": "slider-readout", "key": "pde"}, size="xs", fw=600, mt=2),
                dmc.Slider(id={"type": "param-deferred", "key": "pde"}, min=0.05, max=1.0, step=0.01, value=float(p.get("pde") or 0.40), updatemode="drag", labelAlwaysOn=False, mt=2, mb=4),
                dmc.Group(
                    [
                        dmc.NumberInput(id={"type": "param-deferred", "key": "geometric_factor"}, label="Geometric factor", value=float(p.get("geometric_factor") if p.get("geometric_factor") not in (None, "") else 1.0), min=1e-6, step=0.05, decimalScale=6, size="xs", style={"flex": 1}),
                        dmc.NumberInput(id={"type": "param-deferred", "key": "systematic_rel_pct"}, label="Syst. error [%]", value=float(p.get("systematic_rel_pct") if p.get("systematic_rel_pct") not in (None, "") else 0.0), min=0.0, max=100.0, step=0.5, decimalScale=3, size="xs", style={"flex": 1}),
                    ],
                    gap="xs",
                ),
                dmc.Select(
                    id={"type": "param-instant", "key": "sipm_temp_factor_col"},
                    label="SiPM T-factor (Metadata column)",
                    value=str(p.get("sipm_temp_factor_col") or ""),
                    data=meta_col_opts,
                    size="xs",
                ),
                dmc.NumberInput(
                    id={"type": "param-deferred", "key": "sipm_temp_factor_const"},
                    label="SiPM T-factor (constant fallback)",
                    value=float(p.get("sipm_temp_factor_const") if p.get("sipm_temp_factor_const") not in (None, "") else 1.0),
                    min=1e-6,
                    step=0.05,
                    decimalScale=6,
                    size="xs",
                ),
            ]
        )
        adv_ly: list[Any] = []
        if is_fit_input:
            adv_ly.append(
                dmc.TextInput(
                    id={"type": "param-deferred", "key": "fit_param"},
                    label="Peak parameter in upstream Fit",
                    value=str(p.get("fit_param") or "mean"),
                    size="xs",
                )
            )
        else:
            adv_ly.extend(
                [
                    dmc.Switch(id={"type": "param-switch-instant", "key": "with_linear_bg"}, label="Linear background under photopeak", checked=bool(p.get("with_linear_bg", True)), size="xs"),
                    dmc.Switch(id={"type": "param-switch-instant", "key": "with_exp_bg"}, label="Exponential background (gaus+exp)", checked=bool(p.get("with_exp_bg", False)), size="xs"),
                    dmc.Switch(id={"type": "param-switch-instant", "key": "add_pe_column"}, label="Add 'photoelectrons' column", checked=bool(p.get("add_pe_column", True)), size="xs"),
                    build_bins_control("bins", p.get("bins"), label="Photopeak histogram bins", default_val=BINS_DEFAULT),
                    dmc.Code(f"Photopeak range: {fr}", block=True),
                ]
            )
        controls.append(_adv_section(adv_ly, active_count=int(bool(p.get("with_exp_bg", False)))))
        if len(scoped_runs_ly) > 1 and not is_fit_input:
            controls.append(
                dmc.SegmentedControl(
                    id={"type": "param-instant", "key": "display_mode"},
                    value=p.get("display_mode", "overlay"),
                    size="xs",
                    data=[{"value": "overlay", "label": "All Runs Overlaid"}, {"value": "single", "label": "Inspect Single Run"}],
                )
            )
            if p.get("display_mode") == "single":
                controls.append(
                    dmc.Select(
                        id={"type": "param-instant", "key": "inspect_run"},
                        label="Inspect run",
                        value=p.get("inspect_run") if p.get("inspect_run") in scoped_runs_ly else scoped_runs_ly[0],
                        data=scoped_runs_ly,
                        size="xs",
                    )
                )

    controls.extend(
        [
            dmc.Divider(mt=4),
            dmc.TextInput(
                id={"type": "param-instant", "key": "__comment__"},
                label="Comment",
                placeholder="Optional note...",
                value=blk.comment,
                debounce=True,
                size="xs",
            ),
        ]
    )

    return dmc.Stack(controls, gap="xs")


def render_variables_inspector(session: StudioSession, tab: AnalysisTab) -> dmc.Stack:
    all_vars = dict(tab.variables)
    for name, art in session.shared_artifacts.items():
        if name not in all_vars:
            all_vars[name] = art

    if not all_vars:
        return dmc.Stack([dmc.Text("No variables yet. Load data to inspect variables in tabular format.", size="xs", c="dimmed")])

    chosen = tab.selected_var_name if tab.selected_var_name in all_vars else next(iter(all_vars.keys()))
    var = ensure_variable_table(session, all_vars[chosen])
    owner_title = session.tabs[var.producer_tab_id].title if var.producer_tab_id in session.tabs else "Session"

    children: list[Any] = [
        dmc.Group(
            [
                dmc.Badge(var.kind, size="xs", color="blue", variant="light"),
                dmc.Badge(f"Tab: {owner_title}", size="xs", color="gray", variant="light"),
                dmc.Badge("Pinned", size="xs", color="violet") if var.pinned else html.Span(),
            ],
            gap=4,
        ),
        dmc.Text(var.summary, size="xs", fw=600),
    ]

    if var.table_head and var.table_rows:
        children.append(
            render_sortable_table(
                var.table_head,
                var.table_rows,
                table_scope="var_inspect",
                sort_col=tab.var_sort_col,
                sort_asc=tab.var_sort_asc,
                max_height="340px",
            )
        )
    else:
        children.append(dmc.Text("No tabular summary rows for this variable.", size="xs", c="dimmed"))

    overview_rows = [[v.name, v.kind, "Yes" if v.pinned else "No", v.summary] for v in all_vars.values()]
    children.extend(
        [
            dmc.Divider(label="All Variables in Scope", labelPosition="left", mt="sm"),
            render_sortable_table(
                ["Name", "Type", "Pinned", "Summary"],
                overview_rows,
                table_scope="var_overview",
                sort_col=tab.overview_sort_col,
                sort_asc=tab.overview_sort_asc,
                max_height="220px",
            ),
        ]
    )
    return dmc.Stack(children, gap="xs")


# ---------------------------------------------------------------------------
# Main 3-Zone AppShell
# ---------------------------------------------------------------------------


def build_layout(
    default_data_dir: str | None = None,
    initial_session_id: str | None = None,
    initial_theme: dict[str, Any] | None = None,
    initial_project_path: str | None = None,
) -> dmc.MantineProvider:
    initial_dir = default_data_dir or str(Path.cwd())
    default_project_dir = resolve_writable_project_dir(default_data_dir)
    from pulselab_studio import STUDIO_VERSION
    initial_session = initial_session_id or str(uuid.uuid4())
    active_theme = initial_theme if isinstance(initial_theme, dict) and initial_theme else resolve_theme()
    theme_name = str(active_theme.get("name") or "soft_dark")
    if theme_name not in STUDIO_THEMES:
        theme_name = "soft_dark"
    initial_remotes = pl.list_rclone_remotes()
    initial_subfolders = list_immediate_subfolders(initial_dir)

    header = dmc.AppShellHeader(
        className="pl-header-bar",
        children=dmc.Group(
            [
                # Left Zone: Sidebar toggle + Brand lockup + Runs pill + Activity indicator
                dmc.Group(
                    [
                        dmc.Tooltip(
                            label="Toggle left sidebar",
                            openDelay=350,
                            children=dmc.Button(
                                "☰",
                                id="btn-toggle-left",
                                size="compact-sm",
                                variant="subtle",
                                color="gray",
                                radius="sm",
                                h=28,
                                px=8,
                            ),
                        ),
                        dmc.Group(
                            [
                                html.Span(className="pl-brand-dot"),
                                dmc.Text("PulseLab", size="sm", fw=700, style={"letterSpacing": "-0.015em"}),
                                dmc.Text("Studio", size="sm", fw=500, c="blue.4", style={"letterSpacing": "-0.01em"}),
                            ],
                            gap=5,
                            wrap="nowrap",
                            align="center",
                        ),
                        dmc.Badge(
                            "0 runs",
                            id="badge-global-runs",
                            size="xs",
                            color="gray",
                            variant="light",
                            radius="xl",
                        ),
                        html.Div(
                            id="studio-busy-indicator",
                            children=[
                                html.Span(className="pl-busy-spinner"),
                                html.Span("Working…"),
                            ],
                        ),
                    ],
                    gap="xs",
                    wrap="nowrap",
                    style={"flexShrink": 0},
                ),
                # Center Zone: Unified Tab Dock (Tabs + Tab Tools + Inline Rename)
                html.Div(
                    style={
                        "flex": "1 1 auto",
                        "minWidth": 0,
                        "display": "flex",
                        "justifyContent": "center",
                        "padding": "0 8px",
                    },
                    children=html.Div(
                        className="pl-header-pill",
                        style={"maxWidth": "100%"},
                        children=[
                            html.Div(id="top-tab-strip", className="pl-tab-scroll"),
                            html.Span(className="pl-header-sep"),
                            dmc.Tooltip(
                                label="New analysis tab",
                                openDelay=350,
                                children=dmc.Button(
                                    "+ Tab",
                                    id="btn-new-tab",
                                    size="compact-xs",
                                    variant="light",
                                    color="teal",
                                    radius="sm",
                                    h=26,
                                    px=8,
                                ),
                            ),
                            dmc.Tooltip(
                                label="Duplicate active tab",
                                openDelay=350,
                                children=dmc.Button(
                                    "Dup",
                                    id="btn-dup-tab",
                                    size="compact-xs",
                                    variant="subtle",
                                    color="gray",
                                    radius="sm",
                                    h=26,
                                    px=7,
                                ),
                            ),
                            dmc.Tooltip(
                                label="Move tab left",
                                openDelay=350,
                                children=dmc.Button(
                                    "‹",
                                    id="btn-tab-left",
                                    size="compact-xs",
                                    variant="subtle",
                                    color="gray",
                                    radius="sm",
                                    h=26,
                                    px=7,
                                ),
                            ),
                            dmc.Tooltip(
                                label="Move tab right",
                                openDelay=350,
                                children=dmc.Button(
                                    "›",
                                    id="btn-tab-right",
                                    size="compact-xs",
                                    variant="subtle",
                                    color="gray",
                                    radius="sm",
                                    h=26,
                                    px=7,
                                ),
                            ),
                            dmc.Tooltip(
                                label="Close active tab",
                                openDelay=350,
                                children=dmc.Button(
                                    "×",
                                    id="btn-close-tab",
                                    size="compact-xs",
                                    variant="subtle",
                                    color="red",
                                    radius="sm",
                                    h=26,
                                    px=7,
                                ),
                            ),
                            html.Span(className="pl-header-sep"),
                            dmc.TextInput(
                                id="input-rename-tab",
                                placeholder="Tab name…",
                                size="xs",
                                radius="sm",
                                styles={
                                    "input": {
                                        "height": "26px",
                                        "minHeight": "26px",
                                        "fontSize": "12px",
                                        "backgroundColor": "var(--pl-bg-input)",
                                        "borderColor": "var(--pl-border)",
                                    }
                                },
                                style={"width": "106px"},
                            ),
                            dmc.Tooltip(
                                label="Rename active tab (or press Enter)",
                                openDelay=350,
                                children=dmc.Button(
                                    "Rename",
                                    id="btn-rename-tab",
                                    size="compact-xs",
                                    variant="light",
                                    color="blue",
                                    radius="sm",
                                    h=26,
                                    px=8,
                                ),
                            ),
                        ],
                    ),
                ),
                # Right Zone: View Controls Pill + Workspace Actions Pill + Right Sidebar Toggle
                dmc.Group(
                    [
                        html.Div(
                            className="pl-header-pill",
                            children=[
                                dmc.SegmentedControl(
                                    id="seg-grid-cols",
                                    value="2",
                                    size="xs",
                                    radius="sm",
                                    data=[{"value": "1", "label": "1 Col"}, {"value": "2", "label": "2 Col"}],
                                ),
                                html.Span(className="pl-header-sep"),
                                dmc.Select(
                                    id="select-studio-theme",
                                    value=theme_name,
                                    data=theme_select_options(),
                                    allowDeselect=False,
                                    size="xs",
                                    radius="sm",
                                    styles={
                                        "input": {
                                            "height": "26px",
                                            "minHeight": "26px",
                                            "fontSize": "12px",
                                            "backgroundColor": "var(--pl-bg-input)",
                                            "borderColor": "var(--pl-border)",
                                        }
                                    },
                                    style={"width": "102px"},
                                ),
                            ],
                        ),
                        html.Div(
                            className="pl-header-pill",
                            children=[
                                dmc.Tooltip(
                                    label="Save or open .pulselab project",
                                    openDelay=350,
                                    children=dmc.Button(
                                        "Project",
                                        id="btn-open-project-modal",
                                        size="compact-xs",
                                        color="teal",
                                        variant="light",
                                        radius="sm",
                                        h=26,
                                        px=10,
                                        fw=600,
                                    ),
                                ),
                                dmc.Tooltip(
                                    label="Generate Python script or Jupyter notebook",
                                    openDelay=350,
                                    children=dmc.Button(
                                        "</> Code & Export",
                                        id="btn-open-export-modal",
                                        size="compact-xs",
                                        color="indigo",
                                        variant="filled",
                                        radius="sm",
                                        h=26,
                                        px=10,
                                        fw=600,
                                    ),
                                ),
                            ],
                        ),
                        dmc.Tooltip(
                            label="Toggle right sidebar",
                            openDelay=350,
                            children=dmc.Button(
                                "☰",
                                id="btn-toggle-right",
                                size="compact-sm",
                                variant="subtle",
                                color="gray",
                                radius="sm",
                                h=28,
                                px=8,
                            ),
                        ),
                    ],
                    gap=6,
                    wrap="nowrap",
                    style={"flexShrink": 0},
                ),
            ],
            justify="space-between",
            align="center",
            h="100%",
            px="sm",
            gap="xs",
            wrap="nowrap",
        ),
    )

    left_navbar = dmc.AppShellNavbar(
        p="xs",
        children=[
            html.Div(
                id="pl-resize-left",
                className="pl-resize-handle",
                title="Drag to resize sidebar (double-click to reset)",
            ),
            html.Div(
                style={"display": "flex", "flexDirection": "column", "height": "100%", "minHeight": 0},
                children=[
                    html.Div(
                        id="left-sidebar-scroll",
                        style={"flex": 1, "minHeight": 0, "overflowY": "auto", "overflowX": "hidden", "paddingRight": "4px", "paddingBottom": "35vh"},
                        children=dmc.Tabs(
                id="left-sidebar-tabs",
                value="left-data",
                children=[
                    dmc.TabsList(
                        [
                            dmc.TabsTab("Data", value="left-data"),
                            dmc.TabsTab("Add Block", value="left-blocks"),
                            dmc.TabsTab("Pipeline", value="left-pipeline"),
                        ],
                        grow=True,
                    ),
                    dmc.TabsPanel(
                        value="left-data",
                        pt="xs",
                        children=dmc.Stack(
                            [
                                # 1. Browse & Load Card (clean, primary actions right up front!)
                                dmc.Paper(
                                    withBorder=True,
                                    p="xs",
                                    radius="sm",
                                    children=dmc.Stack(
                                        [
                                            dmc.Text("Browse & Load Data", size="xs", fw=700),
                                            dmc.TextInput(
                                                id="input-folder-path",
                                                label="Folder / Drive path",
                                                value=initial_dir,
                                                debounce=True,
                                                size="xs",
                                            ),
                                            dmc.Group(
                                                [
                                                    dmc.Button("↑ Up", id="btn-folder-up", size="xs", variant="light"),
                                                    dmc.Select(
                                                        id="select-subfolder",
                                                        placeholder="Jump to subfolder..." if initial_subfolders else "No subfolders",
                                                        data=initial_subfolders,
                                                        value=None,
                                                        searchable=True,
                                                        clearable=True,
                                                        size="xs",
                                                        style={"flex": 1},
                                                    ),
                                                ],
                                                gap=4,
                                            ),
                                            dmc.Group(
                                                [
                                                    dmc.Button("Scan Catalog", id="btn-scan-folder", size="xs", variant="light", style={"flex": 1}),
                                                    dmc.Button("Load Folder", id="btn-load-folder", size="xs", color="blue", style={"flex": 1.3}),
                                                ],
                                                gap="xs",
                                            ),
                                            dmc.Accordion(
                                                variant="separated",
                                                radius="xs",
                                                children=[
                                                    dmc.AccordionItem(
                                                        value="load-opts",
                                                        children=[
                                                            dmc.AccordionControl("Load Options"),
                                                            dmc.AccordionPanel(
                                                                dmc.Stack(
                                                                    [
                                                                        dmc.Select(
                                                                            id="select-folder-layout",
                                                                            label="Folder structure",
                                                                            value="auto",
                                                                            size="xs",
                                                                            data=[
                                                                                {"value": "auto", "label": "Auto (flat or 1 folder / run)"},
                                                                                {"value": "flat", "label": "Flat folder (files directly inside)"},
                                                                                {"value": "run_subfolders", "label": "Subfolder per run (waveforms/<run>/)"},
                                                                                {"value": "recursive", "label": "All subfolders (recursive)"},
                                                                            ],
                                                                        ),
                                                                        dmc.TextInput(
                                                                            id="input-processed-dir",
                                                                            label="Processed (.npz) cache folder",
                                                                            value=str(Path.home() / ".cache" / "pulselab" / "npz"),
                                                                            debounce=True,
                                                                            size="xs",
                                                                        ),
                                                                        dmc.Switch(
                                                                            id="switch-prefer-cache",
                                                                            label="Auto-load matching .npz if available",
                                                                            checked=True,
                                                                            size="xs",
                                                                        ),
                                                                        dmc.Group(
                                                                            [
                                                                                dmc.TextInput(id="input-folder-pattern", label="File pattern", value="*", size="xs", style={"flex": 1}),
                                                                                dmc.NumberInput(id="input-max-acquisitions", label="Max acq / run", placeholder="All", min=1, step=500, size="xs", style={"flex": 1}),
                                                                            ],
                                                                            gap="xs",
                                                                        ),
                                                                    ],
                                                                    gap="xs",
                                                                )
                                                            ),
                                                        ],
                                                    ),
                                                    dmc.AccordionItem(
                                                        value="single-file",
                                                        children=[
                                                            dmc.AccordionControl("Single File & Metadata Preview"),
                                                            dmc.AccordionPanel(
                                                                dmc.Stack(
                                                                    [
                                                                        dmc.Select(
                                                                            id="select-discovered-file",
                                                                            placeholder="Click 'Scan Files' first",
                                                                            data=[],
                                                                            searchable=True,
                                                                            size="xs",
                                                                        ),
                                                                        dmc.Group(
                                                                            [
                                                                                dmc.Button("Inspect", id="btn-inspect-meta", size="xs", variant="outline", style={"flex": 1}),
                                                                                dmc.Button("Load File", id="btn-load-single", size="xs", variant="light", style={"flex": 1}),
                                                                            ],
                                                                            gap="xs",
                                                                        ),
                                                                        html.Pre(
                                                                            "Click Inspect to view file metadata.",
                                                                            id="metadata-preview-code",
                                                                            style={
                                                                                "maxHeight": "185px",
                                                                                "overflow": "auto",
                                                                                "fontSize": "11px",
                                                                                "lineHeight": "1.35",
                                                                                "backgroundColor": "var(--pl-bg-code)",
                                                                                "padding": "8px",
                                                                                "borderRadius": "4px",
                                                                                "border": "1px solid var(--pl-border)",
                                                                                "color": "var(--pl-text)",
                                                                                "margin": 0,
                                                                                "whiteSpace": "pre",
                                                                            },
                                                                        ),
                                                                    ],
                                                                    gap="xs",
                                                                )
                                                            ),
                                                        ],
                                                    ),
                                                ],
                                            ),
                                            html.Div(id="data-status-alert"),
                                        ],
                                        gap="xs",
                                    ),
                                ),
                                # 2. Dedicated Loaded Data Menu + Run Metadata Table
                                html.Div(id="loaded-data-panel"),
                                # 3. Active Tab Run Filter
                                dmc.Paper(
                                    withBorder=True,
                                    p="xs",
                                    radius="sm",
                                    children=dmc.MultiSelect(
                                        id="select-tab-runs",
                                        label="Active tab input runs (empty = all loaded)",
                                        placeholder="All loaded runs",
                                        data=[],
                                        size="xs",
                                    ),
                                ),
                                # 4. Optional Remote Drive Sync (collapsed by default)
                                dmc.Accordion(
                                    variant="contained",
                                    radius="sm",
                                    children=[
                                        dmc.AccordionItem(
                                            value="remote-gdrive",
                                            children=[
                                                dmc.AccordionControl("Remote Drive Sync (copy / URL)"),
                                                dmc.AccordionPanel(
                                                    dmc.Stack(
                                                        [
                                                            dmc.Select(
                                                                id="select-gdrive-backend",
                                                                label="Backend",
                                                                value="auto",
                                                                size="xs",
                                                                data=[
                                                                    {"value": "auto", "label": "Auto (rclone / Shared URL / API)"},
                                                                    {"value": "rclone", "label": "rclone copy (remote:Folder)"},
                                                                    {"value": "gdown", "label": "Shared Drive folder URL (gdown)"},
                                                                    {"value": "api", "label": "Google Drive API OAuth"},
                                                                ],
                                                            ),
                                                            dmc.Group(
                                                                [
                                                                    dmc.Select(
                                                                        id="select-rclone-remote",
                                                                        placeholder="Detected rclone remotes" if initial_remotes else "No rclone remote",
                                                                        data=initial_remotes,
                                                                        value=initial_remotes[0] if initial_remotes else None,
                                                                        size="xs",
                                                                        style={"flex": 1},
                                                                    ),
                                                                    dmc.Button("↻", id="btn-refresh-rclone", size="xs", variant="subtle"),
                                                                ],
                                                                gap=4,
                                                            ),
                                                            dmc.TextInput(
                                                                id="input-gdrive-source",
                                                                label="Drive path / Folder URL / ID",
                                                                placeholder="gdrive:PulseLabData/run1 or URL",
                                                                size="xs",
                                                            ),
                                                            dmc.TextInput(
                                                                id="input-gdrive-creds",
                                                                label="OAuth credentials.json (API only)",
                                                                placeholder="Optional",
                                                                size="xs",
                                                            ),
                                                            dmc.Button(
                                                                "Sync & Load from Google Drive",
                                                                id="btn-sync-gdrive",
                                                                color="indigo",
                                                                variant="light",
                                                                size="xs",
                                                                fullWidth=True,
                                                            ),
                                                        ],
                                                        gap="xs",
                                                    )
                                                ),
                                            ],
                                        )
                                    ],
                                ),
                            ],
                            gap="xs",
                        ),
                    ),
                    dmc.TabsPanel(value="left-blocks", pt="xs", children=_build_add_block_catalog()),
                    dmc.TabsPanel(
                        value="left-pipeline",
                        pt="xs",
                        children=html.Div(
                            id="left-pipeline-dropzone",
                            style={"minHeight": "calc(100vh - 140px)"},
                            children=dmc.Stack(
                                [
                                    dmc.Button("Run / Recompute Pipeline", id="btn-run-pipeline", color="blue", size="xs", fullWidth=True),
                                    html.Div(id="pipeline-list-container"),
                                ],
                                gap="xs",
                            ),
                        ),
                    ),
                ],
            ),
                    ),
                    _build_badge_legend_footer(),
                ],
            ),
        ],
    )

    right_aside = dmc.AppShellAside(
        p="xs",
        children=[
            html.Div(
                id="pl-resize-right",
                className="pl-resize-handle",
                title="Drag to resize sidebar (double-click to reset)",
            ),
            html.Div(
                id="right-sidebar-scroll",
                style={"height": "100%", "overflowY": "auto", "overflowX": "hidden", "paddingRight": "4px", "paddingBottom": "35vh"},
                children=dmc.Tabs(
                id="right-sidebar-tabs",
                value="right-settings",
                children=[
                    dmc.TabsList(
                        [
                            dmc.TabsTab("Settings", value="right-settings"),
                            dmc.TabsTab("Variables", value="right-variables"),
                        ],
                        grow=True,
                    ),
                    dmc.TabsPanel(
                        value="right-settings",
                        pt="xs",
                        children=dmc.Stack(
                            [
                                html.Div(id="inspector-container"),
                                dmc.Button(
                                    "Apply Settings",
                                    id="btn-apply-inspector",
                                    color="blue",
                                    size="xs",
                                    fullWidth=True,
                                    style={"display": "none"},
                                ),
                                html.Div(
                                    id="settings-status-indicator",
                                    children=render_settings_status_bar("idle", "gray", "No block selected"),
                                ),
                            ],
                            gap="xs",
                        ),
                    ),
                    dmc.TabsPanel(
                        value="right-variables",
                        pt="xs",
                        children=dmc.Stack(
                            [
                                dmc.Select(id="select-inspect-var", label="Inspect variable", placeholder="Select a variable", data=[], size="xs"),
                                html.Div(id="variables-inspector-container"),
                            ],
                            gap="xs",
                        ),
                    ),
                ],
            ),
        ),
        ],
    )

    export_modal = dmc.Modal(
        id="modal-code-export",
        title="Code & Colab Export",
        opened=False,
        size="90%",
        centered=True,
        children=dmc.Grid(
            gap="md",
            children=[
                dmc.GridCol(
                    span={"base": 12, "md": 4},
                    children=dmc.Stack(
                        [
                            dmc.Text("Select Tabs to Export (in top-bar order)", size="xs", fw=600),
                            dmc.MultiSelect(id="select-export-tabs", placeholder="Choose analysis tabs", data=[], value=[], size="xs"),
                            html.Div(id="export-validation-alert"),
                            dmc.Button(
                                "Include Missing Dependency Tabs",
                                id="btn-fix-export-deps",
                                size="xs",
                                color="orange",
                                variant="light",
                                fullWidth=True,
                                style={"display": "none"},
                            ),
                            dmc.Divider(),
                            dmc.TextInput(id="input-proj-title", label="Notebook / Script title", value="PulseLab Analysis", size="xs"),
                            dmc.Select(
                                id="select-exec-mode",
                                label="Target environment",
                                value="colab_drive",
                                size="xs",
                                data=[
                                    {"value": "colab_drive", "label": "Google Colab + Google Drive"},
                                    {"value": "local", "label": "Local Python / Jupyter"},
                                ],
                            ),
                            dmc.TextInput(id="input-colab-data-dir", label="DATA_DIR path", value="/content/drive/MyDrive/PulseLabData", size="xs"),
                            dmc.TextInput(
                                id="input-export-processed-dir",
                                label="PROCESSED_DIR path (optional .npz cache)",
                                placeholder="Leave empty to load raw CSVs from DATA_DIR",
                                value="",
                                size="xs",
                            ),
                            dmc.TextInput(id="input-github-url", label="GitHub repo URL", value="https://github.com/Pavarotty/PulseLab.git", size="xs"),
                            dmc.Group(
                                [
                                    dmc.Switch(id="switch-auto-install", label="Auto-install on Colab", checked=True, size="xs"),
                                    dmc.Switch(id="switch-mount-drive", label="Mount Drive", checked=True, size="xs"),
                                ]
                            ),
                            dmc.Divider(),
                            dmc.Group(
                                [
                                    dmc.Button("Download Colab (.ipynb)", id="btn-download-ipynb", size="xs", color="blue", style={"flex": 1}),
                                    dmc.Button("Download (.py)", id="btn-download-py", size="xs", variant="outline", style={"flex": 1}),
                                    dmc.Button("Features CSV", id="btn-download-csv", size="xs", variant="light"),
                                ],
                                gap="xs",
                            ),
                        ],
                        gap="xs",
                    ),
                ),
                dmc.GridCol(
                    span={"base": 12, "md": 8},
                    children=dmc.Stack(
                        [
                            dmc.Group(
                                [
                                    dmc.Text("Generated Python Code (editable & runnable in active tab)", size="xs", fw=600),
                                    dmc.Button("Run Code in Active Tab", id="btn-run-code", size="xs", color="teal"),
                                ],
                                justify="space-between",
                            ),
                            dmc.Textarea(
                                id="textarea-live-code",
                                value="# Load data to generate clean PulseLab code.",
                                minRows=16,
                                maxRows=26,
                                autosize=True,
                                spellCheck=False,
                                styles={"input": {"fontFamily": "monospace", "fontSize": "12px"}},
                            ),
                            html.Div(id="code-runner-status"),
                            dmc.Code("Runner stdout / errors will appear here.", id="code-runner-output", block=True),
                            html.Div(id="code-runner-figures"),
                        ],
                        gap="xs",
                    ),
                ),
            ],
        ),
    )

    project_modal = dmc.Modal(
        id="modal-project-io",
        title="Save & Open Project (.pulselab)",
        opened=False,
        size="lg",
        centered=True,
        children=dmc.Stack(
            [
                dmc.Grid(
                    gap="md",
                    children=[
                        dmc.GridCol(
                            span={"base": 12, "md": 6},
                            children=dmc.Paper(
                                withBorder=True,
                                p="sm",
                                radius="sm",
                                children=dmc.Stack(
                                    [
                                        dmc.Title("Save Progress", order=6),
                                        dmc.Text(
                                            "Exports tabs, blocks, variables, Run Metadata, and data paths into one compact gzipped .pulselab file (raw waveforms are never embedded).",
                                            size="xs",
                                            c="dimmed",
                                        ),
                                        dmc.TextInput(
                                            id="input-project-filename",
                                            label="Project filename",
                                            value=Path(initial_project_path).stem if initial_project_path else "pulselab_project",
                                            size="xs",
                                        ),
                                        dmc.Switch(
                                            id="switch-project-previews",
                                            label="Include interactive plot & table previews",
                                            checked=True,
                                            size="xs",
                                        ),
                                        dmc.Text(
                                            "Previews are smartly decimated and compressed so saved projects reopen like a notebook while staying lightweight (~40–250 KB).",
                                            size="10px",
                                            c="dimmed",
                                        ),
                                        dmc.Button(
                                            "Download .pulselab",
                                            id="btn-download-project",
                                            size="xs",
                                            color="teal",
                                            fullWidth=True,
                                        ),
                                        dmc.Divider(label="or save directly to local path", labelPosition="center"),
                                        dmc.Group(
                                            [
                                                dmc.TextInput(
                                                    id="input-project-save-path",
                                                    value=str(initial_project_path) if initial_project_path else "",
                                                    placeholder=str(default_project_dir / "pulselab_project.pulselab"),
                                                    size="xs",
                                                    style={"flex": 1},
                                                ),
                                                dmc.Button(
                                                    "Save",
                                                    id="btn-save-project-path",
                                                    size="xs",
                                                    variant="light",
                                                    color="teal",
                                                ),
                                            ],
                                            gap=4,
                                        ),
                                    ],
                                    gap="xs",
                                ),
                            ),
                        ),
                        dmc.GridCol(
                            span={"base": 12, "md": 6},
                            children=dmc.Paper(
                                withBorder=True,
                                p="sm",
                                radius="sm",
                                style={"height": "100%", "display": "flex", "flexDirection": "column"},
                                children=dmc.Stack(
                                    style={"flex": 1, "justifyContent": "space-between"},
                                    children=[
                                        dmc.Stack(
                                            [
                                                dmc.Title("Open Saved Project", order=6),
                                                dmc.Text(
                                                    "Restores your full workspace and saved previews immediately. Re-import the underlying data when you are ready to edit or recompute.",
                                                    size="xs",
                                                    c="dimmed",
                                                ),
                                                dcc.Upload(
                                                    id="upload-project-file",
                                                    accept=".pulselab,.json",
                                                    multiple=False,
                                                    children=html.Div(
                                                        "Drag & drop a .pulselab file here, or click to browse",
                                                        style={
                                                            "border": "1px dashed var(--mantine-color-blue-5)",
                                                            "borderRadius": "6px",
                                                            "padding": "18px 10px",
                                                            "textAlign": "center",
                                                            "fontSize": "12px",
                                                            "color": "var(--mantine-color-blue-4)",
                                                            "backgroundColor": "var(--pl-bg-subtle)",
                                                            "cursor": "pointer",
                                                        },
                                                    ),
                                                ),
                                                dmc.Divider(label="or open local path", labelPosition="center"),
                                                dmc.Group(
                                                    [
                                                        dmc.TextInput(
                                                            id="input-project-open-path",
                                                            placeholder="/path/to/work.pulselab",
                                                            size="xs",
                                                            style={"flex": 1},
                                                        ),
                                                        dmc.Button(
                                                            "Open",
                                                            id="btn-open-project-path",
                                                            size="xs",
                                                            variant="light",
                                                        ),
                                                    ],
                                                    gap=4,
                                                ),
                                            ],
                                            gap="xs",
                                        ),
                                        dmc.Stack(
                                            [
                                                dmc.Divider(label="Installed Versions", labelPosition="center", mt="xs"),
                                                dmc.Group(
                                                    [
                                                        dmc.Text("PulseLab Core", size="xs", c="dimmed"),
                                                        dmc.Badge(CORE_VERSION, size="xs", variant="light", color="blue"),
                                                    ],
                                                    justify="space-between",
                                                ),
                                                dmc.Group(
                                                    [
                                                        dmc.Text("PulseLab Studio", size="xs", c="dimmed"),
                                                        dmc.Badge(STUDIO_VERSION, size="xs", variant="light", color="teal"),
                                                    ],
                                                    justify="space-between",
                                                ),
                                                dmc.Group(
                                                    [
                                                        dmc.Text("Figure Composer", size="xs", c="dimmed"),
                                                        dmc.Badge(FIGURE_COMPOSER_VERSION, size="xs", variant="light", color="indigo"),
                                                    ],
                                                    justify="space-between",
                                                ),
                                            ],
                                            gap=4,
                                        ),
                                    ],
                                    gap="sm",
                                ),
                            ),
                        ),
                    ],
                ),
                html.Div(id="project-io-status"),
            ],
            gap="xs",
        ),
    )

    catalog_modal = dmc.Modal(
        id="modal-folder-catalog",
        title="Folder Catalog & Pre-Load Check (Header-Only)",
        opened=False,
        size="90%",
        centered=True,
        children=html.Div(id="folder-catalog-body"),
    )

    figure_studio_modal = build_figure_studio_modal()

    return dmc.MantineProvider(
        id="studio-mantine-provider",
        forceColorScheme=str(active_theme.get("color_scheme") or "dark"),
        theme=build_mantine_theme(active_theme),
        children=html.Div(
            id="studio-theme-root",
            style=build_theme_css_vars(active_theme),
            children=[
                dcc.Store(id="session-id-store", data=initial_session),
                dcc.Store(id="rev-store", data={"rev": 0, "targets": "all"}),
                dcc.Store(id="sidebar-ui-store", data={"left_open": True, "right_open": True}),
                dcc.Store(id="sidebar-width-store", data={"left_width": 320, "right_width": 355}),
                dcc.Store(id="pipeline-reorder-store", data=None),
                dcc.Store(id="output-accordion-ack-store", data=None),
                dcc.Download(id="download-ipynb"),
                dcc.Download(id="download-py"),
                dcc.Download(id="download-csv"),
                dcc.Download(id="download-project"),
                dcc.Download(id="download-paper-figure"),
                catalog_modal,
                figure_studio_modal,
                project_modal,
                export_modal,
                dmc.AppShell(
                    id="studio-appshell",
                    header={"height": 54},
                    navbar={"width": 320, "breakpoint": "sm", "collapsed": {"desktop": False, "mobile": False}},
                    aside={"width": 355, "breakpoint": "sm", "collapsed": {"desktop": False, "mobile": False}},
                    padding="sm",
                    children=[
                        header,
                        left_navbar,
                        dmc.AppShellMain(html.Div(id="center-canvas-grid", style={"paddingBottom": "45vh"})),
                        right_aside,
                    ],
                ),
            ],
        ),
    )
