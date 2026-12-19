"""3-zone Colab-like workbench layout for Studio v2.2 (local GDrive, Batch/Subset scope, instant vs deferred Settings)."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

import dash_mantine_components as dmc
import numpy as np
from dash import dcc, html

import pulselab as pl
from pulselab_studio.models import (
    BLOCK_CATALOG,
    CATALOG_CATEGORIES,
    AnalysisTab,
    PendingVisualEdit,
    PipelineBlock,
    StudioSession,
)
from pulselab_studio.pipeline import empty_figure, ensure_variable_table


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
# Helpers & Badges
# ---------------------------------------------------------------------------


def _scope_badge(tab: AnalysisTab, blk: PipelineBlock) -> dmc.Badge:
    scope_info = tab.resolved_scopes.get(blk.block_id)
    if scope_info:
        label = scope_info[0]
    else:
        label = "BATCH" if (blk.supports_batch and blk.scope_mode == "batch") else (
            "SUBSET" if blk.scope_mode == "subset" else "SINGLE RUN"
        )
    color = "blue" if label.startswith("BATCH") else ("teal" if label.startswith("SUBSET") else "orange")
    return dmc.Badge(label, size="xs", color=color, variant="dot")


def _build_add_block_catalog() -> dmc.Stack:
    sections: list[Any] = [
        dmc.Text("B = Batch (or subset) · S = Single run", size="xs", c="dimmed")
    ]
    for category in CATALOG_CATEGORIES:
        sections.append(dmc.Divider(label=category, labelPosition="left", my=4))
        for btype, spec in BLOCK_CATALOG.items():
            if spec["category"] != category:
                continue
            color = (
                "blue"
                if category == "Processing"
                else "teal"
                if category == "Features & Transforms"
                else "indigo"
                if category == "Plots"
                else "grape"
            )
            is_batch = bool(spec["supports_batch"])
            sections.append(
                dmc.Button(
                    f"+ {spec['label']}",
                    id={"type": "btn-add-block", "block_type": btype},
                    variant="light",
                    color=color,
                    size="xs",
                    justify="space-between",
                    fullWidth=True,
                    rightSection=dmc.Badge(
                        "B" if is_batch else "S",
                        size="xs",
                        variant="outline",
                        color="blue" if is_batch else "orange",
                        style={"minWidth": "20px"},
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
                f"{idx + 1}. {tab.title} ({len(tab.blocks)})",
                id={"type": "btn-switch-tab", "tab_id": tid},
                size="xs",
                variant="filled" if is_active else "light",
                color="blue" if is_active else "gray",
            )
        )
    return dmc.Group(items, gap=4, wrap="nowrap")


def render_card_footer(
    block_id: str,
    pending: PendingVisualEdit | None,
    idle_hint: str,
) -> Any:
    """Fixed-height footer content for a card (zero vertical jitter)."""
    if pending is not None:
        buttons: list[Any] = [
            dmc.Button("Apply", id={"type": "btn-card-apply", "block_id": block_id}, size="compact-xs", color="orange")
        ]
        if pending.kind in ("selection_1d", "selection_2d"):
            buttons.extend(
                [
                    dmc.Button("Fit Range", id={"type": "btn-card-apply-fit", "block_id": block_id}, size="compact-xs", color="blue", variant="light"),
                    dmc.Button("LY Range", id={"type": "btn-card-apply-ly", "block_id": block_id}, size="compact-xs", color="grape", variant="light"),
                ]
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
        flow_label = f"{in_name} → {blk.output_var}" if blk.output_var else f"in: {in_name}"

        item_children: list[Any] = [
            dmc.Group(
                [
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

        # Inline quick selectors right inside key Pipeline blocks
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
            dmc.Paper(withBorder=True, p="xs", radius="sm", style=border_style, children=dmc.Stack(item_children, gap=2))
        )
    return dmc.Stack(rows, gap="xs")


# ---------------------------------------------------------------------------
# Center Sequential Cell Canvas
# ---------------------------------------------------------------------------


def _render_operation_card(idx: int, blk: PipelineBlock, tab: AnalysisTab) -> dmc.Paper:
    is_sel = blk.block_id == tab.selected_block_id
    border_style = {"borderColor": "#228be6", "borderWidth": "2px"} if is_sel else {}
    in_name = tab.resolved_inputs.get(blk.block_id, blk.input_var or "auto")
    res = tab.block_results.get(blk.block_id)
    scoped_run_names = (tab.resolved_scopes.get(blk.block_id) or ("", []))[1]

    actions: list[Any] = []
    if blk.has_range_picker:
        actions.append(
            dmc.Button(
                "Hide Range Picker" if blk.show_inline_picker else "Pick Range Visually",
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

    body: list[Any] = [
        dmc.Group(
            [
                dmc.Group(
                    [
                        dmc.Badge(f"Cell {idx + 1}", size="xs", color="dark", variant="filled"),
                        dmc.Text(blk.label, size="sm", fw=700),
                        _scope_badge(tab, blk),
                        dmc.Badge(f"In: {in_name}", size="xs", color="gray", variant="light"),
                        dmc.Text("→", size="xs", c="dimmed"),
                        dmc.Badge(
                            f"Out: {blk.output_var}" if blk.output_var else "Out: —",
                            size="xs",
                            color="violet" if blk.pin_output else "teal",
                            variant="light",
                        ),
                    ],
                    gap=6,
                ),
                dmc.Group(actions, gap=4),
            ],
            justify="space-between",
            wrap="wrap",
        ),
        dmc.Text(
            blk.last_operation_desc or blk.last_summary or BLOCK_CATALOG[blk.block_type]["description"],
            size="xs",
            c="red" if blk.last_error else "dimmed",
            mt=4,
        ),
    ]

    if blk.has_range_picker and blk.show_inline_picker:
        picker_fig = (
            res.picker_figure
            if (res and res.picker_figure is not None)
            else empty_figure("Load data to pick range visually.", height=250)
        )
        # Run / Multi-run comparison selector directly inside the inline range picker (clean run names)
        picker_opts = [{"value": "__COMPARE_AVG__", "label": f"Compare All ({len(scoped_run_names)} runs avg)"}] + [
            {"value": rn, "label": rn} for rn in scoped_run_names
        ]
        picker_toolbar: list[Any] = [
            dmc.Select(
                id={"type": "select-picker-run", "block_id": blk.block_id},
                value=blk.picker_run if (blk.picker_run == "__COMPARE_AVG__" or blk.picker_run in scoped_run_names) else "__COMPARE_AVG__",
                data=picker_opts,
                size="xs",
                style={"minWidth": "230px"},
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
                config={"edits": {"shapePosition": True}, "displaylogo": False},
                style={"height": "275px", "marginTop": "4px"},
            )
        )
        body.append(
            html.Div(
                id={"type": "card-footer", "block_id": blk.block_id},
                style={"minHeight": "34px", "marginTop": "4px"},
                children=render_card_footer(
                    blk.block_id,
                    tab.pending_edits.get(blk.block_id),
                    "Drag the 2 dashed lines on the input waveforms (switch run or compare all above), then click Apply.",
                ),
            )
        )

    return dmc.Paper(
        id={"type": "cell-card", "block_id": blk.block_id},
        withBorder=True,
        p="xs",
        radius="md",
        bg="gray.0" if not blk.last_error else "red.0",
        style=border_style,
        children=body,
    )


def _render_plot_card(idx: int, blk: PipelineBlock, tab: AnalysisTab) -> dmc.Paper:
    is_sel = blk.block_id == tab.selected_block_id
    border_style = {"borderColor": "#228be6", "borderWidth": "2px"} if is_sel else {}
    in_name = tab.resolved_inputs.get(blk.block_id, blk.input_var or "auto")
    res = tab.block_results.get(blk.block_id)
    fig = res.figure if (res and res.figure is not None) else empty_figure("Run pipeline to render plot.")

    badges: list[Any] = [
        dmc.Badge(f"Cell {idx + 1}", size="xs", color="blue", variant="filled"),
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

    actions: list[Any] = []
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
        dmc.Group([dmc.Group(badges, gap=6), dmc.Group(actions, gap=4)], justify="space-between", mb=4, wrap="wrap"),
        dcc.Graph(
            id={"type": "canvas-graph", "block_id": blk.block_id},
            figure=fig,
            config={
                "edits": {"shapePosition": blk.block_type == "waveform_view"},
                "modeBarButtonsToAdd": ["select2d"],
                "displaylogo": False,
            },
            style={"height": "380px"},
        ),
    ]

    if res and res.error:
        children.append(dmc.Alert(res.error, color="red", variant="light", p="xs", mt=4))
    elif res and res.summary_text and blk.block_type in ("curve_fit", "single_cell_calibration", "light_yield"):
        children.append(dmc.Code(res.summary_text, block=True, mt=4))

    idle_hint = (
        res.summary_text
        if (res and res.summary_text and blk.block_type not in ("curve_fit", "single_cell_calibration", "light_yield"))
        else blk.last_summary or "Ready"
    )
    children.append(
        html.Div(
            id={"type": "card-footer", "block_id": blk.block_id},
            style={"minHeight": "34px", "marginTop": "4px"},
            children=render_card_footer(blk.block_id, tab.pending_edits.get(blk.block_id), idle_hint),
        )
    )

    return dmc.Paper(
        id={"type": "cell-card", "block_id": blk.block_id},
        withBorder=True,
        p="sm",
        radius="md",
        style=border_style,
        children=children,
    )


def render_center_canvas(tab: AnalysisTab) -> Any:
    enabled_blocks = [(i, b) for i, b in enumerate(tab.blocks) if b.enabled]
    if not enabled_blocks:
        return dmc.Paper(
            withBorder=True,
            p="xl",
            radius="md",
            children=dmc.Stack(
                [
                    dmc.Title(f"{tab.title} — Empty Cell Flow", order=4, c="dimmed"),
                    dmc.Text("Add processing, feature, average, plot, or fit blocks from the Left 'Add Block' panel.", size="sm", c="dimmed"),
                ],
                align="center",
            ),
        )

    flow_elements: list[Any] = []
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
        if blk.produces_plot:
            plot_buffer.append(_render_plot_card(idx, blk, tab))
        else:
            _flush_plots()
            flow_elements.append(_render_operation_card(idx, blk, tab))
    _flush_plots()

    return dmc.Stack(flow_elements, gap="sm")


# ---------------------------------------------------------------------------
# Right Sidebar: Settings (Instant vs Heavy Controls) & Variables Table
# ---------------------------------------------------------------------------


def _scoped_runs_for_inspector(
    session: StudioSession, tab: AnalysisTab, blk: PipelineBlock | None
) -> list[pl.WaveformDataset]:
    runs: pl.RunCollection | None = None
    if blk is not None:
        in_name = tab.resolved_inputs.get(blk.block_id, "")
        in_var_obj = tab.variables.get(in_name) or session.shared_artifacts.get(in_name)
        if in_var_obj and in_var_obj.kind == "runs":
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
    """Render Settings controls cleanly split into Instant (auto-apply) vs Heavy/Deferred (Apply button).

    Sliders use ``labelAlwaysOn=False`` so floating thumb numbers never cover the label text!
    """
    blk = tab.get_block(tab.selected_block_id)
    if blk is None:
        return dmc.Stack([dmc.Text("Select a cell in the Pipeline or click 'Settings' on any card.", size="xs", c="dimmed")])

    p = blk.params
    btype = blk.block_type
    t_min, t_max = _time_bounds_ns(session, tab, blk)
    t_step = max(round((t_max - t_min) / 200.0, 2), 0.1)

    in_name = tab.resolved_inputs.get(blk.block_id, "")
    in_var_obj = tab.variables.get(in_name) or session.shared_artifacts.get(in_name)
    if in_var_obj and in_var_obj.kind in ("runs", "features"):
        avail_run_names = in_var_obj.value.names
    elif in_var_obj and in_var_obj.kind == "average_waveforms":
        avail_run_names = list(in_var_obj.value.keys())
    else:
        avail_run_names = tab.last_processed_runs.names if len(tab.last_processed_runs) else session.resolve_tab_input_runs(tab).names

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
        # Instant Input Variable selection (no Apply needed)
        dmc.Select(
            id={"type": "param-instant", "key": "__input_var__"},
            label="Input variable (applies immediately)",
            value=blk.input_var,
            data=in_opts,
            size="xs",
        ),
    ]

    # Compact Batch vs Subset Scope toggle (no clutter or intrusive banners)
    if blk.supports_batch:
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

    # ---------------- Block-specific controls ----------------
    if btype == "invert_polarity":
        controls.append(dmc.Text("Flips voltage sign (V → -V) on the scoped input runs.", size="xs"))

    elif btype == "baseline_subtraction":
        s_val = float(p.get("window_start_ns", t_min))
        e_val = float(p.get("window_end_ns", min(t_max, t_min + 0.25 * (t_max - t_min))))
        controls.extend(
            [
                dmc.SegmentedControl(
                    id={"type": "param-instant", "key": "method"},
                    value=p.get("method", "median"),
                    data=[{"value": "median", "label": "Median"}, {"value": "mean", "label": "Mean"}],
                ),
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
                    value=[max(t_min, s_val), min(t_max, e_val)],
                    updatemode="drag",
                    labelAlwaysOn=False,
                    color="blue",
                    mt=4,
                    mb=6,
                ),
            ]
        )

    elif btype == "smoothing_filter":
        controls.extend(
            [
                dmc.SegmentedControl(
                    id={"type": "param-instant", "key": "filter_type"},
                    value=p.get("filter_type", "moving_average"),
                    data=[
                        {"value": "moving_average", "label": "Moving Avg"},
                        {"value": "lowpass", "label": "Low-Pass"},
                        {"value": "savgol", "label": "SavGol"},
                    ],
                ),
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
                dmc.Text(f"Low-Pass Cutoff [MHz]: {p.get('cutoff_mhz', 80.0)}", id={"type": "slider-readout", "key": "cutoff_mhz"}, size="xs", fw=600),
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
                    value=[max(t_min, s_val), min(t_max, e_val)],
                    updatemode="drag",
                    labelAlwaysOn=False,
                    color="violet",
                    mt=4,
                    mb=6,
                ),
            ]
        )

    elif btype == "saturation_cut":
        vmin, vmax = _voltage_bounds(session, tab, blk)
        v_step = max(round((vmax - vmin) / 100.0, 4), 0.0005)
        cur_min, cur_max = max(vmin, float(p.get("min_v", vmin))), min(vmax, float(p.get("max_v", vmax)))
        controls.extend(
            [
                dmc.Switch(id={"type": "param-switch-instant", "key": "use_min"}, label="Enforce min horizontal line", checked=bool(p.get("use_min", False))),
                dmc.Switch(id={"type": "param-switch-instant", "key": "use_max"}, label="Enforce max horizontal line", checked=bool(p.get("use_max", True))),
                dmc.Text(f"Voltage Limits [V]: [{cur_min:.4g}, {cur_max:.4g}]", id={"type": "slider-readout", "key": "range:min_v:max_v"}, size="xs", fw=600, mt=4),
                dmc.RangeSlider(
                    id={"type": "param-deferred", "key": "range:min_v:max_v"},
                    min=vmin,
                    max=vmax,
                    step=v_step,
                    value=[cur_min, cur_max],
                    updatemode="drag",
                    labelAlwaysOn=False,
                    color="red",
                    mt=4,
                    mb=6,
                ),
            ]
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
        ps, pe = float(p.get("peak_start_ns", -10.0)), float(p.get("peak_end_ns", 80.0))
        gs, ge = float(p.get("gate_start_ns", -10.0)), float(p.get("gate_end_ns", 200.0))
        controls.extend(
            [
                dmc.Text("Active lines on visual picker:", size="xs", fw=500),
                dmc.SegmentedControl(
                    id={"type": "param-instant", "key": "__active_range_target__"},
                    value=blk.active_range_target,
                    size="xs",
                    data=[{"value": "peak", "label": "Peak Window"}, {"value": "gate", "label": "Integration Gate"}],
                ),
                dmc.SegmentedControl(id={"type": "param-instant", "key": "polarity"}, value=p.get("polarity", "positive"), data=["positive", "negative"]),
                dmc.SegmentedControl(id={"type": "param-instant", "key": "integration_method"}, value=p.get("integration_method", "trapezoid"), data=["trapezoid", "sum"]),
                dmc.Switch(id={"type": "param-switch-instant", "key": "include_timing"}, label="Include Rise Time & FWHM", checked=bool(p.get("include_timing", False))),
                dmc.Text(f"Peak Window [ns]: [{ps:.1f}, {pe:.1f}]", id={"type": "slider-readout", "key": "range:peak_start_ns:peak_end_ns"}, size="xs", fw=600, mt=4),
                dmc.RangeSlider(
                    id={"type": "param-deferred", "key": "range:peak_start_ns:peak_end_ns"},
                    min=t_min,
                    max=t_max,
                    step=t_step,
                    value=[max(t_min, ps), min(t_max, pe)],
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
                    value=[max(t_min, gs), min(t_max, ge)],
                    updatemode="drag",
                    labelAlwaysOn=False,
                    color="teal",
                    mt=4,
                    mb=6,
                ),
            ]
        )

    elif btype == "visual_cut":
        target_opts = [{"value": "__ALL__", "label": "All runs in scope"}] + [{"value": r, "label": r} for r in avail_run_names]
        x_s = f"[{p.get('x_min'):.4g}, {p.get('x_max'):.4g}]" if (p.get("x_min") is not None and p.get("x_max") is not None) else "Drag on a plot"
        y_s = f"[{p.get('y_min'):.4g}, {p.get('y_max'):.4g}]" if (p.get("y_min") is not None and p.get("y_max") is not None) else "—"
        controls.extend(
            [
                dmc.Select(id={"type": "param-instant", "key": "target_run"}, label="Apply cut to", value=p.get("target_run", "__ALL__"), data=target_opts, size="xs"),
                dmc.SegmentedControl(id={"type": "param-instant", "key": "mode"}, value=p.get("mode", "1d"), data=[{"value": "1d", "label": "1D Range"}, {"value": "2d", "label": "2D Box"}]),
                dmc.Code(f"X ({p.get('x_column', 'area_vs')}): {x_s}\nY ({p.get('y_column', 'peak_amplitude_v')}): {y_s}", block=True),
                dmc.Button("Clear Cut Bounds", id={"type": "btn-clear-cut", "block_id": blk.block_id}, color="orange", variant="light", size="xs"),
            ]
        )

    elif btype == "waveform_view":
        is_avg = bool(in_var_obj and in_var_obj.kind == "average_waveforms")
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
                dmc.Switch(id={"type": "param-switch-instant", "key": "normalize_peak"}, label="Normalize peak (Average)", checked=bool(p.get("normalize_peak", False))),
                dmc.Switch(id={"type": "param-switch-instant", "key": "show_std_band"}, label="Show ±1σ band (Single Avg)", checked=bool(p.get("show_std_band", True))),
                dmc.Text(f"Max overlay traces: {p.get('max_traces', 25)}", id={"type": "slider-readout", "key": "max_traces"}, size="xs", fw=600, mt=4),
                dmc.Slider(id={"type": "param-deferred", "key": "max_traces"}, min=5, max=150, step=5, value=int(p.get("max_traces") or 25), updatemode="drag", labelAlwaysOn=False, mt=4, mb=6),
            ]
        )

    elif btype == "histogram_view":
        controls.extend(
            [
                dmc.Select(
                    id={"type": "param-instant", "key": "dist_mode"},
                    label="Histogram mode",
                    value=p.get("dist_mode", "multi_hist"),
                    data=[
                        {"value": "multi_hist", "label": "Multi-Run Overlay"},
                        {"value": "single_hist", "label": "Single Run"},
                        {"value": "separate_hist", "label": "Side-by-Side Metrics"},
                    ],
                    size="xs",
                ),
                dmc.Select(id={"type": "param-instant", "key": "run_name"}, label="Single-mode run", value=p.get("run_name", ""), data=run_opts, size="xs"),
                dmc.Select(id={"type": "param-instant", "key": "metric"}, label="Metric", value=p.get("metric", "area_vs"), data=metric_opts, size="xs"),
                dmc.MultiSelect(id={"type": "param-instant", "key": "metrics"}, label="Metrics (Side-by-Side)", value=p.get("metrics", ["peak_amplitude_v", "area_vs"]), data=metric_opts, size="xs"),
                dmc.Switch(id={"type": "param-switch-instant", "key": "log_y"}, label="Log Y axis", checked=bool(p.get("log_y", False))),
                dmc.Switch(id={"type": "param-switch-instant", "key": "normalize_area"}, label="Normalize area", checked=bool(p.get("normalize_area", True))),
                dmc.Text(f"Bins: {p.get('bins', 100)}", id={"type": "slider-readout", "key": "bins"}, size="xs", fw=600, mt=4),
                dmc.Slider(id={"type": "param-deferred", "key": "bins"}, min=20, max=300, step=10, value=int(p.get("bins") or 100), updatemode="drag", labelAlwaysOn=False, mt=4, mb=6),
            ]
        )

    elif btype == "scatter_view":
        controls.extend(
            [
                dmc.SegmentedControl(
                    id={"type": "param-instant", "key": "scatter_mode"},
                    value=p.get("scatter_mode", "multi_scatter"),
                    data=[{"value": "multi_scatter", "label": "Multi-Run"}, {"value": "single_scatter", "label": "Single"}, {"value": "density", "label": "2D Density"}],
                ),
                dmc.Select(id={"type": "param-instant", "key": "run_name"}, label="Single-mode run", value=p.get("run_name", ""), data=run_opts, size="xs"),
                dmc.Select(id={"type": "param-instant", "key": "x_column"}, label="X metric", value=p.get("x_column", "peak_amplitude_v"), data=metric_opts, size="xs"),
                dmc.Select(id={"type": "param-instant", "key": "y_column"}, label="Y metric", value=p.get("y_column", "area_vs"), data=metric_opts, size="xs"),
            ]
        )

    elif btype == "curve_fit":
        fr = f"[{p.get('fit_min'):.4g}, {p.get('fit_max'):.4g}]" if (p.get("fit_min") is not None and p.get("fit_max") is not None) else "Full range (X-Select a Histogram)"
        controls.extend(
            [
                dmc.Select(id={"type": "param-instant", "key": "run_name"}, label="Run", value=p.get("run_name", ""), data=run_opts, size="xs"),
                dmc.Select(id={"type": "param-instant", "key": "metric"}, label="Histogram metric", value=p.get("metric", "area_vs"), data=metric_opts, size="xs"),
                dmc.Select(
                    id={"type": "param-instant", "key": "model_choice"},
                    label="Model",
                    value=p.get("model_choice", "gaussian"),
                    data=[
                        {"value": "gaussian", "label": "Gaussian peak (histogram)"},
                        {"value": "gaussian_linear", "label": "Gaussian + linear bg (histogram)"},
                        {"value": "multi_gaussian", "label": "Multi-Gaussian finger (histogram)"},
                        {"value": "exponential", "label": "Exponential decay (avg waveform)"},
                        {"value": "double_exponential", "label": "Double exponential (avg waveform)"},
                        {"value": "custom", "label": "Custom Python function (fit_function)"},
                    ],
                    size="xs",
                ),
                dmc.Text(f"Peaks: {p.get('num_peaks', 4)}", id={"type": "slider-readout", "key": "num_peaks"}, size="xs", fw=600, mt=4),
                dmc.Slider(id={"type": "param-deferred", "key": "num_peaks"}, min=2, max=10, step=1, value=int(p.get("num_peaks") or 4), updatemode="drag", labelAlwaysOn=False, mt=4, mb=6),
                dmc.Text(f"Bins: {p.get('bins', 120)}", id={"type": "slider-readout", "key": "bins"}, size="xs", fw=600),
                dmc.Slider(id={"type": "param-deferred", "key": "bins"}, min=30, max=300, step=10, value=int(p.get("bins") or 120), updatemode="drag", labelAlwaysOn=False, mt=4, mb=6),
                dmc.Code(f"Fit range: {fr}", block=True),
                dmc.Textarea(
                    id={"type": "param-deferred", "key": "custom_code"},
                    label="Custom Python function (Model = Custom)",
                    value=p.get("custom_code", ""),
                    minRows=3,
                    autosize=True,
                    styles={"input": {"fontFamily": "monospace", "fontSize": "11px"}},
                ),
                dmc.TextInput(id={"type": "param-deferred", "key": "initial_guess"}, label="Initial guess (param=val, ...)", value=p.get("initial_guess", ""), size="xs"),
            ]
        )

    elif btype == "single_cell_calibration":
        controls.extend(
            [
                dmc.Select(id={"type": "param-instant", "key": "run_name"}, label="Single-cell run", value=p.get("run_name", ""), data=run_opts, size="xs"),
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
                dmc.Text(f"Bins: {p.get('bins', 120)}", id={"type": "slider-readout", "key": "bins"}, size="xs", fw=600),
                dmc.Slider(id={"type": "param-deferred", "key": "bins"}, min=40, max=300, step=10, value=int(p.get("bins") or 120), updatemode="drag", labelAlwaysOn=False, mt=4, mb=6),
                dmc.TextInput(id={"type": "param-deferred", "key": "peak_centers"}, label="Optional peak centers (comma-separated)", value=p.get("peak_centers", ""), size="xs"),
            ]
        )

    elif btype == "light_yield":
        calib_opts = [{"value": cname, "label": cname} for cname in session.available_calibrations(tab.tab_id)]
        fr = f"[{p.get('fit_min'):.4g}, {p.get('fit_max'):.4g}]" if (p.get("fit_min") is not None and p.get("fit_max") is not None) else "Auto (X-Select Histogram)"
        controls.extend(
            [
                dmc.Alert("WIP: formulas pending manual physics review.", color="yellow", variant="light", p="xs"),
                dmc.Select(id={"type": "param-instant", "key": "run_name"}, label="Crystal run", value=p.get("run_name", ""), data=run_opts, size="xs"),
                dmc.Select(id={"type": "param-instant", "key": "calib_name"}, label="1 p.e. calibration", value=p.get("calib_name", ""), data=calib_opts, placeholder="Run Single-Cell Calibration first", size="xs"),
                dmc.Switch(id={"type": "param-switch-instant", "key": "use_pde"}, label="Compute PDE-corrected ph/MeV", checked=bool(p.get("use_pde", True))),
                dmc.Switch(id={"type": "param-switch-instant", "key": "with_linear_bg"}, label="Linear background under photopeak", checked=bool(p.get("with_linear_bg", True))),
                dmc.Switch(id={"type": "param-switch-instant", "key": "add_pe_column"}, label="Add 'photoelectrons' column", checked=bool(p.get("add_pe_column", True))),
                dmc.NumberInput(id={"type": "param-deferred", "key": "energy_kev"}, label="Gamma energy [keV]", value=float(p.get("energy_kev") or 511.0), min=1.0, decimalScale=1, size="xs"),
                dmc.Text(f"SiPM PDE: {float(p.get('pde') or 0.4):.2f}", id={"type": "slider-readout", "key": "pde"}, size="xs", fw=600, mt=4),
                dmc.Slider(id={"type": "param-deferred", "key": "pde"}, min=0.05, max=1.0, step=0.01, value=float(p.get("pde") or 0.40), updatemode="drag", labelAlwaysOn=False, mt=4, mb=6),
                dmc.Code(f"Photopeak range: {fr}", block=True),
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
            dmc.ScrollArea(
                type="auto",
                children=dmc.Table(
                    striped=True,
                    highlightOnHover=True,
                    withTableBorder=True,
                    withColumnBorders=True,
                    fz="xs",
                    data={"head": var.table_head, "body": var.table_rows},
                ),
            )
        )
    else:
        children.append(dmc.Text("No tabular summary rows for this variable.", size="xs", c="dimmed"))

    overview_rows = [[v.name, v.kind, "Yes" if v.pinned else "No", v.summary] for v in all_vars.values()]
    children.extend(
        [
            dmc.Divider(label="All Variables in Scope", labelPosition="left", mt="sm"),
            dmc.ScrollArea(
                type="auto",
                children=dmc.Table(
                    striped=True,
                    withTableBorder=True,
                    fz="xs",
                    data={"head": ["Name", "Type", "Pinned", "Summary"], "body": overview_rows},
                ),
            ),
        ]
    )
    return dmc.Stack(children, gap="xs")


# ---------------------------------------------------------------------------
# Main 3-Zone AppShell + Prominent Centered Code & Export Action + Local GDrive
# ---------------------------------------------------------------------------


def build_layout(default_data_dir: str | None = None) -> dmc.MantineProvider:
    initial_dir = default_data_dir or str(Path.cwd())
    initial_session = str(uuid.uuid4())
    initial_remotes = pl.list_rclone_remotes()
    initial_subfolders = list_immediate_subfolders(initial_dir)

    header = dmc.AppShellHeader(
        dmc.Group(
            [
                dmc.Group(
                    [
                        dmc.Button("☰ Left", id="btn-toggle-left", size="compact-xs", variant="subtle"),
                        dmc.Title("PulseLab Studio", order=4, c="blue.7"),
                        dmc.Badge("0 runs", id="badge-global-runs", size="xs", color="gray", variant="light"),
                    ],
                    gap="xs",
                    wrap="nowrap",
                ),
                # Center group: Analysis tabs + Prominent Code & Export button!
                dmc.Group(
                    [
                        html.Div(id="top-tab-strip"),
                        dmc.Button("+ New", id="btn-new-tab", size="compact-xs", variant="light", color="teal"),
                        dmc.Button("Dup", id="btn-dup-tab", size="compact-xs", variant="subtle"),
                        dmc.Button("◀", id="btn-tab-left", size="compact-xs", variant="subtle"),
                        dmc.Button("▶", id="btn-tab-right", size="compact-xs", variant="subtle"),
                        dmc.Button("×", id="btn-close-tab", size="compact-xs", variant="subtle", color="red"),
                        dmc.Divider(orientation="vertical", mx=4),
                        dmc.Button(
                            "</> Code & Export",
                            id="btn-open-export-modal",
                            size="sm",
                            color="indigo",
                            variant="filled",
                            fw=700,
                        ),
                    ],
                    gap=4,
                    wrap="nowrap",
                ),
                dmc.Group(
                    [
                        dmc.TextInput(id="input-rename-tab", placeholder="Rename tab...", size="xs", style={"width": "110px"}),
                        dmc.Button("Rename", id="btn-rename-tab", size="compact-xs", variant="light"),
                        dmc.SegmentedControl(
                            id="seg-grid-cols",
                            value="2",
                            size="xs",
                            data=[{"value": "1", "label": "1 Col"}, {"value": "2", "label": "2 Col"}],
                        ),
                        dmc.Button("Right ☰", id="btn-toggle-right", size="compact-xs", variant="subtle"),
                    ],
                    gap="xs",
                    wrap="nowrap",
                ),
            ],
            justify="space-between",
            align="center",
            h="100%",
            px="sm",
            wrap="nowrap",
        )
    )

    left_navbar = dmc.AppShellNavbar(
        p="xs",
        children=dmc.ScrollArea(
            h="100%",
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
                                dmc.Text("Shared Data Pool (all tabs)", size="xs", fw=600),
                                dmc.Button("Load Demo Multi-Run Set (4 runs)", id="btn-load-demo", color="teal", size="xs", fullWidth=True),
                                # Local Folder / Mounted Google Drive (FUSE read-only friendly!)
                                dmc.Divider(label="Local / Mounted Drive Folder", labelPosition="left"),
                                dmc.TextInput(id="input-folder-path", label="Folder path", value=initial_dir, debounce=True, size="xs"),
                                dmc.Group(
                                    [
                                        dmc.Button("↑ Up", id="btn-folder-up", size="xs", variant="subtle"),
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
                                        dmc.TextInput(id="input-folder-pattern", label="Pattern", value="*", size="xs", style={"flex": 1}),
                                        dmc.NumberInput(id="input-max-acquisitions", label="Max acq", placeholder="All", min=1, step=500, size="xs", style={"flex": 1}),
                                    ],
                                    gap="xs",
                                ),
                                dmc.Switch(id="switch-folder-recursive", label="Include subfolders", checked=False, size="xs"),
                                dmc.Group(
                                    [
                                        dmc.Button("Scan", id="btn-scan-folder", size="xs", variant="light", style={"flex": 1}),
                                        dmc.Button("Load Folder", id="btn-load-folder", size="xs", color="blue", style={"flex": 1}),
                                    ],
                                    gap="xs",
                                ),
                                dmc.Select(id="select-discovered-file", label="Single file", placeholder="Scan folder first", data=[], searchable=True, size="xs"),
                                dmc.Group(
                                    [
                                        dmc.Button("Inspect", id="btn-inspect-meta", size="xs", variant="outline", style={"flex": 1}),
                                        dmc.Button("Load File", id="btn-load-single", size="xs", variant="light", style={"flex": 1}),
                                    ],
                                    gap="xs",
                                ),
                                html.Div(id="data-status-alert"),
                                dmc.Code("Metadata preview...", id="metadata-preview-code", block=True),
                                dmc.Divider(label="Active Tab Input Runs", labelPosition="left"),
                                dmc.MultiSelect(id="select-tab-runs", label="Runs fed to current tab (empty = all)", placeholder="All loaded runs", data=[], size="xs"),
                                dmc.Divider(label="Manage Pool & Cache", labelPosition="left"),
                                dmc.Select(id="select-manage-run", placeholder="Select run", data=[], size="xs"),
                                dmc.Group(
                                    [
                                        dmc.Button("Save .npz", id="btn-save-cache", size="xs", variant="light", style={"flex": 1}),
                                        dmc.Button("Remove", id="btn-remove-run", size="xs", color="red", variant="subtle", style={"flex": 1}),
                                        dmc.Button("Clear", id="btn-clear-runs", size="xs", color="red", variant="outline", style={"flex": 1}),
                                    ],
                                    gap=4,
                                ),
                                # Optional Remote Sync (collapsed by default; ideal when Drive isn't FUSE-mounted)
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
                        children=dmc.Stack(
                            [
                                dmc.Button("Run / Recompute Pipeline", id="btn-run-pipeline", color="blue", size="xs", fullWidth=True),
                                html.Div(id="pipeline-list-container"),
                            ],
                            gap="xs",
                        ),
                    ),
                ],
            ),
        ),
    )

    right_aside = dmc.AppShellAside(
        p="xs",
        children=dmc.ScrollArea(
            h="100%",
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
                                    "Apply Heavy Changes (Sliders / Text)",
                                    id="btn-apply-inspector",
                                    color="blue",
                                    size="xs",
                                    fullWidth=True,
                                ),
                                dmc.Text(
                                    "Dropdowns, toggles, scope & mode changes apply automatically.",
                                    size="xs",
                                    c="dimmed",
                                ),
                                html.Div(id="inspector-status-alert"),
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

    center_main = dmc.AppShellMain(html.Div(id="center-canvas-grid"))

    return dmc.MantineProvider(
        theme={"primaryColor": "blue"},
        children=[
            dcc.Store(id="session-id-store", data=initial_session),
            dcc.Store(id="rev-store", data={"rev": 0}),
            dcc.Store(id="sidebar-ui-store", data={"left_open": True, "right_open": True}),
            dcc.Download(id="download-ipynb"),
            dcc.Download(id="download-py"),
            dcc.Download(id="download-csv"),
            export_modal,
            dmc.AppShell(
                id="studio-appshell",
                header={"height": 58},
                navbar={"width": 310, "breakpoint": "sm", "collapsed": {"desktop": False, "mobile": False}},
                aside={"width": 350, "breakpoint": "sm", "collapsed": {"desktop": False, "mobile": False}},
                padding="sm",
                children=[header, left_navbar, center_main, right_aside],
            ),
        ],
    )
