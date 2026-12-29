"""Modular, registry-driven UI control builders for Figure Studio."""

from __future__ import annotations

import copy
from typing import Any

import dash_mantine_components as dmc
from dash import html

from pulselab.plotting.styles import (
    AXIS_UNIT_CONVERSIONS,
    FIGURE_COLORMAPS,
    FIGURE_STYLE_PRESETS,
)
from pulselab_studio.figure_studio.spec import (
    GRID_QUICK_TEMPLATES,
    available_trend_columns,
    promote_to_dynamic_grid,
)


def _fs_id(scope: str, key: str, idx: int = 0) -> dict[str, Any]:
    """Uniform pattern-matching ID for Figure Studio controls (scope: 'global'|'panel'|'style'|'layout')."""
    return {"type": "fs-ctrl", "scope": scope, "key": key, "idx": idx}


def _fs_switch_id(scope: str, key: str, idx: int = 0) -> dict[str, Any]:
    return {"type": "fs-switch", "scope": scope, "key": key, "idx": idx}


def _fmt_opt_num(val: Any) -> str:
    if val is None or val == "":
        return ""
    try:
        return f"{float(val):.8g}"
    except (TypeError, ValueError):
        return str(val)


def _active_source_kinds(pcfg: dict[str, Any], data_sources: dict[str, dict[str, Any]]) -> set[str]:
    req = [k for k in (pcfg.get("source_vars") or []) if k in data_sources]
    keys = req if req else list(data_sources.keys())
    return {str(data_sources[k].get("kind") or "") for k in keys if k in data_sources}


def build_layout_tab(
    spec: dict[str, Any],
    active_panel_idx: int,
    data_sources: dict[str, dict[str, Any]],
    run_names: list[str],
) -> dmc.Stack:
    layout_key = str(spec.get("layout") or "dynamic_grid")
    is_auto_multiples = layout_key == "small_multiples"
    spec_view = spec
    if not is_auto_multiples and layout_key != "dynamic_grid":
        spec_view = copy.deepcopy(spec)
        promote_to_dynamic_grid(spec_view)
        layout_key = "dynamic_grid"

    panels = list(spec_view.get("panels") or [])
    p_idx = max(0, min(active_panel_idx, max(len(panels) - 1, 0)))
    pcfg = panels[p_idx] if panels else {}
    var_opts = [{"value": k, "label": f"{k} [{v['kind']}]"} for k, v in data_sources.items()]

    # Quick-start templates (simply seed dynamic rows/panels — never hard-locking!)
    tpl_buttons = [
        dmc.Button(
            tdef["label"],
            id={"type": "fs-grid-tpl", "tpl": tkey},
            size="compact-xs",
            variant="filled" if (is_auto_multiples and tkey == "small_multiples") else "light",
            color="indigo" if tkey != "small_multiples" else "grape",
        )
        for tkey, tdef in GRID_QUICK_TEMPLATES.items()
    ]

    items: list[Any] = [
        dmc.Text("Quick Templates (or build any grid below)", size="xs", fw=600),
        dmc.Group(tpl_buttons, gap=4, wrap="wrap"),
        dmc.TextInput(
            id=_fs_id("layout", "suptitle"),
            label="Figure super-title (optional, supports $LaTeX$)",
            placeholder="Leave empty for panel titles only",
            value=str(spec.get("suptitle") or ""),
            debounce=True,
            size="xs",
        ),
    ]

    if is_auto_multiples:
        items.append(
            dmc.Alert(
                "Auto Multiples stacks one subplot per run sharing the horizontal axis. Click any template or '+ Same Row' / '+ New Row' to switch to a custom dynamic grid.",
                color="grape",
                variant="light",
                p="xs",
            )
        )
        items.append(
            dmc.Group(
                [
                    dmc.Button("+ Add Panel (Same Row)", id={"type": "fs-panel-act", "act": "add_same", "idx": p_idx}, size="compact-xs", variant="light", color="teal"),
                    dmc.Button("+ Add Panel (New Row)", id={"type": "fs-panel-act", "act": "add_row", "idx": p_idx}, size="compact-xs", variant="light", color="blue"),
                ],
                gap="xs",
            )
        )
    else:
        # Interactive Dynamic GridSpec Panel Composer
        row_groups: dict[int, list[int]] = {}
        for i, pc in enumerate(panels):
            r = int(pc.get("row") or 0)
            row_groups.setdefault(r, []).append(i)
        sorted_rows = sorted(row_groups.keys())
        row_ratios = list((spec_view.get("layout_opts") or {}).get("row_ratios") or [])

        composer_rows: list[Any] = []
        for r_pos, r_key in enumerate(sorted_rows):
            p_indices = row_groups[r_key]
            r_ratio_val = float(row_ratios[r_pos]) if r_pos < len(row_ratios) else 1.0

            panel_chips: list[Any] = []
            for i in p_indices:
                pi = panels[i]
                is_sel = i == p_idx
                kind_tag = "Trend" if pi.get("panel_kind") == "trend" else "Overlay"
                short_title = str(pi.get("title") or "").strip()
                chip_lbl = f"P{i + 1} · {short_title[:16]}" if short_title else f"Panel {i + 1} · {kind_tag}"
                panel_chips.append(
                    dmc.Paper(
                        withBorder=True,
                        px=6,
                        py=4,
                        radius="xs",
                        style={
                            "flex": f"{max(0.2, float(pi.get('width_ratio') or 1.0))} 1 0%",
                            "minWidth": "140px",
                            "borderColor": "#228be6" if is_sel else "var(--pl-border)",
                            "borderWidth": "2px" if is_sel else "1px",
                            "backgroundColor": "var(--pl-bg-subtle)" if is_sel else "transparent",
                        },
                        children=dmc.Group(
                            [
                                dmc.Button(
                                    chip_lbl,
                                    id={"type": "fs-panel-act", "act": "select", "idx": i},
                                    size="compact-xs",
                                    variant="filled" if is_sel else "subtle",
                                    color="blue" if is_sel else "gray",
                                    style={"flex": 1, "justifyContent": "flex-start"},
                                ),
                                dmc.Group(
                                    [
                                        dmc.Button("←", id={"type": "fs-panel-act", "act": "move_up", "idx": i}, size="compact-xs", variant="subtle", px=4, disabled=i == 0),
                                        dmc.Button("→", id={"type": "fs-panel-act", "act": "move_down", "idx": i}, size="compact-xs", variant="subtle", px=4, disabled=i == len(panels) - 1),
                                        dmc.Button("↑R", id={"type": "fs-panel-act", "act": "row_up", "idx": i}, size="compact-xs", variant="subtle", color="indigo", px=4, disabled=(r_key == 0 and len(p_indices) == 1)),
                                        dmc.Button("↓R", id={"type": "fs-panel-act", "act": "row_down", "idx": i}, size="compact-xs", variant="subtle", color="indigo", px=4),
                                        dmc.Button("Dup", id={"type": "fs-panel-act", "act": "dup", "idx": i}, size="compact-xs", variant="subtle", color="teal", px=4),
                                        dmc.Button("×", id={"type": "fs-panel-act", "act": "del", "idx": i}, size="compact-xs", variant="subtle", color="red", px=4, disabled=len(panels) <= 1),
                                    ],
                                    gap=2,
                                    wrap="nowrap",
                                ),
                            ],
                            gap=4,
                            wrap="nowrap",
                            align="center",
                        ),
                    )
                )

            row_header_items: list[Any] = [
                dmc.Badge(f"Row {r_pos + 1}", size="xs", color="gray", variant="light"),
            ]
            if len(sorted_rows) > 1:
                row_header_items.append(
                    dmc.Group(
                        [
                            dmc.Text("Height:", size="10px", c="dimmed"),
                            dmc.NumberInput(
                                id={"type": "fs-row-ratio", "row": r_pos},
                                value=r_ratio_val,
                                min=0.2,
                                max=5.0,
                                step=0.1,
                                decimalScale=2,
                                size="xs",
                                style={"width": "68px"},
                            ),
                        ],
                        gap=4,
                        align="center",
                    )
                )
            composer_rows.append(
                dmc.Paper(
                    withBorder=True,
                    p=6,
                    radius="xs",
                    children=dmc.Stack(
                        [
                            dmc.Group(row_header_items, justify="space-between", align="center"),
                            dmc.Group(panel_chips, gap=4, wrap="wrap", align="stretch"),
                        ],
                        gap=4,
                    ),
                )
            )

        items.extend(
            [
                dmc.Divider(label=f"Dynamic Grid Composer ({len(panels)} panel{'s' if len(panels) != 1 else ''}, {len(sorted_rows)} row{'s' if len(sorted_rows) != 1 else ''})", labelPosition="left"),
                dmc.Group(
                    [
                        dmc.Button("+ Panel (Same Row)", id={"type": "fs-panel-act", "act": "add_same", "idx": p_idx}, size="compact-xs", color="teal", variant="light", style={"flex": 1}),
                        dmc.Button("+ Panel (New Row)", id={"type": "fs-panel-act", "act": "add_row", "idx": p_idx}, size="compact-xs", color="blue", variant="light", style={"flex": 1}),
                    ],
                    gap="xs",
                ),
                dmc.Stack(composer_rows, gap=4),
            ]
        )

    items.extend(
        [
            dmc.Divider(label=f"Panel {p_idx + 1} Data & Title", labelPosition="left"),
            dmc.Group(
                [
                    dmc.SegmentedControl(
                        id=_fs_id("panel", "panel_kind", p_idx),
                        value=str(pcfg.get("panel_kind") or "overlay"),
                        data=[
                            {"value": "overlay", "label": "Overlay / Spectrum / Wfm"},
                            {"value": "trend", "label": "XY Trend / Scatter"},
                        ],
                        size="xs",
                        style={"flex": 1.6},
                    ),
                    dmc.NumberInput(
                        id=_fs_id("panel", "width_ratio", p_idx),
                        label="Width wt" if not is_auto_multiples else None,
                        value=float(pcfg.get("width_ratio") or 1.0),
                        min=0.2,
                        max=5.0,
                        step=0.1,
                        decimalScale=2,
                        size="xs",
                        style={"width": "76px", "display": "none" if is_auto_multiples else "block"},
                    ),
                ],
                gap="xs",
                align="flex-end",
            ),
            dmc.MultiSelect(
                id=_fs_id("panel", "source_vars", p_idx),
                label=f"Panel {p_idx + 1} source variable(s)",
                placeholder="All Output variables",
                value=[v for v in (pcfg.get("source_vars") or []) if v in data_sources],
                data=var_opts,
                size="xs",
            ),
            dmc.MultiSelect(
                id=_fs_id("panel", "selected_runs", p_idx),
                label="Filter specific run(s) (empty = all)",
                placeholder="All runs in selected variables",
                value=[r for r in (pcfg.get("selected_runs") or []) if r in run_names],
                data=run_names,
                size="xs",
            ),
            dmc.TextInput(
                id=_fs_id("panel", "title", p_idx),
                label=f"Panel {p_idx + 1} title (supports $LaTeX$)",
                placeholder="e.g. $59.5\\ \\mathrm{keV}$: $2.32 \\pm 0.02$",
                value=str(pcfg.get("title") or ""),
                debounce=True,
                size="xs",
            ),
        ]
    )
    return dmc.Stack(items, gap="xs")


def build_series_tab(
    spec: dict[str, Any],
    active_panel_idx: int,
    data_sources: dict[str, dict[str, Any]],
    run_metadata: dict[str, dict[str, Any]],
    metric_opts: list[str],
) -> dmc.Stack:
    panels = list(spec.get("panels") or [])
    p_idx = max(0, min(active_panel_idx, max(len(panels) - 1, 0)))
    pcfg = panels[p_idx] if panels else {}
    pkind = str(pcfg.get("panel_kind") or "overlay")

    active_kinds = _active_source_kinds(pcfg, data_sources)
    has_hist = "features" in active_kinds
    has_wfm = bool(active_kinds & {"runs", "average_waveforms"})
    has_fit = bool(active_kinds & {"fit", "fit_collection"})

    unit_opts = [{"value": k, "label": v["label"]} for k, v in AXIS_UNIT_CONVERSIONS.items()]
    legend_pos_opts = [
        {"value": "best", "label": "Best (auto inside)"},
        {"value": "upper_right", "label": "Upper right (inside)"},
        {"value": "upper_left", "label": "Upper left (inside)"},
        {"value": "upper_center", "label": "Upper center (inside)"},
        {"value": "lower_right", "label": "Lower right (inside)"},
        {"value": "lower_left", "label": "Lower left (inside)"},
        {"value": "outside_right", "label": "Outside right"},
        {"value": "outside_bottom", "label": "Outside bottom"},
        {"value": "none", "label": "Hidden"},
    ]
    legend_tpl_opts = [
        {"value": "auto", "label": "Auto"},
        {"value": "run_name", "label": "Run Name"},
        {"value": "temperature", "label": "Temperature (e.g. -40.2 °C)"},
        {"value": "temperature_plain", "label": "Temperature number (-40.2)"},
        {"value": "pt_voltage", "label": "PT & Voltage (PT842 51.2 V)"},
        {"value": "var_name", "label": "Variable Name"},
    ]

    items: list[Any] = [
        dmc.Text(f"Editing Panel {p_idx + 1} ({'XY Trend' if pkind == 'trend' else 'Overlay / Spectrum'})", size="xs", fw=700, c="blue"),
    ]

    if pkind == "trend":
        x_cols, y_cols = available_trend_columns(data_sources, run_metadata, pcfg.get("source_vars"))
        items.extend(
            [
                dmc.Select(
                    id=_fs_id("panel", "x_column", p_idx),
                    label="X column",
                    value=pcfg.get("x_column") or (x_cols[0] if x_cols else ""),
                    data=x_cols,
                    searchable=True,
                    size="xs",
                ),
                dmc.MultiSelect(
                    id=_fs_id("panel", "y_columns", p_idx),
                    label="Y series column(s)",
                    placeholder="Auto first numeric series",
                    value=[c for c in (pcfg.get("y_columns") or []) if c in y_cols],
                    data=y_cols,
                    searchable=True,
                    size="xs",
                ),
                dmc.Group(
                    [
                        dmc.Switch(id=_fs_switch_id("panel", "show_error_bars", p_idx), label="Y error bars", checked=bool(pcfg.get("show_error_bars", True)), size="xs"),
                        dmc.Switch(id=_fs_switch_id("panel", "show_x_error_bars", p_idx), label="X error bars", checked=bool(pcfg.get("show_x_error_bars", True)), size="xs"),
                    ],
                    gap="md",
                ),
                dmc.Group(
                    [
                        dmc.Switch(id=_fs_switch_id("panel", "connect_lines", p_idx), label="Connect lines", checked=bool(pcfg.get("connect_lines", False)), size="xs"),
                        dmc.Switch(id=_fs_switch_id("panel", "alternate_hollow_markers", p_idx), label="Hollow alt. series", checked=bool(pcfg.get("alternate_hollow_markers", True)), size="xs"),
                    ],
                    gap="md",
                ),
                dmc.NumberInput(
                    id=_fs_id("panel", "marker_size", p_idx),
                    label="Marker size [pt]",
                    value=float(pcfg.get("marker_size") or 6.0),
                    min=2.0,
                    max=16.0,
                    step=0.5,
                    size="xs",
                ),
            ]
        )
    else:
        if has_hist:
            items.extend(
                [
                    dmc.Group(
                        [
                            dmc.Select(
                                id=_fs_id("panel", "metric", p_idx),
                                label="Histogram metric",
                                value=str(pcfg.get("metric") or "area_vs"),
                                data=metric_opts,
                                size="xs",
                                style={"flex": 1.2},
                            ),
                            dmc.NumberInput(
                                id=_fs_id("panel", "bins", p_idx),
                                label="Bins",
                                value=int(pcfg.get("bins") or 180),
                                min=10,
                                max=5000,
                                step=10,
                                size="xs",
                                style={"flex": 0.8},
                            ),
                        ],
                        gap="xs",
                    ),
                    dmc.SegmentedControl(
                        id=_fs_id("panel", "hist_style", p_idx),
                        value=str(pcfg.get("hist_style") or "filled"),
                        data=[
                            {"value": "filled", "label": "Filled"},
                            {"value": "step", "label": "Step"},
                            {"value": "errorbars", "label": "Pts ± √N"},
                            {"value": "bars", "label": "Bars"},
                        ],
                        size="xs",
                        fullWidth=True,
                    ),
                ]
            )

        if has_hist or has_wfm:
            items.append(
                dmc.SegmentedControl(
                    id=_fs_id("panel", "norm_mode", p_idx),
                    value=str(pcfg.get("norm_mode") or "none"),
                    data=[
                        {"value": "none", "label": "Raw"},
                        {"value": "density", "label": "Density"},
                        {"value": "peak", "label": "Peak = 1"},
                    ],
                    size="xs",
                    fullWidth=True,
                )
            )

        overlay_switches: list[Any] = []
        if has_fit:
            overlay_switches.extend(
                [
                    dmc.Switch(id=_fs_switch_id("panel", "show_fit_background", p_idx), label="Dotted fit bg", checked=bool(pcfg.get("show_fit_background", True)), size="xs"),
                    dmc.Switch(id=_fs_switch_id("panel", "show_peak_vlines", p_idx), label="Peak v-lines", checked=bool(pcfg.get("show_peak_vlines", False)), size="xs"),
                    dmc.Switch(id=_fs_switch_id("panel", "show_fit_sigma_in_legend", p_idx), label="Show σ signif.", checked=bool(pcfg.get("show_fit_sigma_in_legend", False)), size="xs"),
                ]
            )
        if has_wfm:
            overlay_switches.append(
                dmc.Switch(id=_fs_switch_id("panel", "show_std_band", p_idx), label="±1σ wfm band", checked=bool(pcfg.get("show_std_band", True)), size="xs")
            )
        if overlay_switches:
            items.append(dmc.Group(overlay_switches, gap="md", wrap="wrap"))

        items.append(
            dmc.Group(
                [
                    dmc.NumberInput(
                        id=_fs_id("panel", "line_width", p_idx),
                        label="Line width",
                        value=float(pcfg.get("line_width") or 1.6),
                        min=0.4,
                        max=5.0,
                        step=0.2,
                        size="xs",
                        style={"flex": 1},
                    ),
                    dmc.NumberInput(
                        id=_fs_id("panel", "alpha", p_idx),
                        label="Opacity",
                        value=float(pcfg.get("alpha") if pcfg.get("alpha") is not None else 0.9),
                        min=0.1,
                        max=1.0,
                        step=0.05,
                        size="xs",
                        style={"flex": 1},
                    ),
                ],
                gap="xs",
            )
        )

    items.extend(
        [
            dmc.Divider(label="Axis Unit Scaling", labelPosition="left"),
            dmc.Group(
                [
                    dmc.Select(
                        id=_fs_id("panel", "x_unit", p_idx),
                        label="X unit conversion",
                        value=str(pcfg.get("x_unit") or "native"),
                        data=unit_opts,
                        size="xs",
                        style={"flex": 1},
                    ),
                    dmc.Select(
                        id=_fs_id("panel", "y_unit", p_idx),
                        label="Y unit conversion",
                        value=str(pcfg.get("y_unit") or "native"),
                        data=unit_opts,
                        size="xs",
                        style={"flex": 1},
                    ),
                ],
                gap="xs",
            ),
            dmc.Divider(label="Legend", labelPosition="left"),
            dmc.Group(
                [
                    dmc.Select(
                        id=_fs_id("panel", "legend_pos", p_idx),
                        label="Position",
                        value=str(pcfg.get("legend_pos") or "best"),
                        data=legend_pos_opts,
                        size="xs",
                        style={"flex": 1.3},
                    ),
                    dmc.NumberInput(
                        id=_fs_id("panel", "legend_ncol", p_idx),
                        label="Cols",
                        value=int(pcfg.get("legend_ncol") or 1),
                        min=1,
                        max=6,
                        step=1,
                        size="xs",
                        style={"flex": 0.7},
                    ),
                ],
                gap="xs",
            ),
            dmc.Select(
                id=_fs_id("panel", "legend_template", p_idx),
                label="Legend label format",
                value=str(pcfg.get("legend_template") or "auto"),
                data=legend_tpl_opts,
                size="xs",
            ),
        ]
    )
    return dmc.Stack(items, gap="xs")


def build_axes_colorbar_tab(
    spec: dict[str, Any],
    active_panel_idx: int,
    meta_cols: list[str],
) -> dmc.Stack:
    panels = list(spec.get("panels") or [])
    p_idx = max(0, min(active_panel_idx, max(len(panels) - 1, 0)))
    pcfg = panels[p_idx] if panels else {}
    gcfg = dict(spec.get("global") or {})

    cmap_opts = [{"value": k, "label": lbl} for k, lbl in FIGURE_COLORMAPS.items()]
    color_by_opts = [{"value": "auto", "label": "Auto (Temperature / Resistance)"}] + [
        {"value": c, "label": f"Metadata · {c}"} for c in meta_cols
    ]

    items: list[Any] = [
        dmc.Text(f"Panel {p_idx + 1} Axes & Limits (in converted display units)", size="xs", fw=700, c="blue"),
        dmc.TextInput(
            id=_fs_id("panel", "x_label", p_idx),
            label="X axis label (supports $LaTeX$)",
            placeholder="Auto (e.g. Area [mV·ns] or Temperature [°C])",
            value=str(pcfg.get("x_label") or ""),
            debounce=True,
            size="xs",
        ),
        dmc.TextInput(
            id=_fs_id("panel", "y_label", p_idx),
            label="Y axis label (supports $LaTeX$)",
            placeholder="Auto (e.g. Light Yield $[\\mathrm{ph}/\\mathrm{MeV}]$)",
            value=str(pcfg.get("y_label") or ""),
            debounce=True,
            size="xs",
        ),
        dmc.Group(
            [
                dmc.TextInput(id=_fs_id("panel", "x_min", p_idx), label="X min", placeholder="Auto", value=_fmt_opt_num(pcfg.get("x_min")), debounce=True, size="xs", style={"flex": 1}),
                dmc.TextInput(id=_fs_id("panel", "x_max", p_idx), label="X max", placeholder="Auto", value=_fmt_opt_num(pcfg.get("x_max")), debounce=True, size="xs", style={"flex": 1}),
            ],
            gap="xs",
        ),
        dmc.Group(
            [
                dmc.TextInput(id=_fs_id("panel", "y_min", p_idx), label="Y min", placeholder="Auto", value=_fmt_opt_num(pcfg.get("y_min")), debounce=True, size="xs", style={"flex": 1}),
                dmc.TextInput(id=_fs_id("panel", "y_max", p_idx), label="Y max", placeholder="Auto", value=_fmt_opt_num(pcfg.get("y_max")), debounce=True, size="xs", style={"flex": 1}),
            ],
            gap="xs",
        ),
        dmc.Group(
            [
                dmc.Switch(id=_fs_switch_id("panel", "log_x", p_idx), label="Log X", checked=bool(pcfg.get("log_x", False)), size="xs"),
                dmc.Switch(id=_fs_switch_id("panel", "log_y", p_idx), label="Log Y", checked=bool(pcfg.get("log_y", False)), size="xs"),
            ],
            gap="md",
        ),
        dmc.Divider(label="Continuous Colorbar (Shared)", labelPosition="left"),
        dmc.Switch(
            id=_fs_switch_id("global", "use_colorbar"),
            label="Color runs by metadata + show colorbar",
            checked=bool(gcfg.get("use_colorbar", False)),
            size="xs",
        ),
        dmc.Select(
            id=_fs_id("global", "color_by"),
            label="Color metadata column",
            value=str(gcfg.get("color_by") or "auto"),
            data=color_by_opts,
            size="xs",
        ),
        dmc.Select(
            id=_fs_id("global", "colormap"),
            label="Colormap",
            value=str(gcfg.get("colormap") or "coolwarm"),
            data=cmap_opts,
            size="xs",
        ),
        dmc.TextInput(
            id=_fs_id("global", "cbar_label"),
            label="Colorbar label",
            value=str(gcfg.get("cbar_label") or "Temperature [°C]"),
            debounce=True,
            size="xs",
        ),
        dmc.Group(
            [
                dmc.TextInput(id=_fs_id("global", "cbar_vmin"), label="vmin", placeholder="Auto", value=_fmt_opt_num(gcfg.get("cbar_vmin")), debounce=True, size="xs", style={"flex": 1}),
                dmc.TextInput(id=_fs_id("global", "cbar_vcenter"), label="vcenter", placeholder="Linear", value=_fmt_opt_num(gcfg.get("cbar_vcenter")), debounce=True, size="xs", style={"flex": 1}),
                dmc.TextInput(id=_fs_id("global", "cbar_vmax"), label="vmax", placeholder="Auto", value=_fmt_opt_num(gcfg.get("cbar_vmax")), debounce=True, size="xs", style={"flex": 1}),
            ],
            gap="xs",
        ),
    ]
    return dmc.Stack(items, gap="xs")


def build_style_tab(spec: dict[str, Any]) -> dmc.Stack:
    preset_key = str(spec.get("style_preset") or "paper_serif")
    so = dict(spec.get("style_overrides") or {})
    preset_opts = [{"value": k, "label": v["label"]} for k, v in FIGURE_STYLE_PRESETS.items()]

    return dmc.Stack(
        [
            dmc.Select(
                id={"type": "fs-preset", "idx": 0},
                label="Style preset (applies typography & frame)",
                value=preset_key,
                data=preset_opts,
                allowDeselect=False,
                size="xs",
            ),
            dmc.Divider(label="Dimensions & Export Resolution", labelPosition="left"),
            dmc.Group(
                [
                    dmc.NumberInput(id=_fs_id("style", "width_in"), label="Width [in]", value=float(so.get("width_in") or 7.4), min=2.5, max=18.0, step=0.2, decimalScale=2, size="xs", style={"flex": 1}),
                    dmc.NumberInput(id=_fs_id("style", "height_in"), label="Height [in]", value=float(so.get("height_in") or 4.9), min=2.0, max=22.0, step=0.2, decimalScale=2, size="xs", style={"flex": 1}),
                    dmc.NumberInput(id=_fs_id("style", "dpi"), label="Export DPI", value=int(so.get("dpi") or 300), min=100, max=1200, step=50, size="xs", style={"flex": 1}),
                ],
                gap="xs",
            ),
            dmc.Divider(label="Typography & Frame", labelPosition="left"),
            dmc.SegmentedControl(
                id=_fs_id("style", "font_family"),
                value=str(so.get("font_family") or "serif"),
                data=[
                    {"value": "serif", "label": "Serif (LaTeX)"},
                    {"value": "sans-serif", "label": "Sans-Serif"},
                    {"value": "monospace", "label": "Monospace"},
                ],
                size="xs",
                fullWidth=True,
            ),
            dmc.Group(
                [
                    dmc.NumberInput(id=_fs_id("style", "title_fontsize"), label="Title [pt]", value=float(so.get("title_fontsize") or 12.5), min=6, max=24, step=0.5, size="xs", style={"flex": 1}),
                    dmc.NumberInput(id=_fs_id("style", "label_fontsize"), label="Axes [pt]", value=float(so.get("label_fontsize") or 11.0), min=6, max=22, step=0.5, size="xs", style={"flex": 1}),
                    dmc.NumberInput(id=_fs_id("style", "tick_fontsize"), label="Ticks [pt]", value=float(so.get("tick_fontsize") or 9.5), min=5, max=18, step=0.5, size="xs", style={"flex": 1}),
                ],
                gap="xs",
            ),
            dmc.Group(
                [
                    dmc.Switch(id=_fs_switch_id("style", "box_frame"), label="Boxed 4-spine frame", checked=bool(so.get("box_frame", True)), size="xs"),
                    dmc.Switch(id=_fs_switch_id("style", "minor_ticks"), label="Minor ticks", checked=bool(so.get("minor_ticks", True)), size="xs"),
                ],
                gap="md",
            ),
            dmc.Group(
                [
                    dmc.SegmentedControl(
                        id=_fs_id("style", "tick_direction"),
                        value=str(so.get("tick_direction") or "in"),
                        data=[{"value": "in", "label": "Ticks In"}, {"value": "out", "label": "Ticks Out"}],
                        size="xs",
                        style={"flex": 1},
                    ),
                    dmc.Select(
                        id=_fs_id("style", "grid_style"),
                        value=str(so.get("grid_style") or "dashed"),
                        data=[
                            {"value": "dashed", "label": "Grid: Dashed"},
                            {"value": "dotted", "label": "Grid: Dotted"},
                            {"value": "solid", "label": "Grid: Solid"},
                            {"value": "none", "label": "Grid: None"},
                        ],
                        size="xs",
                        style={"flex": 1.2},
                    ),
                ],
                gap="xs",
            ),
        ],
        gap="xs",
    )


def build_annotations_tab(spec: dict[str, Any], active_panel_idx: int) -> dmc.Stack:
    anns = list(spec.get("annotations") or [])
    panels = list(spec.get("panels") or [])
    p_idx = max(0, min(active_panel_idx, max(len(panels) - 1, 0)))

    ann_rows: list[Any] = []
    for idx, a in enumerate(anns):
        kind = str(a.get("kind") or "?")
        pnum = int(a.get("panel_index") or 0) + 1
        desc = (
            a.get("text")
            or a.get("label")
            or (f"val={a.get('value')}" if a.get("value") is not None else "")
            or (f"[{a.get('min_val')}, {a.get('max_val')}]" if a.get("min_val") is not None else "")
            or a.get("meta_cols")
            or a.get("mode")
            or kind
        )
        ann_rows.append(
            dmc.Paper(
                withBorder=True,
                px="xs",
                py=4,
                radius="xs",
                children=dmc.Group(
                    [
                        dmc.Badge(f"P{pnum} · {kind}", size="xs", variant="light", color="indigo"),
                        dmc.Text(str(desc), size="xs", lineClamp=1, style={"flex": 1}),
                        dmc.Button(
                            "×",
                            id={"type": "fs-btn-del-ann", "idx": idx},
                            size="compact-xs",
                            variant="subtle",
                            color="red",
                        ),
                    ],
                    justify="space-between",
                    gap=4,
                    wrap="nowrap",
                ),
            )
        )

    return dmc.Stack(
        [
            dmc.Text(f"Add Reference / Annotation to Panel {p_idx + 1}", size="xs", fw=700, c="blue"),
            dmc.Select(
                id={"type": "fs-ann-field", "key": "kind"},
                label="Annotation type",
                value="hline",
                data=[
                    {"value": "hline", "label": "Horizontal line (y or auto mean)"},
                    {"value": "vline", "label": "Vertical line (x)"},
                    {"value": "hband", "label": "Horizontal band (min/max or mean ± %)"},
                    {"value": "vband", "label": "Vertical shaded band (x0, x1)"},
                    {"value": "point_labels", "label": "Per-point metadata labels (e.g. PT, V)"},
                    {"value": "textbox", "label": "LaTeX text box"},
                ],
                size="xs",
            ),
            dmc.Group(
                [
                    dmc.TextInput(id={"type": "fs-ann-field", "key": "val1"}, label="Value / Min / Center", placeholder="Number or blank=auto", size="xs", style={"flex": 1}),
                    dmc.TextInput(id={"type": "fs-ann-field", "key": "val2"}, label="Max / ±% (band)", placeholder="e.g. 5 for ±5%", size="xs", style={"flex": 1}),
                ],
                gap="xs",
            ),
            dmc.TextInput(
                id={"type": "fs-ann-field", "key": "label"},
                label="Legend label / Text box / Metadata cols",
                placeholder="e.g. globale ±5%  or  resistance_ohm,voltage_v",
                size="xs",
            ),
            dmc.Group(
                [
                    dmc.Select(
                        id={"type": "fs-ann-field", "key": "loc"},
                        label="Box corner",
                        value="upper_left",
                        data=[
                            {"value": "upper_left", "label": "Upper left"},
                            {"value": "upper_right", "label": "Upper right"},
                            {"value": "lower_left", "label": "Lower left"},
                            {"value": "lower_right", "label": "Lower right"},
                        ],
                        size="xs",
                        style={"flex": 1},
                    ),
                    dmc.TextInput(id={"type": "fs-ann-field", "key": "color"}, label="Color", value="#111827", size="xs", style={"flex": 0.8}),
                ],
                gap="xs",
            ),
            dmc.Button("+ Add Annotation", id={"type": "fs-btn-add-ann", "idx": 0}, size="xs", color="indigo", variant="light", fullWidth=True),
            dmc.Divider(label=f"Active Annotations ({len(anns)})", labelPosition="left"),
            dmc.Stack(ann_rows, gap=4) if ann_rows else dmc.Text("No annotations yet.", size="xs", c="dimmed"),
        ],
        gap="xs",
    )


def render_figure_studio_controls(
    session: Any,
    tab: Any,
    blk: Any,
    spec: dict[str, Any],
    data_sources: dict[str, dict[str, Any]],
    metric_opts: list[str],
) -> Any:
    """Compose the 5 modular tabs for the Figure Studio right-hand sidebar."""
    active_p = int(getattr(session, "figure_studio_active_panel", 0) or 0)
    run_names = list(session.raw_runs.names) or list(session.run_metadata.keys())
    meta_cols = list(session.run_metadata_columns)

    return dmc.Tabs(
        id="fs-controls-tabs",
        value="fs-tab-layout",
        persistence=True,
        persistence_type="memory",
        children=[
            dmc.TabsList(
                [
                    dmc.TabsTab("Layout", value="fs-tab-layout", fz="xs", px=8),
                    dmc.TabsTab("Series", value="fs-tab-series", fz="xs", px=8),
                    dmc.TabsTab("Axes", value="fs-tab-axes", fz="xs", px=8),
                    dmc.TabsTab("Style", value="fs-tab-style", fz="xs", px=8),
                    dmc.TabsTab("Notes", value="fs-tab-ann", fz="xs", px=8),
                ],
                grow=True,
            ),
            dmc.TabsPanel(value="fs-tab-layout", pt="xs", children=build_layout_tab(spec, active_p, data_sources, run_names)),
            dmc.TabsPanel(value="fs-tab-series", pt="xs", children=build_series_tab(spec, active_p, data_sources, session.run_metadata, metric_opts)),
            dmc.TabsPanel(value="fs-tab-axes", pt="xs", children=build_axes_colorbar_tab(spec, active_p, meta_cols)),
            dmc.TabsPanel(value="fs-tab-style", pt="xs", children=build_style_tab(spec)),
            dmc.TabsPanel(value="fs-tab-ann", pt="xs", children=build_annotations_tab(spec, active_p)),
        ],
    )
