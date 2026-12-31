"""Modular, registry-driven UI control builders for Figure Composer (powered by ui_prefabs)."""

from __future__ import annotations

import copy
from typing import Any

import dash_mantine_components as dmc

from pulselab.plotting.layers import describe_panel_series
from pulselab.plotting.styles import (
    AXIS_UNIT_CONVERSIONS,
    FIGURE_COLORMAPS,
    FIGURE_STYLE_PRESETS,
    get_figure_style,
)
from pulselab_studio.figure_studio.spec import (
    GRID_QUICK_TEMPLATES,
    available_panel_runs,
    available_trend_columns,
    promote_to_dynamic_grid,
)
from pulselab_studio.ui_prefabs import (
    prefab_action_row,
    prefab_button,
    prefab_card_section,
    prefab_checkbox,
    prefab_color_input,
    prefab_multiselect,
    prefab_number_input,
    prefab_segmented,
    prefab_select,
    prefab_switch,
    prefab_text_input,
)


def _fs_id(scope: str, key: str, idx: int = 0) -> dict[str, Any]:
    """Uniform pattern-matching ID for Figure Composer controls."""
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


def _resolve_eff_color_mode(gcfg: dict[str, Any]) -> str:
    cm = str(gcfg.get("color_mode") or "").strip().lower()
    if cm in ("palette", "colormap"):
        return cm
    return "colormap" if bool(gcfg.get("use_colorbar", False)) else "palette"


def _resolve_eff_fit_data_style(pcfg: dict[str, Any]) -> str:
    raw = str(pcfg.get("fit_data_style") or "").strip().lower()
    if raw in ("none", "errorbars", "step", "filled"):
        return raw
    return "errorbars" if bool(pcfg.get("show_fit_data", False)) else "none"


def build_persistent_panel_bar(spec: dict[str, Any], active_panel_idx: int) -> Any:
    """Persistent active-panel switcher pinned above all 5 Figure Composer tabs."""
    layout_key = str(spec.get("layout") or "dynamic_grid")
    panels = list(spec.get("panels") or [])
    p_idx = max(0, min(active_panel_idx, max(len(panels) - 1, 0)))

    pills: list[Any] = [dmc.Text("Active Panel:", size="xs", fw=700, c="dimmed")]
    for i, pc in enumerate(panels):
        is_sel = i == p_idx
        short_t = str(pc.get("title") or "").strip()
        lbl = f"P{i + 1}: {short_t[:12]}" if short_t else f"P{i + 1}"
        pills.append(
            prefab_button(
                lbl,
                {"type": "fs-panel-act", "act": "select_bar", "idx": i},
                color="blue" if is_sel else "gray",
                variant="filled" if is_sel else "light",
                px=8,
            )
        )
    if layout_key != "small_multiples":
        pills.append(
            prefab_button(
                "+",
                {"type": "fs-panel-act", "act": "add_quick", "idx": p_idx},
                color="teal",
                variant="subtle",
                px=6,
            )
        )

    return dmc.Paper(
        withBorder=True,
        px=8,
        py=5,
        radius="xs",
        children=prefab_action_row(pills, gap=4, wrap="wrap", align="center"),
    )


def build_layout_tab(
    spec: dict[str, Any],
    active_panel_idx: int,
    data_sources: dict[str, dict[str, Any]],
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
    lopts = dict(spec_view.get("layout_opts") or {})
    var_opts = [{"value": k, "label": f"{k} [{v['kind']}]"} for k, v in data_sources.items()]
    panel_runs = available_panel_runs(pcfg, data_sources)

    tpl_buttons = [
        prefab_button(
            tdef["label"],
            {"type": "fs-grid-tpl", "tpl": tkey},
            variant="filled" if (is_auto_multiples and tkey == "small_multiples") else "light",
            color="indigo" if tkey != "small_multiples" else "grape",
        )
        for tkey, tdef in GRID_QUICK_TEMPLATES.items()
    ]

    items: list[Any] = [
        dmc.Text("Quick Templates (or build any grid below)", size="xs", fw=600),
        prefab_action_row(tpl_buttons, gap=4),
        prefab_text_input(
            _fs_id("layout", "suptitle"),
            label="Figure super-title (optional, supports $LaTeX$)",
            placeholder="Leave empty for panel titles only",
            value=str(spec.get("suptitle") or ""),
            debounce=True,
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
            prefab_action_row(
                [
                    prefab_button("+ Add Panel (Same Row)", {"type": "fs-panel-act", "act": "add_same", "idx": p_idx}, color="teal"),
                    prefab_button("+ Add Panel (New Row)", {"type": "fs-panel-act", "act": "add_row", "idx": p_idx}, color="blue"),
                ],
                gap="xs",
            )
        )
    else:
        row_groups: dict[int, list[int]] = {}
        for i, pc in enumerate(panels):
            r = int(pc.get("row") or 0)
            row_groups.setdefault(r, []).append(i)
        sorted_rows = sorted(row_groups.keys())
        row_ratios = list(lopts.get("row_ratios") or [])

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
                                prefab_button(
                                    chip_lbl,
                                    {"type": "fs-panel-act", "act": "select", "idx": i},
                                    variant="filled" if is_sel else "subtle",
                                    color="blue" if is_sel else "gray",
                                    style={"flex": 1, "justifyContent": "flex-start"},
                                ),
                                dmc.Group(
                                    [
                                        prefab_button("←", {"type": "fs-panel-act", "act": "move_up", "idx": i}, variant="subtle", color="gray", px=4, disabled=i == 0),
                                        prefab_button("→", {"type": "fs-panel-act", "act": "move_down", "idx": i}, variant="subtle", color="gray", px=4, disabled=i == len(panels) - 1),
                                        prefab_button("↑R", {"type": "fs-panel-act", "act": "row_up", "idx": i}, variant="subtle", color="indigo", px=4, disabled=(r_key == 0 and len(p_indices) == 1)),
                                        prefab_button("↓R", {"type": "fs-panel-act", "act": "row_down", "idx": i}, variant="subtle", color="indigo", px=4),
                                        prefab_button("Dup", {"type": "fs-panel-act", "act": "dup", "idx": i}, variant="subtle", color="teal", px=4),
                                        prefab_button("×", {"type": "fs-panel-act", "act": "del", "idx": i}, variant="subtle", color="red", px=4, disabled=len(panels) <= 1),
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
                            prefab_number_input(
                                {"type": "fs-row-ratio", "row": r_pos},
                                value=r_ratio_val,
                                min_val=0.2,
                                max_val=5.0,
                                step=0.1,
                                decimal_scale=2,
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
                dmc.Divider(
                    label=f"Dynamic Grid Composer ({len(panels)} panel{'s' if len(panels) != 1 else ''}, {len(sorted_rows)} row{'s' if len(sorted_rows) != 1 else ''})",
                    labelPosition="left",
                ),
                dmc.Group(
                    [
                        prefab_button("+ Panel (Same Row)", {"type": "fs-panel-act", "act": "add_same", "idx": p_idx}, color="teal", style={"flex": 1}),
                        prefab_button("+ Panel (New Row)", {"type": "fs-panel-act", "act": "add_row", "idx": p_idx}, color="blue", style={"flex": 1}),
                    ],
                    gap="xs",
                ),
                dmc.Stack(composer_rows, gap=4),
            ]
        )
        if len(panels) > 1:
            items.append(
                dmc.Group(
                    [
                        prefab_number_input(
                            _fs_id("layout_opt", "hspace"),
                            label="Row spacing (hspace)",
                            value=float(lopts["hspace"]) if lopts.get("hspace") not in (None, "") else 0.10,
                            min_val=0.0,
                            max_val=0.60,
                            step=0.02,
                            decimal_scale=2,
                            style={"flex": 1},
                        ),
                        prefab_number_input(
                            _fs_id("layout_opt", "wspace"),
                            label="Col spacing (wspace)",
                            value=float(lopts["wspace"]) if lopts.get("wspace") not in (None, "") else 0.06,
                            min_val=0.0,
                            max_val=0.60,
                            step=0.02,
                            decimal_scale=2,
                            style={"flex": 1},
                        ),
                    ],
                    gap="xs",
                )
            )

    items.extend(
        [
            dmc.Divider(label=f"Panel {p_idx + 1} Data & Title", labelPosition="left"),
            dmc.Group(
                [
                    prefab_segmented(
                        _fs_id("panel", "panel_kind", p_idx),
                        value=str(pcfg.get("panel_kind") or "overlay"),
                        data=[
                            {"value": "overlay", "label": "Overlay / Spectrum / Wfm"},
                            {"value": "trend", "label": "XY Trend / Scatter"},
                        ],
                        full_width=False,
                        style={"flex": 1.6},
                    ),
                    prefab_number_input(
                        _fs_id("panel", "width_ratio", p_idx),
                        label="Width wt" if not is_auto_multiples else None,
                        value=float(pcfg.get("width_ratio") or 1.0),
                        min_val=0.2,
                        max_val=5.0,
                        step=0.1,
                        decimal_scale=2,
                        style={"width": "76px", "display": "none" if is_auto_multiples else "block"},
                    ),
                ],
                gap="xs",
                align="flex-end",
            ),
            prefab_multiselect(
                _fs_id("panel", "source_vars", p_idx),
                label=f"Panel {p_idx + 1} source variable(s)",
                placeholder="All Output variables",
                value=[v for v in (pcfg.get("source_vars") or []) if v in data_sources],
                data=var_opts,
            ),
            prefab_multiselect(
                _fs_id("panel", "selected_runs", p_idx),
                label=f"Panel {p_idx + 1} run filter ({len(panel_runs)} available in selected vars; empty = all)",
                placeholder="All runs from selected variables" if panel_runs else "No multi-run selector needed for selected variable(s)",
                value=[r for r in (pcfg.get("selected_runs") or []) if r in panel_runs],
                data=panel_runs,
            ),
            prefab_text_input(
                _fs_id("panel", "title", p_idx),
                label=f"Panel {p_idx + 1} title (supports $LaTeX$)",
                placeholder="e.g. $59.5\\ \\mathrm{keV}$: $2.32 \\pm 0.02$",
                value=str(pcfg.get("title") or ""),
                debounce=True,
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
                prefab_select(
                    _fs_id("panel", "x_column", p_idx),
                    label="X column",
                    value=pcfg.get("x_column") or (x_cols[0] if x_cols else ""),
                    data=x_cols,
                    searchable=True,
                ),
                prefab_multiselect(
                    _fs_id("panel", "y_columns", p_idx),
                    label="Y series column(s)",
                    placeholder="Auto first numeric series",
                    value=[c for c in (pcfg.get("y_columns") or []) if c in y_cols],
                    data=y_cols,
                ),
                dmc.Group(
                    [
                        prefab_switch(_fs_switch_id("panel", "show_error_bars", p_idx), label="Y error bars", checked=bool(pcfg.get("show_error_bars", True))),
                        prefab_switch(_fs_switch_id("panel", "show_x_error_bars", p_idx), label="X error bars", checked=bool(pcfg.get("show_x_error_bars", True))),
                    ],
                    gap="md",
                ),
                dmc.Group(
                    [
                        prefab_switch(_fs_switch_id("panel", "connect_lines", p_idx), label="Connect lines", checked=bool(pcfg.get("connect_lines", False))),
                        prefab_switch(_fs_switch_id("panel", "alternate_hollow_markers", p_idx), label="Hollow alt. series", checked=bool(pcfg.get("alternate_hollow_markers", True))),
                    ],
                    gap="md",
                ),
                prefab_number_input(
                    _fs_id("panel", "marker_size", p_idx),
                    label="Marker size [pt]",
                    value=float(pcfg.get("marker_size") or 6.0),
                    min_val=2.0,
                    max_val=16.0,
                    step=0.5,
                ),
            ]
        )
    else:
        if has_hist:
            items.extend(
                [
                    dmc.Group(
                        [
                            prefab_select(
                                _fs_id("panel", "metric", p_idx),
                                label="Histogram metric",
                                value=str(pcfg.get("metric") or "area_vs"),
                                data=metric_opts,
                                style={"flex": 1.2},
                            ),
                            prefab_number_input(
                                _fs_id("panel", "bins", p_idx),
                                label="Bins",
                                value=int(pcfg.get("bins") or 200),
                                min_val=10,
                                max_val=50000,
                                step=1,
                                allow_decimal=False,
                                style={"flex": 0.8},
                            ),
                        ],
                        gap="xs",
                    ),
                    prefab_segmented(
                        _fs_id("panel", "hist_style", p_idx),
                        value=str(pcfg.get("hist_style") or "filled"),
                        data=[
                            {"value": "filled", "label": "Filled"},
                            {"value": "step", "label": "Step"},
                            {"value": "errorbars", "label": "Pts ± √N"},
                            {"value": "bars", "label": "Bars"},
                        ],
                    ),
                ]
            )

        if has_hist or has_wfm:
            items.append(
                prefab_segmented(
                    _fs_id("panel", "norm_mode", p_idx),
                    value=str(pcfg.get("norm_mode") or "none"),
                    data=[
                        {"value": "none", "label": "Raw"},
                        {"value": "density", "label": "Density"},
                        {"value": "peak", "label": "Peak = 1"},
                    ],
                )
            )

        if has_fit:
            fit_box_items: list[Any] = [
                dmc.Text("Fit Display & Auto-Zoom", size="xs", fw=700),
                dmc.Text("Plot fitted data (fit's own bins)", size="11px", c="dimmed"),
                prefab_segmented(
                    _fs_id("panel", "fit_data_style", p_idx),
                    value=_resolve_eff_fit_data_style(pcfg),
                    data=[
                        {"value": "none", "label": "Off"},
                        {"value": "errorbars", "label": "Pts ± √N"},
                        {"value": "step", "label": "Step"},
                        {"value": "filled", "label": "Filled"},
                    ],
                ),
                dmc.Text("Auto-zoom around fit range (unless X min/max set)", size="11px", c="dimmed"),
                prefab_segmented(
                    _fs_id("panel", "fit_zoom_mode", p_idx),
                    value=str(pcfg.get("fit_zoom_mode") or "none"),
                    data=[
                        {"value": "none", "label": "Full"},
                        {"value": "tight", "label": "Tight ±10%"},
                        {"value": "context", "label": "Context ±35%"},
                        {"value": "wide", "label": "Wide ±75%"},
                    ],
                ),
            ]
            fit_switches: list[Any] = [
                prefab_switch(_fs_switch_id("panel", "show_fit_background", p_idx), label="Dotted fit bg", checked=bool(pcfg.get("show_fit_background", True))),
                prefab_switch(_fs_switch_id("panel", "show_peak_vlines", p_idx), label="Peak v-lines", checked=bool(pcfg.get("show_peak_vlines", False))),
                prefab_switch(_fs_switch_id("panel", "show_fit_sigma_in_legend", p_idx), label="Show σ signif.", checked=bool(pcfg.get("show_fit_sigma_in_legend", False))),
            ]
            if has_hist or has_wfm:
                fit_switches.append(
                    prefab_switch(
                        _fs_switch_id("panel", "match_runs_to_fits", p_idx),
                        label="Match spectrum runs to fits",
                        checked=bool(pcfg.get("match_runs_to_fits", False)),
                    )
                )
            fit_box_items.append(prefab_action_row(fit_switches, gap="sm"))
            items.append(prefab_card_section(fit_box_items, p="xs", gap=4))

        if has_wfm:
            items.append(
                prefab_switch(
                    _fs_switch_id("panel", "show_std_band", p_idx),
                    label="±1σ wfm band",
                    checked=bool(pcfg.get("show_std_band", True)),
                )
            )

        items.append(
            dmc.Group(
                [
                    prefab_number_input(
                        _fs_id("panel", "line_width", p_idx),
                        label="Line width",
                        value=float(pcfg.get("line_width") or 1.6),
                        min_val=0.4,
                        max_val=5.0,
                        step=0.2,
                        style={"flex": 1},
                    ),
                    prefab_number_input(
                        _fs_id("panel", "alpha", p_idx),
                        label="Opacity",
                        value=float(pcfg.get("alpha") if pcfg.get("alpha") is not None else 0.9),
                        min_val=0.1,
                        max_val=1.0,
                        step=0.05,
                        style={"flex": 1},
                    ),
                ],
                gap="xs",
            )
        )

    # Series Colors & Legend Manager (reordering, selective legend inclusion, custom labels, manual hex colors)
    style_cfg = get_figure_style(spec.get("style_preset"), spec.get("style_overrides"))
    series_list = describe_panel_series(
        pcfg,
        data_sources,
        run_metadata=run_metadata,
        style_cfg=style_cfg,
        global_cfg=dict(spec.get("global") or {}),
    )
    kind_badges = {
        "hist": ("Hist", "blue"),
        "waveform": ("Wfm", "cyan"),
        "fit": ("Fit", "red"),
        "fit_bg": ("Bg", "gray"),
        "fit_data": ("Data", "indigo"),
        "trend": ("Trend", "teal"),
    }
    series_rows: list[Any] = []
    for s_idx, s_ent in enumerate(series_list):
        k_lbl, k_col = kind_badges.get(str(s_ent.get("kind")), ("Ser", "gray"))
        series_rows.append(
            dmc.Paper(
                withBorder=True,
                px=6,
                py=4,
                radius="xs",
                children=dmc.Stack(
                    [
                        dmc.Group(
                            [
                                dmc.Group(
                                    [
                                        prefab_button(
                                            "↑",
                                            {"type": "fs-series-act", "act": "up", "p": p_idx, "s": s_idx},
                                            variant="subtle",
                                            color="gray",
                                            px=4,
                                            disabled=s_idx == 0,
                                        ),
                                        prefab_button(
                                            "↓",
                                            {"type": "fs-series-act", "act": "down", "p": p_idx, "s": s_idx},
                                            variant="subtle",
                                            color="gray",
                                            px=4,
                                            disabled=s_idx == len(series_list) - 1,
                                        ),
                                        dmc.Badge(k_lbl, size="xs", color=k_col, variant="light"),
                                        prefab_checkbox(
                                            {"type": "fs-series-leg", "p": p_idx, "s": s_idx},
                                            label="Leg",
                                            checked=bool(s_ent.get("in_legend", True)),
                                        ),
                                    ],
                                    gap=4,
                                    wrap="nowrap",
                                ),
                                prefab_color_input(
                                    {"type": "fs-series-col", "p": p_idx, "s": s_idx},
                                    value=str(s_ent.get("color") or "#1f77b4"),
                                    w=112,
                                ),
                            ],
                            justify="space-between",
                            align="center",
                            gap=4,
                            wrap="nowrap",
                        ),
                        prefab_text_input(
                            {"type": "fs-series-lbl", "p": p_idx, "s": s_idx},
                            placeholder=f"Auto: {str(s_ent.get('default_label') or '')[:44]}",
                            value=str(s_ent.get("custom_label") or ""),
                            debounce=True,
                        ),
                    ],
                    gap=4,
                ),
            )
        )

    items.extend(
        [
            dmc.Divider(label="Axis Unit Scaling", labelPosition="left"),
            dmc.Group(
                [
                    prefab_select(
                        _fs_id("panel", "x_unit", p_idx),
                        label="X unit conversion",
                        value=str(pcfg.get("x_unit") or "native"),
                        data=unit_opts,
                        style={"flex": 1},
                    ),
                    prefab_select(
                        _fs_id("panel", "y_unit", p_idx),
                        label="Y unit conversion",
                        value=str(pcfg.get("y_unit") or "native"),
                        data=unit_opts,
                        style={"flex": 1},
                    ),
                ],
                gap="xs",
            ),
            dmc.Divider(label="Legend", labelPosition="left"),
            dmc.Group(
                [
                    prefab_select(
                        _fs_id("panel", "legend_pos", p_idx),
                        label="Position",
                        value=str(pcfg.get("legend_pos") or "best"),
                        data=legend_pos_opts,
                        style={"flex": 1.3},
                    ),
                    prefab_number_input(
                        _fs_id("panel", "legend_ncol", p_idx),
                        label="Cols",
                        value=int(pcfg.get("legend_ncol") or 1),
                        min_val=1,
                        max_val=6,
                        step=1,
                        allow_decimal=False,
                        style={"flex": 0.7},
                    ),
                ],
                gap="xs",
            ),
            dmc.Group(
                [
                    prefab_text_input(
                        _fs_id("panel", "legend_title", p_idx),
                        label="Legend title (optional, $LaTeX$)",
                        placeholder="None",
                        value=str(pcfg.get("legend_title") or ""),
                        debounce=True,
                        style={"flex": 1.1},
                    ),
                    prefab_select(
                        _fs_id("panel", "legend_template", p_idx),
                        label="Auto label format",
                        value=str(pcfg.get("legend_template") or "auto"),
                        data=legend_tpl_opts,
                        style={"flex": 1.0},
                    ),
                ],
                gap="xs",
            ),
            dmc.Divider(label=f"Series Colors & Legend Entries ({len(series_list)})", labelPosition="left"),
        ]
    )
    if series_rows:
        items.append(
            dmc.Group(
                [
                    dmc.Text("Reorder (↑/↓), pick manual colors, toggle legend inclusion, or override labels.", size="11px", c="dimmed", style={"flex": 1}),
                    prefab_button(
                        "Reset",
                        {"type": "fs-series-reset", "p": p_idx},
                        color="gray",
                        variant="subtle",
                    ),
                ],
                justify="space-between",
                align="center",
                gap=4,
            )
        )
        items.append(dmc.Stack(series_rows, gap=4))
    else:
        items.append(dmc.Text("No series resolved for this panel yet.", size="xs", c="dimmed"))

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
    color_mode = _resolve_eff_color_mode(gcfg)
    use_cbar = bool(gcfg.get("use_colorbar", False))

    cmap_opts = [{"value": k, "label": lbl} for k, lbl in FIGURE_COLORMAPS.items()]
    color_by_opts = [
        {"value": "auto", "label": "Auto (Temperature / Resistance / Order)"},
        {"value": "series_index", "label": "Series order (even gradient)"},
    ] + [{"value": c, "label": f"Metadata · {c}"} for c in meta_cols]

    items: list[Any] = [
        dmc.Text(f"Panel {p_idx + 1} Axes & Limits (in converted display units)", size="xs", fw=700, c="blue"),
        prefab_text_input(
            _fs_id("panel", "x_label", p_idx),
            label="X axis label (supports $LaTeX$)",
            placeholder="Auto (e.g. Area [mV·ns] or Temperature [°C])",
            value=str(pcfg.get("x_label") or ""),
            debounce=True,
        ),
        prefab_text_input(
            _fs_id("panel", "y_label", p_idx),
            label="Y axis label (supports $LaTeX$)",
            placeholder="Auto (e.g. Light Yield $[\\mathrm{ph}/\\mathrm{MeV}]$)",
            value=str(pcfg.get("y_label") or ""),
            debounce=True,
        ),
        dmc.Group(
            [
                prefab_text_input(_fs_id("panel", "x_min", p_idx), label="X min", placeholder="Auto", value=_fmt_opt_num(pcfg.get("x_min")), debounce=True, style={"flex": 1}),
                prefab_text_input(_fs_id("panel", "x_max", p_idx), label="X max", placeholder="Auto", value=_fmt_opt_num(pcfg.get("x_max")), debounce=True, style={"flex": 1}),
            ],
            gap="xs",
        ),
        dmc.Group(
            [
                prefab_text_input(_fs_id("panel", "y_min", p_idx), label="Y min", placeholder="Auto", value=_fmt_opt_num(pcfg.get("y_min")), debounce=True, style={"flex": 1}),
                prefab_text_input(_fs_id("panel", "y_max", p_idx), label="Y max", placeholder="Auto", value=_fmt_opt_num(pcfg.get("y_max")), debounce=True, style={"flex": 1}),
            ],
            gap="xs",
        ),
        dmc.Group(
            [
                prefab_switch(_fs_switch_id("panel", "log_x", p_idx), label="Log X", checked=bool(pcfg.get("log_x", False))),
                prefab_switch(_fs_switch_id("panel", "log_y", p_idx), label="Log Y", checked=bool(pcfg.get("log_y", False))),
            ],
            gap="md",
        ),
        dmc.Divider(label="Coloring & Shared Colorbar", labelPosition="left"),
        prefab_segmented(
            _fs_id("global", "color_mode"),
            value=color_mode,
            data=[
                {"value": "palette", "label": "Style Palette"},
                {"value": "colormap", "label": "Colormap Gradient"},
            ],
        ),
        dmc.Text(
            "Tip: individual series colors can always be overridden manually in the Series tab.",
            size="11px",
            c="dimmed",
        ),
    ]

    if color_mode == "colormap":
        items.extend(
            [
                prefab_select(
                    _fs_id("global", "colormap"),
                    label="Colormap",
                    value=str(gcfg.get("colormap") or "coolwarm"),
                    data=cmap_opts,
                ),
                prefab_select(
                    _fs_id("global", "color_by"),
                    label="Map colors by",
                    value=str(gcfg.get("color_by") or "auto"),
                    data=color_by_opts,
                ),
                prefab_switch(
                    _fs_switch_id("global", "use_colorbar"),
                    label="Show shared colorbar (when numeric metadata is available)",
                    checked=use_cbar,
                ),
            ]
        )
        if use_cbar:
            items.extend(
                [
                    prefab_text_input(
                        _fs_id("global", "cbar_label"),
                        label="Colorbar label",
                        value=str(gcfg.get("cbar_label") or "Temperature [°C]"),
                        debounce=True,
                    ),
                    dmc.Group(
                        [
                            prefab_text_input(_fs_id("global", "cbar_vmin"), label="vmin", placeholder="Auto", value=_fmt_opt_num(gcfg.get("cbar_vmin")), debounce=True, style={"flex": 1}),
                            prefab_text_input(_fs_id("global", "cbar_vcenter"), label="vcenter", placeholder="Linear", value=_fmt_opt_num(gcfg.get("cbar_vcenter")), debounce=True, style={"flex": 1}),
                            prefab_text_input(_fs_id("global", "cbar_vmax"), label="vmax", placeholder="Auto", value=_fmt_opt_num(gcfg.get("cbar_vmax")), debounce=True, style={"flex": 1}),
                        ],
                        gap="xs",
                    ),
                ]
            )

    return dmc.Stack(items, gap="xs")


def build_style_tab(spec: dict[str, Any]) -> dmc.Stack:
    preset_key = str(spec.get("style_preset") or "paper_serif")
    so = dict(spec.get("style_overrides") or {})
    preset_opts = [{"value": k, "label": v["label"]} for k, v in FIGURE_STYLE_PRESETS.items()]

    return dmc.Stack(
        [
            prefab_select(
                {"type": "fs-preset", "idx": 0},
                label="Style preset (applies typography & frame)",
                value=preset_key,
                data=preset_opts,
                allow_deselect=False,
            ),
            dmc.Divider(label="Dimensions & Export Resolution", labelPosition="left"),
            dmc.Group(
                [
                    prefab_number_input(_fs_id("style", "width_in"), label="Width [in]", value=float(so.get("width_in") or 7.4), min_val=2.5, max_val=18.0, step=0.2, decimal_scale=2, style={"flex": 1}),
                    prefab_number_input(_fs_id("style", "height_in"), label="Height [in]", value=float(so.get("height_in") or 4.9), min_val=2.0, max_val=22.0, step=0.2, decimal_scale=2, style={"flex": 1}),
                    prefab_number_input(_fs_id("style", "dpi"), label="Export DPI", value=int(so.get("dpi") or 300), min_val=100, max_val=1200, step=50, allow_decimal=False, style={"flex": 1}),
                ],
                gap="xs",
            ),
            dmc.Divider(label="Typography & Frame", labelPosition="left"),
            prefab_segmented(
                _fs_id("style", "font_family"),
                value=str(so.get("font_family") or "serif"),
                data=[
                    {"value": "serif", "label": "Serif (LaTeX)"},
                    {"value": "sans-serif", "label": "Sans-Serif"},
                    {"value": "monospace", "label": "Monospace"},
                ],
            ),
            dmc.Group(
                [
                    prefab_number_input(_fs_id("style", "title_fontsize"), label="Title [pt]", value=float(so.get("title_fontsize") or 12.5), min_val=6, max_val=24, step=0.5, style={"flex": 1}),
                    prefab_number_input(_fs_id("style", "label_fontsize"), label="Axes [pt]", value=float(so.get("label_fontsize") or 11.0), min_val=6, max_val=22, step=0.5, style={"flex": 1}),
                    prefab_number_input(_fs_id("style", "tick_fontsize"), label="Ticks [pt]", value=float(so.get("tick_fontsize") or 9.5), min_val=5, max_val=18, step=0.5, style={"flex": 1}),
                ],
                gap="xs",
            ),
            dmc.Group(
                [
                    prefab_switch(_fs_switch_id("style", "box_frame"), label="Boxed 4-spine frame", checked=bool(so.get("box_frame", True))),
                    prefab_switch(_fs_switch_id("style", "minor_ticks"), label="Minor ticks", checked=bool(so.get("minor_ticks", True))),
                ],
                gap="md",
            ),
            dmc.Group(
                [
                    prefab_segmented(
                        _fs_id("style", "tick_direction"),
                        value=str(so.get("tick_direction") or "in"),
                        data=[{"value": "in", "label": "Ticks In"}, {"value": "out", "label": "Ticks Out"}],
                        full_width=False,
                        style={"flex": 1},
                    ),
                    prefab_select(
                        _fs_id("style", "grid_style"),
                        value=str(so.get("grid_style") or "dashed"),
                        data=[
                            {"value": "dashed", "label": "Grid: Dashed"},
                            {"value": "dotted", "label": "Grid: Dotted"},
                            {"value": "solid", "label": "Grid: Solid"},
                            {"value": "none", "label": "Grid: None"},
                        ],
                        style={"flex": 1.2},
                    ),
                ],
                gap="xs",
            ),
        ],
        gap="xs",
    )


def _build_inline_annotation_card(
    ann: dict[str, Any],
    idx: int,
    panel_opts: list[dict[str, str]],
    meta_cols: list[str],
) -> Any:
    """Build an inline-editable card tailored strictly to one annotation's kind."""
    kind = str(ann.get("kind") or "hline")
    enabled = bool(ann.get("enabled", True))
    p_idx = int(ann.get("panel_index") or 0)
    kind_labels = {
        "hline": ("H-Line", "blue"),
        "vline": ("V-Line", "red"),
        "hband": ("H-Band", "cyan"),
        "vband": ("V-Band", "teal"),
        "textbox": ("Text Box", "indigo"),
        "point_labels": ("Point Labels", "grape"),
    }
    k_txt, k_col = kind_labels.get(kind, (kind, "gray"))
    ls_opts = [
        {"value": "--", "label": "Dashed (--)"},
        {"value": "-", "label": "Solid (-)"},
        {"value": ":", "label": "Dotted (:)"},
        {"value": "-.", "label": "Dash-dot (-.)"},
    ]

    def _ed(field: str) -> dict[str, Any]:
        return {"type": "fs-ann-edit", "idx": idx, "field": field}

    def _sw(field: str) -> dict[str, Any]:
        return {"type": "fs-ann-sw", "idx": idx, "field": field}

    body: list[Any] = [
        dmc.Group(
            [
                dmc.Group(
                    [
                        prefab_switch(_sw("enabled"), label="", checked=enabled),
                        dmc.Badge(f"P{p_idx + 1} · {k_txt}", size="xs", color=k_col, variant="light"),
                    ],
                    gap=4,
                    wrap="nowrap",
                ),
                dmc.Group(
                    [
                        prefab_button("Dup", {"type": "fs-ann-act", "act": "dup", "idx": idx}, color="teal", variant="subtle", px=6),
                        prefab_button("×", {"type": "fs-ann-act", "act": "del", "idx": idx}, color="red", variant="subtle", px=6),
                    ],
                    gap=2,
                    wrap="nowrap",
                ),
            ],
            justify="space-between",
            align="center",
            wrap="nowrap",
        ),
    ]

    if len(panel_opts) > 1:
        body.append(
            prefab_select(
                _ed("panel_index"),
                label="Target panel",
                value=str(p_idx),
                data=panel_opts,
                allow_deselect=False,
            )
        )

    if kind == "hline":
        hmode = "auto_mean" if (str(ann.get("mode") or "") == "auto_mean" and ann.get("value") in (None, "")) else "fixed"
        body.append(
            prefab_segmented(
                _ed("mode"),
                value=hmode,
                data=[{"value": "fixed", "label": "Fixed Y"}, {"value": "auto_mean", "label": "Auto Mean"}],
            )
        )
        if hmode == "fixed":
            body.append(
                prefab_text_input(
                    _ed("value"),
                    label="Y value (display units)",
                    placeholder="e.g. 1.0",
                    value=_fmt_opt_num(ann.get("value")),
                    debounce=True,
                )
            )
        body.append(
            prefab_text_input(
                _ed("label"),
                label="Legend label (blank = omit from legend)",
                placeholder="e.g. Global mean",
                value=str(ann.get("label") or ""),
                debounce=True,
            )
        )
        body.append(
            dmc.Group(
                [
                    prefab_color_input(_ed("color"), label="Color", value=str(ann.get("color") or "#111827"), style={"flex": 1.1}),
                    prefab_select(_ed("linestyle"), label="Style", value=str(ann.get("linestyle") or "--"), data=ls_opts, style={"flex": 1.0}),
                    prefab_number_input(_ed("linewidth"), label="Width", value=float(ann.get("linewidth") or 1.2), min_val=0.4, max_val=5.0, step=0.2, style={"flex": 0.7}),
                ],
                gap="xs",
            )
        )

    elif kind == "vline":
        body.append(
            dmc.Group(
                [
                    prefab_text_input(_ed("value"), label="X value (display units)", placeholder="e.g. 1.5e-9", value=_fmt_opt_num(ann.get("value")), debounce=True, style={"flex": 1}),
                    prefab_text_input(_ed("label"), label="Legend label", placeholder="Optional", value=str(ann.get("label") or ""), debounce=True, style={"flex": 1.2}),
                ],
                gap="xs",
            )
        )
        body.append(
            dmc.Group(
                [
                    prefab_color_input(_ed("color"), label="Color", value=str(ann.get("color") or "#c0392b"), style={"flex": 1.1}),
                    prefab_select(_ed("linestyle"), label="Style", value=str(ann.get("linestyle") or "--"), data=ls_opts, style={"flex": 1.0}),
                    prefab_number_input(_ed("linewidth"), label="Width", value=float(ann.get("linewidth") or 1.2), min_val=0.4, max_val=5.0, step=0.2, style={"flex": 0.7}),
                ],
                gap="xs",
            )
        )

    elif kind == "hband":
        bmode = str(ann.get("mode") or "")
        if bmode not in ("minmax", "center_pct", "auto_mean_pct"):
            if ann.get("min_val") not in (None, "") and ann.get("max_val") not in (None, ""):
                bmode = "minmax"
            elif ann.get("center") not in (None, ""):
                bmode = "center_pct"
            else:
                bmode = "auto_mean_pct"
        body.append(
            prefab_segmented(
                _ed("mode"),
                value=bmode,
                data=[
                    {"value": "minmax", "label": "Min / Max"},
                    {"value": "center_pct", "label": "Center ± %"},
                    {"value": "auto_mean_pct", "label": "Mean ± %"},
                ],
            )
        )
        if bmode == "minmax":
            body.append(
                dmc.Group(
                    [
                        prefab_text_input(_ed("min_val"), label="Y min", value=_fmt_opt_num(ann.get("min_val")), debounce=True, style={"flex": 1}),
                        prefab_text_input(_ed("max_val"), label="Y max", value=_fmt_opt_num(ann.get("max_val")), debounce=True, style={"flex": 1}),
                    ],
                    gap="xs",
                )
            )
        elif bmode == "center_pct":
            body.append(
                dmc.Group(
                    [
                        prefab_text_input(_ed("center"), label="Center Y", value=_fmt_opt_num(ann.get("center")), debounce=True, style={"flex": 1}),
                        prefab_number_input(_ed("rel_pct"), label="Half-width [%]", value=float(ann.get("rel_pct") or 5.0), min_val=0.1, max_val=100.0, step=0.5, style={"flex": 1}),
                    ],
                    gap="xs",
                )
            )
        else:
            body.append(
                prefab_number_input(_ed("rel_pct"), label="Relative band around mean [±%]", value=float(ann.get("rel_pct") or 5.0), min_val=0.1, max_val=100.0, step=0.5)
            )
        body.append(
            dmc.Group(
                [
                    prefab_text_input(_ed("label"), label="Legend label", value=str(ann.get("label") or ""), debounce=True, style={"flex": 1.2}),
                    prefab_color_input(_ed("color"), label="Color", value=str(ann.get("color") or "#9ca3af"), style={"flex": 1.0}),
                    prefab_number_input(_ed("alpha"), label="Alpha", value=float(ann.get("alpha") if ann.get("alpha") not in (None, "") else 0.22), min_val=0.05, max_val=1.0, step=0.05, style={"flex": 0.7}),
                ],
                gap="xs",
            )
        )

    elif kind == "vband":
        body.append(
            dmc.Group(
                [
                    prefab_text_input(_ed("min_val"), label="X min", value=_fmt_opt_num(ann.get("min_val")), debounce=True, style={"flex": 1}),
                    prefab_text_input(_ed("max_val"), label="X max", value=_fmt_opt_num(ann.get("max_val")), debounce=True, style={"flex": 1}),
                ],
                gap="xs",
            )
        )
        body.append(
            dmc.Group(
                [
                    prefab_text_input(_ed("label"), label="Legend label", value=str(ann.get("label") or ""), debounce=True, style={"flex": 1.2}),
                    prefab_color_input(_ed("color"), label="Color", value=str(ann.get("color") or "#9ca3af"), style={"flex": 1.0}),
                    prefab_number_input(_ed("alpha"), label="Alpha", value=float(ann.get("alpha") if ann.get("alpha") not in (None, "") else 0.18), min_val=0.05, max_val=1.0, step=0.05, style={"flex": 0.7}),
                ],
                gap="xs",
            )
        )

    elif kind == "textbox":
        loc_val = str(ann.get("loc") or "upper_left")
        body.append(
            prefab_text_input(
                _ed("text"),
                label="Text (supports $LaTeX$)",
                placeholder="e.g. $^{241}\\mathrm{Am}$ 59.5 keV",
                value=str(ann.get("text") or ""),
                debounce=True,
            )
        )
        body.append(
            dmc.Group(
                [
                    prefab_select(
                        _ed("loc"),
                        label="Position",
                        value=loc_val,
                        data=[
                            {"value": "upper_left", "label": "Upper left"},
                            {"value": "upper_right", "label": "Upper right"},
                            {"value": "lower_left", "label": "Lower left"},
                            {"value": "lower_right", "label": "Lower right"},
                            {"value": "custom", "label": "Custom X, Y"},
                        ],
                        style={"flex": 1.2},
                    ),
                    prefab_number_input(_ed("fontsize"), label="Font [pt]", value=float(ann.get("fontsize") or 9.0), min_val=5.0, max_val=24.0, step=0.5, style={"flex": 0.8}),
                    prefab_color_input(_ed("color"), label="Color", value=str(ann.get("color") or "#111827"), style={"flex": 1.0}),
                ],
                gap="xs",
            )
        )
        if loc_val == "custom":
            body.append(
                dmc.Group(
                    [
                        prefab_text_input(_ed("x"), label="X", placeholder="0.5", value=_fmt_opt_num(ann.get("x")), debounce=True, style={"flex": 1}),
                        prefab_text_input(_ed("y"), label="Y", placeholder="0.5", value=_fmt_opt_num(ann.get("y")), debounce=True, style={"flex": 1}),
                        prefab_switch(_sw("data_coords"), label="Data coords", checked=bool(ann.get("data_coords", False))),
                    ],
                    gap="xs",
                    align="flex-end",
                )
            )
        body.append(prefab_switch(_sw("show_box"), label="Rounded background box", checked=bool(ann.get("show_box", True))))

    elif kind == "point_labels":
        raw_mc = ann.get("meta_cols")
        cur_cols = (
            [str(c) for c in raw_mc if str(c).strip()]
            if isinstance(raw_mc, (list, tuple))
            else [c.strip() for c in str(raw_mc or "resistance_ohm,voltage_v").split(",") if c.strip()]
        )
        col_choices = list(dict.fromkeys([*meta_cols, *cur_cols, "resistance_ohm", "voltage_v", "temperature_c"]))
        body.append(
            prefab_multiselect(
                _ed("meta_cols"),
                label="Metadata columns shown next to each point",
                value=cur_cols,
                data=col_choices,
            )
        )
        body.append(
            dmc.Group(
                [
                    prefab_number_input(_ed("fontsize"), label="Font [pt]", value=float(ann.get("fontsize") or 7.5), min_val=5.0, max_val=18.0, step=0.5, style={"flex": 0.8}),
                    prefab_number_input(_ed("offset_x"), label="dx [pt]", value=float(ann.get("offset_x") if ann.get("offset_x") not in (None, "") else 5.0), min_val=-40, max_val=40, step=1, style={"flex": 0.7}),
                    prefab_number_input(_ed("offset_y"), label="dy [pt]", value=float(ann.get("offset_y") if ann.get("offset_y") not in (None, "") else 4.0), min_val=-40, max_val=40, step=1, style={"flex": 0.7}),
                    prefab_color_input(_ed("color"), label="Color", value=str(ann.get("color") or "#1f2937"), style={"flex": 1.1}),
                ],
                gap="xs",
            )
        )

    return prefab_card_section(body, p="xs", gap=5, style={"opacity": 1.0 if enabled else 0.55})


def build_annotations_tab(
    spec: dict[str, Any],
    active_panel_idx: int,
    meta_cols: list[str] | None = None,
    notes_scope: str = "panel",
) -> dmc.Stack:
    anns = list(spec.get("annotations") or [])
    panels = list(spec.get("panels") or [])
    p_idx = max(0, min(active_panel_idx, max(len(panels) - 1, 0)))
    panel_opts = [{"value": str(i), "label": f"Panel {i + 1}"} for i in range(max(1, len(panels)))]
    mcols = list(meta_cols or [])

    quick_add_btns = [
        prefab_button("+ H-Line", {"type": "fs-ann-add", "kind": "hline"}, color="blue"),
        prefab_button("+ V-Line", {"type": "fs-ann-add", "kind": "vline"}, color="red"),
        prefab_button("+ H-Band", {"type": "fs-ann-add", "kind": "hband"}, color="cyan"),
        prefab_button("+ V-Band", {"type": "fs-ann-add", "kind": "vband"}, color="teal"),
        prefab_button("+ Text Box", {"type": "fs-ann-add", "kind": "textbox"}, color="indigo"),
        prefab_button("+ Point Labels", {"type": "fs-ann-add", "kind": "point_labels"}, color="grape"),
    ]

    visible_pairs = [
        (idx, a)
        for idx, a in enumerate(anns)
        if isinstance(a, dict) and (notes_scope == "all" or int(a.get("panel_index") or 0) == p_idx)
    ]

    ann_cards = [
        _build_inline_annotation_card(a, idx, panel_opts, mcols)
        for idx, a in visible_pairs
    ]

    items: list[Any] = [
        dmc.Text(f"Quick-Add Annotation to Panel {p_idx + 1}", size="xs", fw=700, c="blue"),
        prefab_action_row(quick_add_btns, gap=4),
        dmc.Group(
            [
                dmc.Text(f"Annotations ({len(visible_pairs)} shown / {len(anns)} total)", size="xs", fw=600),
                prefab_segmented(
                    {"type": "fs-ann-scope", "idx": 0},
                    value="all" if notes_scope == "all" else "panel",
                    data=[
                        {"value": "panel", "label": f"Panel {p_idx + 1}"},
                        {"value": "all", "label": "All Panels"},
                    ],
                    full_width=False,
                ),
            ],
            justify="space-between",
            align="center",
        ),
    ]
    if ann_cards:
        items.append(dmc.Stack(ann_cards, gap=6))
    else:
        items.append(
            dmc.Alert(
                f"No annotations on Panel {p_idx + 1} yet. Click any '+ ...' button above to add one and edit all fields live inline.",
                color="gray",
                variant="light",
                p="xs",
            )
        )
    return dmc.Stack(items, gap="xs")


def render_figure_studio_controls(
    session: Any,
    tab: Any,
    blk: Any,
    spec: dict[str, Any],
    data_sources: dict[str, dict[str, Any]],
    metric_opts: list[str],
) -> Any:
    """Compose the persistent Active Panel Switcher + 5 modular tabs for Figure Composer."""
    active_p = int(getattr(session, "figure_studio_active_panel", 0) or 0)
    notes_scope = str(getattr(session, "figure_composer_notes_scope", "panel") or "panel")
    meta_cols = list(session.run_metadata_columns)

    return dmc.Stack(
        [
            build_persistent_panel_bar(spec, active_p),
            dmc.Tabs(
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
                    dmc.TabsPanel(value="fs-tab-layout", pt="xs", children=build_layout_tab(spec, active_p, data_sources)),
                    dmc.TabsPanel(value="fs-tab-series", pt="xs", children=build_series_tab(spec, active_p, data_sources, session.run_metadata, metric_opts)),
                    dmc.TabsPanel(value="fs-tab-axes", pt="xs", children=build_axes_colorbar_tab(spec, active_p, meta_cols)),
                    dmc.TabsPanel(value="fs-tab-style", pt="xs", children=build_style_tab(spec)),
                    dmc.TabsPanel(value="fs-tab-ann", pt="xs", children=build_annotations_tab(spec, active_p, meta_cols=meta_cols, notes_scope=notes_scope)),
                ],
            ),
        ],
        gap="xs",
    )
