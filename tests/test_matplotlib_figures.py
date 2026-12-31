"""Tests for the modular, registry-driven Matplotlib figure engine in pulselab.plotting.figures."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import pulselab as pl
from pulselab.plotting.layouts import FIGURE_LAYOUT_REGISTRY
from pulselab.plotting.styles import FIGURE_STYLE_PRESETS


def _build_demo_sources() -> tuple[dict[str, dict], dict[str, dict]]:
    rng = np.random.default_rng(101)
    t = np.linspace(-200e-9, 800e-9, 250)
    run_meta = {
        "run_cold": {"temperature_c": -50.0, "resistance_ohm": 802.0, "voltage_v": 50.1},
        "run_mid": {"temperature_c": 0.0, "resistance_ohm": 1000.0, "voltage_v": 52.0},
        "run_warm": {"temperature_c": 25.0, "resistance_ohm": 1097.0, "voltage_v": 53.5},
    }
    fc = pl.FeatureCollection()
    avgs: dict[str, pl.AverageWaveform] = {}
    fits: dict[str, pl.FitResult] = {}
    trend_rows = []

    for idx, (rn, meta) in enumerate(run_meta.items()):
        mu = (2.2 + 0.25 * idx) * 1e-8
        vals = np.concatenate([rng.exponential(1.0e-8, size=600), rng.normal(mu, 0.15e-8, size=500)])
        vals = vals[(vals > 0.2e-8) & (vals < 4.5e-8)]
        acq_m = pl.AcquisitionMetadata(4e-9, len(t), len(vals), float(t[0]), float(t[-1]), 50.0)
        fc.add(pl.PulseFeatures(rn, pd.DataFrame({"acquisition_id": np.arange(len(vals)), "area_vs": vals}), acq_m), name=rn)

        h = pl.compute_histogram(vals, bins=80, value_range=(0.5e-8, 4.0e-8), variable_name="area_vs", unit="V·s", run_name=rn)
        fr = pl.fit_gaussian_peak(h, fit_range=(mu - 0.7e-8, mu + 0.7e-8), with_exponential_background=True)
        fits[rn] = fr

        tau = (45 + 15 * idx) * 1e-9
        mean_v = np.where(t >= 0.0, 0.25 * np.exp(-t / tau), 0.0)
        avgs[rn] = pl.AverageWaveform(rn, t, mean_v, 0.02 * np.abs(mean_v) + 1e-3, 0.004 * np.abs(mean_v) + 2e-4, 100)
        trend_rows.append(
            {
                "run_name": rn,
                "temperature_c": meta["temperature_c"],
                "light_yield": 1800.0 - 5.0 * meta["temperature_c"],
                "light_yield_err": 45.0,
                "alt_yield": 1750.0 - 4.0 * meta["temperature_c"],
                "alt_yield_err": 40.0,
            }
        )

    sources = {
        "feats": {"kind": "features", "value": fc, "metadata": {}},
        "fits": {"kind": "fit_collection", "value": fits, "metadata": {"metric": "area_vs"}},
        "avgs": {"kind": "average_waveforms", "value": avgs, "metadata": {}},
        "summary_tbl": {"kind": "table", "value": pd.DataFrame(trend_rows), "metadata": {}},
    }
    return sources, run_meta


def test_all_builtin_layouts_presets_units_colorbar_and_annotations(tmp_path: Path) -> None:
    sources, run_meta = _build_demo_sources()

    # 1. Overview + 2 Zooms (reproducing the multi-panel spectrum paper style) with mV·ns conversion,
    #    dotted fit backgrounds, peak vertical lines, and sigma significance in legend
    spec = pl.default_figure_spec(layout="overview_zoom_2", style_preset="paper_serif")
    spec["suptitle"] = r"$\mathrm{CTC}$ Spectrum — $T = -50\ ^\circ\mathrm{C}$"
    spec["global"].update(
        {
            "use_colorbar": True,
            "color_by": "temperature_c",
            "colormap": "coolwarm",
            "cbar_vmin": -55.0,
            "cbar_vcenter": 0.0,
            "cbar_vmax": 30.0,
            "cbar_label": "Temperature [°C]",
        }
    )
    for i, pcfg in enumerate(spec["panels"]):
        pcfg["panel_kind"] = "overlay"
        pcfg["source_vars"] = ["feats", "fits"]
        pcfg["metric"] = "area_vs"
        pcfg["x_unit"] = "mv_ns"
        pcfg["bins"] = 90
        pcfg["show_fit_background"] = True
        pcfg["show_peak_vlines"] = True
        pcfg["show_fit_sigma_in_legend"] = True
        if i == 0:
            pcfg["log_y"] = True
            pcfg["title"] = "Overview (Log Y)"
        else:
            pcfg["selected_runs"] = ["run_cold" if i == 1 else "run_warm"]
            pcfg["hist_style"] = "errorbars"
            pcfg["title"] = f"Zoom {i}"

    fig = pl.build_matplotlib_figure(spec, sources, run_metadata=run_meta)
    assert len(fig.axes) >= 3  # 3 panels + colorbar axis

    # Verify PNG, PDF, SVG exports and base64 data URI
    png_path = pl.export_matplotlib_figure(fig, tmp_path / "overview.png", dpi=150)
    pdf_path = pl.export_matplotlib_figure(fig, tmp_path / "overview.pdf")
    svg_path = pl.export_matplotlib_figure(fig, tmp_path / "overview.svg")
    assert png_path.exists() and png_path.stat().st_size > 2000
    assert pdf_path.exists() and pdf_path.read_bytes()[:4] == b"%PDF"
    assert svg_path.exists() and "<svg" in svg_path.read_text(encoding="utf-8")

    uri = pl.figure_to_base64_data_uri(fig, fmt="png", dpi=100)
    assert uri.startswith("data:image/png;base64,") and len(uri) > 1000

    # 2. Trend plot with all 6 built-in annotation types
    t_spec = pl.default_figure_spec(layout="single", style_preset="aps_single", panel_kind="trend")
    t_spec["panels"][0].update(
        {
            "source_vars": ["summary_tbl"],
            "x_column": "temperature_c",
            "y_columns": ["light_yield", "alt_yield"],
            "show_error_bars": True,
            "alternate_hollow_markers": True,
            "x_label": r"Temperature [$^\circ\mathrm{C}$]",
            "y_label": r"Light Yield [$\mathrm{ph}/\mathrm{MeV}$]",
        }
    )
    t_spec["annotations"] = [
        {"kind": "hline", "panel_index": 0, "mode": "auto_mean", "label": "global mean"},
        {"kind": "hband", "panel_index": 0, "mode": "auto_mean_pct", "rel_pct": 5.0, "label": "±5%"},
        {"kind": "vline", "panel_index": 0, "value": 0.0, "label": "0 °C"},
        {"kind": "vband", "panel_index": 0, "min_val": -10.0, "max_val": 10.0},
        {"kind": "point_labels", "panel_index": 0, "meta_cols": "resistance_ohm,voltage_v"},
        {"kind": "textbox", "panel_index": 0, "text": r"$\pm 5\%$ band", "loc": "lower_left"},
    ]
    t_fig = pl.build_matplotlib_figure(t_spec, sources, run_metadata=run_meta)
    assert len(t_fig.axes) >= 1

    # 3. Small multiples & remaining layouts + all style presets
    for layout_key in FIGURE_LAYOUT_REGISTRY:
        l_spec = pl.default_figure_spec(layout=layout_key, style_preset="nature_sans")
        for pcfg in l_spec["panels"]:
            pcfg["source_vars"] = ["avgs"]
            pcfg["x_unit"] = "us"
            pcfg["y_unit"] = "mv"
            pcfg["show_std_band"] = True
        l_fig = pl.build_matplotlib_figure(l_spec, sources, run_metadata=run_meta)
        assert len(l_fig.axes) >= 1

    for preset_key in FIGURE_STYLE_PRESETS:
        p_spec = pl.default_figure_spec(layout="single", style_preset=preset_key)
        p_spec["panels"][0]["source_vars"] = ["avgs"]
        p_fig = pl.build_matplotlib_figure(p_spec, sources, run_metadata=run_meta)
        assert len(p_fig.axes) >= 1


def test_matplotlib_registries_are_open_and_extensible() -> None:
    sources, run_meta = _build_demo_sources()
    called = {"panel": False, "ann": False}

    pl.register_figure_style("test_custom_style", {"label": "Custom Test", "width_in": 6.0, "height_in": 4.0, "font_family": "sans-serif"})
    pl.register_axis_unit("test_uv", label="V → µV (×10⁶)", factor=1e6, unit="µV")

    def _custom_layout(fig, opts):
        return [fig.add_subplot(1, 1, 1)]

    def _custom_panel(ax, panel_cfg, style_cfg, data_sources, run_metadata, global_cfg):
        called["panel"] = True
        ax.plot([0, 1], [1, 2])
        return {"scalar_mappable": None, "y_values": [1.0, 2.0], "points": [], "fit_mus": []}

    def _custom_ann(ax, ann, ctx, panel_cfg):
        called["ann"] = True
        ax.axhline(1.5, color="green")

    pl.register_figure_layout("test_custom_layout", "Custom Test Layout", 1, "Single test panel.", _custom_layout)
    pl.register_panel_renderer("test_custom_panel", _custom_panel)
    pl.register_annotation_renderer("test_custom_ann", _custom_ann)

    try:
        spec = pl.default_figure_spec(layout="test_custom_layout", style_preset="test_custom_style", panel_kind="test_custom_panel")
        spec["panels"][0]["x_unit"] = "test_uv"
        spec["annotations"] = [{"kind": "test_custom_ann", "panel_index": 0}]

        fig = pl.build_matplotlib_figure(spec, sources, run_metadata=run_meta)
        assert len(fig.axes) == 1
        assert called["panel"] is True and called["ann"] is True
    finally:
        from pulselab.plotting.layers import ANNOTATION_RENDERERS, PANEL_RENDERERS
        from pulselab.plotting.layouts import FIGURE_LAYOUT_REGISTRY
        from pulselab.plotting.styles import AXIS_UNIT_CONVERSIONS

        FIGURE_STYLE_PRESETS.pop("test_custom_style", None)
        AXIS_UNIT_CONVERSIONS.pop("test_uv", None)
        FIGURE_LAYOUT_REGISTRY.pop("test_custom_layout", None)
        PANEL_RENDERERS.pop("test_custom_panel", None)
        ANNOTATION_RENDERERS.pop("test_custom_ann", None)


def test_dynamic_grid_layout_and_temperature_legend_fallback() -> None:
    sources, run_meta = _build_demo_sources()

    # 1. Dynamic GridSpec with 3 rows (1 panel on row 0, 2 panels with unequal width on row 1, 1 panel on row 2)
    spec = pl.default_figure_spec(layout="dynamic_grid", style_preset="paper_serif")
    spec["layout_opts"] = {"row_ratios": [1.3, 1.0, 0.9]}
    spec["panels"] = [
        pl.default_panel_spec(row=0, width_ratio=1.0, title="Overview", source_vars=["feats"], x_unit="mv_ns", legend_template="temperature"),
        pl.default_panel_spec(row=1, width_ratio=1.5, title="Left Wide", source_vars=["avgs"], x_unit="ns", legend_template="temperature_plain"),
        pl.default_panel_spec(row=1, width_ratio=0.75, title="Right Narrow", panel_kind="trend", source_vars=["trend"], x_column="temperature_c", y_columns=["ly_ph_mev"]),
        pl.default_panel_spec(row=2, width_ratio=1.0, title="PT Fallback", source_vars=["feats"], legend_template="temperature"),
    ]
    fig = pl.build_matplotlib_figure(spec, sources, run_metadata=run_meta)
    assert len(fig.axes) == 4
    # Left panel on row 1 must be wider than right panel on row 1
    assert fig.axes[1].get_position().width > fig.axes[2].get_position().width
    # Row 0 panel must sit above Row 1 panels, which sit above Row 2 panel
    assert fig.axes[0].get_position().y0 > fig.axes[1].get_position().y0 > fig.axes[3].get_position().y0

    # 2. Temperature legend formatting works BOTH from temperature_c AND from raw PT842 run names without temperature_c!
    leg0_texts = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
    assert any("°C" in t for t in leg0_texts), f"Expected °C temperature legend labels, got: {leg0_texts}"

    # Strip temperature_c completely, keeping only raw PT842 / PT1077 filenames -> IEC 60751 fallback kicks in!
    demo_feat_vals = list(sources["feats"]["value"].values())
    pt_only_feats = pl.FeatureCollection(
        {
            "2026-12-22_CTC_PT842_50.7V": demo_feat_vals[0],
            "2026-12-22_CTC_PT1077_51.8V": demo_feat_vals[1],
        }
    )
    pt_spec = pl.default_figure_spec(layout="dynamic_grid")
    pt_spec["panels"] = [
        pl.default_panel_spec(source_vars=["feats_pt"], legend_template="temperature", hist_style="step"),
    ]
    pt_fig = pl.build_matplotlib_figure(
        pt_spec,
        {"feats_pt": {"kind": "features", "value": pt_only_feats, "metadata": {}}},
        run_metadata={},
    )
    pt_leg_texts = [t.get_text() for t in pt_fig.axes[0].get_legend().get_texts()]
    assert len(pt_leg_texts) == 2
    assert all("°C" in t for t in pt_leg_texts), f"Expected PT->°C fallback labels, got: {pt_leg_texts}"
    assert any(t.startswith("-") for t in pt_leg_texts)  # PT842 is ~ -40.2 °C


def test_figure_composer_v12_layout_no_overlap_fit_zoom_colors_legend_and_annotations() -> None:
    import warnings
    from matplotlib import colors as mcolors
    from pulselab.plotting.layers import describe_panel_series

    sources, run_meta = _build_demo_sources()
    first_rn = next(iter(sources["feats"]["value"].names))

    # 1. Unified flat GridSpec 1 + 3 Zoom: zero constrained_layout warnings AND zero overlap
    #    between top panel's X-axis label ("area_vs") and bottom middle panel's title ("Zoom 2")!
    spec_1x3 = pl.default_figure_spec(layout="dynamic_grid", style_preset="paper_serif")
    spec_1x3["style_overrides"]["width_in"] = 10.5
    spec_1x3["style_overrides"]["height_in"] = 6.8
    spec_1x3["layout_opts"] = {"row_ratios": [1.15, 1.0], "hspace": 0.12, "wspace": 0.08}
    spec_1x3["panels"] = [
        pl.default_panel_spec(
            row=0, width_ratio=1.0, title="Full Spectrum", x_label="area_vs",
            source_vars=["feats"], log_y=True,
        ),
        pl.default_panel_spec(
            row=1, width_ratio=1.0, title="Zoom 1", source_vars=["fits"],
            fit_data_style="errorbars", legend_pos="outside_bottom", legend_ncol=1,
        ),
        pl.default_panel_spec(
            row=1, width_ratio=1.0, title="Zoom 2", source_vars=["feats", "fits"],
            selected_runs=[first_rn], fit_zoom_mode="context", match_runs_to_fits=True,
            legend_pos="upper_right", legend_ncol=2,
        ),
        pl.default_panel_spec(
            row=1, width_ratio=1.0, title="Zoom 3", source_vars=["fits"],
            fit_data_style="step", legend_pos="upper_right", legend_ncol=3,
        ),
    ]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fig = pl.build_matplotlib_figure(spec_1x3, sources, run_metadata=run_meta)
        fig.canvas.draw()
    cl_warns = [str(w.message) for w in caught if "constrained_layout" in str(w.message)]
    assert not cl_warns, f"Unexpected constrained_layout collapse warning: {cl_warns}"
    assert len(fig.axes) == 4

    renderer = fig.canvas.get_renderer()
    top_xlabel_bb = fig.axes[0].xaxis.label.get_window_extent(renderer=renderer)
    bot_mid_title_bb = fig.axes[2].title.get_window_extent(renderer=renderer)
    assert top_xlabel_bb.y0 > bot_mid_title_bb.y1, (
        f"Top panel xlabel ({top_xlabel_bb.y0:.1f}) overlapped bottom middle title ({bot_mid_title_bb.y1:.1f})!"
    )

    # 2. Exact legend_ncol respected in ALL 3 bottom panels (including outside_bottom ncol=1!)
    assert fig.axes[1].get_legend()._ncols == 1
    assert fig.axes[2].get_legend()._ncols == 2
    assert fig.axes[3].get_legend()._ncols == 3

    # 3. Fit-only panel with fit_data_style="errorbars" renders data points + fit curve;
    #    features + fit with fit_zoom_mode="context" auto-zooms around fit range!
    assert len(fig.axes[1].containers) >= 1  # ErrorbarContainer for fitted data points!
    zoom_lo, zoom_hi = fig.axes[2].get_xlim()
    full_lo, full_hi = fig.axes[0].get_xlim()
    assert (zoom_hi - zoom_lo) < (full_hi - full_lo) * 0.95

    # 4. Colormap mode works WITHOUT use_colorbar and WITHOUT numeric metadata, AND manual overrides win!
    demo_feat_vals = list(sources["feats"]["value"].values())
    plain_feats = pl.FeatureCollection({"run_alpha": demo_feat_vals[0], "run_beta": demo_feat_vals[1]})
    plain_src = {"f_plain": {"kind": "features", "value": plain_feats, "metadata": {}}}

    c_spec_cool = pl.default_figure_spec(layout="single")
    c_spec_cool["global"]["color_mode"] = "colormap"
    c_spec_cool["global"]["use_colorbar"] = False
    c_spec_cool["global"]["colormap"] = "coolwarm"
    c_spec_cool["panels"][0]["hist_style"] = "step"

    c_spec_vir = pl.default_figure_spec(layout="single")
    c_spec_vir["global"]["color_mode"] = "colormap"
    c_spec_vir["global"]["use_colorbar"] = False
    c_spec_vir["global"]["colormap"] = "viridis"
    c_spec_vir["panels"][0]["hist_style"] = "step"

    ser_cool = describe_panel_series(c_spec_cool["panels"][0], plain_src, {}, {}, c_spec_cool["global"])
    ser_vir = describe_panel_series(c_spec_vir["panels"][0], plain_src, {}, {}, c_spec_vir["global"])
    assert [s["color"] for s in ser_cool] != [s["color"] for s in ser_vir]

    # Manual color override, custom legend title, reordering, and selective legend visibility
    c_spec_vir["panels"][0]["legend_title"] = "Custom Runs"
    c_spec_vir["panels"][0]["series_order"] = ["hist:f_plain:run_beta", "hist:f_plain:run_alpha"]
    c_spec_vir["panels"][0]["series_overrides"] = {
        "hist:f_plain:run_beta": {"color": "#ff00aa", "label": "Beta Custom", "in_legend": True},
        "hist:f_plain:run_alpha": {"color": "#00aa55", "in_legend": False},
    }
    fig_c = pl.build_matplotlib_figure(c_spec_vir, plain_src, run_metadata={})
    leg_c = fig_c.axes[0].get_legend()
    assert leg_c.get_title().get_text() == "Custom Runs"
    leg_c_texts = [t.get_text() for t in leg_c.get_texts()]
    assert leg_c_texts == ["Beta Custom"]  # run_alpha selectively omitted!
    patch_colors = {mcolors.to_hex(p.get_edgecolor()) for p in fig_c.axes[0].patches}
    assert "#ff00aa" in patch_colors and "#00aa55" in patch_colors

    # 5. Disabled annotation (enabled=False) is skipped cleanly
    c_spec_vir["annotations"] = [
        {"kind": "vline", "panel_index": 0, "enabled": False, "value": 1e-8, "label": "Hidden Line"},
        {"kind": "textbox", "panel_index": 0, "enabled": True, "text": "Visible Note", "loc": "custom", "x": 0.5, "y": 0.8, "show_box": False},
    ]
    fig_ann = pl.build_matplotlib_figure(c_spec_vir, plain_src, run_metadata={})
    ann_leg_texts = [t.get_text() for t in fig_ann.axes[0].get_legend().get_texts()]
    assert "Hidden Line" not in ann_leg_texts
    assert any(t.get_text() == "Visible Note" for t in fig_ann.axes[0].texts)


