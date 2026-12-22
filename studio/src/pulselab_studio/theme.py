"""Customizable theme system for PulseLab Studio (soft dark default, zero AMOLED harshness).

Users can customize Studio's appearance in three ways:
1. Live switcher in the top header bar (`Soft Dark`, `Warm Dusk`, `Light`).
2. CLI flag or env var: ``pulselab-studio --theme warm_dark`` (or ``PULSELAB_STUDIO_THEME``),
   or pass a path to a custom JSON file: ``pulselab-studio --theme my_theme.json``.
3. Drop a JSON override file at ``~/.config/pulselab/studio_theme.json``, for example:
   ```json
   {
     "base": "soft_dark",
     "bg_app": "#212630",
     "bg_surface": "#29303d",
     "primary_color": "teal"
   }
   ```
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any

import plotly.graph_objects as go

DEFAULT_THEME_NAME = "soft_dark"
USER_THEME_PATH = Path.home() / ".config" / "pulselab" / "studio_theme.json"

# ---------------------------------------------------------------------------
# Built-in Theme Presets (flat, human-editable token dictionaries)
# ---------------------------------------------------------------------------

STUDIO_THEMES: dict[str, dict[str, Any]] = {
    "soft_dark": {
        "name": "soft_dark",
        "label": "Soft Dark",
        "color_scheme": "dark",
        "primary_color": "blue",
        # Soft slate charcoal surfaces (inviting, low eye strain — NOT #000 AMOLED)
        "bg_app": "#1e222a",
        "bg_surface": "#262b36",
        "bg_subtle": "#2d3340",
        "bg_subtle_hover": "#343b4a",
        "bg_input": "#232833",
        "bg_code": "#1b1f27",
        "bg_error": "rgba(224, 49, 49, 0.14)",
        "border": "#384052",
        "text_primary": "#e4e8f1",
        "text_muted": "#9aa5b8",
        "busy_bg": "rgba(51, 154, 240, 0.16)",
        "busy_border": "rgba(116, 192, 252, 0.45)",
        "busy_text": "#a5d8ff",
        # Mantine 10-shade dark scale (dark[0]=text .. dark[6]=surface, dark[7]=body)
        "mantine_dark": [
            "#e4e8f1",
            "#c5cede",
            "#9aa5b8",
            "#768299",
            "#465066",
            "#343b4a",
            "#262b36",
            "#1e222a",
            "#181b22",
            "#13161c",
        ],
        # Plotly figure styling matching the soft slate cards
        "plot_paper": "#262b36",
        "plot_bg": "#1f242e",
        "plot_grid": "#343c4d",
        "plot_zero": "#4a556b",
        "plot_font": "#dce2ee",
        "plot_hover_bg": "#2d3340",
        "plot_hover_border": "#4a556b",
    },
    "warm_dark": {
        "name": "warm_dark",
        "label": "Warm Dusk",
        "color_scheme": "dark",
        "primary_color": "teal",
        # Warm charcoal / espresso slate
        "bg_app": "#211f24",
        "bg_surface": "#2a272e",
        "bg_subtle": "#322f38",
        "bg_subtle_hover": "#3b3742",
        "bg_input": "#26232a",
        "bg_code": "#1c1a1f",
        "bg_error": "rgba(224, 49, 49, 0.15)",
        "border": "#443f4c",
        "text_primary": "#ede7e1",
        "text_muted": "#aca2ad",
        "busy_bg": "rgba(32, 201, 151, 0.16)",
        "busy_border": "rgba(99, 230, 190, 0.45)",
        "busy_text": "#96f2d7",
        "mantine_dark": [
            "#ede7e1",
            "#cfc6be",
            "#aca2ad",
            "#857b88",
            "#524b5b",
            "#3b3742",
            "#2a272e",
            "#211f24",
            "#1a181d",
            "#141217",
        ],
        "plot_paper": "#2a272e",
        "plot_bg": "#232027",
        "plot_grid": "#3c3744",
        "plot_zero": "#575063",
        "plot_font": "#e6dfd8",
        "plot_hover_bg": "#322f38",
        "plot_hover_border": "#575063",
    },
    "light": {
        "name": "light",
        "label": "Light",
        "color_scheme": "light",
        "primary_color": "blue",
        "bg_app": "#ffffff",
        "bg_surface": "#ffffff",
        "bg_subtle": "#f8f9fa",
        "bg_subtle_hover": "#f1f3f5",
        "bg_input": "#ffffff",
        "bg_code": "#f8f9fa",
        "bg_error": "#fff5f5",
        "border": "#dee2e6",
        "text_primary": "#212529",
        "text_muted": "#6c757d",
        "busy_bg": "#e7f5ff",
        "busy_border": "#a5d8ff",
        "busy_text": "#1971c2",
        "mantine_dark": None,
        "plot_paper": "#ffffff",
        "plot_bg": "#ffffff",
        "plot_grid": "#e9ecef",
        "plot_zero": "#ced4da",
        "plot_font": "#212529",
        "plot_hover_bg": "#ffffff",
        "plot_hover_border": "#ced4da",
    },
}


def resolve_theme(
    theme_spec: str | Path | None = None,
    user_config_path: Path | None = USER_THEME_PATH,
) -> dict[str, Any]:
    """Resolve a complete Studio theme dictionary from a preset name, JSON path, or user override file."""
    spec_str = str(theme_spec).strip() if theme_spec else os.environ.get("PULSELAB_STUDIO_THEME", "").strip()

    # 1. Explicit JSON file path?
    if spec_str and spec_str not in STUDIO_THEMES:
        cand = Path(spec_str).expanduser()
        if cand.exists() and cand.is_file():
            return _load_custom_theme_json(cand)

    # 2. Named preset?
    if spec_str in STUDIO_THEMES:
        base_theme = copy.deepcopy(STUDIO_THEMES[spec_str])
        # If no explicit CLI override was passed, still allow ~/.config/pulselab/studio_theme.json
        if theme_spec is None and user_config_path and user_config_path.exists() and user_config_path.is_file():
            try:
                return _load_custom_theme_json(user_config_path)
            except Exception:
                return base_theme
        return base_theme

    # 3. Auto-load ~/.config/pulselab/studio_theme.json if present
    if user_config_path and user_config_path.exists() and user_config_path.is_file():
        try:
            return _load_custom_theme_json(user_config_path)
        except Exception:
            pass

    return copy.deepcopy(STUDIO_THEMES[DEFAULT_THEME_NAME])


def _load_custom_theme_json(path: Path) -> dict[str, Any]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Custom theme file '{path}' must contain a JSON object.")
    base_name = str(raw.get("base") or DEFAULT_THEME_NAME)
    merged = copy.deepcopy(STUDIO_THEMES.get(base_name, STUDIO_THEMES[DEFAULT_THEME_NAME]))
    for k, v in raw.items():
        if k != "base" and v is not None:
            merged[k] = v
    # Keep Mantine dark scale synced if user only overrode top-level bg/border/text tokens
    if merged.get("color_scheme") == "dark" and isinstance(merged.get("mantine_dark"), list) and len(merged["mantine_dark"]) == 10:
        scale = list(merged["mantine_dark"])
        scale[0] = str(merged.get("text_primary", scale[0]))
        scale[2] = str(merged.get("text_muted", scale[2]))
        scale[4] = str(merged.get("border", scale[4]))
        scale[5] = str(merged.get("bg_subtle_hover", scale[5]))
        scale[6] = str(merged.get("bg_surface", scale[6]))
        scale[7] = str(merged.get("bg_app", scale[7]))
        merged["mantine_dark"] = scale
    return merged


def build_mantine_theme(theme: dict[str, Any]) -> dict[str, Any]:
    """Build the ``theme`` dict passed to ``dmc.MantineProvider``."""
    cfg: dict[str, Any] = {
        "primaryColor": str(theme.get("primary_color") or "blue"),
        "defaultRadius": "sm",
    }
    dark_scale = theme.get("mantine_dark")
    if isinstance(dark_scale, list) and len(dark_scale) == 10:
        cfg["colors"] = {"dark": list(dark_scale)}
    return cfg


def build_theme_css_vars(theme: dict[str, Any]) -> dict[str, str]:
    """Return CSS custom properties applied to the Studio root container."""
    return {
        "--pl-bg-app": str(theme["bg_app"]),
        "--pl-bg-surface": str(theme["bg_surface"]),
        "--pl-bg-subtle": str(theme["bg_subtle"]),
        "--pl-bg-subtle-hover": str(theme["bg_subtle_hover"]),
        "--pl-bg-input": str(theme["bg_input"]),
        "--pl-bg-code": str(theme["bg_code"]),
        "--pl-bg-error": str(theme["bg_error"]),
        "--pl-border": str(theme["border"]),
        "--pl-text": str(theme["text_primary"]),
        "--pl-text-muted": str(theme["text_muted"]),
        "--pl-busy-bg": str(theme["busy_bg"]),
        "--pl-busy-border": str(theme["busy_border"]),
        "--pl-busy-text": str(theme["busy_text"]),
    }


def apply_theme_to_figure(fig: go.Figure | None, theme: dict[str, Any]) -> go.Figure | None:
    """Return a lightly themed copy of ``fig`` matching the active Studio theme (zero compute overhead)."""
    if fig is None:
        return None
    out = go.Figure(fig)
    is_dark = theme.get("color_scheme") == "dark"
    grid_c = str(theme["plot_grid"])
    zero_c = str(theme["plot_zero"])
    font_c = str(theme["plot_font"])

    out.update_layout(
        template="plotly_dark" if is_dark else "plotly_white",
        paper_bgcolor=str(theme["plot_paper"]),
        plot_bgcolor=str(theme["plot_bg"]),
        font={"color": font_c},
        hoverlabel={
            "bgcolor": str(theme["plot_hover_bg"]),
            "bordercolor": str(theme["plot_hover_border"]),
            "font": {"color": font_c},
        },
    )
    out.update_xaxes(gridcolor=grid_c, zerolinecolor=zero_c, linecolor=grid_c)
    out.update_yaxes(gridcolor=grid_c, zerolinecolor=zero_c, linecolor=grid_c)
    return out


def theme_select_options() -> list[dict[str, str]]:
    """Options for the top-bar live theme switcher."""
    return [{"value": k, "label": str(v["label"])} for k, v in STUDIO_THEMES.items()]
