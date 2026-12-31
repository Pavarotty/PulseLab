"""Centralized, reusable Mantine UI control prefabs for PulseLab Studio & Figure Composer.

Keeping standard inputs, dropdowns, switches, sliders, color pickers, and collapsible sections
in one clean prefab module guarantees consistent typography, spacing, sizing (``size="xs"``),
and interaction behavior across both the main Studio workbench and Figure Composer.
"""

from __future__ import annotations

from typing import Any

import dash_mantine_components as dmc

# ---------------------------------------------------------------------------
# Bins Slider + Manual Override Constants
# ---------------------------------------------------------------------------

BINS_SLIDER_MIN = 10
BINS_SLIDER_MAX = 1000
BINS_SLIDER_STEP = 10
BINS_INPUT_STEP = 1
BINS_DEFAULT = 200
BINS_ACTIVE_STYLE: dict[str, Any] = {
    "opacity": 1.0,
    "transition": "opacity 140ms ease, filter 140ms ease",
}
BINS_INACTIVE_STYLE: dict[str, Any] = {
    "opacity": 0.35,
    "filter": "grayscale(1)",
    "transition": "opacity 140ms ease, filter 140ms ease",
}

DEFAULT_COLOR_SWATCHES: list[str] = [
    "#1f77b4",
    "#c0392b",
    "#0b2545",
    "#2e8b57",
    "#d97706",
    "#7c3aed",
    "#0891b2",
    "#db2777",
    "#4b5563",
    "#111827",
]


def snap_bins_to_slider(val: int, *, slider_min: int = BINS_SLIDER_MIN, slider_max: int = BINS_SLIDER_MAX, step: int = BINS_SLIDER_STEP) -> int:
    """Snap an integer bin count inside ``[slider_min, slider_max]`` to the nearest slider step."""
    clamped = max(slider_min, min(slider_max, int(val)))
    snapped = slider_min + int(round((clamped - slider_min) / step)) * step
    return max(slider_min, min(slider_max, snapped))


# ---------------------------------------------------------------------------
# Reusable Input / Selection / Toggle Prefabs
# ---------------------------------------------------------------------------


def prefab_select(
    cid: Any,
    *,
    label: str | None = None,
    value: Any = None,
    data: list[Any],
    placeholder: str | None = None,
    searchable: bool = False,
    clearable: bool = False,
    allow_deselect: bool = True,
    style: dict[str, Any] | None = None,
) -> dmc.Select:
    kwargs: dict[str, Any] = {
        "id": cid,
        "value": value,
        "data": data,
        "size": "xs",
        "searchable": searchable,
        "clearable": clearable,
        "allowDeselect": allow_deselect,
    }
    if label is not None:
        kwargs["label"] = label
    if placeholder is not None:
        kwargs["placeholder"] = placeholder
    if style is not None:
        kwargs["style"] = style
    return dmc.Select(**kwargs)


def prefab_multiselect(
    cid: Any,
    *,
    label: str | None = None,
    value: list[Any] | None = None,
    data: list[Any],
    placeholder: str | None = None,
    searchable: bool = True,
    clearable: bool = True,
    style: dict[str, Any] | None = None,
) -> dmc.MultiSelect:
    kwargs: dict[str, Any] = {
        "id": cid,
        "value": list(value or []),
        "data": data,
        "size": "xs",
        "searchable": searchable,
        "clearable": clearable,
    }
    if label is not None:
        kwargs["label"] = label
    if placeholder is not None:
        kwargs["placeholder"] = placeholder
    if style is not None:
        kwargs["style"] = style
    return dmc.MultiSelect(**kwargs)


def prefab_segmented(
    cid: Any,
    *,
    value: Any,
    data: list[Any],
    full_width: bool = True,
    style: dict[str, Any] | None = None,
) -> dmc.SegmentedControl:
    kwargs: dict[str, Any] = {
        "id": cid,
        "value": value,
        "data": data,
        "size": "xs",
        "fullWidth": full_width,
    }
    if style is not None:
        kwargs["style"] = style
    return dmc.SegmentedControl(**kwargs)


def prefab_switch(
    cid: Any,
    *,
    label: str,
    checked: bool = False,
    style: dict[str, Any] | None = None,
) -> dmc.Switch:
    kwargs: dict[str, Any] = {
        "id": cid,
        "label": label,
        "checked": bool(checked),
        "size": "xs",
    }
    if style is not None:
        kwargs["style"] = style
    return dmc.Switch(**kwargs)


def prefab_checkbox(
    cid: Any,
    *,
    label: str | None = None,
    checked: bool = False,
    style: dict[str, Any] | None = None,
) -> dmc.Checkbox:
    kwargs: dict[str, Any] = {
        "id": cid,
        "checked": bool(checked),
        "size": "xs",
    }
    if label is not None:
        kwargs["label"] = label
    if style is not None:
        kwargs["style"] = style
    return dmc.Checkbox(**kwargs)


def prefab_text_input(
    cid: Any,
    *,
    label: str | None = None,
    value: str = "",
    placeholder: str | None = None,
    debounce: bool | int = False,
    style: dict[str, Any] | None = None,
) -> dmc.TextInput:
    kwargs: dict[str, Any] = {
        "id": cid,
        "value": value,
        "size": "xs",
    }
    if label is not None:
        kwargs["label"] = label
    if placeholder is not None:
        kwargs["placeholder"] = placeholder
    if debounce:
        kwargs["debounce"] = debounce
    if style is not None:
        kwargs["style"] = style
    return dmc.TextInput(**kwargs)


def prefab_number_input(
    cid: Any,
    *,
    label: str | None = None,
    value: Any = None,
    min_val: float | int | None = None,
    max_val: float | int | None = None,
    step: float | int = 1,
    decimal_scale: int | None = None,
    allow_decimal: bool = True,
    placeholder: str | None = None,
    w: int | str | None = None,
    style: dict[str, Any] | None = None,
) -> dmc.NumberInput:
    kwargs: dict[str, Any] = {
        "id": cid,
        "value": value,
        "step": step,
        "allowDecimal": allow_decimal,
        "size": "xs",
    }
    if label is not None:
        kwargs["label"] = label
    if min_val is not None:
        kwargs["min"] = min_val
    if max_val is not None:
        kwargs["max"] = max_val
    if decimal_scale is not None:
        kwargs["decimalScale"] = decimal_scale
    if placeholder is not None:
        kwargs["placeholder"] = placeholder
    if w is not None:
        kwargs["w"] = w
    if style is not None:
        kwargs["style"] = style
    return dmc.NumberInput(**kwargs)


def prefab_color_input(
    cid: Any,
    *,
    label: str | None = None,
    value: str = "",
    placeholder: str = "Auto",
    swatches: list[str] | None = None,
    w: int | str | None = None,
    style: dict[str, Any] | None = None,
) -> dmc.ColorInput:
    kwargs: dict[str, Any] = {
        "id": cid,
        "value": value,
        "placeholder": placeholder,
        "format": "hex",
        "swatches": list(swatches or DEFAULT_COLOR_SWATCHES),
        "swatchesPerRow": 5,
        "size": "xs",
    }
    if label is not None:
        kwargs["label"] = label
    if w is not None:
        kwargs["w"] = w
    if style is not None:
        kwargs["style"] = style
    return dmc.ColorInput(**kwargs)


def prefab_button(
    label: str,
    cid: Any,
    *,
    color: str = "blue",
    variant: str = "light",
    size: str = "compact-xs",
    full_width: bool = False,
    disabled: bool = False,
    px: int | str | None = None,
    style: dict[str, Any] | None = None,
) -> dmc.Button:
    kwargs: dict[str, Any] = {
        "id": cid,
        "color": color,
        "variant": variant,
        "size": size,
        "fullWidth": full_width,
        "disabled": disabled,
    }
    if px is not None:
        kwargs["px"] = px
    if style is not None:
        kwargs["style"] = style
    return dmc.Button(label, **kwargs)


def prefab_action_row(
    children: list[Any],
    *,
    gap: str | int = "xs",
    justify: str = "flex-start",
    wrap: str = "wrap",
    align: str = "center",
) -> dmc.Group:
    return dmc.Group(children, gap=gap, justify=justify, wrap=wrap, align=align)


def prefab_slider_with_readout(
    param_key: str,
    *,
    label_text: str,
    value: float | int,
    min_val: float | int,
    max_val: float | int,
    step: float | int,
    cid: Any | None = None,
    readout_id: Any | None = None,
) -> dmc.Stack:
    return dmc.Stack(
        [
            dmc.Text(
                label_text,
                id=readout_id if readout_id is not None else {"type": "slider-readout", "key": param_key},
                size="xs",
                fw=600,
                mt=2,
            ),
            dmc.Slider(
                id=cid if cid is not None else {"type": "param-deferred", "key": param_key},
                min=min_val,
                max=max_val,
                step=step,
                value=value,
                updatemode="drag",
                labelAlwaysOn=False,
                mb=4,
            ),
        ],
        gap=2,
    )


def prefab_bins_slider_input(
    param_key: str,
    current_val: Any,
    *,
    label: str = "Bins",
    default_val: int = BINS_DEFAULT,
    slider_min: int = BINS_SLIDER_MIN,
    slider_max: int = BINS_SLIDER_MAX,
    slider_step: int = BINS_SLIDER_STEP,
    input_step: int = BINS_INPUT_STEP,
    input_id: Any | None = None,
    slider_id: Any | None = None,
    hint_id: Any | None = None,
) -> dmc.Stack:
    """Reusable Bins Slider (10–1000, step 10, default 200) paired with a 1-bin precision NumberInput.

    When the manual value exceeds ``slider_max`` (1000), the slider visually dims/grays out
    to indicate manual override while remaining interactive so the user can drag back anytime.
    """
    try:
        val_int = max(slider_min, int(round(float(current_val)))) if current_val not in (None, "") else default_val
    except (TypeError, ValueError):
        val_int = default_val
    above_max = val_int > slider_max
    slider_val = slider_max if above_max else snap_bins_to_slider(
        val_int, slider_min=slider_min, slider_max=slider_max, step=slider_step
    )
    return dmc.Stack(
        [
            dmc.Group(
                [
                    dmc.Group(
                        [
                            dmc.Text(label, size="xs", fw=600),
                            dmc.Text(
                                f"(manual > {slider_max})" if above_max else "",
                                id=hint_id if hint_id is not None else {"type": "bins-override-hint", "key": param_key},
                                size="xs",
                                c="dimmed",
                                fs="italic",
                            ),
                        ],
                        gap=4,
                        align="center",
                    ),
                    prefab_number_input(
                        input_id if input_id is not None else {"type": "param-deferred", "key": param_key},
                        value=val_int,
                        min_val=slider_min,
                        max_val=50000,
                        step=input_step,
                        allow_decimal=False,
                        w=92,
                    ),
                ],
                justify="space-between",
                align="center",
                gap="xs",
                wrap="nowrap",
            ),
            dmc.Slider(
                id=slider_id if slider_id is not None else {"type": "bins-slider", "key": param_key},
                min=slider_min,
                max=slider_max,
                step=slider_step,
                value=slider_val,
                color="gray" if above_max else "blue",
                style=dict(BINS_INACTIVE_STYLE if above_max else BINS_ACTIVE_STYLE),
                updatemode="drag",
                labelAlwaysOn=False,
                mb=4,
            ),
        ],
        gap=4,
        mt=4,
        mb=4,
    )


def prefab_card_section(
    children: list[Any],
    *,
    p: str | int = "xs",
    gap: str | int = 6,
    style: dict[str, Any] | None = None,
) -> dmc.Paper:
    kwargs: dict[str, Any] = {
        "withBorder": True,
        "p": p,
        "radius": "sm",
        "children": dmc.Stack(children, gap=gap),
    }
    if style is not None:
        kwargs["style"] = style
    return dmc.Paper(**kwargs)


def prefab_advanced_section(
    children: list[Any],
    *,
    active_count: int = 0,
    label: str = "Advanced Settings",
    cid: Any | None = None,
    auto_open: bool = False,
) -> Any:
    """Reusable collapsible Advanced Settings accordion (supports persistence when ``cid`` is provided)."""
    if not children:
        return dmc.Box()
    title = f"{label} ({active_count} active)" if active_count > 0 else label
    kwargs: dict[str, Any] = {
        "variant": "separated",
        "radius": "xs",
        "styles": {"control": {"padding": "6px 10px", "fontSize": "11px"}, "content": {"padding": "8px 10px"}},
        "children": [
            dmc.AccordionItem(
                value="adv",
                children=[
                    dmc.AccordionControl(title),
                    dmc.AccordionPanel(dmc.Stack(children, gap="xs")),
                ],
            )
        ],
    }
    if cid is not None:
        kwargs["id"] = cid
        kwargs["persistence"] = True
        kwargs["persistence_type"] = "memory"
    if auto_open and active_count > 0:
        kwargs["value"] = "adv"
    return dmc.Accordion(**kwargs)
