"""Guard tests ensuring docs/STUDIO_GUIDE.md stays in sync with PulseLab Studio features."""

from __future__ import annotations

import re
from pathlib import Path

from pulselab.plotting.layers import ANNOTATION_RENDERERS
from pulselab.plotting.styles import AXIS_UNIT_CONVERSIONS, FIGURE_COLORMAPS, FIGURE_STYLE_PRESETS
from pulselab_studio.figure_studio.spec import GRID_QUICK_TEMPLATES
from pulselab_studio.models import BLOCK_CATALOG, CATALOG_CATEGORIES, COMPUTE_PRESETS
from pulselab_studio.pipeline import FIT_MODEL_OPTIONS

REPO_ROOT = Path(__file__).resolve().parents[1]
STUDIO_GUIDE_PATH = REPO_ROOT / "docs" / "STUDIO_GUIDE.md"
FIGURE_COMPOSER_GUIDE_PATH = REPO_ROOT / "docs" / "FIGURE_COMPOSER_GUIDE.md"


def _read_guide() -> str:
    assert STUDIO_GUIDE_PATH.exists(), f"Missing documentation file: {STUDIO_GUIDE_PATH}"
    return STUDIO_GUIDE_PATH.read_text(encoding="utf-8")


def test_every_studio_category_and_block_is_documented() -> None:
    guide_text = _read_guide()

    # Every catalog category must appear as a section heading (e.g. "### 4.1 Processing")
    missing_categories = [
        cat
        for cat in CATALOG_CATEGORIES
        if not re.search(rf"^#+\s+(?:\d+(?:\.\d+)*\s+)?{re.escape(cat)}\s*$", guide_text, re.MULTILINE)
    ]
    assert not missing_categories, (
        "The following Studio catalog categories are missing from docs/STUDIO_GUIDE.md: "
        f"{missing_categories}. Please document them clearly for human users."
    )

    # Every block in BLOCK_CATALOG must have a heading containing both its human label and internal key,
    # e.g. "#### Baseline Subtraction (`baseline_subtraction`)"
    documented_blocks = {
        match.group("key"): match.group("label").strip()
        for match in re.finditer(
            r"^#+\s+(?P<label>.+?)\s+\(`(?P<key>[A-Za-z_][A-Za-z0-9_]*)`\)\s*$",
            guide_text,
            re.MULTILINE,
        )
    }

    missing_blocks = sorted(set(BLOCK_CATALOG) - set(documented_blocks))
    assert not missing_blocks, (
        "The following blocks in BLOCK_CATALOG are missing from docs/STUDIO_GUIDE.md: "
        f"{missing_blocks}. Add a human-friendly section heading '#### <Label> (`<block_type>`)'."
    )

    stale_blocks = sorted(set(documented_blocks) - set(BLOCK_CATALOG))
    assert not stale_blocks, (
        "The following documented blocks in docs/STUDIO_GUIDE.md no longer exist in BLOCK_CATALOG: "
        f"{stale_blocks}. Remove or update their sections in docs/STUDIO_GUIDE.md."
    )

    mismatched_labels = {
        btype: (documented_blocks[btype], BLOCK_CATALOG[btype]["label"])
        for btype in BLOCK_CATALOG
        if documented_blocks[btype] != BLOCK_CATALOG[btype]["label"]
    }
    assert not mismatched_labels, (
        "Block labels in docs/STUDIO_GUIDE.md do not match BLOCK_CATALOG labels (guide vs catalog): "
        f"{mismatched_labels}. Please update the headings in docs/STUDIO_GUIDE.md."
    )


def test_every_compute_preset_and_fit_model_is_documented() -> None:
    guide_text = _read_guide()

    missing_presets = [
        key for key in COMPUTE_PRESETS if f"(`{key}`)" not in guide_text
    ]
    assert not missing_presets, (
        "The following built-in Compute presets in COMPUTE_PRESETS are missing from docs/STUDIO_GUIDE.md: "
        f"{missing_presets}. Please document them under the Compute block section."
    )

    missing_fit_models = [
        opt["value"] for opt in FIT_MODEL_OPTIONS if f"(`{opt['value']}`)" not in guide_text
    ]
    assert not missing_fit_models, (
        "The following Fit Function models in FIT_MODEL_OPTIONS are missing from docs/STUDIO_GUIDE.md: "
        f"{missing_fit_models}. Please document them under the Fit Function block section."
    )

    missing_output_modes = [
        mode for mode in ("Table", "Trend Plot", "Overlay") if f"`{mode}`" not in guide_text
    ]
    assert not missing_output_modes, (
        "The following Output block modes are missing from docs/STUDIO_GUIDE.md: "
        f"{missing_output_modes}."
    )


def test_figure_composer_guide_covers_all_tabs_templates_styles_colormaps_and_annotations() -> None:
    assert FIGURE_COMPOSER_GUIDE_PATH.exists(), f"Missing Figure Composer guide: {FIGURE_COMPOSER_GUIDE_PATH}"
    fc_text = FIGURE_COMPOSER_GUIDE_PATH.read_text(encoding="utf-8")
    assert "Figure Studio" not in fc_text, "Stale 'Figure Studio' reference found in docs/FIGURE_COMPOSER_GUIDE.md"

    # 1. All 5 Figure Composer tabs must be documented
    for tab_name in ("Layout", "Series", "Axes", "Style", "Notes"):
        assert f"`{tab_name}`" in fc_text, f"Figure Composer tab '{tab_name}' missing from docs/FIGURE_COMPOSER_GUIDE.md"

    # 2. All quick-start GridSpec templates must be documented
    missing_tpls = [k for k in GRID_QUICK_TEMPLATES if f"`{k}`" not in fc_text]
    assert not missing_tpls, f"GRID_QUICK_TEMPLATES missing from docs/FIGURE_COMPOSER_GUIDE.md: {missing_tpls}"

    # 3. All built-in style presets must be documented
    missing_styles = [k for k in FIGURE_STYLE_PRESETS if f"`{k}`" not in fc_text]
    assert not missing_styles, f"FIGURE_STYLE_PRESETS missing from docs/FIGURE_COMPOSER_GUIDE.md: {missing_styles}"

    # 4. All built-in colormaps must be documented
    missing_cmaps = [k for k in FIGURE_COLORMAPS if f"`{k}`" not in fc_text]
    assert not missing_cmaps, f"FIGURE_COLORMAPS missing from docs/FIGURE_COMPOSER_GUIDE.md: {missing_cmaps}"

    # 5. All built-in axis unit conversions must be documented
    missing_units = [k for k in AXIS_UNIT_CONVERSIONS if f"`{k}`" not in fc_text]
    assert not missing_units, f"AXIS_UNIT_CONVERSIONS missing from docs/FIGURE_COMPOSER_GUIDE.md: {missing_units}"

    # 6. All built-in annotation types must be documented
    built_in_anns = ("hline", "vline", "hband", "vband", "point_labels", "textbox")
    missing_anns = [k for k in built_in_anns if k in ANNOTATION_RENDERERS and f"`{k}`" not in fc_text]
    assert not missing_anns, f"Annotation renderers missing from docs/FIGURE_COMPOSER_GUIDE.md: {missing_anns}"


def test_guide_titles_match_installed_component_versions() -> None:
    from pulselab import CORE_VERSION, FIGURE_COMPOSER_VERSION
    from pulselab_studio import STUDIO_VERSION

    api_first = (REPO_ROOT / "docs" / "API_GUIDE.md").read_text(encoding="utf-8").splitlines()[0]
    studio_first = STUDIO_GUIDE_PATH.read_text(encoding="utf-8").splitlines()[0]
    fc_first = FIGURE_COMPOSER_GUIDE_PATH.read_text(encoding="utf-8").splitlines()[0]

    assert CORE_VERSION in api_first, f"Expected {CORE_VERSION} in API_GUIDE.md title, got: {api_first}"
    assert STUDIO_VERSION in studio_first, f"Expected {STUDIO_VERSION} in STUDIO_GUIDE.md title, got: {studio_first}"
    assert FIGURE_COMPOSER_VERSION in fc_first, f"Expected {FIGURE_COMPOSER_VERSION} in FIGURE_COMPOSER_GUIDE.md title, got: {fc_first}"
