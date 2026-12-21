"""Guard tests ensuring docs/STUDIO_GUIDE.md stays in sync with PulseLab Studio features."""

from __future__ import annotations

import re
from pathlib import Path

from pulselab_studio.models import BLOCK_CATALOG, CATALOG_CATEGORIES, COMPUTE_PRESETS
from pulselab_studio.pipeline import FIT_MODEL_OPTIONS

REPO_ROOT = Path(__file__).resolve().parents[1]
STUDIO_GUIDE_PATH = REPO_ROOT / "docs" / "STUDIO_GUIDE.md"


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
