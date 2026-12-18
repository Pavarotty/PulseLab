"""Guard test ensuring every public symbol in pulselab.__all__ is documented in docs/API_GUIDE.md."""

from __future__ import annotations

import re
from pathlib import Path

import pulselab as pl

REPO_ROOT = Path(__file__).resolve().parents[1]
API_GUIDE_PATH = REPO_ROOT / "docs" / "API_GUIDE.md"


def test_every_public_symbol_is_documented_in_api_guide() -> None:
    assert API_GUIDE_PATH.exists(), f"Missing documentation file: {API_GUIDE_PATH}"
    guide_text = API_GUIDE_PATH.read_text(encoding="utf-8")

    # Match headings like "### `symbol`" or "#### `symbol`" or "- ### `symbol`"
    documented_symbols = set(re.findall(r"#+\s+`([A-Za-z_][A-Za-z0-9_]*)`", guide_text))
    public_symbols = {name for name in pl.__all__ if name != "__version__"}

    missing = sorted(public_symbols - documented_symbols)
    assert not missing, (
        "The following public symbols in pulselab.__all__ are missing from docs/API_GUIDE.md: "
        f"{missing}. Please document them with clear usage instructions and examples."
    )
