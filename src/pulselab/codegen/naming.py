"""Human-readable identifier generation (strictly no random hashes or UUIDs)."""

from __future__ import annotations

import keyword
import re


def slugify_identifier(text: str, default: str = "item") -> str:
    """Convert arbitrary human text into a clean, readable snake_case Python identifier."""
    normalized = text.strip().lower()
    normalized = re.sub(r"[^a-z0-9]+", "_", normalized)
    normalized = re.sub(r"_+", "_", normalized).strip("_")
    if not normalized:
        normalized = default
    if normalized[0].isdigit():
        normalized = f"{default}_{normalized}"
    if keyword.iskeyword(normalized):
        normalized = f"{normalized}_value"
    return normalized


class ReadableNameRegistry:
    """Allocates unique, readable variable names with numeric suffixes only on collision."""

    def __init__(self) -> None:
        self._counts: dict[str, int] = {}
        self._allocated: set[str] = set()

    def allocate(self, desired_name: str, default: str = "item") -> str:
        base = slugify_identifier(desired_name, default=default)
        if base not in self._allocated:
            self._allocated.add(base)
            self._counts[base] = 1
            return base

        counter = self._counts.get(base, 1) + 1
        candidate = f"{base}_{counter}"
        while candidate in self._allocated:
            counter += 1
            candidate = f"{base}_{counter}"
        self._counts[base] = counter
        self._allocated.add(candidate)
        return candidate
