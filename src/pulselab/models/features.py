"""Typed feature tables for single-run and multi-run pulse analysis."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pulselab.models.metadata import AcquisitionMetadata


@dataclass
class PulseFeatures:
    """Extensible per-acquisition feature table produced by atomic feature extractors."""

    run_name: str
    table: pd.DataFrame
    metadata: AcquisitionMetadata
    active_mask: np.ndarray | None = None
    extraction_params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if "acquisition_id" not in self.table.columns:
            self.table = self.table.copy()
            self.table.insert(0, "acquisition_id", np.arange(len(self.table), dtype=np.int64))
        if self.active_mask is None:
            self.active_mask = np.ones(len(self.table), dtype=bool)
        else:
            self.active_mask = np.asarray(self.active_mask, dtype=bool)
            if len(self.active_mask) != len(self.table):
                raise ValueError(
                    f"active_mask length ({len(self.active_mask)}) does not match "
                    f"table rows ({len(self.table)})."
                )

    @property
    def num_rows(self) -> int:
        return len(self.table)

    @property
    def num_active(self) -> int:
        assert self.active_mask is not None
        return int(np.count_nonzero(self.active_mask))

    @property
    def active_table(self) -> pd.DataFrame:
        assert self.active_mask is not None
        return self.table.loc[self.active_mask].reset_index(drop=True)

    @property
    def feature_columns(self) -> list[str]:
        return [col for col in self.table.columns if col != "acquisition_id"]

    def column(self, column_name: str, active_only: bool = True) -> np.ndarray:
        if column_name not in self.table.columns:
            available = ", ".join(self.table.columns)
            raise KeyError(f"Column '{column_name}' not found. Available columns: {available}")
        series = self.table.loc[self.active_mask, column_name] if active_only else self.table[column_name]
        return series.to_numpy(dtype=np.float64)

    def add_column(
        self,
        column_name: str,
        values: np.ndarray | pd.Series,
        params: dict[str, Any] | None = None,
    ) -> PulseFeatures:
        """Return a new PulseFeatures object with an added or updated column."""
        array = np.asarray(values)
        if len(array) != len(self.table):
            raise ValueError(
                f"Length of '{column_name}' ({len(array)}) does not match table rows ({len(self.table)})."
            )
        new_table = self.table.copy()
        new_table[column_name] = array
        new_params = dict(self.extraction_params)
        if params:
            new_params[column_name] = params
        return replace(self, table=new_table, extraction_params=new_params)

    def with_mask(self, new_mask: np.ndarray) -> PulseFeatures:
        mask_array = np.asarray(new_mask, dtype=bool)
        if len(mask_array) != len(self.table):
            raise ValueError(
                f"Mask length ({len(mask_array)}) does not match table rows ({len(self.table)})."
            )
        return replace(self, active_mask=mask_array.copy())

    def summary(self, active_only: bool = True) -> pd.DataFrame:
        df = self.active_table if active_only else self.table
        numeric_cols = [c for c in df.columns if c != "acquisition_id"]
        return df[numeric_cols].describe().T

    def to_csv(self, output_path: str | Path, active_only: bool = True) -> Path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        df = self.active_table if active_only else self.table
        df.to_csv(path, index=False)
        return path


class FeatureCollection:
    """Ordered collection of PulseFeatures across multiple experimental runs."""

    def __init__(self, runs: dict[str, PulseFeatures] | list[PulseFeatures] | None = None) -> None:
        self._features: dict[str, PulseFeatures] = {}
        if isinstance(runs, dict):
            for name, feat in runs.items():
                self.add(feat, name=name)
        elif isinstance(runs, list):
            for feat in runs:
                self.add(feat)

    def add(self, features: PulseFeatures, name: str | None = None) -> FeatureCollection:
        key = name or features.run_name
        if not key:
            raise ValueError("Run name must be non-empty.")
        stored = features if features.run_name == key else replace(features, run_name=key)
        self._features[key] = stored
        return self

    @property
    def names(self) -> list[str]:
        return list(self._features.keys())

    def __len__(self) -> int:
        return len(self._features)

    def __iter__(self) -> Iterator[str]:
        return iter(self._features)

    def __contains__(self, key: object) -> bool:
        return key in self._features

    def __getitem__(self, key: str) -> PulseFeatures:
        return self._features[key]

    def remove(self, name: str) -> PulseFeatures:
        """Remove and return a run's PulseFeatures by name."""
        return self._features.pop(name)

    def items(self):
        return self._features.items()

    def values(self):
        return self._features.values()

    def to_long_dataframe(self, active_only: bool = True) -> pd.DataFrame:
        """Concatenate all runs into one tidy DataFrame with a 'run_name' column."""
        frames: list[pd.DataFrame] = []
        for run_name, feat in self._features.items():
            df = (feat.active_table if active_only else feat.table).copy()
            df.insert(0, "run_name", run_name)
            frames.append(df)
        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True)

    def summary_table(self, columns: list[str] | None = None, active_only: bool = True) -> pd.DataFrame:
        """Compute per-run mean, std, median and count for key metrics."""
        rows: list[dict[str, Any]] = []
        for run_name, feat in self._features.items():
            df = feat.active_table if active_only else feat.table
            selected_cols = columns or feat.feature_columns
            row: dict[str, Any] = {"run_name": run_name, "num_events": len(df)}
            for col in selected_cols:
                if col in df.columns:
                    values = df[col].to_numpy(dtype=np.float64)
                    row[f"{col}_mean"] = float(np.nanmean(values)) if len(values) else np.nan
                    row[f"{col}_std"] = float(np.nanstd(values, ddof=1)) if len(values) > 1 else np.nan
                    row[f"{col}_median"] = float(np.nanmedian(values)) if len(values) else np.nan
            rows.append(row)
        return pd.DataFrame(rows)
