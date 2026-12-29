"""Core waveform containers for single runs and multi-run comparisons."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from pulselab.models.metadata import AcquisitionMetadata


@dataclass
class WaveformDataset:
    """Standardized 2D waveform container with shared time axis and non-destructive mask."""

    run_name: str
    time_axis_s: np.ndarray
    voltages: np.ndarray
    metadata: AcquisitionMetadata
    source_paths: tuple[Path, ...] = ()
    active_mask: np.ndarray | None = None
    tags: dict[str, Any] = field(default_factory=dict)
    processing_history: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        self.time_axis_s = np.asarray(self.time_axis_s, dtype=np.float64)
        self.voltages = np.asarray(self.voltages)

        if self.time_axis_s.ndim != 1:
            raise ValueError(f"time_axis_s must be 1D, got shape {self.time_axis_s.shape}")
        if self.voltages.ndim == 1:
            self.voltages = self.voltages[np.newaxis, :]
        if self.voltages.ndim != 2:
            raise ValueError(f"voltages must be 2D (n_acq, record_len), got {self.voltages.shape}")
        if self.voltages.shape[1] != self.time_axis_s.shape[0]:
            raise ValueError(
                f"Mismatched record length: voltages has {self.voltages.shape[1]} samples, "
                f"time_axis_s has {self.time_axis_s.shape[0]} samples."
            )

        if self.active_mask is None:
            self.active_mask = np.ones(self.voltages.shape[0], dtype=bool)
        else:
            self.active_mask = np.asarray(self.active_mask, dtype=bool)
            if self.active_mask.shape != (self.voltages.shape[0],):
                raise ValueError(
                    f"active_mask shape {self.active_mask.shape} does not match "
                    f"num_acquisitions ({self.voltages.shape[0]})."
                )

    @property
    def num_acquisitions(self) -> int:
        return int(self.voltages.shape[0])

    @property
    def num_active_acquisitions(self) -> int:
        assert self.active_mask is not None
        return int(np.count_nonzero(self.active_mask))

    @property
    def record_length(self) -> int:
        return int(self.voltages.shape[1])

    @property
    def active_indices(self) -> np.ndarray:
        assert self.active_mask is not None
        return np.flatnonzero(self.active_mask)

    @property
    def active_voltages(self) -> np.ndarray:
        assert self.active_mask is not None
        if bool(np.all(self.active_mask)):
            return self.voltages
        return self.voltages[self.active_mask]

    def with_mask(self, new_mask: np.ndarray, reason: str = "mask_updated") -> WaveformDataset:
        """Return a new dataset view with an updated boolean mask without copying voltages."""
        mask_array = np.asarray(new_mask, dtype=bool)
        if mask_array.shape != (self.num_acquisitions,):
            raise ValueError(
                f"Mask shape {mask_array.shape} does not match num_acquisitions ({self.num_acquisitions})."
            )
        return replace(
            self,
            active_mask=mask_array.copy(),
            processing_history=(*self.processing_history, reason),
        )

    def with_voltages(
        self,
        new_voltages: np.ndarray,
        reason: str,
        time_axis_s: np.ndarray | None = None,
        sample_interval_s: float | None = None,
        vertical_unit: str | None = None,
    ) -> WaveformDataset:
        """Return a new dataset with transformed voltages (and optionally updated time axis / dt / unit)."""
        updated_time = self.time_axis_s if time_axis_s is None else np.asarray(time_axis_s, dtype=np.float64)
        updated_voltages = np.asarray(new_voltages)
        if sample_interval_s is not None:
            dt_val = float(sample_interval_s)
        elif time_axis_s is not None and len(updated_time) >= 2:
            dt_val = float(np.median(np.diff(updated_time)))
        else:
            dt_val = self.metadata.sample_interval_s
        updated_metadata = replace(
            self.metadata,
            sample_interval_s=dt_val,
            record_length=int(updated_voltages.shape[1]),
            num_acquisitions=int(updated_voltages.shape[0]),
            time_start_s=float(updated_time[0]),
            time_stop_s=float(updated_time[-1] + dt_val),
            vertical_unit=vertical_unit if vertical_unit is not None else self.metadata.vertical_unit,
        )
        return replace(
            self,
            time_axis_s=updated_time,
            voltages=updated_voltages,
            metadata=updated_metadata,
            active_mask=self.active_mask.copy() if self.active_mask is not None else None,
            processing_history=(*self.processing_history, reason),
        )

    def materialize_active(self) -> WaveformDataset:
        """Create a compact dataset containing only currently active acquisitions."""
        active_v = self.active_voltages.copy()
        updated_metadata = replace(self.metadata, num_acquisitions=int(active_v.shape[0]))
        return replace(
            self,
            voltages=active_v,
            metadata=updated_metadata,
            active_mask=np.ones(active_v.shape[0], dtype=bool),
            processing_history=(*self.processing_history, "materialize_active"),
        )

    def slice_acquisitions(self, indices: np.ndarray | list[int] | slice) -> WaveformDataset:
        """Return a subset dataset for the requested acquisition indices."""
        sliced_voltages = self.voltages[indices]
        if sliced_voltages.ndim == 1:
            sliced_voltages = sliced_voltages[np.newaxis, :]
        assert self.active_mask is not None
        sliced_mask = np.atleast_1d(self.active_mask[indices])
        updated_metadata = replace(self.metadata, num_acquisitions=int(sliced_voltages.shape[0]))
        return replace(
            self,
            voltages=sliced_voltages,
            metadata=updated_metadata,
            active_mask=sliced_mask.astype(bool),
            processing_history=(*self.processing_history, "slice_acquisitions"),
        )


class RunCollection:
    """Ordered collection of named WaveformDataset objects for multi-run workflows."""

    def __init__(self, runs: dict[str, WaveformDataset] | list[WaveformDataset] | None = None) -> None:
        self._runs: dict[str, WaveformDataset] = {}
        if isinstance(runs, dict):
            for name, dataset in runs.items():
                self.add(dataset, name=name)
        elif isinstance(runs, list):
            for dataset in runs:
                self.add(dataset)

    def add(self, dataset: WaveformDataset, name: str | None = None) -> RunCollection:
        key = name or dataset.run_name
        if not key:
            raise ValueError("Run name must be a non-empty string.")
        stored = dataset if dataset.run_name == key else replace(dataset, run_name=key)
        self._runs[key] = stored
        return self

    @property
    def names(self) -> list[str]:
        return list(self._runs.keys())

    def __len__(self) -> int:
        return len(self._runs)

    def __iter__(self) -> Iterator[str]:
        return iter(self._runs)

    def __contains__(self, key: object) -> bool:
        return key in self._runs

    def __getitem__(self, key: str) -> WaveformDataset:
        return self._runs[key]

    def remove(self, name: str) -> WaveformDataset:
        """Remove and return a run by name."""
        return self._runs.pop(name)

    def items(self):
        return self._runs.items()

    def values(self):
        return self._runs.values()

    def apply(
        self,
        transform_fn: Callable[..., WaveformDataset],
        *args: Any,
        **kwargs: Any,
    ) -> RunCollection:
        """Apply any WaveformDataset -> WaveformDataset function uniformly across all runs."""
        transformed = {
            run_name: transform_fn(dataset, *args, **kwargs)
            for run_name, dataset in self._runs.items()
        }
        return RunCollection(transformed)

    def __repr__(self) -> str:
        summary = ", ".join(
            f"{name}({ds.num_active_acquisitions}/{ds.num_acquisitions})"
            for name, ds in self._runs.items()
        )
        return f"RunCollection([{summary}])"


def merge_datasets(
    datasets: Sequence[WaveformDataset] | RunCollection,
    run_name: str = "merged_run",
    *,
    active_only: bool = True,
    resample: str = "none",
    range_mode: str = "intersection",
    fill_value: float = 0.0,
) -> WaveformDataset:
    """Combine one or more WaveformDatasets into a single WaveformDataset.

    By default (``resample="none"``), all input datasets must share the same ``record_length``
    and compatible ``time_axis_s``. Set ``resample="coarsest"`` or ``resample="finest"`` to
    explicitly resample datasets with differing sampling rates or acquisition windows onto a
    common uniform grid (using ``range_mode="intersection"`` or ``"union"``) before merging.
    """
    ds_list = list(datasets.values()) if isinstance(datasets, RunCollection) else list(datasets)
    if not ds_list:
        raise ValueError("No datasets provided to merge_datasets.")

    cleaned_name = str(run_name or "").strip() or "merged_run"
    if resample not in ("none", "coarsest", "finest"):
        raise ValueError(f"Unknown resample mode '{resample}'. Expected 'none', 'coarsest', or 'finest'.")

    ref = ds_list[0]
    ref_len = ref.record_length
    ref_time = ref.time_axis_s
    needs_resample = any(
        ds.record_length != ref_len or not np.allclose(ref_time, ds.time_axis_s, rtol=1e-4, atol=1e-12)
        for ds in ds_list[1:]
    )

    resampled_note = ""
    if needs_resample:
        if resample == "none":
            for ds in ds_list[1:]:
                if ds.record_length != ref_len:
                    raise ValueError(
                        f"Cannot merge '{ds.run_name}' (record_length={ds.record_length}) with "
                        f"'{ref.run_name}' (record_length={ref_len}): record lengths must match. "
                        "Use resample='coarsest'/'finest' or standardize_run_grid first."
                    )
                if not np.allclose(ref_time, ds.time_axis_s, rtol=1e-4, atol=1e-12):
                    raise ValueError(
                        f"Cannot merge '{ds.run_name}' with '{ref.run_name}': time axes are not compatible. "
                        "Use resample='coarsest'/'finest' or standardize_run_grid first."
                    )
        else:
            from pulselab.processing.resampling import build_common_time_axis, normalize_vertical_scale, resample_dataset

            ds_list = [normalize_vertical_scale(ds, normalize_unit_to_volts=True) for ds in ds_list]
            common_t, common_dt = build_common_time_axis(
                ds_list,
                dt_mode=resample,  # type: ignore[arg-type]
                range_mode=range_mode,  # type: ignore[arg-type]
            )
            ds_list = [resample_dataset(ds, common_t, fill_value=fill_value) for ds in ds_list]
            ref = ds_list[0]
            ref_len = ref.record_length
            ref_time = ref.time_axis_s
            resampled_note = f", resample={resample} (dt={common_dt:.4g}s, range={range_mode})"

    if active_only:
        chunks = [ds.active_voltages for ds in ds_list]
        common_dtype = np.result_type(*(c.dtype for c in chunks))
        merged_voltages = np.concatenate([c.astype(common_dtype, copy=False) for c in chunks], axis=0)
        if merged_voltages.shape[0] == 0:
            raise ValueError("Cannot merge datasets: 0 active acquisitions across selected runs.")
        merged_mask = np.ones(merged_voltages.shape[0], dtype=bool)
    else:
        chunks = [ds.voltages for ds in ds_list]
        common_dtype = np.result_type(*(c.dtype for c in chunks))
        merged_voltages = np.concatenate([c.astype(common_dtype, copy=False) for c in chunks], axis=0)
        masks = [
            ds.active_mask if ds.active_mask is not None else np.ones(ds.num_acquisitions, dtype=bool)
            for ds in ds_list
        ]
        merged_mask = np.concatenate(masks, axis=0)

    seen_paths: list[Path] = []
    for ds in ds_list:
        for sp in ds.source_paths:
            if sp not in seen_paths:
                seen_paths.append(sp)

    merged_tags: dict[str, Any] = {"merged_from": [ds.run_name for ds in ds_list]}
    for k, v in ref.tags.items():
        if k != "merged_from" and all(ds.tags.get(k) == v for ds in ds_list[1:]):
            merged_tags[k] = v

    merged_meta = replace(
        ref.metadata,
        num_acquisitions=int(merged_voltages.shape[0]),
        record_length=int(ref_len),
        time_start_s=float(ref_time[0]),
        time_stop_s=float(ref_time[-1] + ref.metadata.sample_interval_s),
        source_format="merged" if len(ds_list) > 1 else ref.metadata.source_format,
    )

    src_labels = ", ".join(ds.run_name for ds in ds_list)
    return WaveformDataset(
        run_name=cleaned_name,
        time_axis_s=ref_time.copy(),
        voltages=merged_voltages,
        metadata=merged_meta,
        source_paths=tuple(seen_paths),
        active_mask=merged_mask,
        tags=merged_tags,
        processing_history=(f"merge_datasets([{src_labels}], active_only={active_only}{resampled_note})",),
    )
