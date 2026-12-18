"""Parser adapter for PulseLab binary .npz dataset cache archives."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from pulselab.io.base import BaseOscilloscopeParser
from pulselab.io.exporters import load_dataset_cache
from pulselab.models.dataset import WaveformDataset
from pulselab.models.metadata import AcquisitionMetadata


class PulseLabNpzParser(BaseOscilloscopeParser):
    """Adapter for PulseLab binary .npz cache files created by ``save_dataset_cache``."""

    format_name: str = "pulselab_npz"

    def can_parse(self, path: Path) -> bool:
        file_path = Path(path)
        if not file_path.is_file() or file_path.suffix.lower() != ".npz":
            return False
        try:
            with np.load(file_path, allow_pickle=False) as archive:
                return "metadata_json" in archive.files and "voltages" in archive.files
        except Exception:
            return False

    def read_metadata(self, path: Path) -> AcquisitionMetadata:
        file_path = Path(path)
        if not file_path.exists():
            raise FileNotFoundError(f"PulseLab cache file not found: {file_path}")
        with np.load(file_path, allow_pickle=False) as archive:
            meta_payload: dict[str, Any] = json.loads(str(archive["metadata_json"].item()))
        return AcquisitionMetadata(
            sample_interval_s=float(meta_payload["sample_interval_s"]),
            record_length=int(meta_payload["record_length"]),
            num_acquisitions=int(meta_payload["num_acquisitions"]),
            time_start_s=float(meta_payload["time_start_s"]),
            time_stop_s=float(meta_payload["time_stop_s"]),
            impedance_ohm=meta_payload.get("impedance_ohm"),
            vertical_unit=str(meta_payload.get("vertical_unit", "V")),
            horizontal_unit=str(meta_payload.get("horizontal_unit", "s")),
            channel_name=str(meta_payload.get("channel_name", "Ch1")),
            source_format=str(meta_payload.get("source_format", self.format_name)),
            raw_metadata=dict(meta_payload.get("raw_metadata", {})),
        )

    def load(
        self,
        path: Path,
        run_name: str | None = None,
        max_acquisitions: int | None = None,
        dtype: np.dtype | type = np.float32,
    ) -> WaveformDataset:
        dataset = load_dataset_cache(path)
        if max_acquisitions is not None and max_acquisitions < dataset.num_acquisitions:
            dataset = dataset.slice_acquisitions(slice(0, max_acquisitions))
        target_dtype = np.dtype(dtype)
        if dataset.voltages.dtype != target_dtype:
            dataset = replace(dataset, voltages=dataset.voltages.astype(target_dtype))
        if run_name is not None:
            dataset = replace(dataset, run_name=run_name)
        return dataset
