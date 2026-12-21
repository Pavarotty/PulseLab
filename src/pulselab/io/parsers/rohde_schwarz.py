"""Parser adapter for Rohde & Schwarz oscilloscope CSV metadata + .Wfm.csv exports."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pulselab.io.base import BaseOscilloscopeParser
from pulselab.models.dataset import WaveformDataset
from pulselab.models.metadata import AcquisitionMetadata


def _strip_wfm_suffix(path: Path) -> Path:
    """Resolve the paired header .csv path from either <stem>.csv or <stem>.Wfm.csv."""
    name = path.name
    lower_name = name.lower()
    if lower_name.endswith(".wfm.csv"):
        header_name = name[:-8] + ".csv"
        return path.with_name(header_name)
    return path


def _resolve_pair(path: Path) -> tuple[Path, Path]:
    """Return (header_csv_path, waveform_csv_path) for a Rohde & Schwarz export pair."""
    header_path = _strip_wfm_suffix(path)
    stem = header_path.stem
    candidates = [
        header_path.with_name(f"{stem}.Wfm.csv"),
        header_path.with_name(f"{stem}.wfm.csv"),
    ]
    if path.name.lower().endswith(".wfm.csv"):
        wfm_path = path
    else:
        wfm_path = next((candidate for candidate in candidates if candidate.exists()), candidates[0])
    return header_path, wfm_path


def _parse_header_line(raw_line: str) -> tuple[str, str] | None:
    """Parse one Rohde & Schwarz colon-delimited header line.

    Handles edge cases observed in real exports:
    - Trailing colon: ``Resolution:8e-10:`` -> ``("Resolution", "8e-10")``
    - Embedded colons in timestamps: ``Timestamp:8:49 5,746.577.362 s:``
    - Nested key prefix: ``CPgReferenceCurveAttributes:SourceType:Source:``
    - Multi-channel vectors: ``MultiChannelVerticalScale:4:0:0:0:0:``
    """
    line = raw_line.strip()
    if not line or ":" not in line:
        return None
    if line.endswith(":"):
        line = line[:-1]
    if not line:
        return None
    if ":" not in line:
        return line.strip(), ""

    if line.startswith("CPgReferenceCurveAttributes:"):
        parts = line.split(":", 2)
        if len(parts) == 3:
            return f"{parts[0]}:{parts[1]}", parts[2]

    key, value = line.split(":", 1)
    return key.strip(), value.strip()


def _parse_optional_float(raw: dict[str, Any], *keys: str, default: float | None = None) -> float | None:
    for key in keys:
        val = raw.get(key)
        if val is not None and val != "":
            try:
                return float(val)
            except ValueError:
                continue
    return default


def _parse_optional_int(raw: dict[str, Any], *keys: str, default: int | None = None) -> int | None:
    for key in keys:
        val = raw.get(key)
        if val is not None and val != "":
            try:
                return int(float(val))
            except ValueError:
                continue
    return default


def _read_waveform_column(
    wfm_path: Path,
    max_samples: int | None,
    dtype: np.dtype | type,
) -> np.ndarray:
    """Load single-column float values from a .Wfm.csv file efficiently.

    Uses pandas C-engine for fast parsing of tens of millions of rows, with a
    resilient fallback if a truncated file contains trailing non-numeric text.
    """
    target_dtype = np.dtype(dtype)
    try:
        frame = pd.read_csv(
            wfm_path,
            header=None,
            usecols=[0],
            dtype=target_dtype,
            nrows=max_samples,
            engine="c",
            memory_map=False,
        )
        return frame.iloc[:, 0].to_numpy(dtype=target_dtype, copy=False)
    except ValueError:
        values: list[float] = []
        with wfm_path.open("r", encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                if max_samples is not None and len(values) >= max_samples:
                    break
                token = line.strip().split(",")[0].strip()
                if not token:
                    continue
                try:
                    values.append(float(token))
                except ValueError:
                    break
        return np.asarray(values, dtype=target_dtype)


class RohdeSchwarzCsvParser(BaseOscilloscopeParser):
    """Adapter for Rohde & Schwarz oscilloscope exports (<name>.csv + <name>.Wfm.csv)."""

    format_name: str = "rohde_schwarz_csv"

    def can_parse(self, path: Path) -> bool:
        path = Path(path)
        header_path, _ = _resolve_pair(path)
        if not header_path.exists() or not header_path.is_file():
            return False
        try:
            with header_path.open("r", encoding="utf-8", errors="ignore") as handle:
                head_lines = [handle.readline() for _ in range(25)]
        except OSError:
            return False

        keys_found = set()
        for line in head_lines:
            parsed = _parse_header_line(line)
            if parsed is not None:
                keys_found.add(parsed[0])

        required_markers = {"Resolution", "RecordLength", "XStart"}
        return required_markers.issubset(keys_found)

    def read_metadata(self, path: Path) -> AcquisitionMetadata:
        header_path, _ = _resolve_pair(Path(path))
        if not header_path.exists():
            raise FileNotFoundError(f"Rohde & Schwarz header file not found: {header_path}")

        raw_metadata: dict[str, Any] = {}
        with header_path.open("r", encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                parsed = _parse_header_line(line)
                if parsed is None:
                    continue
                key, value = parsed
                if key.startswith("MultiChannel") and ":" in value:
                    raw_metadata[key] = value.split(":")
                else:
                    raw_metadata[key] = value

        resolution = _parse_optional_float(raw_metadata, "Resolution", "SignalResolution")
        record_length = _parse_optional_int(
            raw_metadata, "RecordLength", "SignalRecordLength", "HWRecordLength"
        )
        num_acquisitions = _parse_optional_int(raw_metadata, "NumberOfAcquisitions", default=1)
        x_start = _parse_optional_float(raw_metadata, "XStart", "HardwareXStart", default=0.0)
        x_stop = _parse_optional_float(raw_metadata, "XStop", "HardwareXStop")

        if resolution is None or record_length is None:
            raise ValueError(
                f"Header file '{header_path}' is missing mandatory fields "
                "'Resolution' or 'RecordLength'."
            )

        assert x_start is not None
        assert num_acquisitions is not None
        if x_stop is None:
            x_stop = x_start + record_length * resolution

        impedance = _parse_optional_float(raw_metadata, "Impedance")
        vertical_unit = str(raw_metadata.get("BaseUnit") or raw_metadata.get("ViewUnit") or "V")
        channel_name = str(raw_metadata.get("Source") or "Ch1")

        return AcquisitionMetadata(
            sample_interval_s=resolution,
            record_length=record_length,
            num_acquisitions=num_acquisitions,
            time_start_s=x_start,
            time_stop_s=x_stop,
            impedance_ohm=impedance,
            vertical_unit=vertical_unit,
            horizontal_unit="s",
            channel_name=channel_name,
            source_format=self.format_name,
            raw_metadata=raw_metadata,
        )

    def load(
        self,
        path: Path,
        run_name: str | None = None,
        max_acquisitions: int | None = None,
        dtype: np.dtype | type = np.float32,
    ) -> WaveformDataset:
        header_path, wfm_path = _resolve_pair(Path(path))
        metadata = self.read_metadata(header_path)

        if not wfm_path.exists():
            raise FileNotFoundError(
                f"Rohde & Schwarz waveform data file not found: {wfm_path} "
                f"(expected alongside {header_path.name})."
            )

        multi_channel = str(metadata.raw_metadata.get("MultiChannelExport", "Off")).lower() == "on"
        if multi_channel:
            warnings.warn(
                "MultiChannelExport is 'On'; currently loading channel 0 column only.",
                UserWarning,
                stacklevel=2,
            )

        expected_acquisitions = metadata.num_acquisitions
        target_acquisitions = (
            min(expected_acquisitions, max_acquisitions)
            if max_acquisitions is not None
            else expected_acquisitions
        )
        max_samples = target_acquisitions * metadata.record_length

        flat_samples = _read_waveform_column(wfm_path, max_samples=max_samples, dtype=dtype)
        complete_acquisitions = len(flat_samples) // metadata.record_length
        remainder = len(flat_samples) % metadata.record_length

        if complete_acquisitions == 0:
            raise ValueError(
                f"Waveform file '{wfm_path}' contains only {len(flat_samples)} samples, "
                f"fewer than one full acquisition (RecordLength={metadata.record_length})."
            )

        if complete_acquisitions < target_acquisitions or remainder > 0:
            warnings.warn(
                f"Loaded {complete_acquisitions} complete acquisitions from '{wfm_path.name}' "
                f"(header declared {expected_acquisitions}; dropped {remainder} trailing samples).",
                UserWarning,
                stacklevel=2,
            )

        usable_samples = complete_acquisitions * metadata.record_length
        voltages = flat_samples[:usable_samples].reshape(complete_acquisitions, metadata.record_length)

        time_axis_s = (
            metadata.time_start_s
            + np.arange(metadata.record_length, dtype=np.float64) * metadata.sample_interval_s
        )

        adjusted_raw = dict(metadata.raw_metadata)
        adjusted_raw["DeclaredNumberOfAcquisitions"] = expected_acquisitions
        final_metadata = AcquisitionMetadata(
            sample_interval_s=metadata.sample_interval_s,
            record_length=metadata.record_length,
            num_acquisitions=complete_acquisitions,
            time_start_s=metadata.time_start_s,
            time_stop_s=metadata.time_stop_s,
            impedance_ohm=metadata.impedance_ohm,
            vertical_unit=metadata.vertical_unit,
            horizontal_unit=metadata.horizontal_unit,
            channel_name=metadata.channel_name,
            source_format=self.format_name,
            raw_metadata=adjusted_raw,
        )

        resolved_run_name = run_name or header_path.stem
        return WaveformDataset(
            run_name=resolved_run_name,
            time_axis_s=time_axis_s,
            voltages=voltages,
            metadata=final_metadata,
            source_paths=(header_path, wfm_path),
            processing_history=(f"loaded:{self.format_name}",),
        )
