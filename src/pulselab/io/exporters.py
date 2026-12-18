"""Export helpers for processed datasets, features, average waveforms and figures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from pulselab.models.dataset import WaveformDataset
from pulselab.models.features import FeatureCollection, PulseFeatures
from pulselab.models.metadata import AcquisitionMetadata
from pulselab.models.results import AverageWaveform


def save_dataset_cache(dataset: WaveformDataset, output_path: str | Path) -> Path:
    """Save a WaveformDataset into a fast binary .npz archive for instant reloading."""
    path = Path(output_path)
    if path.suffix.lower() != ".npz":
        path = path.with_suffix(".npz")
    path.parent.mkdir(parents=True, exist_ok=True)

    meta_payload = {
        "run_name": dataset.run_name,
        "sample_interval_s": dataset.metadata.sample_interval_s,
        "record_length": dataset.metadata.record_length,
        "num_acquisitions": dataset.metadata.num_acquisitions,
        "time_start_s": dataset.metadata.time_start_s,
        "time_stop_s": dataset.metadata.time_stop_s,
        "impedance_ohm": dataset.metadata.impedance_ohm,
        "vertical_unit": dataset.metadata.vertical_unit,
        "horizontal_unit": dataset.metadata.horizontal_unit,
        "channel_name": dataset.metadata.channel_name,
        "source_format": dataset.metadata.source_format,
        "raw_metadata": dataset.metadata.raw_metadata,
        "tags": dataset.tags,
        "processing_history": list(dataset.processing_history),
    }

    np.savez_compressed(
        path,
        time_axis_s=dataset.time_axis_s,
        voltages=dataset.voltages,
        active_mask=dataset.active_mask,
        metadata_json=np.array(json.dumps(meta_payload)),
    )
    return path


def load_dataset_cache(cache_path: str | Path) -> WaveformDataset:
    """Reload a WaveformDataset previously saved with save_dataset_cache."""
    path = Path(cache_path)
    with np.load(path, allow_pickle=False) as archive:
        meta_payload: dict[str, Any] = json.loads(str(archive["metadata_json"].item()))
        metadata = AcquisitionMetadata(
            sample_interval_s=float(meta_payload["sample_interval_s"]),
            record_length=int(meta_payload["record_length"]),
            num_acquisitions=int(meta_payload["num_acquisitions"]),
            time_start_s=float(meta_payload["time_start_s"]),
            time_stop_s=float(meta_payload["time_stop_s"]),
            impedance_ohm=meta_payload.get("impedance_ohm"),
            vertical_unit=str(meta_payload.get("vertical_unit", "V")),
            horizontal_unit=str(meta_payload.get("horizontal_unit", "s")),
            channel_name=str(meta_payload.get("channel_name", "Ch1")),
            source_format=str(meta_payload.get("source_format", "pulselab_npz")),
            raw_metadata=dict(meta_payload.get("raw_metadata", {})),
        )
        return WaveformDataset(
            run_name=str(meta_payload["run_name"]),
            time_axis_s=archive["time_axis_s"],
            voltages=archive["voltages"],
            metadata=metadata,
            source_paths=(path,),
            active_mask=archive["active_mask"],
            tags=dict(meta_payload.get("tags", {})),
            processing_history=tuple(meta_payload.get("processing_history", [])),
        )


def export_features_csv(
    features: PulseFeatures | FeatureCollection,
    output_path: str | Path,
    active_only: bool = True,
) -> Path:
    """Export single-run or multi-run extracted features to CSV."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(features, FeatureCollection):
        df = features.to_long_dataframe(active_only=active_only)
    else:
        df = features.active_table if active_only else features.table
    df.to_csv(path, index=False)
    return path


def export_average_waveform_csv(
    average_waveform: AverageWaveform,
    output_path: str | Path,
) -> Path:
    """Export an AverageWaveform (time, mean, std, sem) to CSV."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(
        {
            "time_s": average_waveform.time_axis_s,
            "mean_voltage_v": average_waveform.mean_voltage_v,
            "std_voltage_v": average_waveform.std_voltage_v,
            "sem_voltage_v": average_waveform.sem_voltage_v,
        }
    )
    df.to_csv(path, index=False)
    return path


def export_figure(
    figure: go.Figure,
    output_path: str | Path,
    width: int | None = None,
    height: int | None = None,
    scale: float = 2.0,
) -> Path:
    """Export a Plotly figure to .html, .json, .png, .svg, or .pdf based on file extension."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower()

    if ext == ".html":
        figure.write_html(str(path), include_plotlyjs="cdn")
    elif ext == ".json":
        path.write_text(figure.to_json(), encoding="utf-8")
    elif ext in {".png", ".svg", ".pdf", ".jpeg", ".jpg", ".webp"}:
        figure.write_image(str(path), width=width, height=height, scale=scale)
    else:
        raise ValueError(
            f"Unsupported figure export format '{ext}'. Use .html, .json, .png, .svg, or .pdf."
        )
    return path
