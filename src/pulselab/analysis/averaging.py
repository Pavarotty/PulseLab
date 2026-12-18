"""Waveform averaging across single or multiple runs."""

from __future__ import annotations

import numpy as np

from pulselab.models.dataset import RunCollection, WaveformDataset
from pulselab.models.results import AverageWaveform


def compute_average_waveform(
    dataset: WaveformDataset,
    mask: np.ndarray | None = None,
    alignment_method: str = "none",
) -> AverageWaveform:
    """Compute sample-wise mean, standard deviation, and SEM over selected waveforms."""
    effective_mask = dataset.active_mask if mask is None else np.asarray(mask, dtype=bool)
    assert effective_mask is not None
    if effective_mask.shape != (dataset.num_acquisitions,):
        raise ValueError(
            f"Mask shape {effective_mask.shape} does not match num_acquisitions ({dataset.num_acquisitions})."
        )

    selected = dataset.voltages[effective_mask].astype(np.float64, copy=False)
    num_waveforms = int(selected.shape[0])
    if num_waveforms == 0:
        raise ValueError(f"No active waveforms available to average for run '{dataset.run_name}'.")

    mean_v = np.mean(selected, axis=0)
    if num_waveforms > 1:
        std_v = np.std(selected, axis=0, ddof=1)
        sem_v = std_v / np.sqrt(num_waveforms)
    else:
        std_v = np.zeros_like(mean_v)
        sem_v = np.zeros_like(mean_v)

    return AverageWaveform(
        run_name=dataset.run_name,
        time_axis_s=dataset.time_axis_s.copy(),
        mean_voltage_v=mean_v,
        std_voltage_v=std_v,
        sem_voltage_v=sem_v,
        num_waveforms_averaged=num_waveforms,
        alignment_method=alignment_method,
        vertical_unit=dataset.metadata.vertical_unit,
    )


def compute_multi_run_average_waveforms(
    runs: RunCollection,
    masks: dict[str, np.ndarray] | None = None,
) -> dict[str, AverageWaveform]:
    """Compute AverageWaveform for every run in a RunCollection."""
    averages: dict[str, AverageWaveform] = {}
    for run_name, dataset in runs.items():
        run_mask = masks.get(run_name) if masks is not None else None
        averages[run_name] = compute_average_waveform(dataset, mask=run_mask)
    return averages
