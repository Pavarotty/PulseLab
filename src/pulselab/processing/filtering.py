"""Signal conditioning filters for WaveformDataset objects."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, savgol_filter, sosfiltfilt

from pulselab.models.dataset import WaveformDataset


def invert_polarity(dataset: WaveformDataset) -> WaveformDataset:
    """Invert waveform voltage polarity (V -> -V), useful for negative pulses."""
    return dataset.with_voltages(-dataset.voltages, reason="invert_polarity")


def apply_moving_average(dataset: WaveformDataset, window_samples: int) -> WaveformDataset:
    """Apply a centered moving-average filter along the time axis."""
    if window_samples < 1:
        raise ValueError(f"window_samples must be >= 1, got {window_samples}")
    if window_samples == 1:
        return dataset
    filtered = uniform_filter1d(dataset.voltages.astype(np.float64), size=window_samples, axis=1)
    return dataset.with_voltages(
        filtered.astype(dataset.voltages.dtype),
        reason=f"moving_average(window={window_samples})",
    )


def apply_lowpass_filter(
    dataset: WaveformDataset,
    cutoff_hz: float,
    order: int = 4,
) -> WaveformDataset:
    """Apply a zero-phase Butterworth low-pass filter along the time axis."""
    nyquist_hz = 0.5 * dataset.metadata.sampling_rate_hz
    if not (0.0 < cutoff_hz < nyquist_hz):
        raise ValueError(
            f"cutoff_hz ({cutoff_hz:.4g} Hz) must be strictly between 0 and Nyquist ({nyquist_hz:.4g} Hz)."
        )
    sos = butter(order, cutoff_hz / nyquist_hz, btype="lowpass", output="sos")
    filtered = sosfiltfilt(sos, dataset.voltages.astype(np.float64), axis=1)
    return dataset.with_voltages(
        filtered.astype(dataset.voltages.dtype),
        reason=f"lowpass_butterworth(cutoff={cutoff_hz:.4g}Hz, order={order})",
    )


def apply_savgol_filter(
    dataset: WaveformDataset,
    window_samples: int,
    polyorder: int = 3,
) -> WaveformDataset:
    """Apply a Savitzky-Golay smoothing filter along the time axis."""
    if window_samples % 2 == 0 or window_samples <= polyorder:
        raise ValueError(
            f"window_samples must be odd and > polyorder ({polyorder}), got {window_samples}."
        )
    filtered = savgol_filter(
        dataset.voltages.astype(np.float64),
        window_length=window_samples,
        polyorder=polyorder,
        axis=1,
    )
    return dataset.with_voltages(
        filtered.astype(dataset.voltages.dtype),
        reason=f"savgol_filter(window={window_samples}, polyorder={polyorder})",
    )
