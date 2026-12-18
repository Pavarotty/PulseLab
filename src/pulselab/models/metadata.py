"""Normalized acquisition metadata independent of oscilloscope vendor."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class AcquisitionMetadata:
    """Physical and instrumental metadata describing a set of oscilloscope waveforms."""

    sample_interval_s: float
    record_length: int
    num_acquisitions: int
    time_start_s: float
    time_stop_s: float
    impedance_ohm: float | None = None
    vertical_unit: str = "V"
    horizontal_unit: str = "s"
    channel_name: str = "Ch1"
    source_format: str = "unknown"
    raw_metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.sample_interval_s <= 0:
            raise ValueError(f"sample_interval_s must be positive, got {self.sample_interval_s}")
        if self.record_length <= 0:
            raise ValueError(f"record_length must be positive, got {self.record_length}")
        if self.num_acquisitions < 0:
            raise ValueError(f"num_acquisitions must be non-negative, got {self.num_acquisitions}")

    @property
    def sampling_rate_hz(self) -> float:
        """Sampling frequency in Hz."""
        return 1.0 / self.sample_interval_s

    @property
    def duration_s(self) -> float:
        """Total acquisition window duration in seconds."""
        return self.record_length * self.sample_interval_s

    def summary_dict(self) -> dict[str, Any]:
        """Return a concise, human-readable summary dictionary."""
        return {
            "source_format": self.source_format,
            "channel_name": self.channel_name,
            "num_acquisitions": self.num_acquisitions,
            "record_length": self.record_length,
            "sample_interval_s": self.sample_interval_s,
            "sampling_rate_hz": self.sampling_rate_hz,
            "time_start_s": self.time_start_s,
            "time_stop_s": self.time_stop_s,
            "impedance_ohm": self.impedance_ohm,
            "vertical_unit": self.vertical_unit,
            "horizontal_unit": self.horizontal_unit,
        }
