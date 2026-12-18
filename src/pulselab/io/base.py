"""Abstract adapter interface for oscilloscope file parsers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from pulselab.models.dataset import WaveformDataset
from pulselab.models.metadata import AcquisitionMetadata


class BaseOscilloscopeParser(ABC):
    """Base interface implemented by every vendor-specific oscilloscope parser."""

    format_name: str = "base"

    @abstractmethod
    def can_parse(self, path: Path) -> bool:
        """Return True if this parser recognizes the given file or file pair."""

    @abstractmethod
    def read_metadata(self, path: Path) -> AcquisitionMetadata:
        """Read acquisition metadata quickly without loading the waveform samples."""

    @abstractmethod
    def load(
        self,
        path: Path,
        run_name: str | None = None,
        max_acquisitions: int | None = None,
        dtype: np.dtype | type = np.float32,
    ) -> WaveformDataset:
        """Load waveforms and metadata into a standardized WaveformDataset."""
