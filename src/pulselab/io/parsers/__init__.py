"""Built-in oscilloscope parser adapters."""

from pulselab.io.parsers.npz_cache import PulseLabNpzParser
from pulselab.io.parsers.rohde_schwarz import RohdeSchwarzCsvParser

__all__ = ["PulseLabNpzParser", "RohdeSchwarzCsvParser"]
