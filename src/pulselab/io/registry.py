"""Factory and registry for extensible oscilloscope file parsers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from pulselab.io.base import BaseOscilloscopeParser
from pulselab.io.parsers.npz_cache import PulseLabNpzParser
from pulselab.io.parsers.rohde_schwarz import RohdeSchwarzCsvParser
from pulselab.models.dataset import RunCollection, WaveformDataset
from pulselab.models.metadata import AcquisitionMetadata


class ParserRegistry:
    """Registry that resolves the appropriate oscilloscope parser adapter."""

    _parsers: dict[str, type[BaseOscilloscopeParser]] = {}

    @classmethod
    def register(cls, parser_cls: type[BaseOscilloscopeParser]) -> type[BaseOscilloscopeParser]:
        if not issubclass(parser_cls, BaseOscilloscopeParser):
            raise TypeError(f"{parser_cls!r} must inherit from BaseOscilloscopeParser.")
        cls._parsers[parser_cls.format_name] = parser_cls
        return parser_cls

    @classmethod
    def available_formats(cls) -> list[str]:
        return list(cls._parsers.keys())

    @classmethod
    def get_parser(cls, format_name: str) -> BaseOscilloscopeParser:
        if format_name not in cls._parsers:
            available = ", ".join(cls.available_formats()) or "none"
            raise ValueError(f"Unknown format '{format_name}'. Registered formats: {available}")
        return cls._parsers[format_name]()

    @classmethod
    def detect_parser(cls, path: Path) -> BaseOscilloscopeParser:
        for parser_cls in cls._parsers.values():
            parser = parser_cls()
            if parser.can_parse(path):
                return parser
        available = ", ".join(cls.available_formats()) or "none"
        raise ValueError(
            f"Could not auto-detect oscilloscope format for '{path}'. "
            f"Registered formats: {available}"
        )


# Register built-in parsers
ParserRegistry.register(RohdeSchwarzCsvParser)
ParserRegistry.register(PulseLabNpzParser)


def inspect_metadata(path: str | Path, format_name: str = "auto") -> AcquisitionMetadata:
    """Read acquisition metadata quickly without loading the full waveform matrix."""
    file_path = Path(path)
    parser = (
        ParserRegistry.detect_parser(file_path)
        if format_name == "auto"
        else ParserRegistry.get_parser(format_name)
    )
    return parser.read_metadata(file_path)


def load_waveforms(
    path: str | Path,
    run_name: str | None = None,
    format_name: str = "auto",
    max_acquisitions: int | None = None,
    dtype: np.dtype | type = np.float32,
) -> WaveformDataset:
    """Load an oscilloscope waveform file into a standardized WaveformDataset."""
    file_path = Path(path)
    parser = (
        ParserRegistry.detect_parser(file_path)
        if format_name == "auto"
        else ParserRegistry.get_parser(format_name)
    )
    return parser.load(
        file_path,
        run_name=run_name,
        max_acquisitions=max_acquisitions,
        dtype=dtype,
    )


def load_multiple_runs(
    sources: Mapping[str, str | Path] | Sequence[str | Path],
    format_name: str = "auto",
    max_acquisitions: int | None = None,
    dtype: np.dtype | type = np.float32,
) -> RunCollection:
    """Load multiple oscilloscope runs into a RunCollection for comparative analysis."""
    collection = RunCollection()
    if isinstance(sources, Mapping):
        for run_name, source_path in sources.items():
            dataset = load_waveforms(
                source_path,
                run_name=run_name,
                format_name=format_name,
                max_acquisitions=max_acquisitions,
                dtype=dtype,
            )
            collection.add(dataset, name=run_name)
    else:
        for source_path in sources:
            dataset = load_waveforms(
                source_path,
                format_name=format_name,
                max_acquisitions=max_acquisitions,
                dtype=dtype,
            )
            collection.add(dataset)
    return collection


def discover_run_files(
    directory: str | Path,
    pattern: str = "*",
    recursive: bool = False,
) -> list[Path]:
    """Find loadable oscilloscope run files in a directory, skipping duplicate .Wfm.csv pairs."""
    root = Path(directory)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Directory not found: {root}")

    candidates = sorted(root.rglob(pattern) if recursive else root.glob(pattern))
    discovered: list[Path] = []
    for path in candidates:
        if not path.is_file():
            continue
        if path.name.lower().endswith(".wfm.csv"):
            continue
        for parser_cls in ParserRegistry._parsers.values():
            if parser_cls().can_parse(path):
                discovered.append(path)
                break
    return discovered


def load_folder(
    directory: str | Path,
    pattern: str = "*",
    recursive: bool = False,
    format_name: str = "auto",
    max_acquisitions: int | None = None,
    dtype: np.dtype | type = np.float32,
) -> RunCollection:
    """Load all recognized oscilloscope runs inside a folder into a RunCollection.

    Automatically skips paired ``.Wfm.csv`` data files so each Rohde & Schwarz
    measurement is loaded once under its header stem name (or relative stem if
    ``recursive=True``).
    """
    root = Path(directory)
    if format_name == "auto":
        files = discover_run_files(root, pattern=pattern, recursive=recursive)
    else:
        parser = ParserRegistry.get_parser(format_name)
        candidates = sorted(root.rglob(pattern) if recursive else root.glob(pattern))
        files = [
            p
            for p in candidates
            if p.is_file() and not p.name.lower().endswith(".wfm.csv") and parser.can_parse(p)
        ]

    if not files:
        raise FileNotFoundError(
            f"No loadable oscilloscope runs matching '{pattern}' were found in '{root}'."
        )

    sources: dict[str, Path] = {}
    for file_path in files:
        if recursive:
            rel = file_path.relative_to(root).with_suffix("")
            run_name = str(rel).replace("\\", "/")
        else:
            run_name = file_path.stem
        unique_name = run_name
        suffix = 2
        while unique_name in sources:
            unique_name = f"{run_name}_{suffix}"
            suffix += 1
        sources[unique_name] = file_path

    return load_multiple_runs(
        sources,
        format_name=format_name,
        max_acquisitions=max_acquisitions,
        dtype=dtype,
    )
