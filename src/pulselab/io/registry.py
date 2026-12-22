"""Factory and registry for extensible oscilloscope file parsers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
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
    if not file_path.exists():
        raise FileNotFoundError(f"Waveform file not found: '{file_path}'")
    if not file_path.is_file():
        raise FileNotFoundError(f"Expected a waveform file, but '{file_path}' is not a file.")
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
    if not file_path.exists():
        raise FileNotFoundError(f"Waveform file not found: '{file_path}'")
    if not file_path.is_file():
        raise FileNotFoundError(f"Expected a waveform file, but '{file_path}' is not a file.")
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


def _infer_clean_run_name(root: Path, file_path: Path, recursive: bool) -> str:
    """Derive a clean run name without duplicating ``folder/folder`` in one-folder-per-run layouts."""
    stem = file_path.stem
    if not recursive:
        return stem
    rel = file_path.relative_to(root)
    parts = list(rel.parts)
    if len(parts) == 1:
        return stem
    # Common lab layout: waveforms/<run_name>/<run_name>.csv -> keep clean "<run_name>"
    if len(parts) == 2 and parts[0] == stem:
        return stem
    # Nested folder where parent matches stem: .../group/<run_name>/<run_name>.csv -> group/<run_name>
    if parts[-2] == stem:
        return "/".join(parts[:-1])
    return str(rel.with_suffix("")).replace("\\", "/")


def _find_cached_npz(run_name: str, raw_path: Path, processed_dir: Path | None) -> Path | None:
    """Look for a pre-processed ``.npz`` cache file matching ``run_name`` before parsing raw CSV."""
    if processed_dir is None:
        return None
    if raw_path.suffix.lower() == ".npz":
        return None
    # Check flat processed_dir/<run_name>.npz and mirrored relative subpath
    flat_name = run_name.replace("/", "_")
    candidates = [
        processed_dir / f"{run_name}.npz",
        processed_dir / f"{flat_name}.npz",
        processed_dir / f"{raw_path.stem}.npz",
    ]
    for cand in candidates:
        if cand.exists() and cand.is_file():
            return cand
    return None


def discover_run_files(
    directory: str | Path,
    pattern: str = "*",
    recursive: bool = False,
    folder_layout: str = "auto",
) -> list[Path]:
    """Find loadable oscilloscope run files in a directory, skipping duplicate .Wfm.csv pairs.

    Args:
        directory: Root directory to inspect.
        pattern: Filename/run glob filter (e.g. ``"*"``, ``"*_SC*"``, ``"*241Am*"``).
        recursive: Legacy flag — when ``True`` and ``folder_layout == "auto"``, searches recursively.
        folder_layout: One of:
            - ``"auto"`` (default): checks immediate files first; if none are found, scans 1-level run subfolders
              (e.g. ``waveforms/<run>/<run>.csv``) automatically.
            - ``"flat"``: only files directly inside ``directory``.
            - ``"run_subfolders"``: files inside immediate child subdirectories (``<dir>/<run>/<file>``).
            - ``"recursive"``: arbitrary depth search via ``rglob``.
    """
    root = Path(directory)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Directory not found: {root}")

    effective_layout = "recursive" if (recursive and folder_layout == "auto") else folder_layout

    def _scan_paths(paths: list[Path]) -> list[Path]:
        found: list[Path] = []
        for path in sorted(paths):
            if not path.is_file():
                continue
            if path.name.lower().endswith(".wfm.csv"):
                continue
            for parser_cls in ParserRegistry._parsers.values():
                if parser_cls().can_parse(path):
                    found.append(path)
                    break
        return found

    if effective_layout == "flat":
        return _scan_paths(list(root.glob(pattern)))

    if effective_layout == "run_subfolders":
        sub_candidates: list[Path] = []
        for sub in sorted(root.iterdir()):
            if sub.is_dir() and not sub.name.startswith("."):
                sub_candidates.extend(sub.glob(pattern))
        return _scan_paths(sub_candidates)

    if effective_layout == "recursive":
        return _scan_paths(list(root.rglob(pattern)))

    # "auto": try flat first; if empty, seamlessly check 1-level run subfolders!
    flat_found = _scan_paths(list(root.glob(pattern)))
    if flat_found:
        return flat_found
    sub_candidates = []
    for sub in sorted(root.iterdir()):
        if sub.is_dir() and not sub.name.startswith("."):
            sub_candidates.extend(sub.glob(pattern))
    return _scan_paths(sub_candidates)


def load_folder(
    directory: str | Path,
    pattern: str = "*",
    recursive: bool = False,
    format_name: str = "auto",
    max_acquisitions: int | None = None,
    dtype: np.dtype | type = np.float32,
    folder_layout: str = "auto",
    processed_dir: str | Path | None = None,
) -> RunCollection:
    """Load all recognized oscilloscope runs inside a folder into a RunCollection.

    Supports both flat folders and one-subfolder-per-run hierarchies (e.g.
    ``waveforms/<run_name>/<run_name>.csv``) automatically when ``folder_layout="auto"``.
    When ``processed_dir`` is provided, any existing ``<run_name>.npz`` cache file found
    there is loaded automatically instead of re-parsing heavy raw CSV files.
    """
    root = Path(directory)
    proc_root = Path(processed_dir).expanduser() if processed_dir else None
    effective_layout = "recursive" if (recursive and folder_layout == "auto") else folder_layout

    if format_name == "auto":
        files = discover_run_files(root, pattern=pattern, recursive=recursive, folder_layout=folder_layout)
    else:
        parser = ParserRegistry.get_parser(format_name)
        all_files = discover_run_files(root, pattern=pattern, recursive=recursive, folder_layout=folder_layout)
        files = [p for p in all_files if parser.can_parse(p)]

    if not files:
        raise FileNotFoundError(
            f"No loadable oscilloscope runs matching '{pattern}' were found in '{root}'."
        )

    is_nested = effective_layout != "flat" and any(p.parent != root for p in files)
    sources: dict[str, Path] = {}
    raw_sources: dict[str, Path] = {}
    for file_path in files:
        run_name = _infer_clean_run_name(root, file_path, recursive=is_nested)
        unique_name = run_name
        suffix = 2
        while unique_name in sources:
            unique_name = f"{run_name}_{suffix}"
            suffix += 1
        cached = _find_cached_npz(unique_name, file_path, proc_root)
        sources[unique_name] = cached if cached is not None else file_path
        raw_sources[unique_name] = file_path

    # Always auto-detect format per source when a .npz cache hit replaces a raw CSV
    collection = RunCollection()
    for run_name, source_path in sources.items():
        use_fmt = "auto" if source_path.suffix.lower() == ".npz" else format_name
        dataset = load_waveforms(
            source_path,
            run_name=run_name,
            format_name=use_fmt,
            max_acquisitions=max_acquisitions,
            dtype=dtype,
        )
        raw_path = raw_sources[run_name]
        if raw_path != source_path:
            new_raw_meta = dict(dataset.metadata.raw_metadata)
            new_raw_meta["raw_source_path"] = str(raw_path)
            dataset = replace(dataset, metadata=replace(dataset.metadata, raw_metadata=new_raw_meta))
        collection.add(dataset, name=run_name)
    return collection
