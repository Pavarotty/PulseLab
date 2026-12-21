"""Tests for Rohde & Schwarz CSV + .Wfm.csv parser, registry, and NPZ caching."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import pulselab as pl

SAMPLE_RS_HEADER = """CPgReferenceCurveAttributes:SourceType:Source:
Resolution:8e-10:
RecordLength:{record_length}:
HWRecordLength:{record_length}:
TriggerOffset:0:
BaseUnit:V:
Impedance:50:
XStart:-1.456e-07:
XStop:{x_stop}:
SignalResolution:8e-10:
Source:Ch1:
MultiChannelExport:Off:
MultiChannelVerticalScale:4:0:0:0:0:
FirmwareVersion:4.75.1.0:
SignalFormat:FLOAT:
NumberOfAcquisitions:{num_acquisitions}:
TimestampState:Off:
Timestamp:8:49 5,746.577.362 s:
XAxisMode:Linear:
"""


def _write_rs_pair(
    directory: Path,
    stem: str,
    waveforms: np.ndarray,
    declared_acquisitions: int | None = None,
    trailing_garbage: str = "",
) -> tuple[Path, Path]:
    num_acq, rec_len = waveforms.shape
    x_stop = -1.456e-07 + rec_len * 8e-10
    header_path = directory / f"{stem}.csv"
    wfm_path = directory / f"{stem}.Wfm.csv"

    header_path.write_text(
        SAMPLE_RS_HEADER.format(
            record_length=rec_len,
            x_stop=x_stop,
            num_acquisitions=declared_acquisitions if declared_acquisitions is not None else num_acq,
        ),
        encoding="utf-8",
    )

    lines = [f"{val:.8g}" for val in waveforms.ravel()]
    if trailing_garbage:
        lines.append(trailing_garbage)
    wfm_path.write_text("\r\n".join(lines) + "\r\n", encoding="utf-8")
    return header_path, wfm_path


def test_rohde_schwarz_metadata_and_load(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    expected = rng.normal(0.0, 0.001, size=(5, 40)).astype(np.float32)
    header_path, wfm_path = _write_rs_pair(tmp_path, "CTC_50.1V_802Ohm_Na", expected)

    meta = pl.inspect_metadata(header_path)
    assert meta.source_format == "rohde_schwarz_csv"
    assert meta.record_length == 40
    assert meta.num_acquisitions == 5
    assert np.isclose(meta.sample_interval_s, 8e-10)
    assert np.isclose(meta.impedance_ohm or 0.0, 50.0)
    assert meta.raw_metadata["Timestamp"] == "8:49 5,746.577.362 s"
    assert meta.raw_metadata["MultiChannelVerticalScale"] == ["4", "0", "0", "0", "0"]

    # Loading via either header or .Wfm.csv works seamlessly
    ds_from_header = pl.load_waveforms(header_path)
    ds_from_wfm = pl.load_waveforms(wfm_path)
    assert ds_from_header.run_name == "CTC_50.1V_802Ohm_Na"
    assert ds_from_header.voltages.shape == (5, 40)
    assert np.allclose(ds_from_header.voltages, expected, rtol=1e-5, atol=1e-6)
    assert np.allclose(ds_from_wfm.voltages, expected, rtol=1e-5, atol=1e-6)
    assert np.isclose(ds_from_header.time_axis_s[0], -1.456e-07)
    assert np.isclose(ds_from_header.time_axis_s[1] - ds_from_header.time_axis_s[0], 8e-10)


def test_rohde_schwarz_partial_file_warns_and_loads_complete_acquisitions(tmp_path: Path) -> None:
    waveforms = np.ones((3, 20), dtype=np.float32) * 0.005
    header_path, _ = _write_rs_pair(
        tmp_path,
        "partial_run",
        waveforms,
        declared_acquisitions=10,
        trailing_garbage="... tagliato per brevita",
    )

    with pytest.warns(UserWarning, match="complete acquisitions"):
        ds = pl.load_waveforms(header_path)

    assert ds.num_acquisitions == 3
    assert ds.metadata.raw_metadata["DeclaredNumberOfAcquisitions"] == 10


def test_dataset_cache_roundtrip(tmp_path: Path) -> None:
    waveforms = np.linspace(0.0, 1.0, 60, dtype=np.float32).reshape(3, 20)
    header_path, _ = _write_rs_pair(tmp_path, "cache_test", waveforms)
    ds = pl.load_waveforms(header_path)

    cache_path = pl.save_dataset_cache(ds, tmp_path / "cached_dataset.npz")
    reloaded = pl.load_dataset_cache(cache_path)

    assert reloaded.run_name == ds.run_name
    assert np.allclose(reloaded.voltages, ds.voltages)
    assert np.allclose(reloaded.time_axis_s, ds.time_axis_s)
    assert reloaded.metadata.impedance_ohm == ds.metadata.impedance_ohm

    # Also verify unified load_waveforms & inspect_metadata work directly on .npz caches
    meta = pl.inspect_metadata(cache_path)
    assert meta.num_acquisitions == 3
    loaded_via_registry = pl.load_waveforms(cache_path, max_acquisitions=2, run_name="custom_cache")
    assert loaded_via_registry.run_name == "custom_cache"
    assert loaded_via_registry.num_acquisitions == 2


def test_discover_and_load_folder_skips_wfm_duplicates(tmp_path: Path) -> None:
    w1 = np.ones((4, 20), dtype=np.float32) * 0.01
    w2 = np.ones((6, 20), dtype=np.float32) * 0.02
    _write_rs_pair(tmp_path, "run_50V", w1)
    _write_rs_pair(tmp_path, "run_52V", w2)
    (tmp_path / "notes.txt").write_text("not a waveform", encoding="utf-8")

    discovered = pl.discover_run_files(tmp_path)
    assert [p.name for p in discovered] == ["run_50V.csv", "run_52V.csv"]

    runs = pl.load_folder(tmp_path, max_acquisitions=3)
    assert runs.names == ["run_50V", "run_52V"]
    assert "run_50V" in runs
    assert runs["run_50V"].num_acquisitions == 3
    assert runs["run_52V"].num_acquisitions == 3

    removed = runs.remove("run_50V")
    assert removed.run_name == "run_50V"
    assert "run_50V" not in runs


def test_rohde_schwarz_header_with_empty_value_key_loads_cleanly(tmp_path: Path) -> None:
    waveforms = np.ones((2, 20), dtype=np.float32) * 0.01
    header_path, _ = _write_rs_pair(tmp_path, "empty_val_run", waveforms)
    # Append empty-value header lines (single trailing colon) past line 25
    with header_path.open("a", encoding="utf-8") as handle:
        handle.write("Comment:\nLabel:\n:\n")

    assert pl.discover_run_files(tmp_path) == [header_path]
    runs = pl.load_folder(tmp_path)
    assert runs.names == ["empty_val_run"]
    assert runs["empty_val_run"].metadata.raw_metadata["Comment"] == ""
    assert runs["empty_val_run"].metadata.raw_metadata["Label"] == ""
