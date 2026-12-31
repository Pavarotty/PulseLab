"""Compact, notebook-like `.pulselab` project save/load serialization for PulseLab Studio.

Design goals:
- Single portable `.pulselab` file (gzip-compressed UTF-8 JSON; uncompressed JSON also readable).
- Preserves complete multi-tab workspace state: tabs, block order/params/scopes/pinning,
  data manifest (folder, layout, cache dir, loaded run records), and full Run Metadata.
- Optionally embeds lightweight, interactive Plotly figure & table previews (smart trace decimation
  + 6-sig-fig float rounding + gzip compression -> typically 30-250 KB even for multi-tab workspaces,
  NEVER embedding heavy raw waveform arrays!).
- On reopen, previews render immediately like a saved notebook while notifying the user that
  re-importing the underlying data is required to edit/recompute (with one-click Re-import Original Data).
"""

from __future__ import annotations

import copy
import datetime
import gzip
import json
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go

from pulselab_studio.models import (
    BLOCK_CATALOG,
    AnalysisTab,
    BlockExecutionResult,
    PipelineBlock,
    RunLoadRecord,
    StudioSession,
    TabVariable,
)
from pulselab_studio.pipeline import ensure_variable_table, execute_tab_pipeline

PROJECT_MAGIC = "pulselab-studio-project"
PROJECT_SCHEMA_VERSION = 1

_ID_NUM_RE = re.compile(r"(\d+)$")


# ---------------------------------------------------------------------------
# Compact JSON & Smart Plotly Preview Decimation
# ---------------------------------------------------------------------------


def _json_safe(obj: Any, sig_figs: int | None = None) -> Any:
    """Recursively convert numpy/pandas/Path objects into pure JSON-serializable primitives."""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        if not math.isfinite(f):
            return None
        if sig_figs is not None and f != 0.0:
            return float(f"{f:.{sig_figs}g}")
        return f
    if isinstance(obj, str):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist(), sig_figs=sig_figs)
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v, sig_figs=sig_figs) for v in obj]
    if isinstance(obj, dict):
        return {str(k): _json_safe(v, sig_figs=sig_figs) for k, v in obj.items()}
    return str(obj)


def _decimate_trace_dict(trace: dict[str, Any], max_points: int = 1500) -> dict[str, Any]:
    """Keep Plotly preview traces crisp while preventing huge raw scatter/waveform arrays from bloating files."""
    out = dict(trace)
    ttype = str(out.get("type") or "scatter").lower()
    cap = 3000 if ttype in ("histogram2d", "histogram2dcontour") else max_points

    x_raw = out.get("x")
    y_raw = out.get("y")
    x_list = x_raw.tolist() if isinstance(x_raw, np.ndarray) else (list(x_raw) if isinstance(x_raw, (list, tuple)) else None)
    y_list = y_raw.tolist() if isinstance(y_raw, np.ndarray) else (list(y_raw) if isinstance(y_raw, (list, tuple)) else None)

    n_x = len(x_list) if x_list is not None else 0
    n_y = len(y_list) if y_list is not None else 0
    n_pts = max(n_x, n_y)

    if n_pts > cap and (x_list is not None or y_list is not None):
        step = max(1, math.ceil(n_pts / cap))
        indices = list(range(0, n_pts, step))
        if indices[-1] != n_pts - 1:
            indices.append(n_pts - 1)

        if x_list is not None and len(x_list) == n_pts:
            out["x"] = [x_list[i] for i in indices]
        if y_list is not None and len(y_list) == n_pts:
            out["y"] = [y_list[i] for i in indices]

        # Keep parallel per-point arrays aligned
        for pkey in ("text", "hovertext", "customdata", "width"):
            pval = out.get(pkey)
            if isinstance(pval, np.ndarray):
                pval = pval.tolist()
            if isinstance(pval, list) and len(pval) == n_pts:
                out[pkey] = [pval[i] for i in indices]

        if isinstance(out.get("error_y"), dict):
            ey = dict(out["error_y"])
            earr = ey.get("array")
            if isinstance(earr, np.ndarray):
                earr = earr.tolist()
            if isinstance(earr, list) and len(earr) == n_pts:
                ey["array"] = [earr[i] for i in indices]
            out["error_y"] = ey

        if isinstance(out.get("marker"), dict):
            mk = dict(out["marker"])
            mcol = mk.get("color")
            if isinstance(mcol, np.ndarray):
                mcol = mcol.tolist()
            if isinstance(mcol, list) and len(mcol) == n_pts:
                mk["color"] = [mcol[i] for i in indices]
            out["marker"] = mk

    return _json_safe(out, sig_figs=6)


def decimate_figure_for_preview(fig: go.Figure | None, max_points_per_trace: int = 1500) -> dict[str, Any] | None:
    """Serialize a Plotly Figure into a lightweight interactive preview dict."""
    if fig is None:
        return None
    raw = fig.to_plotly_json()
    traces = [_decimate_trace_dict(tr, max_points=max_points_per_trace) for tr in (raw.get("data") or [])]
    layout = dict(raw.get("layout") or {})
    layout.pop("uirevision", None)
    layout.pop("selections", None)
    return {
        "data": traces,
        "layout": _json_safe(layout, sig_figs=6),
    }


def _safe_result_metadata(meta: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(meta, dict):
        return {}
    allowed_keys = {
        "output_mode",
        "source_vars",
        "input_kind",
        "run_name",
        "time_unit",
        "x_column",
        "y_column",
        "column_labels",
        "matched_names",
        "excluded_names",
        "merged_run_name",
        "source_runs",
        "npz_path",
    }
    return {k: _json_safe(v) for k, v in meta.items() if k in allowed_keys}


def _extract_id_num(identifier: str) -> int:
    m = _ID_NUM_RE.search(str(identifier or ""))
    return int(m.group(1)) if m else 0


# ---------------------------------------------------------------------------
# Serialization (StudioSession -> `.pulselab` bytes / file)
# ---------------------------------------------------------------------------


def build_project_payload(
    session: StudioSession,
    title: str | None = None,
    include_previews: bool = True,
    max_points_per_trace: int = 1500,
    saved_path: str | None = None,
) -> dict[str, Any]:
    """Assemble the complete JSON-serializable `.pulselab` project dictionary."""
    proj_title = str(title or session.restored_project_title or "PulseLab Analysis").strip() or "PulseLab Analysis"

    # Build data manifest (paths, load caps, and full Run Metadata)
    run_records_payload: list[dict[str, Any]] = []
    seen_runs: set[str] = set()
    for rn, rec in session.run_records.items():
        run_records_payload.append(
            {
                "run_name": rec.run_name,
                "filename": rec.filename,
                "source_path": rec.source_path,
                "format_name": rec.format_name,
                "max_acquisitions": rec.max_acquisitions,
            }
        )
        seen_runs.add(rn)
    for rn in session.raw_runs.names:
        if rn not in seen_runs:
            ds = session.raw_runs[rn]
            src_path = str(ds.source_paths[0]) if ds.source_paths else ""
            run_records_payload.append(
                {
                    "run_name": rn,
                    "filename": ds.source_paths[0].name if ds.source_paths else f"{rn}.csv",
                    "source_path": src_path,
                    "format_name": ds.metadata.source_format,
                    "max_acquisitions": None,
                }
            )

    overlays_payload: list[dict[str, Any]] = []
    for (tid, bid), (ocols, omap) in session.compute_meta_overlays.items():
        overlays_payload.append(
            {
                "tab_id": tid,
                "block_id": bid,
                "columns": list(ocols),
                "values_by_run": _json_safe(omap),
            }
        )

    tabs_payload: list[dict[str, Any]] = []
    for tid in session.tab_order:
        tab = session.tabs.get(tid)
        if tab is None:
            continue
        blocks_payload: list[dict[str, Any]] = []
        for blk in tab.blocks:
            blocks_payload.append(
                {
                    "block_id": blk.block_id,
                    "block_type": blk.block_type,
                    "label": blk.label,
                    "enabled": bool(blk.enabled),
                    "comment": blk.comment,
                    "params": _json_safe(blk.params),
                    "input_var": blk.input_var,
                    "output_var": blk.output_var,
                    "pin_output": bool(blk.pin_output),
                    "scope_mode": blk.scope_mode,
                    "target_runs": list(blk.target_runs),
                    "picker_run": blk.picker_run,
                    "collapsed": bool(blk.collapsed),
                    "sort_col": blk.sort_col,
                    "sort_asc": bool(blk.sort_asc),
                    "active_range_target": blk.active_range_target,
                    "last_summary": blk.last_summary if include_previews else "",
                    "last_operation_desc": blk.last_operation_desc if include_previews else "",
                    "last_error": blk.last_error if include_previews else None,
                }
            )

        block_previews: dict[str, dict[str, Any]] = {}
        var_previews: list[dict[str, Any]] = []
        if include_previews:
            for bid, res in tab.block_results.items():
                fig_json = decimate_figure_for_preview(res.figure, max_points_per_trace=max_points_per_trace)
                block_previews[bid] = {
                    "figure": fig_json,
                    "paper_preview_uri": res.paper_preview_uri,
                    "summary_text": res.summary_text,
                    "error": res.error,
                    "table_head": list(res.table_head),
                    "table_rows": _json_safe(res.table_rows[:200]),
                    "metadata": _safe_result_metadata(res.metadata),
                }
            for vname, var in tab.variables.items():
                # Ensure table preview is ready for live variables so Variables inspector works after reopen
                if not var.table_built and not var.is_preview and var.value is not None:
                    try:
                        ensure_variable_table(session, var)
                    except Exception:
                        pass
                var_previews.append(
                    {
                        "name": vname,
                        "kind": var.kind,
                        "producer_tab_id": var.producer_tab_id,
                        "producer_block_id": var.producer_block_id,
                        "pinned": bool(var.pinned),
                        "summary": var.summary,
                        "table_head": list(var.table_head),
                        "table_rows": _json_safe(var.table_rows[:200]),
                        "metadata": _safe_result_metadata(var.metadata),
                    }
                )

        tabs_payload.append(
            {
                "tab_id": tab.tab_id,
                "title": tab.title,
                "selected_runs": list(tab.selected_runs),
                "selected_block_id": tab.selected_block_id,
                "selected_var_name": tab.selected_var_name,
                "var_sort_col": tab.var_sort_col,
                "var_sort_asc": bool(tab.var_sort_asc),
                "overview_sort_col": tab.overview_sort_col,
                "overview_sort_asc": bool(tab.overview_sort_asc),
                "grid_columns": int(tab.grid_columns or 2),
                "blocks": blocks_payload,
                "resolved_inputs": dict(tab.resolved_inputs) if include_previews else {},
                "resolved_scopes": {
                    bid: [lbl, list(rns)] for bid, (lbl, rns) in tab.resolved_scopes.items()
                }
                if include_previews
                else {},
                "block_previews": block_previews,
                "variable_previews": var_previews,
            }
        )

    return {
        "magic": PROJECT_MAGIC,
        "schema_version": PROJECT_SCHEMA_VERSION,
        "saved_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "title": proj_title,
        "last_saved_path": str(saved_path) if saved_path else (session.restored_project_path or None),
        "include_previews": bool(include_previews),
        "active_tab_id": session.active_tab_id,
        "data_manifest": {
            "loaded_folder": session.loaded_folder,
            "folder_layout": session.folder_layout,
            "processed_dir": session.processed_dir,
            "prefer_processed_cache": bool(session.prefer_processed_cache),
            "suggested_colab_data_dir": session.suggested_colab_data_dir,
            "run_records": run_records_payload,
            "base_run_metadata": _json_safe(session.base_run_metadata),
            "base_run_metadata_columns": list(session.base_run_metadata_columns),
            "compute_meta_overlays": overlays_payload,
            "meta_sort_col": session.meta_sort_col,
            "meta_sort_asc": bool(session.meta_sort_asc),
            "excluded_catalog_files": list(session.excluded_catalog_files),
            "catalog_warning_rules": _json_safe(session.catalog_warning_rules),
            "catalog_status_overrides": _json_safe(session.catalog_status_overrides),
            "catalog_metadata_overrides": _json_safe(session.catalog_metadata_overrides),
            "pt1000_params": _json_safe(session.pt1000_params),
        },
        "tabs": tabs_payload,
    }


def serialize_session_to_project_bytes(
    session: StudioSession,
    title: str | None = None,
    include_previews: bool = True,
    max_points_per_trace: int = 1500,
    compress: bool = True,
    saved_path: str | None = None,
) -> bytes:
    """Serialize a StudioSession into compact gzipped `.pulselab` bytes."""
    payload = build_project_payload(
        session,
        title=title,
        include_previews=include_previews,
        max_points_per_trace=max_points_per_trace,
        saved_path=saved_path,
    )
    raw_json = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return gzip.compress(raw_json, compresslevel=6) if compress else raw_json


def _is_readonly_or_rclone_mount(path: Path) -> bool:
    """Return True if ``path`` sits under an rclone/FUSE mount or read-only mountpoint."""
    try:
        resolved = path.resolve()
    except OSError:
        resolved = path
    proc_mounts = Path("/proc/mounts")
    if proc_mounts.exists():
        best_mp: Path | None = None
        best_ro = False
        try:
            for line in proc_mounts.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.split()
                if len(parts) < 4:
                    continue
                mp = Path(parts[1].replace("\\040", " "))
                if resolved == mp or mp in resolved.parents:
                    if best_mp is None or len(mp.parts) > len(best_mp.parts):
                        best_mp = mp
                        fs_type = parts[2].lower()
                        opts = parts[3].split(",")
                        best_ro = ("ro" in opts) or ("rclone" in fs_type)
        except OSError:
            pass
        if best_mp is not None and best_ro:
            return True
    return False


def is_directory_writable(directory: str | Path) -> bool:
    """Return True only if ``directory`` (or its nearest existing ancestor) is locally writable."""
    try:
        p = Path(directory).expanduser()
        probe = p
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        if not probe.exists() or not probe.is_dir():
            return False
        if _is_readonly_or_rclone_mount(probe):
            return False
        if not os.access(probe, os.W_OK | os.X_OK):
            return False
        with tempfile.NamedTemporaryFile(dir=probe, prefix=".pl_write_probe_", delete=True):
            return True
    except OSError:
        return False


def resolve_writable_project_dir(preferred_dir: str | Path | None = None) -> Path:
    """Pick a safe, locally writable directory for saving `.pulselab` projects (never a read-only/rclone mount)."""
    candidates: list[Path] = []
    if preferred_dir:
        candidates.append(Path(preferred_dir).expanduser())
    try:
        candidates.append(Path.cwd())
    except OSError:
        pass
    candidates.append(Path.home() / "PulseLab_Projects")
    candidates.append(Path.home())

    for cand in candidates:
        if is_directory_writable(cand):
            return cand
    return Path.home()


def save_project_file(
    session: StudioSession,
    output_path: str | Path,
    title: str | None = None,
    include_previews: bool = True,
) -> Path:
    """Write a StudioSession directly to a `.pulselab` file on disk."""
    path = Path(output_path).expanduser()
    if path.suffix.lower() != ".pulselab":
        path = path.with_suffix(".pulselab")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        suggestion = resolve_writable_project_dir() / path.name
        raise PermissionError(
            f"Cannot write project to read-only or non-writable folder '{path.parent}' ({exc}). "
            f"Use a writable local path such as '{suggestion}'."
        ) from exc
    resolved_str = str(path.resolve())
    data = serialize_session_to_project_bytes(
        session,
        title=title,
        include_previews=include_previews,
        saved_path=resolved_str,
    )
    try:
        path.write_bytes(data)
    except OSError as exc:
        suggestion = resolve_writable_project_dir() / path.name
        raise PermissionError(
            f"Cannot write project to read-only or non-writable folder '{path.parent}' ({exc}). "
            f"Use a writable local path such as '{suggestion}'."
        ) from exc
    session.restored_project_path = resolved_str
    return path


# ---------------------------------------------------------------------------
# Deserialization (`.pulselab` bytes / file -> StudioSession) & Data Re-import
# ---------------------------------------------------------------------------


def _decode_project_bytes(raw_bytes: bytes) -> dict[str, Any]:
    if not raw_bytes:
        raise ValueError("Project file is empty.")
    text_bytes = gzip.decompress(raw_bytes) if raw_bytes[:2] == b"\x1f\x8b" else raw_bytes
    try:
        payload = json.loads(text_bytes.decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"Invalid .pulselab file (corrupted JSON): {exc}") from exc
    if not isinstance(payload, dict) or payload.get("magic") != PROJECT_MAGIC:
        raise ValueError("File is not a valid PulseLab Studio (.pulselab) project.")
    ver = int(payload.get("schema_version") or 0)
    if ver > PROJECT_SCHEMA_VERSION:
        raise ValueError(
            f"Project schema version {ver} is newer than supported version {PROJECT_SCHEMA_VERSION}."
        )
    return payload


def load_project_bytes(
    session: StudioSession,
    raw_bytes: bytes,
    filename: str = "project.pulselab",
) -> dict[str, Any]:
    """Restore a `.pulselab` project into ``session`` with notebook-style previews intact."""
    payload = _decode_project_bytes(raw_bytes)
    manifest = payload.get("data_manifest") or {}
    tabs_data = payload.get("tabs") or []
    include_previews = bool(payload.get("include_previews", True))

    # Reset existing session cleanly
    session.clear_all_runs()
    session.tabs.clear()
    session.tab_order.clear()
    session.shared_artifacts.clear()

    # Restore data manifest & metadata
    session.loaded_folder = manifest.get("loaded_folder")
    session.folder_layout = str(manifest.get("folder_layout") or "auto")
    manifest_pdir = str(manifest.get("processed_dir") or "").strip()
    if manifest_pdir:
        cand_pdir = Path(manifest_pdir).expanduser()
        if cand_pdir.exists() and cand_pdir.is_dir():
            session.processed_dir = manifest_pdir
        elif not session.processed_dir or not Path(session.processed_dir).expanduser().exists():
            # Preserve the user's local cache default when a collaborator's path does not exist here
            session.processed_dir = str(Path.home() / ".cache" / "pulselab" / "npz")
    session.prefer_processed_cache = bool(manifest.get("prefer_processed_cache", True))
    if manifest.get("suggested_colab_data_dir"):
        session.suggested_colab_data_dir = str(manifest["suggested_colab_data_dir"])
    session.meta_sort_col = str(manifest.get("meta_sort_col") or "run_name")
    session.meta_sort_asc = bool(manifest.get("meta_sort_asc", True))
    session.excluded_catalog_files = [str(f) for f in (manifest.get("excluded_catalog_files") or [])]
    if isinstance(manifest.get("catalog_warning_rules"), dict):
        session.catalog_warning_rules.update(manifest["catalog_warning_rules"])
    if isinstance(manifest.get("catalog_status_overrides"), dict):
        session.catalog_status_overrides = {str(k): str(v) for k, v in manifest["catalog_status_overrides"].items()}
    if isinstance(manifest.get("catalog_metadata_overrides"), dict):
        session.catalog_metadata_overrides = {
            str(k): dict(v) for k, v in manifest["catalog_metadata_overrides"].items() if isinstance(v, dict)
        }
    if isinstance(manifest.get("pt1000_params"), dict):
        session.pt1000_params.update(manifest["pt1000_params"])

    for rdict in manifest.get("run_records") or []:
        rn = str(rdict.get("run_name") or "").strip()
        if not rn:
            continue
        session.run_records[rn] = RunLoadRecord(
            run_name=rn,
            filename=str(rdict.get("filename") or f"{rn}.csv"),
            source_path=str(rdict.get("source_path") or ""),
            format_name=str(rdict.get("format_name") or "auto"),
            max_acquisitions=rdict.get("max_acquisitions"),
        )

    session.base_run_metadata_columns = [str(c) for c in (manifest.get("base_run_metadata_columns") or [])]
    session.base_run_metadata = {
        str(rn): dict(vals) for rn, vals in (manifest.get("base_run_metadata") or {}).items() if isinstance(vals, dict)
    }

    max_tab_num = 0
    max_blk_num = 0
    total_blocks = 0
    has_any_preview = False

    for tdict in tabs_data:
        tid = str(tdict.get("tab_id") or f"tab_{max_tab_num + 1}")
        max_tab_num = max(max_tab_num, _extract_id_num(tid))

        blocks: list[PipelineBlock] = []
        for bdict in tdict.get("blocks") or []:
            btype = str(bdict.get("block_type") or "")
            if btype not in BLOCK_CATALOG:
                continue
            bid = str(bdict.get("block_id") or f"blk_{max_blk_num + 1}")
            max_blk_num = max(max_blk_num, _extract_id_num(bid))
            spec = BLOCK_CATALOG[btype]
            merged_params = copy.deepcopy(spec["default_params"])
            if isinstance(bdict.get("params"), dict):
                merged_params.update(bdict["params"])
            blk = PipelineBlock(
                block_id=bid,
                block_type=btype,
                label=str(bdict.get("label") or spec["label"]),
                enabled=bool(bdict.get("enabled", True)),
                comment=str(bdict.get("comment") or ""),
                params=merged_params,
                input_var=str(bdict.get("input_var") or ""),
                output_var=str(bdict.get("output_var") or ""),
                pin_output=bool(bdict.get("pin_output", False)),
                scope_mode=str(bdict.get("scope_mode") or spec["default_scope"]),
                target_runs=[str(r) for r in (bdict.get("target_runs") or [])],
                picker_run=str(bdict.get("picker_run") or "__COMPARE_AVG__"),
                show_inline_picker=False,
                collapsed=bool(bdict.get("collapsed", False)),
                sort_col=bdict.get("sort_col"),
                sort_asc=bool(bdict.get("sort_asc", True)),
                active_range_target=str(bdict.get("active_range_target") or "gate"),
                last_summary=str(bdict.get("last_summary") or ""),
                last_operation_desc=str(bdict.get("last_operation_desc") or ""),
                last_error=bdict.get("last_error"),
            )
            blocks.append(blk)
            total_blocks += 1

        tab = AnalysisTab(
            tab_id=tid,
            title=str(tdict.get("title") or tid),
            selected_runs=[str(r) for r in (tdict.get("selected_runs") or [])],
            blocks=blocks,
            selected_block_id=tdict.get("selected_block_id"),
            selected_var_name=str(tdict.get("selected_var_name") or ""),
            var_sort_col=tdict.get("var_sort_col"),
            var_sort_asc=bool(tdict.get("var_sort_asc", True)),
            overview_sort_col=tdict.get("overview_sort_col"),
            overview_sort_asc=bool(tdict.get("overview_sort_asc", True)),
            grid_columns=int(tdict.get("grid_columns") or 2),
        )
        if tab.selected_block_id and tab.get_block(tab.selected_block_id) is None:
            tab.selected_block_id = blocks[0].block_id if blocks else None

        # Restore saved visual/tabular previews
        if include_previews:
            tab.resolved_inputs = {str(k): str(v) for k, v in (tdict.get("resolved_inputs") or {}).items()}
            for bid, sc in (tdict.get("resolved_scopes") or {}).items():
                if isinstance(sc, (list, tuple)) and len(sc) == 2:
                    tab.resolved_scopes[str(bid)] = (str(sc[0]), [str(r) for r in (sc[1] or [])])

            for bid, pdict in (tdict.get("block_previews") or {}).items():
                if tab.get_block(str(bid)) is None or not isinstance(pdict, dict):
                    continue
                fig_obj = None
                if isinstance(pdict.get("figure"), dict):
                    try:
                        fig_obj = go.Figure(pdict["figure"])
                    except Exception:
                        fig_obj = None
                tab.block_results[str(bid)] = BlockExecutionResult(
                    figure=fig_obj,
                    paper_preview_uri=pdict.get("paper_preview_uri"),
                    summary_text=str(pdict.get("summary_text") or ""),
                    error=pdict.get("error"),
                    table_head=[str(c) for c in (pdict.get("table_head") or [])],
                    table_rows=list(pdict.get("table_rows") or []),
                    is_preview=True,
                    metadata=dict(pdict.get("metadata") or {}),
                )
                has_any_preview = True

            for vdict in tdict.get("variable_previews") or []:
                vname = str(vdict.get("name") or "")
                if not vname:
                    continue
                var = TabVariable(
                    name=vname,
                    kind=str(vdict.get("kind") or "table"),
                    value=None,
                    producer_tab_id=str(vdict.get("producer_tab_id") or tid),
                    producer_block_id=vdict.get("producer_block_id"),
                    pinned=bool(vdict.get("pinned", False)),
                    version_id=session.next_var_version(),
                    summary=str(vdict.get("summary") or ""),
                    table_head=[str(c) for c in (vdict.get("table_head") or [])],
                    table_rows=list(vdict.get("table_rows") or []),
                    table_built=True,
                    is_preview=True,
                    metadata=dict(vdict.get("metadata") or {}),
                )
                tab.variables[vname] = var
                if var.pinned:
                    session.shared_artifacts[vname] = var
                has_any_preview = True

        session.tabs[tid] = tab
        session.tab_order.append(tid)

    if not session.tab_order:
        session.create_tab(title="Analysis 1")

    req_active = str(payload.get("active_tab_id") or "")
    session.active_tab_id = req_active if req_active in session.tabs else session.tab_order[0]
    session._tab_counter = max(session._tab_counter, max_tab_num, len(session.tab_order))
    session._block_counter = max(session._block_counter, max_blk_num, total_blocks)

    # Restore compute metadata overlays AFTER tabs/blocks exist so _ordered_overlay_keys preserves them
    for ov in manifest.get("compute_meta_overlays") or []:
        tid = str(ov.get("tab_id") or "")
        bid = str(ov.get("block_id") or "")
        ocols = [str(c) for c in (ov.get("columns") or [])]
        omap = {
            str(rn): dict(vals)
            for rn, vals in (ov.get("values_by_run") or {}).items()
            if isinstance(vals, dict)
        }
        if tid in session.tabs and ocols:
            session.compute_meta_overlays[(tid, bid)] = (ocols, omap)
    session.rebuild_effective_run_metadata(bump_version=True)

    session.restored_project_name = str(filename or "project.pulselab")
    session.restored_project_title = str(payload.get("title") or "PulseLab Analysis")
    saved_p = payload.get("last_saved_path")
    session.restored_project_path = str(saved_p).strip() if saved_p else None
    has_data_blocks = any(
        blk.block_type != "section_note" for t in session.tabs.values() for blk in t.blocks
    )
    session.needs_data_reimport = bool(session.run_records or has_data_blocks or has_any_preview)

    return {
        "title": session.restored_project_title,
        "filename": session.restored_project_name,
        "num_tabs": len(session.tab_order),
        "num_blocks": total_blocks,
        "expected_runs": list(session.run_records.keys()),
        "loaded_folder": session.loaded_folder,
        "include_previews": include_previews,
        "has_previews": has_any_preview,
    }


def load_project_file(session: StudioSession, file_path: str | Path) -> dict[str, Any]:
    """Load a `.pulselab` project directly from a path on disk."""
    path = Path(file_path).expanduser()
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Project file not found: {path}")
    info = load_project_bytes(session, path.read_bytes(), filename=path.name)
    session.restored_project_path = str(path.resolve())
    return info


def _find_npz_for_record(
    rec: RunLoadRecord,
    cache_dirs: list[Path],
) -> Path | None:
    """Locate a matching cached ``.npz`` file across prioritized local cache directories."""
    from pulselab.io.registry import _find_cached_npz

    safe_rn = rec.run_name.replace("/", "_")
    fname = str(rec.filename or "").strip()
    raw_name = Path(fname).name if fname else f"{rec.run_name}.csv"
    stem = Path(raw_name).stem
    if stem.lower().endswith(".wfm"):
        stem = stem[:-4]
    dummy_raw = Path(fname or f"{rec.run_name}.csv")
    if dummy_raw.suffix.lower() == ".npz":
        dummy_raw = dummy_raw.with_suffix(".csv")

    for pdir in cache_dirs:
        if not pdir.exists() or not pdir.is_dir():
            continue
        found = _find_cached_npz(rec.run_name, dummy_raw, pdir)
        if found is not None:
            return found
        for cand in (
            pdir / f"{safe_rn}.npz",
            pdir / f"{rec.run_name}.npz",
            pdir / f"{stem}.npz",
        ):
            if cand.exists() and cand.is_file():
                return cand
    return None


def _build_folder_file_index(
    folder: Path,
    folder_layout: str,
    meta_ov_map: dict[str, dict[str, Any]],
) -> dict[str, Path]:
    """Build a lookup map (relative path, basename, inferred/overridden run name -> Path) for a local directory."""
    import pulselab as pl
    from pulselab.io.registry import _infer_clean_run_name

    index: dict[str, Path] = {}
    if not folder.exists() or not folder.is_dir():
        return index
    try:
        discovered = pl.discover_run_files(folder, pattern="*", folder_layout=folder_layout)
    except Exception:
        return index
    is_nested = folder_layout != "flat" and any(p.parent != folder for p in discovered)
    for fpath in discovered:
        rel_fn = str(fpath.relative_to(folder)).replace("\\", "/") if folder in fpath.parents else fpath.name
        rn_base = _infer_clean_run_name(folder, fpath, recursive=is_nested)
        ov_entry = meta_ov_map.get(rel_fn) or meta_ov_map.get(fpath.name) or {}
        ov_name = str(ov_entry.get("run_name") or "").strip()
        index.setdefault(f"rel:{rel_fn}", fpath)
        index.setdefault(f"name:{fpath.name}", fpath)
        index.setdefault(f"run:{rn_base}", fpath)
        if ov_name:
            index.setdefault(f"run:{ov_name}", fpath)
    return index


def _is_record_excluded(rec: RunLoadRecord, excl_set: set[str]) -> bool:
    if not excl_set:
        return False
    fname = str(rec.filename or "").strip()
    bname = Path(fname).name if fname else ""
    return (
        (fname and fname in excl_set)
        or (bname and bname in excl_set)
        or (rec.run_name in excl_set)
        or (rec.source_path and rec.source_path in excl_set)
    )


def reimport_project_data(
    session: StudioSession,
    folder_override: str | Path | None = None,
    processed_dir_override: str | Path | None = None,
    prefer_processed_cache: bool | None = None,
) -> tuple[bool, str]:
    """Attempt one-click re-import of the runs referenced by a restored `.pulselab` project.

    Supports cross-machine collaboration: if ``folder_override`` or ``processed_dir_override``
    (e.g. from the UI's Data tab inputs) are provided, they are searched first before falling
    back to paths recorded inside the `.pulselab` manifest. Preserves ``max_acquisitions``,
    Catalog exclusions, Catalog metadata overrides, and manual Run Metadata edits, then
    executes all tabs in order.
    """
    saved_records = list(session.run_records.values())
    saved_folder = str(session.loaded_folder or "").strip() or None
    saved_base_meta = copy.deepcopy(session.base_run_metadata)
    saved_base_cols = list(session.base_run_metadata_columns)
    excl_set = set(session.excluded_catalog_files or [])
    meta_ov_map = dict(session.catalog_metadata_overrides or {})

    ui_folder = str(folder_override).strip() if folder_override is not None and str(folder_override).strip() else None
    ui_pdir = (
        str(processed_dir_override).strip()
        if processed_dir_override is not None and str(processed_dir_override).strip()
        else None
    )
    use_cache = session.prefer_processed_cache if prefer_processed_cache is None else bool(prefer_processed_cache)
    if prefer_processed_cache is not None:
        session.prefer_processed_cache = use_cache

    # Prioritize UI processed_dir override, then existing session.processed_dir, then standard local cache
    raw_cache_strs: list[str] = []
    for p_str in (ui_pdir, session.processed_dir, str(Path.home() / ".cache" / "pulselab" / "npz")):
        if p_str and str(p_str).strip() and str(p_str).strip() not in raw_cache_strs:
            raw_cache_strs.append(str(p_str).strip())
    cache_dirs = [Path(s).expanduser() for s in raw_cache_strs]

    if ui_pdir:
        session.processed_dir = ui_pdir
    effective_pdir: str | None = ui_pdir or session.processed_dir or None

    # Prioritize UI folder override before the saved manifest folder
    folder_candidates: list[Path] = []
    for f_str in (ui_folder, saved_folder):
        if f_str:
            fp = Path(f_str).expanduser()
            if fp not in folder_candidates:
                folder_candidates.append(fp)

    ui_folder_path = Path(ui_folder).expanduser() if ui_folder else None
    saved_folder_path = Path(saved_folder).expanduser() if saved_folder else None
    ui_folder_changed = bool(ui_folder_path and (saved_folder_path is None or ui_folder_path != saved_folder_path))
    folder_indices: dict[Path, dict[str, Path]] = {}

    def _lookup_in_folder(folder: Path, rec: RunLoadRecord) -> Path | None:
        if not folder.exists() or not folder.is_dir():
            return None
        fname = str(rec.filename or "").strip()
        direct_cands: list[Path] = []
        if fname:
            direct_cands.append(folder / fname)
            bname = Path(fname).name
            if bname != fname:
                direct_cands.append(folder / bname)
        for cand in direct_cands:
            if cand.exists() and cand.is_file():
                return cand
        if folder not in folder_indices:
            folder_indices[folder] = _build_folder_file_index(folder, session.folder_layout, meta_ov_map)
        idx = folder_indices[folder]
        if fname and f"rel:{fname}" in idx:
            return idx[f"rel:{fname}"]
        if fname and f"name:{Path(fname).name}" in idx:
            return idx[f"name:{Path(fname).name}"]
        if f"run:{rec.run_name}" in idx:
            return idx[f"run:{rec.run_name}"]
        return None

    loaded_names: list[str] = []
    missing_names: list[str] = []
    used_folder: Path | None = None

    # 1. Try loading each saved run record individually (honoring UI overrides, exclusions & .npz cache)
    for rec in saved_records:
        if _is_record_excluded(rec, excl_set):
            continue

        chosen_path: Path | None = None
        matched_from_folder: Path | None = None

        # 1a. If collaborator explicitly changed folder path in UI, search that folder FIRST
        if ui_folder_changed and ui_folder_path is not None:
            hit = _lookup_in_folder(ui_folder_path, rec)
            if hit is not None:
                chosen_path = hit
                matched_from_folder = ui_folder_path

        # 1b. Try recorded source_path (fast path on same machine)
        if chosen_path is None and rec.source_path:
            sp = Path(rec.source_path).expanduser()
            if sp.exists() and sp.is_file():
                chosen_path = sp
                if saved_folder_path and saved_folder_path in sp.parents:
                    matched_from_folder = saved_folder_path

        # 1c. Try remaining candidate folders (e.g. saved_folder or unchanged ui_folder)
        if chosen_path is None:
            for folder in folder_candidates:
                hit = _lookup_in_folder(folder, rec)
                if hit is not None:
                    chosen_path = hit
                    matched_from_folder = folder
                    break

        # 1d. Even if raw source moved or is unavailable, check local processed_dir .npz cache(s)!
        loaded_from_cache_only = False
        if chosen_path is None and use_cache:
            npz_hit = _find_npz_for_record(rec, cache_dirs)
            if npz_hit is not None:
                chosen_path = npz_hit
                loaded_from_cache_only = True

        if chosen_path is not None:
            # Determine best processed_dir for load_file cache lookup when loading a raw file
            load_pdir = effective_pdir
            if use_cache and not loaded_from_cache_only:
                npz_pref = _find_npz_for_record(rec, cache_dirs)
                if npz_pref is not None:
                    load_pdir = str(npz_pref.parent)
            if matched_from_folder is not None and used_folder is None:
                used_folder = matched_from_folder
                session.loaded_folder = str(matched_from_folder)
            session.load_file(
                chosen_path,
                run_name=rec.run_name,
                max_acquisitions=rec.max_acquisitions,
                processed_dir=load_pdir,
                prefer_processed_cache=use_cache,
            )
            # Apply any Catalog metadata overrides saved for this file
            fname = str(rec.filename or "").strip()
            ov = meta_ov_map.get(fname) or (meta_ov_map.get(Path(fname).name) if fname else None)
            if isinstance(ov, dict):
                entry = session.base_run_metadata.setdefault(rec.run_name, {})
                for col in ("run_type", "resistance_ohm", "voltage_v", "sources"):
                    if col in ov:
                        if col not in session.base_run_metadata_columns:
                            session.base_run_metadata_columns.append(col)
                        val_ov = ov[col]
                        if val_ov is None or str(val_ov).strip() == "":
                            entry.pop(col, None)
                        else:
                            entry[col] = val_ov
            loaded_names.append(rec.run_name)
        else:
            missing_names.append(rec.run_name)

    # 2. Fallback: if no individual records loaded, try loading the first existing candidate folder
    if not loaded_names:
        # Preserve common max_acquisitions cap from saved records if consistent
        saved_caps = {rec.max_acquisitions for rec in saved_records if not _is_record_excluded(rec, excl_set)}
        fallback_max_acq = next(iter(saved_caps)) if len(saved_caps) == 1 else None
        for folder in folder_candidates:
            if not folder.exists() or not folder.is_dir():
                continue
            try:
                loaded_names = session.load_folder(
                    folder,
                    folder_layout=session.folder_layout,
                    max_acquisitions=fallback_max_acq,
                    processed_dir=effective_pdir,
                    prefer_processed_cache=use_cache,
                    exclude_files=session.excluded_catalog_files,
                )
                used_folder = folder
                missing_names = [
                    rec.run_name
                    for rec in saved_records
                    if not _is_record_excluded(rec, excl_set) and rec.run_name not in session.raw_runs
                ]
                break
            except FileNotFoundError:
                continue

    if not loaded_names:
        searched = ", ".join(f"'{p}'" for p in folder_candidates) if folder_candidates else "'(no folder)'"
        return (
            False,
            f"Could not find the project data files in {searched} or the local .npz cache. "
            "Set the local folder or processed cache directory in the Left 'Data' tab and click Re-import Original Data.",
        )

    if used_folder is not None:
        session.loaded_folder = str(used_folder)

    # Restore saved manual metadata values on top of auto-parsed defaults
    for col in saved_base_cols:
        if col not in session.base_run_metadata_columns:
            session.base_run_metadata_columns.append(col)
    for rn, vals in saved_base_meta.items():
        if rn in session.raw_runs:
            session.base_run_metadata.setdefault(rn, {}).update(vals)
    session.rebuild_effective_run_metadata(bump_version=True)

    session.needs_data_reimport = False
    # Execute all tabs in top-bar order so pinned cross-tab variables are live!
    for tid in session.tab_order:
        for blk in session.tabs[tid].blocks:
            blk.invalidate_cache()
        execute_tab_pipeline(session, tid)

    msg = f"Re-imported {len(loaded_names)} run(s) successfully — all tabs are now live and editable."
    if missing_names:
        msg += f" ({len(missing_names)} run(s) not found: {', '.join(missing_names[:4])}.)"
    return True, msg
