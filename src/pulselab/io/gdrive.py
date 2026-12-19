"""Local Google Drive folder sync & browsing helpers for non-Colab workflows.

Supports three backends with zero mandatory dependencies in core ``pulselab``:
1. ``rclone`` (recommended on Linux/macOS/Windows): uses any configured ``rclone``
   remote such as ``gdrive:PulseLabData/bias_scan`` for incremental local caching.
2. Shared Google Drive folder/file URLs via optional ``gdown`` (``pip install -e ".[gdrive]"``).
3. Native Google Drive API OAuth2 via optional ``google-api-python-client`` +
   ``google-auth-oauthlib`` using a local Desktop OAuth ``credentials.json``.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Literal

DEFAULT_GDRIVE_CACHE_ROOT = Path.home() / ".cache" / "pulselab" / "gdrive"
DEFAULT_GDRIVE_TOKEN_PATH = Path.home() / ".config" / "pulselab" / "gdrive_token.json"

_DRIVE_FOLDER_ID_RE = re.compile(r"/folders/([A-Za-z0-9_-]{10,})")
_DRIVE_FILE_ID_RE = re.compile(r"/d/([A-Za-z0-9_-]{10,})|[?&]id=([A-Za-z0-9_-]{10,})")


def extract_gdrive_id(source: str) -> str | None:
    """Extract a Google Drive folder or file ID from a URL or return the ID if already raw."""
    text = source.strip()
    m_folder = _DRIVE_FOLDER_ID_RE.search(text)
    if m_folder:
        return m_folder.group(1)
    m_file = _DRIVE_FILE_ID_RE.search(text)
    if m_file:
        return m_file.group(1) or m_file.group(2)
    if re.fullmatch(r"[A-Za-z0-9_-]{15,}", text):
        return text
    return None


def list_rclone_remotes() -> list[str]:
    """Return configured rclone remote names (e.g. ``['gdrive:']``), or ``[]`` if unavailable."""
    if shutil.which("rclone") is None:
        return []
    try:
        proc = subprocess.run(
            ["rclone", "listremotes"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if proc.returncode != 0:
        return []
    return [line.strip() for line in proc.stdout.splitlines() if line.strip().endswith(":")]


def _sanitize_cache_subdir(label: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", label.strip().strip("/:"))
    return cleaned or "drive_folder"


def _resolve_backend(
    source: str,
    backend: Literal["auto", "rclone", "gdown", "api"],
    credentials_path: str | Path | None,
) -> Literal["rclone", "gdown", "api"]:
    if backend != "auto":
        return backend
    src = source.strip()
    is_url = src.startswith("http://") or src.startswith("https://")
    if ":" in src and not is_url:
        return "rclone"
    if credentials_path is not None and Path(credentials_path).expanduser().exists():
        return "api"
    if DEFAULT_GDRIVE_TOKEN_PATH.exists():
        try:
            import googleapiclient  # noqa: F401

            return "api"
        except ImportError:
            pass
    return "gdown"


def _sync_via_rclone(source: str, target_dir: Path, pattern: str) -> Path:
    if shutil.which("rclone") is None:
        raise RuntimeError(
            "rclone is not installed on PATH. Install rclone or switch to the Google Drive URL/API mode."
        )
    target_dir.mkdir(parents=True, exist_ok=True)
    cmd = ["rclone", "copy", source, str(target_dir), "--fast-list"]
    if pattern and pattern != "*":
        cmd.extend(["--include", pattern])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(
            f"rclone sync failed for '{source}': {err}\n"
            "Hint: run 'rclone config' in a terminal once to connect your Google Drive remote."
        )
    return target_dir


def _sync_via_gdown(source: str, target_dir: Path) -> Path:
    try:
        import gdown
    except ImportError as exc:
        raise ImportError(
            "The optional package 'gdown' is required for public/shared Google Drive URLs. "
            "Install it with: pip install -e '.[gdrive]' (or configure an rclone remote with 'rclone config')."
        ) from exc

    target_dir.mkdir(parents=True, exist_ok=True)
    if "/folders/" in source or (extract_gdrive_id(source) and "/file/" not in source):
        url = source if source.startswith("http") else f"https://drive.google.com/drive/folders/{source}"
        gdown.download_folder(url=url, output=str(target_dir), quiet=False, use_cookies=False)
    else:
        gdown.download(url=source, output=str(target_dir) + "/", quiet=False, fuzzy=True)
    return target_dir


def _sync_via_drive_api(
    source: str,
    target_dir: Path,
    credentials_path: str | Path | None,
    token_path: Path = DEFAULT_GDRIVE_TOKEN_PATH,
) -> Path:
    try:
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from google_auth_oauthlib.flow import InstalledAppFlow
        from googleapiclient.discovery import build
        from googleapiclient.http import MediaIoBaseDownload
    except ImportError as exc:
        raise ImportError(
            "Google Drive API dependencies are not installed. "
            "Install them with: pip install -e '.[gdrive]'."
        ) from exc

    folder_id = extract_gdrive_id(source)
    if not folder_id:
        raise ValueError(f"Could not extract a Google Drive folder ID from '{source}'.")

    scopes = ["https://www.googleapis.com/auth/drive.readonly"]
    creds = None
    if token_path.exists():
        creds = Credentials.from_authorized_user_file(str(token_path), scopes)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            if not credentials_path or not Path(credentials_path).expanduser().exists():
                raise FileNotFoundError(
                    "Provide a valid Google Cloud Desktop OAuth 'credentials.json' path for Drive API mode, "
                    "or use an rclone remote ('rclone config')."
                )
            flow = InstalledAppFlow.from_client_secrets_file(str(Path(credentials_path).expanduser()), scopes)
            creds = flow.run_local_server(port=0)
        token_path.parent.mkdir(parents=True, exist_ok=True)
        token_path.write_text(creds.to_json(), encoding="utf-8")

    service = build("drive", "v3", credentials=creds)
    query = f"'{folder_id}' in parents and trashed = false"
    results = service.files().list(q=query, fields="files(id, name, mimeType, size)", pageSize=200).execute()
    files = results.get("files", [])

    target_dir.mkdir(parents=True, exist_ok=True)
    for item in files:
        if item.get("mimeType") == "application/vnd.google-apps.folder":
            continue
        dest = target_dir / item["name"]
        expected_size = int(item["size"]) if item.get("size") else None
        if dest.exists() and expected_size is not None and dest.stat().st_size == expected_size:
            continue
        request = service.files().get_media(fileId=item["id"])
        with dest.open("wb") as handle:
            downloader = MediaIoBaseDownload(handle, request)
            done = False
            while not done:
                _, done = downloader.next_chunk()
    return target_dir


def list_rclone_entries(remote_path: str) -> list[dict[str, Any]]:
    """List files/folders inside an rclone remote path (e.g. ``gdrive:PulseLabData``)."""
    if shutil.which("rclone") is None:
        raise RuntimeError("rclone is not installed on PATH.")
    proc = subprocess.run(
        ["rclone", "lsjson", remote_path],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"rclone lsjson failed for '{remote_path}': {(proc.stderr or proc.stdout).strip()}")
    return json.loads(proc.stdout or "[]")


def sync_gdrive_folder(
    source: str,
    cache_dir: str | Path | None = None,
    backend: Literal["auto", "rclone", "gdown", "api"] = "auto",
    pattern: str = "*",
    credentials_path: str | Path | None = None,
) -> Path:
    """Sync a Google Drive folder to a local cache directory so PulseLab can load it offline/locally.

    Args:
        source: Either an ``rclone`` remote path (e.g. ``"gdrive:PulseLabData/bias_scan"``),
            a Google Drive shared folder URL, or a Drive folder ID.
        cache_dir: Optional local destination folder. Defaults to
            ``~/.cache/pulselab/gdrive/<sanitized_source>``.
        backend: ``"auto"``, ``"rclone"``, ``"gdown"``, or ``"api"``.
        pattern: Optional filename glob pattern (supported by ``rclone``).
        credentials_path: Path to Google OAuth ``credentials.json`` when using ``backend="api"``.

    Returns:
        Path to the synchronized local folder ready for ``pl.load_folder(...)``.
    """
    resolved = _resolve_backend(source, backend, credentials_path)
    if cache_dir is not None:
        target = Path(cache_dir).expanduser()
    else:
        sub = _sanitize_cache_subdir(extract_gdrive_id(source) or source)
        target = DEFAULT_GDRIVE_CACHE_ROOT / resolved / sub

    if resolved == "rclone":
        return _sync_via_rclone(source, target, pattern=pattern)
    if resolved == "api":
        return _sync_via_drive_api(source, target, credentials_path=credentials_path)
    return _sync_via_gdown(source, target)
