"""Application factory and CLI entrypoint for PulseLab Studio (3-zone Dash workbench)."""

from __future__ import annotations

import argparse
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

import dash
import dash_mantine_components as dmc
from werkzeug.serving import make_server

from pulselab_studio.callbacks import register_callbacks
from pulselab_studio.layout import build_layout
from pulselab_studio.models import SessionStore
from pulselab_studio.project_io import load_project_file

REQUIRED_REACT_VERSION = "19.2.4"

# Inject a tiny, non-intrusive top-left activity indicator hooked into Dash callback requests.
_STUDIO_INDEX_STRING = """<!DOCTYPE html>
<html>
    <head>
        {%metas%}
        <title>{%title%}</title>
        {%favicon%}
        {%css%}
        <style>
            @keyframes pl-spin {
                from { transform: rotate(0deg); }
                to { transform: rotate(360deg); }
            }
            #studio-busy-indicator {
                display: inline-flex;
                align-items: center;
                gap: 5px;
                padding: 2px 7px;
                border-radius: 999px;
                background: #e7f5ff;
                border: 1px solid #a5d8ff;
                color: #1971c2;
                font-size: 11px;
                font-weight: 600;
                line-height: 1;
                opacity: 0;
                pointer-events: none;
                transition: opacity 120ms ease;
                white-space: nowrap;
            }
            #studio-busy-indicator.pl-busy {
                opacity: 1;
            }
            .pl-busy-spinner {
                width: 10px;
                height: 10px;
                border: 2px solid #a5d8ff;
                border-top-color: #1971c2;
                border-radius: 50%;
                animation: pl-spin 0.7s linear infinite;
                display: inline-block;
            }
        </style>
    </head>
    <body>
        {%app_entry%}
        <footer>
            {%config%}
            {%scripts%}
            {%renderer%}
            <script>
                (function () {
                    var active = 0;
                    var showTimer = null;
                    function setBusy(on) {
                        var el = document.getElementById("studio-busy-indicator");
                        if (!el) return;
                        if (on) {
                            el.classList.add("pl-busy");
                            el.setAttribute("aria-busy", "true");
                        } else {
                            el.classList.remove("pl-busy");
                            el.setAttribute("aria-busy", "false");
                        }
                    }
                    function onStart() {
                        active += 1;
                        if (active === 1 && !showTimer) {
                            showTimer = window.setTimeout(function () {
                                showTimer = null;
                                if (active > 0) setBusy(true);
                            }, 120);
                        }
                    }
                    function onDone() {
                        active = Math.max(0, active - 1);
                        if (active === 0) {
                            if (showTimer) {
                                window.clearTimeout(showTimer);
                                showTimer = null;
                            }
                            setBusy(false);
                        }
                    }
                    function isDashCallback(url) {
                        return typeof url === "string" && url.indexOf("_dash-update-component") !== -1;
                    }
                    if (window.fetch) {
                        var origFetch = window.fetch.bind(window);
                        window.fetch = function (input, init) {
                            var url = typeof input === "string" ? input : (input && input.url ? input.url : "");
                            if (!isDashCallback(url)) {
                                return origFetch(input, init);
                            }
                            onStart();
                            return origFetch(input, init).then(
                                function (resp) { onDone(); return resp; },
                                function (err) { onDone(); throw err; }
                            );
                        };
                    }
                    if (window.XMLHttpRequest) {
                        var origOpen = XMLHttpRequest.prototype.open;
                        var origSend = XMLHttpRequest.prototype.send;
                        XMLHttpRequest.prototype.open = function (method, url) {
                            this._plDashCb = isDashCallback(String(url || ""));
                            return origOpen.apply(this, arguments);
                        };
                        XMLHttpRequest.prototype.send = function () {
                            if (this._plDashCb) {
                                onStart();
                                this.addEventListener("loadend", onDone, { once: true });
                            }
                            return origSend.apply(this, arguments);
                        };
                    }
                })();
            </script>
        </footer>
    </body>
</html>
"""


def _connect_host(host: str) -> str:
    """Return a connectable loopback host when bound to a wildcard address."""
    return "127.0.0.1" if host in ("0.0.0.0", "::", "") else host


def _build_server_url(host: str, port: int) -> str:
    return f"http://{_connect_host(host)}:{port}"


def _pick_free_port(host: str) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((_connect_host(host), 0))
        return int(sock.getsockname()[1])


def _resolve_port(host: str, requested_port: int, allow_fallback: bool = False) -> int:
    if requested_port == 0:
        return _pick_free_port(host)
    if not allow_fallback:
        return requested_port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind((host, requested_port))
            return requested_port
        except OSError:
            free_port = _pick_free_port(host)
            print(f"Port {requested_port} is busy; using free port {free_port} instead.")
            return free_port


def _wait_for_server(host: str, port: int, timeout_s: float = 15.0) -> bool:
    deadline = time.monotonic() + timeout_s
    target_host = _connect_host(host)
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((target_host, port), timeout=0.25):
                return True
        except OSError:
            time.sleep(0.05)
    return False


def _find_chromium_binary() -> str | None:
    """Locate a Chromium-based browser executable supporting ``--app=<url>``."""
    candidates = [
        "google-chrome",
        "google-chrome-stable",
        "chromium",
        "chromium-browser",
        "microsoft-edge",
        "microsoft-edge-stable",
        "brave-browser",
        "msedge",
        "chrome",
    ]
    for name in candidates:
        found = shutil.which(name)
        if found:
            return found

    if sys.platform == "win32":
        win_roots = [
            os.environ.get("PROGRAMFILES", r"C:\Program Files"),
            os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)"),
            os.environ.get("LOCALAPPDATA", ""),
        ]
        rel_paths = [
            r"Google\Chrome\Application\chrome.exe",
            r"Microsoft\Edge\Application\msedge.exe",
            r"BraveSoftware\Brave-Browser\Application\brave.exe",
            r"Chromium\Application\chrome.exe",
        ]
        for root in win_roots:
            if not root:
                continue
            for rel in rel_paths:
                candidate = Path(root) / rel
                if candidate.is_file():
                    return str(candidate)
    elif sys.platform == "darwin":
        mac_apps = [
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
            "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
            "/Applications/Chromium.app/Contents/MacOS/Chromium",
        ]
        for app_path in mac_apps:
            if Path(app_path).is_file():
                return app_path
    return None


def _open_webapp_window(url: str) -> str:
    """Open ``url`` in a frameless Chromium app window, falling back to the default browser."""
    browser = _find_chromium_binary()
    if browser is not None:
        popen_kwargs: dict[str, object] = {
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
        }
        if sys.platform != "win32":
            popen_kwargs["start_new_session"] = True
        try:
            subprocess.Popen(
                [browser, f"--app={url}", "--new-window"],
                **popen_kwargs,  # type: ignore[arg-type]
            )
            return "app"
        except OSError:
            pass
    webbrowser.open(url, new=1)
    return "browser"


def _run_webapp_mode(app: dash.Dash, host: str, port: int) -> None:
    """Run Dash server in the background and open it in dedicated browser app mode."""
    resolved_port = _resolve_port(host, port, allow_fallback=True)
    url = _build_server_url(host, resolved_port)
    server = make_server(host, resolved_port, app.server, threaded=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        if not _wait_for_server(host, resolved_port):
            raise RuntimeError(f"Timed out waiting for PulseLab Studio server at {url}.")
        launch_kind = _open_webapp_window(url)
        if launch_kind == "app":
            print(f"PulseLab Studio (App Mode) running at {url}")
        else:
            print(
                f"No Chromium/Chrome/Edge binary found; opened PulseLab Studio in default browser at {url}"
            )
        print("Press Ctrl+C to stop the server.")
        while thread.is_alive():
            thread.join(timeout=0.5)
    except KeyboardInterrupt:
        print("\nStopping PulseLab Studio...")
    finally:
        server.shutdown()
        server.server_close()


def _run_desktop_mode(app: dash.Dash, host: str, port: int) -> None:
    """Run Dash server in the background inside a native OS desktop window (pywebview)."""
    try:
        import webview  # type: ignore[import-not-found]
    except ImportError as exc:
        print(
            "Desktop mode requires the optional 'pywebview' dependency.\n"
            "Install it with:\n"
            '    pip install "pulselab-studio[desktop]"\n'
            "or run with '--app' instead to use a dedicated browser app window.",
            file=sys.stderr,
        )
        raise SystemExit(1) from exc

    resolved_port = _resolve_port(host, port, allow_fallback=True)
    url = _build_server_url(host, resolved_port)
    server = make_server(host, resolved_port, app.server, threaded=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        if not _wait_for_server(host, resolved_port):
            raise RuntimeError(f"Timed out waiting for PulseLab Studio server at {url}.")
        print(f"PulseLab Studio (Desktop Window) running at {url}")
        webview.create_window(
            "PulseLab Studio",
            url=url,
            width=1440,
            height=900,
            min_size=(960, 640),
        )
        webview.start()
    finally:
        server.shutdown()
        server.server_close()


def create_app(
    default_data_dir: str | None = None,
    default_project_path: str | None = None,
) -> dash.Dash:
    """Create and configure a PulseLab Studio Dash application instance."""
    # dash-mantine-components >= 3.0 requires React 19.2.4+ (Dash 4.x defaults to React 18).
    dash._dash_renderer._set_react_version(REQUIRED_REACT_VERSION)

    app = dash.Dash(
        __name__,
        title="PulseLab Studio",
        external_stylesheets=dmc.styles.ALL,
        suppress_callback_exceptions=True,
    )
    app.index_string = _STUDIO_INDEX_STRING
    store = SessionStore()
    initial_session_id: str | None = None
    resolved_dir = default_data_dir
    if default_project_path:
        proj_path = Path(default_project_path).expanduser()
        if proj_path.exists() and proj_path.is_file():
            session = store.get_or_create("startup-project")
            load_project_file(session, proj_path)
            initial_session_id = session.session_id
            if not resolved_dir and session.loaded_folder:
                resolved_dir = session.loaded_folder

    app.layout = build_layout(default_data_dir=resolved_dir, initial_session_id=initial_session_id)
    register_callbacks(app, store)
    return app


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for ``pulselab-studio``."""
    parser = argparse.ArgumentParser(
        prog="pulselab-studio",
        description="Streamlined 3-zone Plotly Dash workbench and Colab notebook generator built on pulselab.",
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--app",
        action="store_true",
        help="Open Studio in a dedicated frameless browser window (Chrome/Edge/Chromium app mode; falls back to default browser).",
    )
    mode_group.add_argument(
        "--desktop",
        action="store_true",
        help="Open Studio in a native OS desktop window using pywebview (requires pip install 'pulselab-studio[desktop]').",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Host address to bind (default: 127.0.0.1).")
    parser.add_argument(
        "--port",
        type=int,
        default=8050,
        help="Port to listen on (default: 8050; use 0 to pick any free port).",
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Default local folder path shown in the Data Pool browser.",
    )
    parser.add_argument(
        "--project",
        default=None,
        help="Optional path to a saved .pulselab project file to open on startup.",
    )
    parser.add_argument("--debug", action="store_true", help="Enable Dash debug hot-reloading (server mode only).")
    return parser


def main(argv: list[str] | None = None) -> None:
    """Launch PulseLab Studio locally in server, dedicated web-app, or native desktop mode."""
    args = build_arg_parser().parse_args(argv)
    app = create_app(default_data_dir=args.data_dir, default_project_path=args.project)

    if args.desktop:
        _run_desktop_mode(app, host=args.host, port=args.port)
    elif args.app:
        _run_webapp_mode(app, host=args.host, port=args.port)
    else:
        resolved_port = _resolve_port(args.host, args.port, allow_fallback=False)
        app.run(host=args.host, port=resolved_port, debug=args.debug)


if __name__ == "__main__":
    main()
