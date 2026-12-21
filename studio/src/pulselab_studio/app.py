"""Application factory and CLI entrypoint for PulseLab Studio (3-zone Dash workbench)."""

from __future__ import annotations

import argparse
from pathlib import Path

import dash
import dash_mantine_components as dmc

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


def main(argv: list[str] | None = None) -> None:
    """Launch PulseLab Studio locally."""
    parser = argparse.ArgumentParser(
        prog="pulselab-studio",
        description="Streamlined 3-zone Plotly Dash workbench and Colab notebook generator built on pulselab.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Host address to bind (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8050, help="Port to listen on (default: 8050).")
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
    parser.add_argument("--debug", action="store_true", help="Enable Dash debug hot-reloading.")
    args = parser.parse_args(argv)

    app = create_app(default_data_dir=args.data_dir, default_project_path=args.project)
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
