"""Application factory and CLI entrypoint for PulseLab Studio (Plotly Dash UI wrapper over pulselab)."""

from __future__ import annotations

import argparse

import dash
import dash_mantine_components as dmc

from pulselab_studio.callbacks import register_callbacks
from pulselab_studio.layout import build_layout
from pulselab_studio.state import WorkspaceStore


def create_app(default_data_dir: str | None = None) -> dash.Dash:
    """Create and configure a PulseLab Studio Dash application instance."""
    # dash-mantine-components v3 requires React 19.2.4+ (bundled in Dash >= 4.5)
    dash._dash_renderer._set_react_version("19.2.4")
    app = dash.Dash(
        __name__,
        title="PulseLab Studio",
        external_stylesheets=dmc.styles.ALL,
        suppress_callback_exceptions=True,
    )
    store = WorkspaceStore()
    app.layout = build_layout(default_data_dir=default_data_dir)
    register_callbacks(app, store)
    return app


def main(argv: list[str] | None = None) -> None:
    """Launch PulseLab Studio locally."""
    parser = argparse.ArgumentParser(
        prog="pulselab-studio",
        description="Interactive Plotly Dash workspace and Colab notebook generator built on pulselab.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Host address to bind (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8050, help="Port to listen on (default: 8050).")
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Default local folder path shown in the Data & Runs browser.",
    )
    parser.add_argument("--debug", action="store_true", help="Enable Dash debug hot-reloading.")
    args = parser.parse_args(argv)

    app = create_app(default_data_dir=args.data_dir)
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
