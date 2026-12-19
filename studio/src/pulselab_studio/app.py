"""Application factory and CLI entrypoint for PulseLab Studio v2 (3-zone Dash workbench)."""

from __future__ import annotations

import argparse

import dash
import dash_mantine_components as dmc

from pulselab_studio.callbacks import register_callbacks
from pulselab_studio.layout import build_layout
from pulselab_studio.models import SessionStore


REQUIRED_REACT_VERSION = "19.2.4"


def create_app(default_data_dir: str | None = None) -> dash.Dash:
    """Create and configure a PulseLab Studio Dash application instance."""
    # dash-mantine-components >= 3.0 requires React 19.2.4+ (Dash 4.x defaults to React 18).
    dash._dash_renderer._set_react_version(REQUIRED_REACT_VERSION)

    app = dash.Dash(
        __name__,
        title="PulseLab Studio",
        external_stylesheets=dmc.styles.ALL,
        suppress_callback_exceptions=True,
    )
    store = SessionStore()
    app.layout = build_layout(default_data_dir=default_data_dir)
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
    parser.add_argument("--debug", action="store_true", help="Enable Dash debug hot-reloading.")
    args = parser.parse_args(argv)

    app = create_app(default_data_dir=args.data_dir)
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
