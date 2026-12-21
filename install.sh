#!/usr/bin/env bash
# PulseLab installer for Linux (and macOS)
#
# Supports installing:
#   --core     Only the standalone `pulselab` Python library
#   --studio   `pulselab` + `pulselab-studio` (Browser & dedicated --app window)
#   --desktop  `pulselab` + `pulselab-studio[desktop]` (adds native pywebview window)
#   --all      Same as --desktop plus [export,gdrive] optional extras
#
# Works both inside a cloned repository and standalone (installs from GitHub).

set -euo pipefail

REPO_URL="https://github.com/Pavarotty/PulseLab.git"
MODE=""
VENV_DIR=""
CREATE_SHORTCUTS=1

usage() {
    cat <<'EOF'
Usage: install.sh [OPTIONS]

Install modes (pick one; prompts interactively if omitted in a terminal):
  --core         Install only the standalone `pulselab` core library
  --studio       Install `pulselab` + `pulselab-studio` (browser & --app mode)
  --desktop      Install `pulselab` + `pulselab-studio[desktop]` (native window)
  --all          Install core[export,gdrive] + studio[desktop]

Options:
  --venv DIR     Target virtual environment path
                 (default: ./\.venv inside a repo, or ~/.local/share/pulselab/.venv)
  --no-shortcut  Skip creating ~/.local/bin symlink and .desktop menu shortcuts
  -h, --help     Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --core) MODE="core"; shift ;;
        --studio) MODE="studio"; shift ;;
        --desktop) MODE="desktop"; shift ;;
        --all) MODE="all"; shift ;;
        --venv)
            if [[ $# -lt 2 ]]; then
                echo "Error: --venv requires a directory path." >&2
                exit 1
            fi
            VENV_DIR="$2"
            shift 2
            ;;
        --no-shortcut) CREATE_SHORTCUTS=0; shift ;;
        -h|--help) usage; exit 0 ;;
        *)
            echo "Error: Unknown option '$1'." >&2
            usage >&2
            exit 1
            ;;
    esac
done

# Interactive prompt when no mode flag was given
if [[ -z "$MODE" ]]; then
    if [[ -t 0 ]]; then
        echo "Select PulseLab installation mode:"
        echo "  1) Core only          (pulselab Python library, no GUI)"
        echo "  2) Core + Studio App  (browser + dedicated --app window) [default]"
        echo "  3) Core + Studio + Desktop window (adds pywebview)"
        echo "  4) Everything         (core[export,gdrive] + studio[desktop])"
        printf "Choice [1-4]: "
        read -r choice
        case "${choice:-2}" in
            1) MODE="core" ;;
            2) MODE="studio" ;;
            3) MODE="desktop" ;;
            4) MODE="all" ;;
            *) echo "Invalid choice '$choice'." >&2; exit 1 ;;
        esac
    else
        MODE="studio"
    fi
fi

# Locate Python 3.10+
PYTHON_BIN=""
for cand in python3 python; do
    if command -v "$cand" >/dev/null 2>&1; then
        if "$cand" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)'; then
            PYTHON_BIN="$cand"
            break
        fi
    fi
done

if [[ -z "$PYTHON_BIN" ]]; then
    echo "Error: Python 3.10 or newer is required." >&2
    exit 1
fi

# Detect whether we are running inside a cloned PulseLab repository
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IN_REPO=0
if [[ -f "$SCRIPT_DIR/pyproject.toml" && -d "$SCRIPT_DIR/src/pulselab" && -f "$SCRIPT_DIR/studio/pyproject.toml" ]]; then
    IN_REPO=1
fi

if [[ -z "$VENV_DIR" ]]; then
    if [[ "$IN_REPO" -eq 1 ]]; then
        VENV_DIR="$SCRIPT_DIR/.venv"
    else
        VENV_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/pulselab/.venv"
    fi
fi

echo "==> Installing PulseLab (mode: $MODE)"
echo "==> Virtual environment: $VENV_DIR"

if [[ ! -d "$VENV_DIR" ]]; then
    "$PYTHON_BIN" -m venv "$VENV_DIR"
fi

VENV_PY="$VENV_DIR/bin/python"
VENV_PIP="$VENV_DIR/bin/pip"
"$VENV_PY" -m pip install --upgrade pip

if [[ "$IN_REPO" -eq 1 ]]; then
    echo "==> Source: local repository ($SCRIPT_DIR)"
    case "$MODE" in
        core)
            "$VENV_PIP" install -e "$SCRIPT_DIR"
            ;;
        studio)
            "$VENV_PIP" install -e "$SCRIPT_DIR" -e "$SCRIPT_DIR/studio"
            ;;
        desktop)
            "$VENV_PIP" install -e "$SCRIPT_DIR" -e "$SCRIPT_DIR/studio[desktop]"
            ;;
        all)
            "$VENV_PIP" install -e "$SCRIPT_DIR[export,gdrive]" -e "$SCRIPT_DIR/studio[desktop]"
            ;;
    esac
else
    echo "==> Source: GitHub ($REPO_URL)"
    case "$MODE" in
        core)
            "$VENV_PIP" install --upgrade "git+$REPO_URL"
            ;;
        studio)
            "$VENV_PIP" install --upgrade \
                "git+$REPO_URL" \
                "pulselab-studio @ git+$REPO_URL#subdirectory=studio"
            ;;
        desktop)
            "$VENV_PIP" install --upgrade \
                "git+$REPO_URL" \
                "pulselab-studio[desktop] @ git+$REPO_URL#subdirectory=studio"
            ;;
        all)
            "$VENV_PIP" install --upgrade \
                "pulselab[export,gdrive] @ git+$REPO_URL" \
                "pulselab-studio[desktop] @ git+$REPO_URL#subdirectory=studio"
            ;;
    esac
fi

# Create convenient CLI symlink and desktop application menu entries (Linux/POSIX)
if [[ "$MODE" != "core" && "$CREATE_SHORTCUTS" -eq 1 ]]; then
    LOCAL_BIN="$HOME/.local/bin"
    mkdir -p "$LOCAL_BIN"
    ln -sf "$VENV_DIR/bin/pulselab-studio" "$LOCAL_BIN/pulselab-studio"
    echo "==> Linked launcher: $LOCAL_BIN/pulselab-studio"

    if [[ "$(uname -s)" == "Linux" ]]; then
        APPS_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
        mkdir -p "$APPS_DIR"

        cat > "$APPS_DIR/pulselab-studio-app.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=PulseLab Studio (App)
Comment=Interactive oscilloscope waveform analysis workbench (dedicated browser window)
Exec="$VENV_DIR/bin/pulselab-studio" --app
Terminal=true
Categories=Science;Physics;DataVisualization;
EOF

        if [[ "$MODE" == "desktop" || "$MODE" == "all" ]]; then
            cat > "$APPS_DIR/pulselab-studio-desktop.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=PulseLab Studio (Desktop)
Comment=Interactive oscilloscope waveform analysis workbench (native desktop window)
Exec="$VENV_DIR/bin/pulselab-studio" --desktop
Terminal=false
Categories=Science;Physics;DataVisualization;
EOF
            echo "==> Created menu entries in $APPS_DIR (App & Desktop)"
        else
            rm -f "$APPS_DIR/pulselab-studio-desktop.desktop"
            echo "==> Created menu entry in $APPS_DIR (App)"
        fi
    fi

    if [[ ":$PATH:" != *":$LOCAL_BIN:"* ]]; then
        echo ""
        echo "Note: $LOCAL_BIN is not currently in your PATH."
        echo "Add this line to ~/.bashrc or ~/.zshrc to run 'pulselab-studio' directly:"
        echo "    export PATH=\"\$HOME/.local/bin:\$PATH\""
    fi
fi

echo ""
echo "PulseLab installation complete!"
if [[ "$MODE" == "core" ]]; then
    echo "Activate environment: source \"$VENV_DIR/bin/activate\""
    echo "Then in Python:       import pulselab as pl"
else
    echo "Launch in browser:    \"$VENV_DIR/bin/pulselab-studio\" --port 8050"
    echo "Launch app window:    \"$VENV_DIR/bin/pulselab-studio\" --app"
    if [[ "$MODE" == "desktop" || "$MODE" == "all" ]]; then
        echo "Launch desktop win:   \"$VENV_DIR/bin/pulselab-studio\" --desktop"
    fi
fi
