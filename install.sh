#!/usr/bin/env bash
# PulseLab installer, updater, and uninstaller for Linux (and macOS)
#
# Supports:
#   --core       Install only the standalone `pulselab` Python library
#   --studio     Install `pulselab` + `pulselab-studio` (Browser & dedicated --app window)
#   --desktop    Install `pulselab` + `pulselab-studio[desktop]` (adds native pywebview window)
#   --all        Same as --desktop plus [export,gdrive] optional extras
#   --update     Update an existing PulseLab installation in place (auto-detects edition)
#   --uninstall  Remove PulseLab virtual environment, launcher symlink, and desktop shortcuts
#
# Works both inside a cloned repository and standalone (installs/updates from GitHub).

set -euo pipefail

REPO_URL="https://github.com/Pavarotty/PulseLab.git"
ACTION="install"
MODE=""
VENV_DIR=""
CREATE_SHORTCUTS=1
DO_GIT_PULL=1
ASSUME_YES=0

usage() {
    cat <<'EOF'
Usage: install.sh [ACTION / MODE] [OPTIONS]

Install modes (pick one; prompts interactively if omitted in a terminal):
  --core         Install only the standalone `pulselab` core library
  --studio       Install `pulselab` + `pulselab-studio` (browser & --app mode)
  --desktop      Install `pulselab` + `pulselab-studio[desktop]` (native window)
  --all          Install core[export,gdrive] + studio[desktop]

Maintenance actions:
  --update       Update an existing installation (pulls git repo if cloned and upgrades packages;
                 combine with --core/--studio/--desktop/--all to change edition while updating)
  --uninstall    Uninstall PulseLab (removes venv, ~/.local/bin symlink, and .desktop shortcuts)

Options:
  --venv DIR     Target virtual environment path
                 (default: ./.venv inside a repo, or ~/.local/share/pulselab/.venv)
  --no-shortcut  Skip creating ~/.local/bin symlink and .desktop menu shortcuts
  --no-pull      With --update inside a git clone, skip `git pull --ff-only`
  -y, --yes      Skip confirmation prompt when uninstalling
  -h, --help     Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --core) MODE="core"; shift ;;
        --studio) MODE="studio"; shift ;;
        --desktop) MODE="desktop"; shift ;;
        --all) MODE="all"; shift ;;
        --update) ACTION="update"; shift ;;
        --uninstall) ACTION="uninstall"; shift ;;
        --venv)
            if [[ $# -lt 2 ]]; then
                echo "Error: --venv requires a directory path." >&2
                exit 1
            fi
            VENV_DIR="$2"
            shift 2
            ;;
        --no-shortcut) CREATE_SHORTCUTS=0; shift ;;
        --no-pull) DO_GIT_PULL=0; shift ;;
        -y|--yes) ASSUME_YES=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *)
            echo "Error: Unknown option '$1'." >&2
            usage >&2
            exit 1
            ;;
    esac
done

# Detect whether we are running inside a cloned PulseLab repository
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IN_REPO=0
if [[ -f "$SCRIPT_DIR/pyproject.toml" && -d "$SCRIPT_DIR/src/pulselab" && -f "$SCRIPT_DIR/studio/pyproject.toml" ]]; then
    IN_REPO=1
fi

DEFAULT_STANDALONE_BASE="${XDG_DATA_HOME:-$HOME/.local/share}/pulselab"
LOCAL_BIN="$HOME/.local/bin"
APPS_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/applications"

resolve_default_venv() {
    if [[ -n "$VENV_DIR" ]]; then
        return
    fi
    if [[ "$IN_REPO" -eq 1 ]]; then
        VENV_DIR="$SCRIPT_DIR/.venv"
        return
    fi
    # For update/uninstall outside a repo, also follow existing launcher symlink if present
    if [[ "$ACTION" != "install" && -L "$LOCAL_BIN/pulselab-studio" ]]; then
        local target
        target="$(readlink -f "$LOCAL_BIN/pulselab-studio" 2>/dev/null || true)"
        if [[ -n "$target" && "$target" == */bin/pulselab-studio ]]; then
            VENV_DIR="$(dirname "$(dirname "$target")")"
            return
        fi
    fi
    VENV_DIR="$DEFAULT_STANDALONE_BASE/.venv"
}

detect_installed_mode() {
    local vdir="$1"
    if [[ -f "$vdir/.pulselab-install-mode" ]]; then
        local saved
        saved="$(tr -d '[:space:]' < "$vdir/.pulselab-install-mode")"
        case "$saved" in
            core|studio|desktop|all)
                echo "$saved"
                return
                ;;
        esac
    fi
    local vpy="$vdir/bin/python"
    if [[ -x "$vpy" ]]; then
        "$vpy" - <<'PY' 2>/dev/null || echo "studio"
import importlib.util as u
has_studio = u.find_spec("pulselab_studio") is not None
has_webview = u.find_spec("webview") is not None
has_extras = (u.find_spec("gdown") is not None) or (u.find_spec("kaleido") is not None)
if not has_studio:
    print("core")
elif has_webview and has_extras:
    print("all")
elif has_webview:
    print("desktop")
else:
    print("studio")
PY
        return
    fi
    echo "studio"
}

print_installed_versions() {
    local vpy="$1"
    if [[ -x "$vpy" ]]; then
        "$vpy" - <<'PY' 2>/dev/null || true
try:
    import pulselab as pl
    core_v = getattr(pl, "CORE_VERSION", getattr(pl, "__version__", "?"))
    fc_v = getattr(pl, "FIGURE_COMPOSER_VERSION", getattr(pl, "FIGURE_STUDIO_VERSION", "?"))
    print(f"    PulseLab Core:   {core_v}")
    try:
        import pulselab_studio as pls
        st_v = getattr(pls, "STUDIO_VERSION", getattr(pls, "__version__", "?"))
        print(f"    PulseLab Studio: {st_v}")
    except Exception:
        print("    PulseLab Studio: not installed (core-only mode)")
    print(f"    Figure Composer: {fc_v}")
except Exception:
    pass
PY
    fi
}

do_uninstall() {
    resolve_default_venv
    local symlink_path="$LOCAL_BIN/pulselab-studio"
    local app_desktop="$APPS_DIR/pulselab-studio-app.desktop"
    local win_desktop="$APPS_DIR/pulselab-studio-desktop.desktop"

    local items=()
    [[ -d "$VENV_DIR" ]] && items+=("Virtual environment: $VENV_DIR")
    if [[ -L "$symlink_path" || -e "$symlink_path" ]]; then
        items+=("Launcher symlink:    $symlink_path")
    fi
    [[ -f "$app_desktop" ]] && items+=("Desktop shortcut:    $app_desktop")
    [[ -f "$win_desktop" ]] && items+=("Desktop shortcut:    $win_desktop")

    if [[ ${#items[@]} -eq 0 ]]; then
        echo "Nothing to uninstall — no PulseLab environment or shortcuts found at '$VENV_DIR'."
        exit 0
    fi

    echo "==> PulseLab uninstall will remove:"
    for item in "${items[@]}"; do
        echo "  - $item"
    done
    echo "Note: Your analysis data, .pulselab project files, and any cloned git repository are untouched."

    if [[ "$ASSUME_YES" -ne 1 ]]; then
        if [[ -t 0 ]]; then
            printf "Proceed with uninstall? [y/N]: "
            read -r ans
            case "${ans:-n}" in
                y|Y|yes|YES) ;;
                *) echo "Uninstall cancelled."; exit 0 ;;
            esac
        else
            echo "Error: Refusing to uninstall non-interactively without --yes." >&2
            exit 1
        fi
    fi

    if [[ -d "$VENV_DIR" ]]; then
        rm -rf "$VENV_DIR"
        echo "==> Removed $VENV_DIR"
    fi
    if [[ -L "$symlink_path" || -e "$symlink_path" ]]; then
        rm -f "$symlink_path"
        echo "==> Removed $symlink_path"
    fi
    if [[ -f "$app_desktop" ]]; then
        rm -f "$app_desktop"
        echo "==> Removed $app_desktop"
    fi
    if [[ -f "$win_desktop" ]]; then
        rm -f "$win_desktop"
        echo "==> Removed $win_desktop"
    fi

    # Remove standalone base folder only if it is now completely empty
    if [[ -d "$DEFAULT_STANDALONE_BASE" ]]; then
        rmdir "$DEFAULT_STANDALONE_BASE" 2>/dev/null || true
    fi

    echo ""
    echo "PulseLab has been uninstalled."
    exit 0
}

# Interactive prompt when no action/mode flag was given
if [[ "$ACTION" == "install" && -z "$MODE" ]]; then
    if [[ -t 0 ]]; then
        echo "Select PulseLab action / installation mode:"
        echo "  1) Core only          (pulselab Python library, no GUI)"
        echo "  2) Core + Studio App  (browser + dedicated --app window) [default]"
        echo "  3) Core + Studio + Desktop window (adds pywebview)"
        echo "  4) Everything         (core[export,gdrive] + studio[desktop])"
        echo "  5) Update existing installation"
        echo "  6) Uninstall PulseLab"
        printf "Choice [1-6]: "
        read -r choice
        case "${choice:-2}" in
            1) ACTION="install"; MODE="core" ;;
            2) ACTION="install"; MODE="studio" ;;
            3) ACTION="install"; MODE="desktop" ;;
            4) ACTION="install"; MODE="all" ;;
            5) ACTION="update" ;;
            6) ACTION="uninstall" ;;
            *) echo "Invalid choice '$choice'." >&2; exit 1 ;;
        esac
    else
        MODE="studio"
    fi
fi

if [[ "$ACTION" == "uninstall" ]]; then
    do_uninstall
fi

resolve_default_venv

if [[ "$ACTION" == "update" ]]; then
    if [[ ! -d "$VENV_DIR" ]]; then
        echo "Error: No existing PulseLab virtual environment found at '$VENV_DIR'." >&2
        echo "Run './install.sh' to install first, or pass '--venv /path/to/.venv'." >&2
        exit 1
    fi
    if [[ -z "$MODE" ]]; then
        MODE="$(detect_installed_mode "$VENV_DIR")"
    fi
    echo "==> Updating PulseLab (mode: $MODE)"
    echo "==> Virtual environment: $VENV_DIR"

    if [[ "$IN_REPO" -eq 1 && "$DO_GIT_PULL" -eq 1 && -d "$SCRIPT_DIR/.git" ]] && command -v git >/dev/null 2>&1; then
        if git -C "$SCRIPT_DIR" diff-index --quiet HEAD -- 2>/dev/null; then
            echo "==> Pulling latest commits from git remote..."
            git -C "$SCRIPT_DIR" pull --ff-only || echo "Warning: 'git pull --ff-only' could not fast-forward; continuing with local files."
        else
            echo "Note: Local uncommitted changes detected — skipping 'git pull' and updating from local repository."
        fi
    fi
else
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

    echo "==> Installing PulseLab (mode: $MODE)"
    echo "==> Virtual environment: $VENV_DIR"

    if [[ ! -d "$VENV_DIR" ]]; then
        "$PYTHON_BIN" -m venv "$VENV_DIR"
    fi
fi

VENV_PY="$VENV_DIR/bin/python"
VENV_PIP="$VENV_DIR/bin/pip"
"$VENV_PY" -m pip install --upgrade pip

if [[ "$IN_REPO" -eq 1 ]]; then
    echo "==> Source: local repository ($SCRIPT_DIR)"
    PIP_FLAGS=()
    if [[ "$ACTION" == "update" ]]; then
        PIP_FLAGS=(--upgrade)
    fi
    case "$MODE" in
        core)
            "$VENV_PIP" install "${PIP_FLAGS[@]}" -e "$SCRIPT_DIR"
            ;;
        studio)
            "$VENV_PIP" install "${PIP_FLAGS[@]}" -e "$SCRIPT_DIR" -e "$SCRIPT_DIR/studio"
            ;;
        desktop)
            "$VENV_PIP" install "${PIP_FLAGS[@]}" -e "$SCRIPT_DIR" -e "$SCRIPT_DIR/studio[desktop]"
            ;;
        all)
            "$VENV_PIP" install "${PIP_FLAGS[@]}" -e "$SCRIPT_DIR[export,gdrive]" -e "$SCRIPT_DIR/studio[desktop]"
            ;;
    esac
else
    echo "==> Source: GitHub ($REPO_URL)"
    PIP_FLAGS=(--upgrade)
    if [[ "$ACTION" == "update" ]]; then
        # Force git checkout refresh even if version string has not bumped
        PIP_FLAGS=(--upgrade --upgrade-strategy eager)
    fi
    case "$MODE" in
        core)
            "$VENV_PIP" install "${PIP_FLAGS[@]}" "git+$REPO_URL"
            ;;
        studio)
            "$VENV_PIP" install "${PIP_FLAGS[@]}" \
                "git+$REPO_URL" \
                "pulselab-studio @ git+$REPO_URL#subdirectory=studio"
            ;;
        desktop)
            "$VENV_PIP" install "${PIP_FLAGS[@]}" \
                "git+$REPO_URL" \
                "pulselab-studio[desktop] @ git+$REPO_URL#subdirectory=studio"
            ;;
        all)
            "$VENV_PIP" install "${PIP_FLAGS[@]}" \
                "pulselab[export,gdrive] @ git+$REPO_URL" \
                "pulselab-studio[desktop] @ git+$REPO_URL#subdirectory=studio"
            ;;
    esac
fi

# Persist chosen mode so future `--update` remembers it automatically
printf '%s\n' "$MODE" > "$VENV_DIR/.pulselab-install-mode"

# Create or refresh convenient CLI symlink and desktop application menu entries (Linux/POSIX)
if [[ "$MODE" != "core" && "$CREATE_SHORTCUTS" -eq 1 ]]; then
    mkdir -p "$LOCAL_BIN"
    ln -sf "$VENV_DIR/bin/pulselab-studio" "$LOCAL_BIN/pulselab-studio"
    echo "==> Linked launcher: $LOCAL_BIN/pulselab-studio"

    if [[ "$(uname -s)" == "Linux" ]]; then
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
if [[ "$ACTION" == "update" ]]; then
    echo "PulseLab update complete!"
else
    echo "PulseLab installation complete!"
fi
print_installed_versions "$VENV_PY"
echo ""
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
