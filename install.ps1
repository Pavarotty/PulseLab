# PulseLab installer for Windows (PowerShell)
#
# Supports installing:
#   -Mode core     Only the standalone `pulselab` Python library
#   -Mode studio   `pulselab` + `pulselab-studio` (browser & dedicated --app window)
#   -Mode desktop  `pulselab` + `pulselab-studio[desktop]` (adds native pywebview window)
#   -Mode all      Same as desktop plus [export,gdrive] optional extras
#
# Works both inside a cloned repository and standalone (installs from GitHub).

[CmdletBinding()]
param(
    [ValidateSet("core", "studio", "desktop", "all", "")]
    [string]$Mode = "",
    [string]$VenvPath = "",
    [switch]$NoShortcut
)

$ErrorActionPreference = "Stop"
$RepoUrl = "https://github.com/Pavarotty/PulseLab.git"

# Interactive menu when -Mode is omitted
if ([string]::IsNullOrWhiteSpace($Mode)) {
    if ([Environment]::UserInteractive) {
        Write-Host "Select PulseLab installation mode:"
        Write-Host "  1) Core only          (pulselab Python library, no GUI)"
        Write-Host "  2) Core + Studio App  (browser + dedicated --app window) [default]"
        Write-Host "  3) Core + Studio + Desktop window (adds pywebview)"
        Write-Host "  4) Everything         (core[export,gdrive] + studio[desktop])"
        $choice = Read-Host "Choice [1-4]"
        if ([string]::IsNullOrWhiteSpace($choice)) { $choice = "2" }
        switch ($choice) {
            "1" { $Mode = "core" }
            "2" { $Mode = "studio" }
            "3" { $Mode = "desktop" }
            "4" { $Mode = "all" }
            default { throw "Invalid choice '$choice'." }
        }
    } else {
        $Mode = "studio"
    }
}

# Locate Python 3.10+
$PyLauncher = $null
$PyArgs = @()
if (Get-Command "py" -ErrorAction SilentlyContinue) {
    & py -3 -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" 2>$null
    if ($LASTEXITCODE -eq 0) {
        $PyLauncher = "py"
        $PyArgs = @("-3")
    }
}
if (-not $PyLauncher -and (Get-Command "python" -ErrorAction SilentlyContinue)) {
    & python -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" 2>$null
    if ($LASTEXITCODE -eq 0) {
        $PyLauncher = "python"
        $PyArgs = @()
    }
}
if (-not $PyLauncher) {
    throw "Python 3.10 or newer is required. Install Python from https://www.python.org/downloads/ and re-run."
}

# Detect local repository vs standalone GitHub install
$ScriptDir = if ($PSScriptRoot) { $PSScriptRoot } else { (Get-Location).Path }
$InRepo = (Test-Path (Join-Path $ScriptDir "pyproject.toml")) -and
          (Test-Path (Join-Path $ScriptDir "src\pulselab")) -and
          (Test-Path (Join-Path $ScriptDir "studio\pyproject.toml"))

if ([string]::IsNullOrWhiteSpace($VenvPath)) {
    if ($InRepo) {
        $VenvPath = Join-Path $ScriptDir ".venv"
    } else {
        $VenvPath = Join-Path $env:LOCALAPPDATA "PulseLab\.venv"
    }
}

Write-Host "==> Installing PulseLab (mode: $Mode)" -ForegroundColor Cyan
Write-Host "==> Virtual environment: $VenvPath"

if (-not (Test-Path $VenvPath)) {
    & $PyLauncher @PyArgs -m venv $VenvPath
    if ($LASTEXITCODE -ne 0) { throw "Failed to create virtual environment." }
}

$VenvPy = Join-Path $VenvPath "Scripts\python.exe"
$VenvStudio = Join-Path $VenvPath "Scripts\pulselab-studio.exe"

& $VenvPy -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw "Failed to upgrade pip." }

if ($InRepo) {
    Write-Host "==> Source: local repository ($ScriptDir)"
    $StudioDir = Join-Path $ScriptDir "studio"
    switch ($Mode) {
        "core"    { & $VenvPy -m pip install -e $ScriptDir }
        "studio"  { & $VenvPy -m pip install -e $ScriptDir -e $StudioDir }
        "desktop" { & $VenvPy -m pip install -e $ScriptDir -e "$StudioDir[desktop]" }
        "all"     { & $VenvPy -m pip install -e "$ScriptDir[export,gdrive]" -e "$StudioDir[desktop]" }
    }
} else {
    Write-Host "==> Source: GitHub ($RepoUrl)"
    switch ($Mode) {
        "core"    { & $VenvPy -m pip install --upgrade "git+$RepoUrl" }
        "studio"  { & $VenvPy -m pip install --upgrade "git+$RepoUrl" "pulselab-studio @ git+$RepoUrl#subdirectory=studio" }
        "desktop" { & $VenvPy -m pip install --upgrade "git+$RepoUrl" "pulselab-studio[desktop] @ git+$RepoUrl#subdirectory=studio" }
        "all"     { & $VenvPy -m pip install --upgrade "pulselab[export,gdrive] @ git+$RepoUrl" "pulselab-studio[desktop] @ git+$RepoUrl#subdirectory=studio" }
    }
}
if ($LASTEXITCODE -ne 0) { throw "pip install failed." }

# Create Desktop shortcuts for Studio modes
if ($Mode -ne "core" -and -not $NoShortcut) {
    $DesktopDir = [Environment]::GetFolderPath("Desktop")
    $WshShell = New-Object -ComObject WScript.Shell

    $AppShortcutPath = Join-Path $DesktopDir "PulseLab Studio (App).lnk"
    $AppShortcut = $WshShell.CreateShortcut($AppShortcutPath)
    $AppShortcut.TargetPath = $VenvStudio
    $AppShortcut.Arguments = "--app"
    $AppShortcut.WorkingDirectory = if ($InRepo) { $ScriptDir } else { $env:USERPROFILE }
    $AppShortcut.Description = "Launch PulseLab Studio in a dedicated browser app window"
    $AppShortcut.Save()
    Write-Host "==> Created shortcut: $AppShortcutPath"

    $DeskShortcutPath = Join-Path $DesktopDir "PulseLab Studio (Desktop).lnk"
    if ($Mode -eq "desktop" -or $Mode -eq "all") {
        $DeskShortcut = $WshShell.CreateShortcut($DeskShortcutPath)
        $DeskShortcut.TargetPath = $VenvStudio
        $DeskShortcut.Arguments = "--desktop"
        $DeskShortcut.WorkingDirectory = if ($InRepo) { $ScriptDir } else { $env:USERPROFILE }
        $DeskShortcut.Description = "Launch PulseLab Studio in a native desktop window"
        $DeskShortcut.Save()
        Write-Host "==> Created shortcut: $DeskShortcutPath"
    } elseif (Test-Path $DeskShortcutPath) {
        Remove-Item $DeskShortcutPath -Force
    }
}

Write-Host ""
Write-Host "PulseLab installation complete!" -ForegroundColor Green
if ($Mode -eq "core") {
    Write-Host "Activate environment: `"$VenvPath\Scripts\Activate.ps1`""
    Write-Host "Then in Python:       import pulselab as pl"
} else {
    Write-Host "Launch in browser:    `"$VenvStudio`" --port 8050"
    Write-Host "Launch app window:    `"$VenvStudio`" --app"
    if ($Mode -eq "desktop" -or $Mode -eq "all") {
        Write-Host "Launch desktop win:   `"$VenvStudio`" --desktop"
    }
}
