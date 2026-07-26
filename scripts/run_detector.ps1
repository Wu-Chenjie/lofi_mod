param(
    [switch]$NoPreview,
    [string]$Config = ""
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$detector = Join-Path $root "detector"
$pythonExe = Join-Path $detector ".venv/Scripts/python.exe"
if (-not (Test-Path $pythonExe)) {
    throw "未找到 detector/.venv，请先运行 .\scripts\setup_detector.ps1"
}
if ([string]::IsNullOrWhiteSpace($Config)) {
    $Config = Join-Path $detector "config.yaml"
}
$arguments = @((Join-Path $detector "main.py"), "--config", $Config)
if ($NoPreview) { $arguments += "--no-preview" }
& $pythonExe @arguments
