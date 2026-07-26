param(
    [string]$PythonLauncher = "py",
    [string]$PythonVersion = "-3.11"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$detector = Join-Path $root "detector"
$venv = Join-Path $detector ".venv"

& $PythonLauncher $PythonVersion -m venv $venv
if ($LASTEXITCODE -ne 0) { throw "创建 Python 虚拟环境失败" }
$pythonExe = Join-Path $venv "Scripts/python.exe"
& $pythonExe -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw "升级 pip 失败" }
& $pythonExe -m pip install -r (Join-Path $detector "requirements.txt")
if ($LASTEXITCODE -ne 0) { throw "安装检测端依赖失败" }

Write-Host "检测端环境已完成。运行："
Write-Host "  .\scripts\run_detector.ps1"
