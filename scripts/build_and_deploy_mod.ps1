param(
    [Parameter(Mandatory = $true)]
    [string]$GameRoot,
    [ValidateSet("Debug", "Release")]
    [string]$Configuration = "Release"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$project = Join-Path $root "CongyinReminderMod/CongyinReminderMod.csproj"
$bepInEx = Join-Path $GameRoot "BepInEx"
if (-not (Test-Path (Join-Path $bepInEx "core/BepInEx.dll"))) {
    throw "未找到 BepInEx 5：$bepInEx。请先把 BepInEx 5 x64 解压到游戏根目录并启动游戏一次。"
}
$managed = Get-ChildItem -Path $GameRoot -Directory -Filter "*_Data" |
    ForEach-Object { Join-Path $_.FullName "Managed" } |
    Where-Object { Test-Path (Join-Path $_ "UnityEngine.CoreModule.dll") } |
    Select-Object -First 1
if (-not $managed) {
    throw "未找到 *_Data/Managed。本项目当前针对 Unity Mono + BepInEx 5；若游戏是 IL2CPP，需要改用 BepInEx 6 IL2CPP 适配。"
}
$requiredUnityModules = @(
    "UnityEngine.dll",
    "UnityEngine.AnimationModule.dll",
    "UnityEngine.AudioModule.dll",
    "UnityEngine.IMGUIModule.dll",
    "UnityEngine.ImageConversionModule.dll",
    "UnityEngine.InputLegacyModule.dll",
    "UnityEngine.JSONSerializeModule.dll",
    "UnityEngine.TextRenderingModule.dll",
    "UnityEngine.UnityWebRequestModule.dll",
    "UnityEngine.UnityWebRequestAudioModule.dll"
)
foreach ($module in $requiredUnityModules) {
    if (-not (Test-Path (Join-Path $managed $module))) {
        throw "游戏缺少 Mod 所需的 Unity 模块：$module"
    }
}

dotnet build $project -c $Configuration -p:BepInExDir="$bepInEx" -p:GameManagedDir="$managed"
if ($LASTEXITCODE -ne 0) { throw "Mod 编译失败" }

$destination = Join-Path $bepInEx "plugins/CongyinReminder"
New-Item -ItemType Directory -Force -Path $destination | Out-Null
$dll = Join-Path $root "CongyinReminderMod/bin/$Configuration/netstandard2.1/CongyinReminderMod.dll"
$timestamp = Get-Date -Format "yyyyMMdd-HHmmss"
$backup = Join-Path $destination "backups/$timestamp"
New-Item -ItemType Directory -Force -Path $backup | Out-Null
$installedDll = Join-Path $destination "CongyinReminderMod.dll"
$generatedConfig = Join-Path $bepInEx "config/com.lofi.congyin-reminder.cfg"
if (Test-Path $installedDll) {
    Copy-Item $installedDll (Join-Path $backup "CongyinReminderMod.dll") -Force
}
if (Test-Path $generatedConfig) {
    Copy-Item $generatedConfig (Join-Path $backup "com.lofi.congyin-reminder.cfg") -Force
}
Copy-Item $dll $destination -Force
$audioSource = Join-Path $root "CongyinReminderMod/audio"
Copy-Item $audioSource $destination -Recurse -Force
Write-Host "已部署到 $destination"
Write-Host "部署前备份：$backup"
Write-Host "配置会生成在 BepInEx/config/com.lofi.congyin-reminder.cfg；F8/F9 调试热键默认关闭"
