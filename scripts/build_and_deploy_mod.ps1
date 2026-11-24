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
    throw "BepInEx 5 was not found at $bepInEx. Install BepInEx 5 x64 and start the game once before deploying."
}
$managed = Get-ChildItem -Path $GameRoot -Directory -Filter "*_Data" |
    ForEach-Object { Join-Path $_.FullName "Managed" } |
    Where-Object { Test-Path (Join-Path $_ "UnityEngine.CoreModule.dll") } |
    Select-Object -First 1
if (-not $managed) {
    throw "No *_Data/Managed directory was found. This project requires Unity Mono with BepInEx 5, not IL2CPP."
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
        throw "The game is missing a Unity module required by the mod: $module"
    }
}

dotnet build $project -c $Configuration -p:BepInExDir="$bepInEx" -p:GameManagedDir="$managed"
if ($LASTEXITCODE -ne 0) { throw "Mod build failed" }

$destination = Join-Path $bepInEx "plugins/CongyinReminder"
New-Item -ItemType Directory -Force -Path $destination | Out-Null
$dll = Join-Path $root "CongyinReminderMod/bin/$Configuration/netstandard2.1/CongyinReminderMod.dll"
$timestamp = Get-Date -Format "yyyyMMdd-HHmmss"
$backupRoot = Join-Path $bepInEx "backups/CongyinReminder"
$legacyBackup = Join-Path $destination "backups"
New-Item -ItemType Directory -Force -Path $backupRoot | Out-Null
if (Test-Path -LiteralPath $legacyBackup -PathType Container) {
    $legacyMigration = Join-Path $backupRoot "migrated-from-plugins-$timestamp"
    if (Test-Path -LiteralPath $legacyMigration) {
        throw "Legacy backup migration destination already exists: $legacyMigration"
    }
    Move-Item -LiteralPath $legacyBackup -Destination $legacyMigration
    Write-Host "Moved legacy plugin backups to $legacyMigration"
}
$backup = Join-Path $backupRoot $timestamp
New-Item -ItemType Directory -Force -Path $backup | Out-Null
$installedDll = Join-Path $destination "CongyinReminderMod.dll"
$generatedConfig = Join-Path $bepInEx "config/com.lofi.congyin-reminder.cfg"
if (Test-Path $installedDll) {
    Copy-Item $installedDll (Join-Path $backup "CongyinReminderMod.dll") -Force
}
if (Test-Path $generatedConfig) {
    Copy-Item $generatedConfig (Join-Path $backup "com.lofi.congyin-reminder.cfg") -Force
}
$pathFile = Join-Path $destination "detector-path.txt"
if (Test-Path -LiteralPath $pathFile) {
    Copy-Item -LiteralPath $pathFile -Destination $backup -Force
}
Copy-Item $dll $destination -Force
$detectorPath = Join-Path $root "detector"
Set-Content -LiteralPath $pathFile -Value $detectorPath -Encoding UTF8
$audioSource = Join-Path $root "CongyinReminderMod/audio"
Copy-Item $audioSource $destination -Recurse -Force
Write-Host "Deployed to $destination"
Write-Host "Pre-deployment backup: $backup"
Write-Host "Configuration: BepInEx/config/com.lofi.congyin-reminder.cfg; F8/F9 debug hotkeys are disabled by default"
