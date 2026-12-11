<#
.SYNOPSIS
Direct standalone CLI launcher for SIXTY (no GUI launcher required).
.EXAMPLE
.\Run-SIXTY-CLI.ps1 -GameExe "D:\Games\Title\game_scarlett_master.exe"
.\Run-SIXTY-CLI.ps1 -GameExe "D:\Games\Title\game_scarlett_master.exe" -Console series-s
.\Run-SIXTY-CLI.ps1 -GameExe "D:\Games\Title\game_scarlett_master.exe" -Profile -LogFile .\profile-60fps.log
#>
param(
    [Parameter(Mandatory=$true)][string]$GameExe,
    [ValidateSet('series-x','series-s')][string]$Console = 'series-x',
    [string]$DataDir = (Join-Path $PSScriptRoot 'user-data\data'),
    [string]$CacheDir = (Join-Path $PSScriptRoot 'user-data\cache'),
    [string]$Resolution = '',
    [switch]$ShowIntro,
    [switch]$Profile,
    [string]$LogFile = ''
)
$ErrorActionPreference = 'Stop'
$exeFull = (Resolve-Path -LiteralPath $GameExe).Path
$gameDir = Split-Path -Parent $exeFull
New-Item -ItemType Directory -Path $DataDir, (Join-Path $CacheDir 'runtime'), (Join-Path $CacheDir 'shaders'), (Join-Path $CacheDir 'dstorage') -Force | Out-Null

# Locate runtime executable (portable release layout OR source cargo target/release)
$runtimeExe = @(
    (Join-Path $PSScriptRoot 'bin\runtime\larp.exe'),
    (Join-Path $PSScriptRoot 'bin\runtime\vodka.exe'),
    (Join-Path $PSScriptRoot 'target\release\vodka.exe'),
    (Join-Path $PSScriptRoot 'target\release\larp.exe')
) | Where-Object { Test-Path $_ } | Select-Object -First 1

if (-not $runtimeExe) {
    throw "Runtime executable not found. Download the release zip or run 'cargo build --release -p larp'."
}
$runtimeDir = Split-Path -Parent $runtimeExe

$env:LARP_GAME_DIR = $gameDir
$env:LARP_DATA_DIR = $DataDir
$env:LARP_CACHE_DIR = Join-Path $CacheDir 'runtime'
$env:LARP_SHADER_CACHE_DIR = Join-Path $CacheDir 'shaders'
$env:LARP_DSTORAGE_CACHE_DIR = Join-Path $CacheDir 'dstorage'
if (Test-Path (Join-Path $PSScriptRoot 'bin\dlss')) { $env:LARP_DLSS_PATH = Join-Path $PSScriptRoot 'bin\dlss' }
if (Test-Path (Join-Path $PSScriptRoot 'bin\fsr'))  { $env:LARP_FSR_PATH  = Join-Path $PSScriptRoot 'bin\fsr' }
if (Test-Path (Join-Path $runtimeDir 'shader-replace')) { $env:LARP_SHADER_REPLACE = Join-Path $runtimeDir 'shader-replace' }
if ($Resolution) { $env:LARP_RESOLUTION = $Resolution }

if ($Profile) {
    $env:LARP_CARD_TIMES = '1'
    $env:LARP_PHASE_TIMES = '1'
    $env:LARP_CPU_BREAKDOWN = '1'
    $env:LARP_MEM_LOG = '1'
}

$argsList = @('run', $exeFull, '--execute', '--console', $Console)
if (-not $ShowIntro) { $argsList += @('--', '-skipToIIS') }
Push-Location $runtimeDir
try {
    if ($LogFile) {
        $logParent = Split-Path -Parent $LogFile
        if ($logParent -and -not (Test-Path $logParent)) { New-Item -ItemType Directory -Force -Path $logParent | Out-Null }
        & $runtimeExe @argsList *>&1 | Tee-Object -FilePath $LogFile
    } else {
        & $runtimeExe @argsList
    }
} finally {
    Pop-Location
}