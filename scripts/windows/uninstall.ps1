#Requires -RunAsAdministrator
<#
.SYNOPSIS
    Unregisters and removes the Mei Windows TSF IME while preserving user memory.

.DESCRIPTION
    Stops `mei-server.exe`, unregisters `mei_tsf.dll` via `regsvr32 /u /s`, and removes
    `C:\Program Files\Mei` and `C:\ProgramData\Mei`. Preserves `%APPDATA%\Mei\user.wal`.
#>

[CmdletBinding()]
param(
    [string]$InstallDir = 'C:\Program Files\Mei',
    [string]$ProgramDataRoot = 'C:\ProgramData\Mei'
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

Write-Host "[1/3] Stopping mei-server.exe..."
Get-Process -Name 'mei-server' -ErrorAction SilentlyContinue | Stop-Process -Force
Start-Sleep -Milliseconds 300

$dllPath = Join-Path $InstallDir 'mei_tsf.dll'
if (Test-Path $dllPath) {
    Write-Host "[2/3] Unregistering TSF COM server via regsvr32 /u..."
    $regProc = Start-Process -FilePath 'regsvr32.exe' -ArgumentList @('/u', '/s', "`"$dllPath`"") -Wait -PassThru
    if ($regProc.ExitCode -ne 0) {
        Write-Warning "regsvr32 /u returned exit code $($regProc.ExitCode); continuing cleanup."
    }
} else {
    Write-Host "[2/3] $dllPath not found; skipping regsvr32 /u."
}

Write-Host "[3/3] Cleaning installation directories..."
$hadLockedFiles = $false

foreach ($dir in @($InstallDir, $ProgramDataRoot)) {
    if (Test-Path $dir) {
        try {
            Remove-Item -Path $dir -Recurse -Force -ErrorAction Stop
            Write-Host "  Removed $dir"
        } catch {
            $hadLockedFiles = $true
            Write-Warning "Could not fully remove ${dir}: $($_.Exception.Message)"
        }
    }
}

Write-Host ""
if ($hadLockedFiles) {
    Write-Warning "Some files (typically mei_tsf.dll) are still loaded by active desktop apps."
    Write-Host "Sign out / restart Windows (or close apps using the IME), then delete '$InstallDir'."
} else {
    Write-Host "Mei IME uninstalled cleanly." -ForegroundColor Green
}
Write-Host "Preserved user memory at: $env:APPDATA\Mei\user.wal"
