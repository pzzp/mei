#Requires -RunAsAdministrator
<#
.SYNOPSIS
    Installs and registers the Mei Windows TSF IME (`mei_tsf.dll`) and `mei-server.exe`.

.DESCRIPTION
    Copies binaries to `C:\Program Files\Mei`, copies compiled dictionaries/LM to
    `C:\ProgramData\Mei\compiled`, grants `ALL APPLICATION PACKAGES` (`*S-1-15-2-1`)
    read/execute permissions so UWP/AppContainer apps (Edge, Notepad, Terminal) can
    load the DLL and read dictionaries, registers `mei_tsf.dll` via `regsvr32`, and
    starts `mei-server.exe`.
#>

[CmdletBinding()]
param(
    [string]$BinDir = '',
    [string]$DataDir = '',
    [string]$InstallDir = 'C:\Program Files\Mei',
    [string]$ProgramDataRoot = 'C:\ProgramData\Mei',
    [switch]$NoStart
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$repoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)

if ([string]::IsNullOrWhiteSpace($BinDir)) {
    $candidates = @(
        (Join-Path $repoRoot 'target\x86_64-pc-windows-msvc\release'),
        (Join-Path $repoRoot 'target\release'),
        $PSScriptRoot
    )
    foreach ($dir in $candidates) {
        if ((Test-Path (Join-Path $dir 'mei_tsf.dll')) -and (Test-Path (Join-Path $dir 'mei-server.exe'))) {
            $BinDir = $dir
            break
        }
    }
}

if ([string]::IsNullOrWhiteSpace($BinDir)) {
    throw "Could not locate mei_tsf.dll and mei-server.exe. Build release binaries first or pass -BinDir <path>."
}

if ([string]::IsNullOrWhiteSpace($DataDir)) {
    $dataCandidates = @(
        (Join-Path $repoRoot 'data\compiled'),
        (Join-Path $PSScriptRoot 'compiled')
    )
    foreach ($dir in $dataCandidates) {
        if (Test-Path $dir) {
            $DataDir = $dir
            break
        }
    }
}

$srcDll = Join-Path $BinDir 'mei_tsf.dll'
$srcServer = Join-Path $BinDir 'mei-server.exe'
if (-not (Test-Path $srcDll)) {
    throw "Missing required binary: $srcDll"
}
if (-not (Test-Path $srcServer)) {
    throw "Missing required binary: $srcServer"
}

$compiledDataDir = Join-Path $ProgramDataRoot 'compiled'

Write-Host "[1/5] Stopping any running mei-server.exe..."
Get-Process -Name 'mei-server' -ErrorAction SilentlyContinue | Stop-Process -Force
Start-Sleep -Milliseconds 300

Write-Host "[2/5] Copying binaries to $InstallDir and dictionaries to $compiledDataDir..."
New-Item -ItemType Directory -Path $InstallDir -Force | Out-Null
New-Item -ItemType Directory -Path $compiledDataDir -Force | Out-Null

$dstDll = Join-Path $InstallDir 'mei_tsf.dll'
$dstServer = Join-Path $InstallDir 'mei-server.exe'
Copy-Item -Path $srcDll -Destination $dstDll -Force
Copy-Item -Path $srcServer -Destination $dstServer -Force

if (-not [string]::IsNullOrWhiteSpace($DataDir) -and (Test-Path $DataDir)) {
    $dictFiles = Get-ChildItem -Path $DataDir -Filter '*.mei*' -File -ErrorAction SilentlyContinue
    if ($null -eq $dictFiles -or $dictFiles.Count -eq 0) {
        Write-Warning "No *.mei* compiled data files found in $DataDir."
    } else {
        foreach ($file in $dictFiles) {
            Copy-Item -Path $file.FullName -Destination (Join-Path $compiledDataDir $file.Name) -Force
        }
    }
    $neuralCandidates = @(
        (Join-Path $DataDir 'zh_neural.gguf'),
        (Join-Path $repoRoot 'experiments\mei-lm\out\gguf\mei-15m-kd-q8_0.gguf'),
        (Join-Path $repoRoot 'experiments\mei-lm\out\gguf\mei-15m-s1-q8_0.gguf')
    )
    foreach ($gguf in $neuralCandidates) {
        if (Test-Path $gguf) {
            Copy-Item -Path $gguf -Destination (Join-Path $compiledDataDir 'zh_neural.gguf') -Force
            Write-Host "  Installed neural LM: $gguf -> $compiledDataDir\zh_neural.gguf"
            break
        }
    }
} else {
    Write-Warning "Compiled data directory not found; skipped copying *.mei* files."
}

Write-Host "[3/5] Granting ALL APPLICATION PACKAGES (*S-1-15-2-1) read/execute ACLs..."
& icacls.exe $InstallDir /grant '*S-1-15-2-1:(OI)(CI)RX' /T /Q | Out-Null
if ($LASTEXITCODE -ne 0) {
    throw "icacls failed on $InstallDir (exit code $LASTEXITCODE)."
}
& icacls.exe $ProgramDataRoot /grant '*S-1-15-2-1:(OI)(CI)RX' /T /Q | Out-Null
if ($LASTEXITCODE -ne 0) {
    throw "icacls failed on $ProgramDataRoot (exit code $LASTEXITCODE)."
}

Write-Host "[4/5] Registering TSF COM server via regsvr32..."
$regProc = Start-Process -FilePath 'regsvr32.exe' -ArgumentList @('/s', "`"$dstDll`"") -Wait -PassThru
if ($regProc.ExitCode -ne 0) {
    throw "regsvr32 failed to register $dstDll (exit code $($regProc.ExitCode))."
}

if (-not $NoStart) {
    Write-Host "[5/5] Starting mei-server.exe..."
    Start-Process -FilePath $dstServer -WorkingDirectory $InstallDir -WindowStyle Hidden
} else {
    Write-Host "[5/5] Skipped starting mei-server.exe (-NoStart)."
}

Write-Host ""
Write-Host "MEI installed successfully." -ForegroundColor Green
Write-Host "  Binaries : $InstallDir"
Write-Host "  Data     : $compiledDataDir"
Write-Host "  User WAL : $env:APPDATA\Mei\user.wal (created on first use)"
Write-Host "Switch to 'MEI 输入法' with Win+Space."
