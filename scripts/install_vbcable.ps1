# Automated VB-Cable Virtual Microphone Installer (Downloads to E:\, runs official setup as Admin)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$DlDir = Join-Path $Root ".build_cache\vbcable"
New-Item -ItemType Directory -Force -Path $DlDir | Out-Null

$ZipPath = Join-Path $DlDir "VBCABLE_Driver_Pack45.zip"
$Url = "https://download.vb-audio.com/Download_CABLE/VBCABLE_Driver_Pack45.zip"

Write-Host "[1/3] Downloading official VB-Cable Driver Pack (1.3 MB) to $DlDir ..."
Invoke-WebRequest -Uri $Url -OutFile $ZipPath -UseBasicParsing

Write-Host "[2/3] Extracting driver package on E:\ ..."
Expand-Archive -Path $ZipPath -DestinationPath $DlDir -Force

$SetupExe = if ([Environment]::Is64BitOperatingSystem) {
    Join-Path $DlDir "VBCABLE_Setup_x64.exe"
} else {
    Join-Path $DlDir "VBCABLE_Setup.exe"
}

if (-not (Test-Path $SetupExe)) {
    Write-Error "Installer binary not found at $SetupExe"
    exit 1
}

Write-Host "[3/3] Launching VB-Cable Setup (Accept Windows UAC prompt, then click 'Install Driver')..."
Start-Process -FilePath $SetupExe -WorkingDirectory $DlDir -Verb RunAs -Wait

Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $DlDir
Write-Host "[+] Done! Click 'Refresh' inside VoxShield Studio -> 'CABLE Input' will be auto-selected."
