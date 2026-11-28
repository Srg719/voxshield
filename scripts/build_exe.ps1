# Build VoxShield Windows executable (.exe) strictly on E:\ (zero C:\ temp/cache writes)
# Default mode 'onedir' launches ~15x faster than 'onefile' (no 53 MB unpack or Defender re-scan on every click)
# and compiles a tiny instant native root launcher at E:\Realtime_voicechanger\VoxShield.exe!
param(
    [ValidateSet("onedir", "onefile")]
    [string]$Mode = "onedir"
)

$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot
$VenvPy = Join-Path $Root ".venv\Scripts\python.exe"
$VenvPip = Join-Path $Root ".venv\Scripts\pip.exe"
$VenvPyi = Join-Path $Root ".venv\Scripts\pyinstaller.exe"

if (-not (Test-Path $VenvPy)) {
    Write-Error "Virtual environment not found at $VenvPy"
    exit 1
}

# Redirect ALL caches & temp folders to E:\ so C:\ SSD stays untouched
$CacheRoot = Join-Path $Root ".build_cache"
$PipCache = Join-Path $CacheRoot "pip"
$PyiCache = Join-Path $CacheRoot "pyinstaller"
$TempDir  = Join-Path $CacheRoot "temp"
New-Item -ItemType Directory -Force -Path $PipCache, $PyiCache, $TempDir | Out-Null

$env:PIP_CACHE_DIR = $PipCache
$env:PYINSTALLER_CONFIG_DIR = $PyiCache
$env:TEMP = $TempDir
$env:TMP  = $TempDir

Write-Host "[1/4] Checking PyInstaller inside .venv (cache on E:\)..."
if (-not (Test-Path $VenvPyi)) {
    & $VenvPip install --quiet pyinstaller
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Host "[2/4] Generating VoxShield .ico asset..."
& $VenvPy (Join-Path $Root "scripts\generate_icon.py")
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$IconPath = Join-Path $Root "assets\voxshield.ico"
$WorkPath = Join-Path $CacheRoot "work"
$SpecPath = $CacheRoot
$DistPath = Join-Path $Root "dist"

$ModeFlag = if ($Mode -eq "onefile") { "--onefile" } else { "--onedir" }

Write-Host "[3/4] Building VoxShield ($Mode) -> $DistPath ..."
$PyiArgs = @(
    "-m", "PyInstaller",
    "--noconfirm",
    "--clean",
    $ModeFlag,
    "--windowed",
    "--name", "VoxShield",
    "--icon", $IconPath,
    "--add-data", "$IconPath;assets",
    "--collect-data", "_sounddevice_data",
    "--collect-all", "customtkinter",
    "--hidden-import", "miniaudio",
    "--hidden-import", "_miniaudio",
    "--hidden-import", "edge_tts",
    "--hidden-import", "speech_recognition",
    "--exclude-module", "pytest",
    "--exclude-module", "pip",
    "--exclude-module", "setuptools",
    "--workpath", $WorkPath,
    "--specpath", $SpecPath,
    "--distpath", $DistPath,
    (Join-Path $Root "voxshield_app.py")
)

& $VenvPy @PyiArgs
if ($LASTEXITCODE -ne 0) {
    Write-Error "PyInstaller build failed with exit code $LASTEXITCODE"
    exit $LASTEXITCODE
}

$RootExe = Join-Path $Root "VoxShield.exe"

if ($Mode -eq "onefile") {
    $SrcExe = Join-Path $DistPath "VoxShield.exe"
    Copy-Item -Force $SrcExe $RootExe
} else {
    # Compile a tiny (~12 KB) instant zero-unpack Win32 launcher at root VoxShield.exe
    # forwarding straight to dist\VoxShield\VoxShield.exe (0 temp extraction, instant startup!)
    $Csc = "C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
    if (-not (Test-Path $Csc)) {
        $Csc = "C:\Windows\Microsoft.NET\Framework\v4.0.30319\csc.exe"
    }
    $CsFile = Join-Path $TempDir "VoxShieldLauncher.cs"
    $CsCode = @"
using System;
using System.Diagnostics;
using System.IO;
using System.Windows.Forms;

static class VoxShieldLauncher {
    [STAThread]
    static int Main(string[] args) {
        string baseDir = AppDomain.CurrentDomain.BaseDirectory;
        string target = Path.Combine(baseDir, "dist", "VoxShield", "VoxShield.exe");
        if (!File.Exists(target)) {
            MessageBox.Show("VoxShield bundle not found at:\n" + target, "VoxShield Launcher", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
        var psi = new ProcessStartInfo(target);
        psi.WorkingDirectory = baseDir;
        if (args != null && args.Length > 0) {
            for (int i = 0; i < args.Length; i++) {
                string a = args[i].Contains(" ") ? "\"" + args[i] + "\"" : args[i];
                psi.Arguments = string.IsNullOrEmpty(psi.Arguments) ? a : psi.Arguments + " " + a;
            }
            psi.UseShellExecute = false;
            var p = Process.Start(psi);
            p.WaitForExit();
            return p.ExitCode;
        }
        psi.UseShellExecute = true;
        Process.Start(psi);
        return 0;
    }
}
"@
    Set-Content -Path $CsFile -Value $CsCode -Encoding UTF8
    & $Csc /nologo /target:winexe /optimize+ "/win32icon:$IconPath" "/out:$RootExe" /r:System.Windows.Forms.dll $CsFile
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Failed to compile native root launcher"
        exit $LASTEXITCODE
    }
}

Write-Host "[4/4] Cleaning temporary build cache on E:\..."
Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $WorkPath, $TempDir

$SizeKB = [math]::Round((Get-Item $RootExe).Length / 1KB, 1)
Write-Host "[+] Build complete ($Mode): $RootExe ($SizeKB KB root launcher -> dist\VoxShield\VoxShield.exe)"
