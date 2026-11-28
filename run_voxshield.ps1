# Launch VoxShield Real-Time Voice Anonymizer from E:\Realtime_voicechanger
param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ArgsList
)

$VenvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    Write-Error "Virtual environment not found at $VenvPython. Run: python -m venv .venv; .\.venv\Scripts\pip install -r requirements.txt"
    exit 1
}

if ($ArgsList.Count -eq 0) {
    & $VenvPython -m voxshield gui
} else {
    & $VenvPython -m voxshield @ArgsList
}
