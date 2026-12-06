$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path

$Candidates = @(
    "C:\Python313\python.exe",
    "$env:LOCALAPPDATA\Programs\Python\Python313\python.exe",
    "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe",
    "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe"
)

$PyExe = $null
foreach ($c in $Candidates) {
    if (Test-Path $c) {
        $PyExe = $c
        break
    }
}
if (-not $PyExe) {
    $PyExe = (Get-Command python -ErrorAction Stop).Source
}

Write-Host "Starting Mentor using $PyExe ..." -ForegroundColor Cyan
& $PyExe (Join-Path $ScriptDir "start_mentor.py") @args
