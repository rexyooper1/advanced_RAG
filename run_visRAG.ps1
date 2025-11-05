# PowerShell script to run local_visRAG.py with the virtual environment
$scriptPath = Split-Path -Parent $MyInvocation.MyCommand.Path
$venvPython = Join-Path $scriptPath ".venv\Scripts\python.exe"

if (Test-Path $venvPython) {
    Write-Host "Running with virtual environment Python..." -ForegroundColor Green
    & $venvPython "$scriptPath\local_visRAG.py" $args
} else {
    Write-Host "Virtual environment not found. Activating manually..." -ForegroundColor Yellow
    & "$scriptPath\.venv\Scripts\Activate.ps1"
    python "$scriptPath\local_visRAG.py" $args
}

