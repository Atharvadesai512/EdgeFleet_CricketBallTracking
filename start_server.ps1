param([int]$Port = 8000)
Set-Location -LiteralPath $PSScriptRoot
$candidates = @(
    "$PSScriptRoot\.venv\Scripts\python.exe",
    "$env:VIRTUAL_ENV\Scripts\python.exe",
    "python"
)
foreach ($interpreter in $candidates) {
    if ($interpreter -eq "python" -or (Test-Path -LiteralPath $interpreter)) {
        & $interpreter -m uvicorn backend.server:app --host 127.0.0.1 --port $Port
        exit $LASTEXITCODE
    }
}
