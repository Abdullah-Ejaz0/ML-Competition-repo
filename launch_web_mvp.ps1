# Launch the full-stack web MVP (UI + REST API + SQLite case queue + alerts + PDF + copilot).
Write-Host "Starting full-stack web MVP..." -ForegroundColor Cyan
Write-Host "  - Web App UI:       http://localhost:8080" -ForegroundColor Green
Write-Host "  - REST API Swagger: http://localhost:8080/docs" -ForegroundColor Green

Set-Location $PSScriptRoot
Start-Process "http://localhost:8080"
python -m uvicorn mvp_web.server:app --host 127.0.0.1 --port 8080
