# Launch the FastAPI backend (port 8000) in a new window and the Streamlit MVP (port 8501) here.
Write-Host "Starting ML MVP..." -ForegroundColor Cyan
Write-Host "  - FastAPI Swagger Docs: http://localhost:8000/docs" -ForegroundColor Green
Write-Host "  - Streamlit MVP UI:     http://localhost:8501" -ForegroundColor Green

Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$PSScriptRoot'; python -m uvicorn api.main:app --host 127.0.0.1 --port 8000"
Start-Sleep -Seconds 2
python -m streamlit run "$PSScriptRoot\app\streamlit_app.py" --server.port 8501
