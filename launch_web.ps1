# FEEDER-24 control-room website: http://localhost:8080
Set-Location $PSScriptRoot
Start-Process "http://localhost:8080"
python -m uvicorn feeder24.web.server:app --host 0.0.0.0 --port 8080
