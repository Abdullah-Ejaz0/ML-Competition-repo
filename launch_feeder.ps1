# FEEDER-24 control room
Set-Location $PSScriptRoot
python -m streamlit run app/feeder_app.py --server.port 8503
