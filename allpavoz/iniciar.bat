@echo off
cd /d "%~dp0"
start "" cmd /c "timeout /t 4 >nul & start http://localhost:8000"
python -m uvicorn app.backend.main:app --host 0.0.0.0 --port 8000
pause
