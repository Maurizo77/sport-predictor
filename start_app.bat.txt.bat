@echo off
setlocal
cd /d "%~dp0"
set "APP_LOCAL_DEV_BYPASS=1"
set "APP_PORT=8503"
if not exist "venv\Scripts\python.exe" (
    echo Python environment not found. Follow the setup steps in README.md.
    pause
    exit /b 1
)
powershell -NoProfile -Command "if (Get-NetTCPConnection -LocalPort %APP_PORT% -State Listen -ErrorAction SilentlyContinue) { exit 0 } else { exit 1 }"
if errorlevel 1 (
    start "Sports Predictor engine" /min cmd /c "venv\Scripts\python.exe -m streamlit run app.py --server.headless true --server.port %APP_PORT%"
    timeout /t 7 /nobreak >nul
)
start "" msedge --app=http://localhost:%APP_PORT%
