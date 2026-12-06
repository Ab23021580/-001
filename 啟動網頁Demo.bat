@echo off
cd /d "%~dp0"

set "PY_CMD="
if exist ".venv\Scripts\python.exe" (
    set "PY_CMD=.venv\Scripts\python.exe"
) else (
    py -3 --version >nul 2>&1
    if not errorlevel 1 (
        set "PY_CMD=py -3"
    ) else (
        python --version >nul 2>&1
        if not errorlevel 1 (
            set "PY_CMD=python"
        )
    )
)

if "%PY_CMD%"=="" (
    echo [ERROR] Python is not installed or not in PATH!
    echo Please install Python from https://www.python.org/downloads/
    echo (Remember to check "Add Python to PATH" during installation^)
    pause
    exit /b 1
)

%PY_CMD% -c "import streamlit" >nul 2>&1
if errorlevel 1 (
    echo [INFO] First time setup: installing required packages...
    %PY_CMD% -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [ERROR] Failed to install packages. Please check your internet or Python setup.
        pause
        exit /b 1
    )
)

echo Starting Streamlit Web Demo...
%PY_CMD% -m streamlit run app.py
if errorlevel 1 (
    echo [ERROR] Streamlit exited with an error.
)
pause
