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

%PY_CMD% -c "import pandas, sklearn, matplotlib" >nul 2>&1
if errorlevel 1 (
    echo [INFO] First time setup: installing required packages...
    %PY_CMD% -m pip install -r requirements.txt
)

echo Running model evaluation...
%PY_CMD% evaluate_models.py
echo.
echo Done! Check outputs\model_comparison.png and outputs\metrics_summary.csv
pause
