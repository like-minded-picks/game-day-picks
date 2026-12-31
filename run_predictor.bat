@echo off
rem Double-click this file to get fresh predictions.
rem The first run sets everything up, which takes a few minutes. Later runs are quick.
rem "run_predictor.bat quiet" does the same without opening the report or waiting (for schedules).
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Setting up for the first time...
    py -3 -m venv .venv || python -m venv .venv
)
if not exist ".venv\Scripts\python.exe" (
    echo.
    echo Python was not found. Install it from https://www.python.org/downloads/
    echo and tick "Add python.exe to PATH", then run this again.
    if not "%1"=="quiet" pause
    exit /b 1
)
if not exist ".venv\ready.txt" (
    ".venv\Scripts\python.exe" -m pip install --quiet -r requirements.txt || goto failed
    echo ok> ".venv\ready.txt"
)

".venv\Scripts\python.exe" predict.py > last_run.txt 2>&1 || goto failed
if not "%1"=="quiet" start "" "output\report.html"
exit /b 0

:failed
echo Something went wrong. Details may be in last_run.txt
if not "%1"=="quiet" pause
exit /b 1
