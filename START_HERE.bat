@echo off
REM ============================================================
REM  AI-Based Waste Classification System - one-click start
REM  First run: installs everything (needs internet, ~5-10 min).
REM  Later runs: starts in a few seconds.
REM  Then open http://127.0.0.1:5000 (it opens by itself).
REM  To stop: close this window.
REM ============================================================
cd /d "%~dp0"
set TF_CPP_MIN_LOG_LEVEL=2

if exist ".venv\Scripts\python.exe" goto run

echo Looking for Python 3.12...
set PY=
py -3.12 --version >nul 2>&1 && set PY=py -3.12
if not defined PY python --version >nul 2>&1 && set PY=python
if not defined PY (
  echo.
  echo Python was not found. Please install Python 3.12 from
  echo https://www.python.org/downloads/  ^(tick "Add python.exe to PATH"^)
  echo and then double-click START_HERE.bat again.
  pause
  exit /b 1
)

echo Creating a private environment in .venv ...
%PY% -m venv .venv || (echo Could not create the environment. & pause & exit /b 1)
echo Installing the required packages (first run only, several minutes)...
".venv\Scripts\python.exe" -m pip install --upgrade pip >nul
".venv\Scripts\python.exe" -m pip install -r requirements.txt || (echo Package installation failed - check the internet connection. & pause & exit /b 1)

:run
echo.
echo Starting the Waste Classifier... your browser will open at http://127.0.0.1:5000
echo Try the photos in the sample_photos folder. Close this window to stop.
start "" cmd /c "timeout /t 8 >nul & start http://127.0.0.1:5000"
".venv\Scripts\python.exe" app\app.py
pause
