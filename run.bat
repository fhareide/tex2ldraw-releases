@echo off
rem tex2ldraw launcher: sets up a private Python environment on first run, then opens the UI.
rem   run.bat            start the UI
rem   run.bat --update   reinstall the dependencies first (after updating the code)
setlocal
cd /d "%~dp0"
set PY=.venv\Scripts\python.exe
if "%~1"=="--update" (del /q .venv\.installed 2>nul & shift)
if not exist "%PY%" (
  echo Creating the Python environment in .venv ...
  py -3 -m venv .venv 2>nul || python -m venv .venv
  if not exist "%PY%" (
    echo Python 3.10 or newer is needed. Get it from https://www.python.org/downloads/
    echo and tick "Add python.exe to PATH" during setup, then run this again.
    pause
    exit /b 1
  )
)
if not exist .venv\.installed (
  echo Installing dependencies, this takes a minute the first time ...
  "%PY%" -m pip install --upgrade pip >nul
  "%PY%" -m pip install -e . || (pause & exit /b 1)
  echo ok> .venv\.installed
)
"%PY%" -m tex2ldraw.ui --window %1 %2 %3 %4 %5 %6 %7 %8 %9
