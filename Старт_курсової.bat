@echo off
setlocal
cd /d "%~dp0coursework_app"
set "PYRUN=py -3"
where py >nul 2>nul
if errorlevel 1 (
  where python >nul 2>nul
  if errorlevel 1 (
    echo Python was not found. Install Python 3 and enable the py launcher.
    pause
    exit /b 1
  )
  set "PYRUN=python"
)
if not exist ".venv\Scripts\python.exe" (
  %PYRUN% -m venv .venv
  if errorlevel 1 (
    echo Could not create the virtual environment.
    pause
    exit /b 1
  )
)
".venv\Scripts\python.exe" -c "import streamlit, numpy, pandas, plotly" >nul 2>nul
if errorlevel 1 (
  ".venv\Scripts\python.exe" -m pip install --disable-pip-version-check streamlit numpy pandas plotly
  if errorlevel 1 (
    echo Package installation failed. Check your internet connection and Python installation.
    pause
    exit /b 1
  )
)
".venv\Scripts\python.exe" -m streamlit run app.py
if errorlevel 1 pause
