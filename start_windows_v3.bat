@echo off
cd /d "%~dp0"
setlocal
title PHYTO AI 3.0 - Botanical Intelligence System
echo Starting PHYTO AI 3.0...
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv
  if errorlevel 1 (
    py -3.11 -m venv .venv
    if errorlevel 1 python -m venv .venv
  )
)
if not exist ".venv\Scripts\python.exe" (
 echo Python 3.11 or 3.12 (64-bit) is required. Install from python.org.
 pause
 exit /b 1
)
if not exist ".venv\phyto_installed_v3" (
 ".venv\Scripts\python.exe" -m pip install --upgrade pip
 ".venv\Scripts\python.exe" -m pip install -r requirements-api.txt
 if errorlevel 1 (
  echo Installation failed. Check Python version and internet access.
  pause
  exit /b 1
 )
 echo installed > ".venv\phyto_installed_v3"
)
if not exist "web\dist\index.html" (
 echo Missing precompiled web application. Build with Node.js: cd web ^&^& npm ci ^&^& npm run build
 pause
 exit /b 1
)
set TF_NUM_INTRAOP_THREADS=4
set TF_NUM_INTEROP_THREADS=2
echo Open http://localhost:8501 in your browser when Uvicorn is running.
start "" "http://localhost:8501"
".venv\Scripts\python.exe" -m uvicorn api.main:app --host 127.0.0.1 --port 8501
pause
