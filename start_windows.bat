@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  python -m venv .venv
  if errorlevel 1 goto error
)
if not exist ".venv\phyto_installed" (
  .venv\Scripts\python.exe -m pip install --upgrade pip
  .venv\Scripts\python.exe -m pip install -r requirements.txt
  if errorlevel 1 goto error
  echo ready> .venv\phyto_installed
)
.venv\Scripts\python.exe -m streamlit run app.py
if errorlevel 1 goto error
exit /b 0
:error
echo Setup failed. Please install Python 3.11/3.12 and see README.md.
pause
exit /b 1
