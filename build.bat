@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
 call setup.bat
 if errorlevel 1 exit /b 1
)
".venv\Scripts\python.exe" -m PyInstaller --noconfirm interview.spec
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" tools\package_assets.py
exit /b %errorlevel%
