@echo off
setlocal
cd /d "%~dp0"
if exist "dist\Instant Interview AI\Instant Interview AI.exe" (
 start "" "dist\Instant Interview AI\Instant Interview AI.exe"
 exit /b 0
)
if not exist ".venv\Scripts\pythonw.exe" (
 call setup.bat
 if errorlevel 1 exit /b 1
)
start "" ".venv\Scripts\pythonw.exe" main.py
