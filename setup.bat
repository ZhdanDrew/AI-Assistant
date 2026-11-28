@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto deps
where py >nul 2>nul
if errorlevel 1 goto pythoncmd
py -3.12 -m venv .venv
if not errorlevel 1 goto deps
:pythoncmd
python -c "import sys; sys.exit(sys.version_info[:2] != (3,12))"
if errorlevel 1 (
 echo Install 64-bit Python 3.12 from python.org and run setup again.
 exit /b 1
)
python -m venv .venv
if errorlevel 1 exit /b 1
:deps
".venv\Scripts\python.exe" -m pip install ".[build]"
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" -m app.models --root models
if errorlevel 1 exit /b 1
if /I "%~1"=="--cuda" (
 ".venv\Scripts\python.exe" -m pip install ".[cuda]"
 if errorlevel 1 exit /b 1
 ".venv\Scripts\python.exe" -m app.models --root models --size small
)
exit /b %errorlevel%
