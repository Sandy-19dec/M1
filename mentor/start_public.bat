@echo off
setlocal
cd /d "%~dp0"

set "PY_EXE="
if exist "C:\Python313\python.exe" set "PY_EXE=C:\Python313\python.exe"
if not defined PY_EXE (
    where python >nul 2>nul && set "PY_EXE=python"
)

if not defined PY_EXE (
    echo Python 3.11+ not found. Please install Python 3.13.
    pause
    exit /b 1
)

"%PY_EXE%" "%~dp0start_public.py" %*
pause
