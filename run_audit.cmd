@echo off
setlocal
set "PYTHONUTF8=1"
if exist "%~dp0.venv\Scripts\python.exe" (
    "%~dp0.venv\Scripts\python.exe" -B "%~dp0run_audit.py" %*
) else if exist "F:\anaconda3\python.exe" (
    "F:\anaconda3\python.exe" -B "%~dp0run_audit.py" %*
) else (
    python -B "%~dp0run_audit.py" %*
)
set "code=%errorlevel%"
if "%code%"=="0" if "%~1"=="" start "" notepad.exe "%~dp0results\audit\R2_EVIDENCE.md"
if not "%code%"=="0" pause
exit /b %code%
