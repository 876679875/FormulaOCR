@echo off
setlocal
cd /d "%~dp0"
set "QTWEBENGINE_DISABLE_SANDBOX=1"
set "QTWEBENGINE_CHROMIUM_FLAGS=--no-sandbox"

if exist "%~dp0.venv\Scripts\pythonw.exe" (
    start "" "%~dp0.venv\Scripts\pythonw.exe" -m formula_ocr.main
    exit /b 0
)

if exist "%~dp0.venv\Scripts\python.exe" (
    "%~dp0.venv\Scripts\python.exe" -m formula_ocr.main
    exit /b %ERRORLEVEL%
)

echo [ERROR] Virtual environment .venv not found.
pause
exit /b 1
