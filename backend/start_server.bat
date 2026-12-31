@echo off
echo ================================================
echo  PaddleOCR API Server
echo ================================================
cd /d "%~dp0"
set "VIRTUAL_ENV=%~dp0venv311"
set "PATH=%VIRTUAL_ENV%\Scripts;%PATH%"
echo Starting server at http://127.0.0.1:8000
echo Frontend workspace at http://127.0.0.1:8000/workspace
echo Docs available at http://127.0.0.1:8000/docs
echo Press Ctrl+C to stop the server.
echo ================================================
"%~dp0venv311\Scripts\python.exe" api.py
if errorlevel 1 pause
