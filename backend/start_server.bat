@echo off
echo ================================================
echo  PaddleOCR API Server
echo ================================================
cd /d "%~dp0"
call venv\Scripts\activate.bat
echo Starting server at http://127.0.0.1:8000
echo Docs available at http://127.0.0.1:8000/docs
echo Press Ctrl+C to stop the server.
echo ================================================
python api.py
if errorlevel 1 pause
