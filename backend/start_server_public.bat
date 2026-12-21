@echo off
echo ================================================
echo  PaddleOCR API Server + Cloudflare Public Tunnel
echo ================================================
cd /d "%~dp0"
set "VIRTUAL_ENV=%~dp0venv"
set "PATH=%VIRTUAL_ENV%\Scripts;%PATH%"
echo Starting API server and temporary public URL...
echo Press Ctrl+C to stop both the tunnel and server.
echo ================================================
"%~dp0venv\Scripts\python.exe" start_public.py
if errorlevel 1 pause
