@echo off
setlocal EnableExtensions
set "ROOT=%~dp0"
set "UV_CACHE_DIR=%ROOT%.uv-cache"
set "YOLO_CONFIG_DIR=%ROOT%.config\ultralytics"
set "TORCH_HOME=%ROOT%.config\torch"
cd /d "%ROOT%"
call "%ROOT%GUNCELLE.bat"
if not exist "%ROOT%.venv\Scripts\pythonw.exe" (
    call "%ROOT%KURULUM_VE_BASLAT.bat"
    exit /b %errorlevel%
)
start "" "%ROOT%.venv\Scripts\pythonw.exe" "%ROOT%main.py" --watch-only
exit /b 0
