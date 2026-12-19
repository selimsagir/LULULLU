@echo off
rem Depodan son surumu ceker. Git yoksa veya internet yoksa sessizce gecer.
if not exist "%~dp0.git" exit /b 0
where git >nul 2>&1
if errorlevel 1 exit /b 0
git -C "%~dp0." pull --ff-only --quiet >nul 2>&1
exit /b 0
