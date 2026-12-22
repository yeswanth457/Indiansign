@echo off
setlocal
set "PROJECT_ROOT=%~dp0"
set "PS_SCRIPT=%PROJECT_ROOT%scripts\install.ps1"

echo ============================================================================
echo   Indian Sign Language Recognition System - Automated Installer
echo ============================================================================
echo.

if not exist "%PS_SCRIPT%" (
    echo [ERROR] Installer script not found: "%PS_SCRIPT%"
    pause
    exit /b 1
)

powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%PS_SCRIPT%"
set "EXIT_CODE=%ERRORLEVEL%"

echo.
if "%~1"=="--no-pause" exit /b %EXIT_CODE%
pause
exit /b %EXIT_CODE%
