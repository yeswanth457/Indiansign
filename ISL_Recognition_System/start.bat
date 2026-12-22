@echo off
setlocal
set "PROJECT_ROOT=%~dp0"
set "PS_SCRIPT=%PROJECT_ROOT%scripts\start.ps1"
set "NO_PAUSE=0"
set "PS_ARGS="

:parse_args
if "%~1"=="" goto run_ps
if /I "%~1"=="--no-pause" (
    set "NO_PAUSE=1"
) else (
    set "PS_ARGS=%PS_ARGS% %1"
)
shift
goto parse_args

:run_ps
echo ============================================================================
echo   Indian Sign Language Recognition System - Smart Launcher
echo ============================================================================
echo.

if not exist "%PS_SCRIPT%" (
    echo [ERROR] Launcher script not found: "%PS_SCRIPT%"
    if "%NO_PAUSE%"=="0" pause
    exit /b 1
)

powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%PS_SCRIPT%" %PS_ARGS%
set "EXIT_CODE=%ERRORLEVEL%"

echo.
if %EXIT_CODE% NEQ 0 (
    echo [ERROR] Startup failed with exit code %EXIT_CODE%. Check logs\start.log for details.
    if "%NO_PAUSE%"=="0" pause
)
exit /b %EXIT_CODE%
