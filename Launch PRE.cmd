@echo off
setlocal
:: ============================================================
::  PRE - Personal Reasoning Engine
::  Double-click this file to launch PRE on Windows.
:: ============================================================
::
:: Starts the model backend PRE is set up with (Ollama, llama.cpp,
:: LM Studio or an API endpoint - whatever the installer saved),
:: starts the web server, and opens your browser at
:: http://localhost:7749. Close this window or press Ctrl+C to stop.
::
:: The work is done by web\pre-server.ps1, the same script the tray
:: app and the "pre" command use.

title PRE - Personal Reasoning Engine

set "PS1_FILE=%~dp0web\pre-server.ps1"
if not exist "%PS1_FILE%" (
    echo.
    echo   ERROR: web\pre-server.ps1 was not found next to this file.
    echo   Run install.cmd first, from the folder PRE was downloaded to.
    echo.
    pause
    exit /b 1
)

echo.
echo   PRE - Personal Reasoning Engine
echo   ================================
echo.

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%PS1_FILE%" -open %*
set "PRE_EXIT=%errorlevel%"

:: A clean stop (or PRE was already running and the browser was opened)
:: closes the window; anything else leaves it up to be read.
if not "%PRE_EXIT%"=="0" (
    echo.
    echo   PRE stopped with an error. Press any key to close this window...
    pause >nul
)
exit /b %PRE_EXIT%
