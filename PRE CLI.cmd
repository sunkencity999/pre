@echo off
setlocal
:: ============================================================
::  PRE - terminal chat
::  Double-click, or run from a terminal:  "PRE CLI.cmd" [options]
::
::  Opens a chat prompt for PRE in this window. It uses the same
::  agent, sessions and tools as the web GUI, including desktop
::  control, and starts the PRE server if it is not running.
::  The model backend (Ollama) must be running: start PRE once with
::  "Launch PRE.cmd" or the tray app if it is not.
::
::    "PRE CLI.cmd" -p "open Notepad and type hello"   one message
::    "PRE CLI.cmd" --help                             all options
:: ============================================================

title PRE - Terminal
where node >nul 2>&1
if errorlevel 1 (
    echo   Node.js was not found. Run install.cmd first.
    pause
    exit /b 1
)
node "%~dp0web\pre-cli.js" %*
set "PRE_EXIT=%errorlevel%"
if not "%PRE_EXIT%"=="0" if "%~1"=="" pause
exit /b %PRE_EXIT%
