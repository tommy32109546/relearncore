@echo off
setlocal
cd /d "%~dp0"
title ReLearnCore Setup

rem Opens the easy setup window (ReLearnCore-Setup.pyw).
rem If Python is missing, this shows a short message instead of a broken window.

set "APP=%~dp0ReLearnCore-Setup.pyw"

where pyw >nul 2>nul
if not errorlevel 1 (
    start "" pyw -3 "%APP%"
    exit /b 0
)

where pythonw >nul 2>nul
if not errorlevel 1 (
    start "" pythonw "%APP%"
    exit /b 0
)

where py >nul 2>nul
if not errorlevel 1 (
    start "" py -3 "%APP%"
    exit /b 0
)

where python >nul 2>nul
if not errorlevel 1 (
    start "" python "%APP%"
    exit /b 0
)

echo.
echo Python 3 was not found.
echo Install Python 3 from https://www.python.org/downloads/
echo During install, tick "Add python.exe to PATH", then run this file again.
echo.
pause
exit /b 1
