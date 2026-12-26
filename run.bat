@echo off
setlocal
cd /d "%~dp0"
title DialogFix

if not exist "venv\Scripts\python.exe" (
    echo Virtual environment not found!
    echo Please run install.bat first.
    echo.
    pause
    exit /b 1
)

call "venv\Scripts\activate.bat"
"venv\Scripts\python.exe" app_gui.py
if errorlevel 1 (
    echo.
    echo Application exited with an error.
    pause
    exit /b 1
)
