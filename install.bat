@echo off
setlocal
cd /d "%~dp0"
title DialogFix - Installer

echo =========================================================
echo   DialogFix - Setup
echo =========================================================
echo.

set "SYS_PYTHON="
python -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
if not errorlevel 1 (
    set "SYS_PYTHON=python"
) else (
    py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
    if not errorlevel 1 set "SYS_PYTHON=py -3"
)
if not defined SYS_PYTHON (
    echo [ERROR] Python 3.10 or newer was not found on your system!
    echo Please install Python 3.10+ from https://www.python.org/
    echo and make sure to check "Add Python to PATH".
    echo.
    pause
    exit /b 1
)

echo [1/3] Creating virtual environment (venv)...
if not exist "venv\Scripts\python.exe" (
    %SYS_PYTHON% -m venv venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
)

echo [2/3] Activating virtual environment and upgrading pip...
call "venv\Scripts\activate.bat"
"venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 (
    echo [WARN] Failed to upgrade pip, continuing with existing version...
)

echo [3/3] Installing lightweight dependencies (ONNX Runtime, SciPy, GUI)...
"venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] An error occurred while installing dependencies.
    pause
    exit /b 1
)

echo.
echo =========================================================
echo   Setup completed successfully!
echo =========================================================
echo.

rem --- Preview player dependency: 64-bit libVLC runtime ---
set "VLC64_DIR=C:\Program Files\VideoLAN\VLC"
set "VLC32_DIR=C:\Program Files (x86)\VideoLAN\VLC"
if exist "%VLC64_DIR%\libvlc.dll" (
    echo [OK]   VLC 64-bit runtime found: %VLC64_DIR%
    echo        The in-app preview player is ready.
) else if exist "%VLC32_DIR%\libvlc.dll" (
    echo [WARN] Found 32-bit VLC in %VLC32_DIR%, which 64-bit Python cannot load.
    echo        Please install 64-bit VLC from https://www.videolan.org/vlc/
    echo        ^(the app still works without it, only preview playback is disabled^).
) else (
    echo [HINT] VLC was not found in the default location.
    echo        The in-app preview player needs 64-bit VLC - install it from
    echo        https://www.videolan.org/vlc/  ^(app works without it, only preview
    echo        playback is disabled^).
)
echo.
echo   Launch the application by running 'run.bat'.
echo =========================================================
echo.
pause
