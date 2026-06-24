@echo off
chcp 65001 >nul
title Alpha Research Agent Launcher
echo ============================================
echo   Alpha Research Agent Launcher v0.2
echo ============================================
echo.

REM Check Python
where python >nul 2>nul
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Python not found. Please install Python 3.11+.
    pause
    exit /b 1
)

echo [1/3] Checking dependencies...
pip show fastapi >nul 2>nul
if %ERRORLEVEL% NEQ 0 (
    echo Installing dependencies...
    pip install -r requirements.txt
)

echo [2/3] Starting backend API server...
start "Alpha API Server" cmd /k "cd /d %~dp0 && python api/main.py"
timeout /t 3 /nobreak >nul

echo [3/3] Starting desktop client...
python app.py

pause
