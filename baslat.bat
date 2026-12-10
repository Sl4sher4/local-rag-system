@echo off
chcp 65001 >nul
title Lokal Hibrit RAG Sistemi
cd /d "%~dp0"
echo [Baslatiliyor] Lokal Hibrit RAG Sistemi aciliyor, lutfen bekleyin...
set PYTHONUNBUFFERED=1
set PYTHONIOENCODING=utf-8
if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" (
    "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" -u run.py
) else if exist "venv\Scripts\python.exe" (
    "venv\Scripts\python.exe" -u run.py
) else (
    python -u run.py
)
pause
