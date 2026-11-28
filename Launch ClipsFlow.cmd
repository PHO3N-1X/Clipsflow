@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo ClipsFlow needs its Python 3.11 environment. Follow README.md to create .venv.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" main.py
if errorlevel 1 pause
