@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" "tools\sim_studio.py"
) else (
    python "tools\sim_studio.py"
)
