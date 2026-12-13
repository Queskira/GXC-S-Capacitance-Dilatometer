@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" "tools\fdc_gui.py"
) else (
    python "tools\fdc_gui.py"
)
