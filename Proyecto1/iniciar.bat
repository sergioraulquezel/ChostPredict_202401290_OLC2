@echo off
cd /d "%~dp0"
if exist ".python\python.exe" (
  ".python\python.exe" -X utf8 app.py
) else if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -X utf8 app.py
) else (
  echo Instala las dependencias siguiendo README.md.
  pause
)
