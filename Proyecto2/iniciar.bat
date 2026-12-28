@echo off
cd /d "%~dp0"
if exist .venv\Scripts\python.exe (
  .venv\Scripts\python.exe app.py
) else if exist ..\Proyecto1\.python\python.exe (
  ..\Proyecto1\.python\python.exe -c "import sys,runpy;sys.path.insert(0,'.');runpy.run_path('app.py',run_name='__main__')"
) else (
  python app.py
)
pause
