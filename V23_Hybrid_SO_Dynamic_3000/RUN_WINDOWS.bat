@echo off
cd /d "%~dp0"
set OPENBLAS_NUM_THREADS=1
set MKL_NUM_THREADS=1
set OMP_NUM_THREADS=1
python run_simple.py --workers 8
if errorlevel 1 exit /b 1
