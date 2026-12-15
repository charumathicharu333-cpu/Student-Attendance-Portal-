
@echo off
setlocal

echo ==========================================
echo       STUDENT ATTENDANCE PORTAL
echo ==========================================

cd /d "E:\Student-Attendance-Portal"

echo [1/4] Activating Conda environment...
call C:\Users\YALU\anaconda3\Scripts\activate.bat E:\conda-envs\attendance-day21
if errorlevel 1 goto error

echo [2/4] Generating attendance records...
python -m src.attendance.generator
if errorlevel 1 goto error

echo [3/4] Preprocessing attendance data...
python -m src.attendance.preprocessing
if errorlevel 1 goto error

echo [4/4] Running automated tests...
python -m pytest tests -v
if errorlevel 1 goto error

echo.
echo PROJECT EXECUTED SUCCESSFULLY!
pause
exit /b 0

:error
echo PROJECT EXECUTION FAILED!
pause
exit /b 1
