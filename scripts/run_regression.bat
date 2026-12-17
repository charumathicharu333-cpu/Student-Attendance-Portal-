@echo off
setlocal

cd /d "%~dp0.."

echo ========================================
echo DAY 23 - ATTENDANCE REGRESSION PIPELINE
echo ========================================

echo.
echo [1/3] Generating 55,000 records...
python -m src.attendance.regression_data
if errorlevel 1 exit /b 1

echo.
echo [2/3] Training Linear Regression model...
python -m src.attendance.regression_model
if errorlevel 1 exit /b 1

echo.
echo [3/3] Running regression tests...
python -m pytest tests/test_regression.py -v
if errorlevel 1 exit /b 1

echo.
echo DAY 23 PIPELINE COMPLETED SUCCESSFULLY!

endlocal