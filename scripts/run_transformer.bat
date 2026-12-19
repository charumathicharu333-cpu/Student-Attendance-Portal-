@echo off
echo ========================================
echo DAY 24 - TRANSFORMER ATTENDANCE PIPELINE
echo ========================================

python -m src.attendance.run_transformer

if errorlevel 1 (
    echo.
    echo TRANSFORMER PIPELINE FAILED
    exit /b 1
)

echo.
echo TRANSFORMER PIPELINE COMPLETED