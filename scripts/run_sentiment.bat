@echo off
setlocal

cd /d "%~dp0.."

echo ========================================
echo DAY 23 - SENTIMENT CLASSIFICATION
echo ========================================

echo.
echo [1/2] Generating 55,000 feedback records...
python -m src.attendance.sentiment_data
if errorlevel 1 exit /b 1

echo.
echo [2/2] Training and evaluating LinearSVC...
python -m src.attendance.sentiment_model
if errorlevel 1 exit /b 1

echo.
echo ========================================
echo DAY 23 SENTIMENT PIPELINE COMPLETED
echo ========================================

endlocal