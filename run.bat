@echo off
echo.
echo ========================================
echo     Starting MindMend Application
echo ========================================
echo.

echo Checking if Streamlit is installed...
pip show streamlit >nul 2>&1
if %errorlevel% neq 0 (
    echo ERROR: Streamlit not found. Please run install.bat first
    pause
    exit /b 1
)

echo Starting MindMend...
echo.
echo The application will open in your default web browser.
echo If it doesn't open automatically, go to: http://localhost:8501
echo.
echo Press Ctrl+C to stop the application when you're done.
echo.

streamlit run app.py