@echo off
echo.
echo ========================================
echo   MindMend Installation Script
echo ========================================
echo.

echo Checking Python installation...
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo ERROR: Python is not installed or not in PATH
    echo Please install Python 3.8+ from https://python.org
    echo Make sure to check "Add Python to PATH" during installation
    pause
    exit /b 1
)

echo Python found! Installing dependencies...
echo.

echo Installing core dependencies...
pip install streamlit==1.28.1 pandas==2.1.1 numpy==1.24.3 matplotlib==3.7.2 plotly==5.16.1

echo Installing NLP dependencies...
pip install transformers==4.33.2 torch==2.0.1 vaderSentiment==3.3.2 textblob==0.17.1

echo Installing audio processing dependencies...
pip install librosa==0.10.1 soundfile==0.12.1 scipy==1.11.2

echo Installing computer vision dependencies...
pip install opencv-python==4.8.0.76 deepface==0.0.79 tensorflow==2.13.0

echo Installing additional utilities...
pip install pillow==10.0.0 python-dateutil==2.8.2 requests==2.31.0

echo.
echo ========================================
echo   Installation Complete!
echo ========================================
echo.
echo To run MindMend:
echo   streamlit run app.py
echo.
echo Note: First run may take time to download AI models
pause