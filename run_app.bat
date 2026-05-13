@echo off
echo.
echo  =========================================================
echo    DiaMeal AI -- Diabetic Meal Risk Analyzer
echo    Starting Streamlit Application...
echo  =========================================================
echo.

:: Change to the project root (one level above this script)
cd /d "%~dp0"

:: Activate virtual environment if present
if exist "venv\Scripts\activate.bat" (
    echo [INFO] Activating virtual environment...
    call venv\Scripts\activate.bat
) else if exist ".venv\Scripts\activate.bat" (
    echo [INFO] Activating .venv environment...
    call .venv\Scripts\activate.bat
) else (
    echo [INFO] No virtual environment found, using system Python.
)

:: Install / upgrade dependencies silently
echo [INFO] Checking dependencies...
pip install -q -r requirements.txt

:: Launch the Streamlit app
echo.
echo [INFO] Launching DiaMeal AI at http://localhost:8501
echo [INFO] Press Ctrl+C to stop the server.
echo.
streamlit run app/app.py ^
    --server.port 8501 ^
    --server.headless false ^
    --browser.gatherUsageStats false ^
    --theme.base dark ^
    --theme.primaryColor "#00d4ff" ^
    --theme.backgroundColor "#020711" ^
    --theme.secondaryBackgroundColor "#050f23" ^
    --theme.textColor "#e8f4ff"

pause
