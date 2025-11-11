@echo off
:: RAG Document Q&A System - Windows Quick Start Script
echo 🤖 Starting RAG Document Q&A System...
echo ==================================

:: Check if streamlit is installed
where streamlit >nul 2>nul
if %errorlevel% neq 0 (
    echo ❌ Streamlit not found. Installing dependencies...
    pip install -r requirements.txt
)

:: Start the application
echo 🚀 Launching Streamlit app...
echo 📱 The app will open in your browser at: http://localhost:8501
echo.
streamlit run app.py

pause