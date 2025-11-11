#!/bin/bash

# RAG Document Q&A System - Quick Start Script
echo "🤖 Starting RAG Document Q&A System..."
echo "=================================="

# Check if virtual environment should be used
if [ -d "venv" ]; then
    echo "Activating virtual environment..."
    source venv/bin/activate
fi

# Check if streamlit is installed
if ! command -v streamlit &> /dev/null; then
    echo "❌ Streamlit not found. Installing dependencies..."
    pip install -r requirements.txt
fi

# Start the application
echo "🚀 Launching Streamlit app..."
echo "📱 The app will open in your browser at: http://localhost:8501"
echo ""
streamlit run app.py