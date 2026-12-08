@echo off
REM VSMOKED Analysis Web App launcher
REM Double-click this file or run from the command line.

cd /d "%~dp0"
echo Starting VSMOKED Analysis App...
echo Open http://localhost:8501 in your browser.
echo Press Ctrl+C to stop.
echo.
C:\Users\vuvinh\anaconda3\envs\vsmoked\python.exe -m streamlit run app.py --server.port 8501
pause
