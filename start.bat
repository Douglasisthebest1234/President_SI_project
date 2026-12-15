@echo off
rem Starts Stick It! on this computer and opens it in your browser.
cd /d "%~dp0"
start "" http://localhost:8000/
python serve.py
