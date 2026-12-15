@echo off
rem Starts Present AI on this computer and opens it in your browser.
cd /d "%~dp0"
start "" http://localhost:8000/
python serve.py
