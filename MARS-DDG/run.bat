@echo off
setlocal
cd /d "%~dp0"
python -B train_skempi_v2.py %*
