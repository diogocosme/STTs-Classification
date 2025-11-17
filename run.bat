@echo off
REM start_mlflow.bat
REM A script to start the MLflow Tracking Server and UI in separate Command Prompt windows.

REM Define your virtual environment name
SET VENV_NAME=.venv

REM Define MLflow host and port
SET MLFLOW_HOST=127.0.0.1
SET MLFLOW_PORT=5000

REM Get YAML file path from parameter (default if not provided)
SET CONFIG_FILE=%1

ECHO --- Starting MLflow Tracking Server and UI ---

REM Terminal 1: Start MLflow Tracking Server
start "MLflow Server" cmd /k "call %VENV_NAME%\Scripts\activate && mlflow server --host %MLFLOW_HOST% --port %MLFLOW_PORT%"

REM Terminal 2: Run your Python application
start "Run Configuration" cmd /k "call %VENV_NAME%\Scripts\activate && python .\src\run_configuration.py --config %CONFIG_FILE%"

ECHO MLflow server and your application are starting in separate Command Prompt windows.
ECHO Close the windows manually when done.