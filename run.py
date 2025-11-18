import os
import sys
import subprocess
import platform

# Define your virtual environment name
VENV_NAME = ".venv"
MLFLOW_HOST = "127.0.0.1"
MLFLOW_PORT = "5000"

# Get YAML file path from parameter (default if not provided)
CONFIG_FILE = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"

print("--- Starting MLflow Tracking Server and UI ---")

# Detect the operating system
system = platform.system()

if system == "Windows":
    # Windows: Open separate Command Prompt windows
    mlflow_cmd = f'call {VENV_NAME}\\Scripts\\activate && mlflow server --host {MLFLOW_HOST} --port {MLFLOW_PORT}'
    app_cmd = f'call {VENV_NAME}\\Scripts\\activate && python .\\src\\run_configuration.py --config {CONFIG_FILE}'
    
    subprocess.Popen(['start', 'MLflow Server', 'cmd', '/k', mlflow_cmd], shell=True)
    subprocess.Popen(['start', 'Run Configuration', 'cmd', '/k', app_cmd], shell=True)
    
elif system == "Darwin":
    # macOS: Open separate Terminal windows
    mlflow_cmd = f'source {VENV_NAME}/bin/activate && mlflow server --host {MLFLOW_HOST} --port {MLFLOW_PORT}'
    app_cmd = f'source {VENV_NAME}/bin/activate && python ./src/run_configuration.py --config {CONFIG_FILE}'
    
    subprocess.Popen(['open', '-a', 'Terminal', '--args', 'bash', '-c', mlflow_cmd])
    subprocess.Popen(['open', '-a', 'Terminal', '--args', 'bash', '-c', app_cmd])
    
elif system == "Linux":
    # Linux: Open separate terminal windows (gnome-terminal or xterm)
    mlflow_cmd = f'source {VENV_NAME}/bin/activate && mlflow server --host {MLFLOW_HOST} --port {MLFLOW_PORT}'
    app_cmd = f'source {VENV_NAME}/bin/activate && python ./src/run_configuration.py --config {CONFIG_FILE}'
    
    subprocess.Popen(['gnome-terminal', '--', 'bash', '-c', mlflow_cmd])
    subprocess.Popen(['gnome-terminal', '--', 'bash', '-c', app_cmd])
else:
    print(f"Unsupported operating system: {system}")
    sys.exit(1)

print("MLflow server and your application are starting in separate terminal windows.")
print("Close the windows manually when done.")