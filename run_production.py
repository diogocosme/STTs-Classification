import sys
import subprocess
import platform

# Define your virtual environment name
VENV_NAME = ".venv"
MLFLOW_HOST = "127.0.0.1"
MLFLOW_PORT = "5000"
FAST_API_PORT = "8000"

print("--- Starting MLflow Tracking Server and UI ---")

# Detect the operating system
system = platform.system()

if system == "Windows":
    # Windows: Open separate Command Prompt windows
    mlflow_cmd = f'call {VENV_NAME}\\Scripts\\activate && mlflow server --host {MLFLOW_HOST} --port {MLFLOW_PORT}'
    fastapi_cmd = f'call {VENV_NAME}\\Scripts\\activate && uvicorn src.api.main:app --reload --host {MLFLOW_HOST} --port {FAST_API_PORT}'
    streamlit_cmd = f'call {VENV_NAME}\\Scripts\\activate && streamlit run .\\src\\ui\\app.py'
    
    subprocess.Popen(['start', 'MLflow Server', 'cmd', '/k', mlflow_cmd], shell=True)
    subprocess.Popen(['start', 'Run Configuration', 'cmd', '/k', fastapi_cmd], shell=True)
    subprocess.Popen(['start', 'Streamlit App', 'cmd', '/k', streamlit_cmd], shell=True)
    
elif system == "Darwin":
    # macOS: Open separate Terminal windows
    mlflow_cmd = f'source {VENV_NAME}/bin/activate && mlflow server --host {MLFLOW_HOST} --port {MLFLOW_PORT}'
    fastapi_cmd = f'source {VENV_NAME}/bin/activate && uvicorn src.api.main:app --reload --host {MLFLOW_HOST} --port {FAST_API_PORT}'
    streamlit_cmd = f'source {VENV_NAME}/bin/activate && streamlit run ./src/ui/app.py'
    
    subprocess.Popen(['open', '-a', 'Terminal', '--args', 'bash', '-c', mlflow_cmd])
    subprocess.Popen(['open', '-a', 'Terminal', '--args', 'bash', '-c', fastapi_cmd])
    subprocess.Popen(['open', '-a', 'Terminal', '--args', 'bash', '-c', streamlit_cmd])
    
elif system == "Linux":
    # Linux: Open separate terminal windows (gnome-terminal or xterm)
    mlflow_cmd = f'source {VENV_NAME}/bin/activate && mlflow server --host {MLFLOW_HOST} --port {MLFLOW_PORT}'
    fastapi_cmd = f'source {VENV_NAME}/bin/activate && uvicorn src.api.main:app --reload --host {MLFLOW_HOST} --port {FAST_API_PORT}'
    streamlit_cmd = f'source {VENV_NAME}/bin/activate && streamlit run ./src/ui/app.py'
    
    subprocess.Popen(['gnome-terminal', '--', 'bash', '-c', mlflow_cmd])
    subprocess.Popen(['gnome-terminal', '--', 'bash', '-c', fastapi_cmd])
    subprocess.Popen(['gnome-terminal', '--', 'bash', '-c', streamlit_cmd])
else:
    print(f"Unsupported operating system: {system}")
    sys.exit(1)

print("MLflow server and your application are starting in separate terminal windows.")
print("Close the windows manually when done.")