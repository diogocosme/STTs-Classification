import sys
from pathlib import Path

# Add the project root to Python path
project_root = Path("..").resolve()
sys.path.append(str(project_root))

import yaml
import argparse
import hashlib
import os
from utils.mlflow_tracker import MLflowTracker
import dvc.api
from dvc.exceptions import RevError

"""
The script is invoked with a single command-line argument pointing to an experiment configuration file.

python src/run_configuration.py --config configs/experiments/<EXPERIMENT_CONFIG_FILE>.yaml
"""
EXPERIMENT_NAME = 'experiment_name'
DATASET_CONFIG = 'dataset_config'
RUNS_DIRECTORY = 'runs_directory'

def get_file_hash(*file_paths):
    """Computes a SHA256 hash from the contents of one or more files."""
    hasher = hashlib.sha256()
    for path in file_paths:
        with open(path, 'rb') as f:
            hasher.update(f.read())
    return hasher.hexdigest()

def load_config(config_path):
    """Loads a YAML configuration file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)
    
def fetch_dvc_file(file_path, rev):
    try:
        data_url = dvc.api.get_url(
            path=file_path,
            repo=project_root,
            rev=rev
        )
        return data_url
    except RevError:
        raise ValueError(f"Revision '{rev}' not found in the repository.")
    except FileNotFoundError:
        raise ValueError(f"File '{file_path}' not found in revision '{rev}'")
    except Exception as e:
        raise ValueError(f"Error fetching DVC URL: {type(e).__name__}: {e}")
    
def set_up_experiment(config_path: str) -> MLflowTracker:
    config = load_config(config_path)
    
    experiment_name = config.get(EXPERIMENT_NAME, None)
    dataset_config_path = config.get(DATASET_CONFIG, None)
    runs_directory = config.get(RUNS_DIRECTORY, None)
    
    if not experiment_name or not dataset_config_path or not runs_directory:
        raise ValueError("Experiment configuration must include 'experiment_name', 'dataset_config', and 'runs_directory'.")
    
    dataset_config = load_config(dataset_config_path)
    
    catalog_path = dataset_config.get('catalog_path', None)
    ground_truth_path = dataset_config.get('ground_truth_path', None)
    dvc_tag = dataset_config.get('dvc_tag', None)
    
    catalog_url = fetch_dvc_file(catalog_path, dvc_tag)
    ground_truth_url = fetch_dvc_file(ground_truth_path, dvc_tag)
    
    if not catalog_path or not ground_truth_path or not dvc_tag:
        raise ValueError("Dataset configuration must include 'catalog_path', 'ground_truth_path', and 'dvc_tag'.")
    
    tracking_uri = os.getenv("TRACKING_URI", None)
    if tracking_uri is None:
        raise ValueError("TRACKING_URI environment variable not set.")
    else:
        print(f"Using MLflow tracking URI: {tracking_uri}")
    
    mlflow = MLflowTracker(
        experiment_name=experiment_name,
        tags = {
            'catalog_path': catalog_url,
            'ground_truth_path': ground_truth_url,
            'dvc_tag': dvc_tag
        },
        tracking_uri=tracking_uri
    )
    
    return mlflow, runs_directory

def main():
    print("Setting up experiment...")
    parser = argparse.ArgumentParser(description='Run experiment configuration')
    parser.add_argument('--config', required=True, help='Path to experiment configuration file')
    args = parser.parse_args()
    
    mlflow, runs_directory = set_up_experiment(args.config)

if __name__ == '__main__':
    main()