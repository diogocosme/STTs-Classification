import sys
from pathlib import Path

# Add the project root to Python path
project_root = Path(".").resolve()
sys.path.append(str(project_root))

import yaml
import argparse
import hashlib
import os
from utils.mlflow_tracker import MLflowTracker
import dvc.api
from dotenv import load_dotenv

"""
The script is invoked with a single command-line argument pointing to an experiment configuration file.

python src/run_configuration.py --config configs/experiments/<EXPERIMENT_CONFIG_FILE>.yaml
"""
EXPERIMENT_NAME = 'experiment_name'
DATASET_CONFIG = 'dataset_config'
RUNS_DIRECTORY = 'runs_directory'

load_dotenv()


def check_field_exists(config, field_name, config_type):
    if field_name not in config and config[field_name] is not None:
        raise ValueError(f"{config_type} configuration missing '{field_name}' field: ", yaml.dump(config))


def check_run_config_fields(run_config):
    check_field_exists(run_config, 'description', 'Run')
    check_field_exists(run_config, 'model', 'Run')
    check_field_exists(run_config, 'prompts', 'Run')
    check_field_exists(run_config['prompts'], 'identifier_prompt_path', 'Run prompts')
    check_field_exists(run_config['prompts'], 'identifier_prompt_version', 'Run prompts')
    check_field_exists(run_config['prompts'], 'classifier_prompt_path', 'Run prompts')
    check_field_exists(run_config['prompts'], 'classifier_prompt_version', 'Run prompts')

def check_model_config_fields(model_config):
    check_field_exists(model_config, 'name', 'Model')
    check_field_exists(model_config, 'provider', 'Model')
    check_field_exists(model_config, 'parameters', 'Model')
    
def check_dataset_config_fields(dataset_config):
    check_field_exists(dataset_config, 'catalog_path', 'Dataset')
    check_field_exists(dataset_config, 'ground_truth_path', 'Dataset')
    check_field_exists(dataset_config, 'dvc_tag', 'Dataset')
    
def check_experiment_config_fields(experiment_config):
    check_field_exists(experiment_config, EXPERIMENT_NAME, 'Experiment')
    check_field_exists(experiment_config, DATASET_CONFIG, 'Experiment')
    check_field_exists(experiment_config, RUNS_DIRECTORY, 'Experiment')
    
def check_mlflow_tracking_uri() -> str:
    tracking_uri = os.getenv("TRACKING_URI", None)
    if tracking_uri is None:
        raise ValueError("TRACKING_URI environment variable not set.")
    else:
        print(f"Using MLflow tracking URI: {tracking_uri}")
        
    return tracking_uri

def fetch_dvc_file(file_path, rev):
    try:
        data_url = dvc.api.get_url(
            path=file_path,
            repo=project_root,
            rev=rev
        )
        return data_url
    except FileNotFoundError:
        raise ValueError(f"File '{file_path}' not found in revision '{rev}'")
    except Exception as e:
        raise ValueError(f"Error fetching DVC URL: {type(e).__name__}: {e}")

def load_config(config_path):
    """Loads a YAML configuration file."""
    try:
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        raise ValueError(f"Configuration file not found: {config_path}")
        
def load_experiment_config_file(experiment_config_path):
    config = load_config(experiment_config_path)
    
    check_experiment_config_fields(config)
    
    experiment_name = config[EXPERIMENT_NAME]
    dataset_config_path = config[DATASET_CONFIG]
    runs_directory = config[RUNS_DIRECTORY]
    
    return experiment_name, dataset_config_path, runs_directory
    
    
def load_dataset_config_file(dataset_config_path):
    dataset_config = load_config(dataset_config_path)
    
    check_dataset_config_fields(dataset_config)
    
    
    catalog_path = dataset_config['catalog_path']
    ground_truth_path = dataset_config['ground_truth_path']
    dvc_tag = dataset_config['dvc_tag']
    
    catalog_url = fetch_dvc_file(catalog_path, dvc_tag)
    ground_truth_url = fetch_dvc_file(ground_truth_path, dvc_tag)
    
    return catalog_url, ground_truth_url, dvc_tag, dataset_config
    

def compute_run_signature(run_config, dataset_config, model_config):
    """
    Computes a SHA256 hash signature based on:
    - Run configuration (prompts, tags)
    - Dataset configuration file
    - Model configuration file
    
    Returns a hex digest representing the run's unique configuration.
    """
    hasher = hashlib.sha256()
    
    # Hash the run config (prompts and tags)
    # Hash only model and prompts from run config
    filtered_config = {
        'model': run_config['model'],
        'prompts': run_config['prompts']
    }
    run_config_str = yaml.dump(filtered_config, sort_keys=True)
    hasher.update(run_config_str.encode())
    
    dataset_config_str = yaml.dump(dataset_config, sort_keys=True)    
    hasher.update(dataset_config_str.encode())
    
    model_config_str = yaml.dump(model_config, sort_keys=True)
    hasher.update(model_config_str.encode())
    
    return hasher.hexdigest()

    
def set_up_experiment(config_path: str) -> MLflowTracker:
    experiment_name, dataset_config_path, runs_directory = load_experiment_config_file(config_path)
    
    catalog_url, ground_truth_url, dvc_tag, dataset_config = load_dataset_config_file(dataset_config_path)
    
    tracking_uri = check_mlflow_tracking_uri()
        
    mlflow = MLflowTracker(
        experiment_name=experiment_name,
        tags = {
            'catalog_path': catalog_url,
            'ground_truth_path': ground_truth_url,  
            'dvc_tag': dvc_tag
        },
        tracking_uri=tracking_uri
    )
    
    return mlflow, runs_directory, dataset_config

def check_run_exists(mlflow, run_config, dataset_config) -> bool:
    check_run_config_fields(run_config)
    
    model_config = load_config(run_config['model'])
    check_model_config_fields(model_config)
    
    hash_signature = compute_run_signature(
        run_config,
        dataset_config=dataset_config,
        model_config=model_config
    )
    
    runs_found = mlflow.search_runs_by_tag('run_signature', hash_signature)
    
    if len(runs_found) > 0:
        print(f"Run with an existing signature. Skipping execution.\n{run_config['description']}\n")
        return True
    
    print(f"No existing run found with the same signature. Proceeding with execution.\n{run_config['description']}\n")
    return False
    

def main():
    print("Setting up experiment...")
    
    parser = argparse.ArgumentParser(description='Run experiment configuration')
    parser.add_argument('--config', required=True, help='Path to experiment configuration file')
    args = parser.parse_args()
    
    mlflow, runs_directory, dataset_config = set_up_experiment(args.config)

    runs_path = Path(runs_directory)

    for yaml_file in runs_path.glob('*.yaml'):
        print(f"Processing run configuration: {yaml_file}")
        run_config = load_config(yaml_file)
        try:
            run_exists = check_run_exists(mlflow, run_config, dataset_config)
            
            if run_exists:
                continue
            
            # If we reach here, the run does not exist and can be executed
            """
            Implement the logic to execute the run here.
            """
        except ValueError as e:
            print(f"Skipping run because of error checking run configuration in file {yaml_file}: {e}")
            continue
        
        
if __name__ == '__main__':
    main()