import sys
from pathlib import Path

# Add the project root to Python path
project_root = Path(".").resolve()
sys.path.append(str(project_root))

import yaml
import argparse
import hashlib
from utils.mlflow_tracker import MLflowTracker
import dvc.api
import subprocess
from utils.check_fields import check_dataset_config_fields, check_experiment_config_fields, check_model_config_fields, check_run_config_fields, check_mlflow_tracking_uri, check_if_prompts_exist, check_temperature_value

"""
The script is invoked with a single command-line argument pointing to an experiment configuration file.

python src/run_configuration.py --config configs/experiments/<EXPERIMENT_CONFIG_FILE>.yaml
"""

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
    
    prompt_major_version = config['prompt_major_version']
    dataset_config_path = config['dataset_config']
    runs_directory = config['runs_directory']
    description = config['description']
    
    return prompt_major_version, dataset_config_path, runs_directory, description
    
    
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

    
def setup_experiment(config_path: str) -> MLflowTracker:
    prompt_major_version, dataset_config_path, runs_directory, description = load_experiment_config_file(config_path)
    
    catalog_url, ground_truth_url, dvc_tag, dataset_config = load_dataset_config_file(dataset_config_path)
    
    tracking_uri = check_mlflow_tracking_uri()
        
    mlflow_tracker = MLflowTracker(
        experiment_name=f'STT_Classification_{dvc_tag}_{prompt_major_version}',
        tags = {
            'catalog_path': catalog_url,
            'ground_truth_path': ground_truth_url,  
            'dvc_tag': dvc_tag,
            'experiment_description': description,
            'prompt_major_version': prompt_major_version
        },
        tracking_uri=tracking_uri
    )
    
    return mlflow_tracker, runs_directory, dataset_config

def get_git_commit_hash():
    """Get the current git commit hash"""
    try:
        result = subprocess.run(
            ['git', 'rev-parse', 'HEAD'],
            cwd=project_root,
            capture_output=True,
            text=True,
            check=False
        )
        if result.returncode == 0:
            return result.stdout.strip()
        else:
            print(f"⚠️ Could not get git commit hash: {result.stderr.strip()}")
            return "unknown"
    except Exception as e:
        print(f"⚠️ Could not get git commit hash: {e}")
        return "unknown"

def check_run_exists(mlflow_tracker: MLflowTracker, run_config, dataset_config) -> bool:
    check_run_config_fields(run_config)
    
    model_config = load_config(run_config['model'])
    check_model_config_fields(model_config)
    
    hash_signature = compute_run_signature(
        run_config,
        dataset_config=dataset_config,
        model_config=model_config
    )
    
    runs_found = mlflow_tracker.search_runs_by_tag('run_signature', hash_signature)
    
    return len(runs_found) > 0, model_config, hash_signature

def start_new_run(mlflow_tracker: MLflowTracker, run_config, model_config, hash_signature):
    
    identifier_prompt, identifier_prompt_uri, classifier_prompt, classifier_prompt_uri = check_if_prompts_exist(mlflow_tracker, run_config)
    
    temperature = check_temperature_value(model_config)
    
    print("-"*20 + " MLflow print messages " + "-"*20)
    run_id = mlflow_tracker.start_run(
        model_name=model_config['name'],
        tags={
            'run_description': run_config['description'],
            'run_signature': hash_signature,
            'git_commit_hash': get_git_commit_hash()
        }    
    )
    print("-"*50)
    
    mlflow_tracker.log_model_config(
        model_name=model_config['name'], 
        temperature=temperature,
        identifier_prompt_uri=identifier_prompt_uri,
        classifier_prompt_uri=classifier_prompt_uri,
        identifier_prompt_version=run_config['prompts']['identifier_prompt_version'],
        classifier_prompt_version=run_config['prompts']['classifier_prompt_version']
    )
    
    mlflow_tracker.log_artifact(identifier_prompt, artifact_path="prompts", artifact_name=run_config['prompts']['identifier_prompt_path'].split('/')[-1])
    
    mlflow_tracker.log_artifact(classifier_prompt, artifact_path="prompts", artifact_name=run_config['prompts']['classifier_prompt_path'].split('/')[-1])

    
    return run_id
    

def main():
    print("Setting up experiment...")
    
    parser = argparse.ArgumentParser(description='Run experiment configuration')
    parser.add_argument('--config', required=True, help='Path to experiment configuration file')
    args = parser.parse_args()
    
    mlflow_tracker, runs_directory, dataset_config = setup_experiment(args.config)

    runs_path = Path(runs_directory)

    for yaml_file in runs_path.glob('*.yaml'):
        print("\n" + "#"*60)
        print(f"ℹ️ Processing the run: {yaml_file}")
        run_config = load_config(yaml_file)
        try:
            run_exists, model_config, hash_signature= check_run_exists(mlflow_tracker, run_config, dataset_config)
            
            if run_exists:
                print(f"ℹ️ Run with an existing signature. Skipping execution.\n\tDescription: {run_config['description']}\n")
                continue
            
            print(f"ℹ️ No existing run found with the same signature. Proceeding with execution.\n\tDescription: {run_config['description']}\n")
            
            # If we reach here, the run does not exist and can be executed
            """
            Implement the logic to execute the run here.
            """
            run_id = start_new_run(mlflow_tracker, run_config, model_config, hash_signature)
            
        except ValueError as e:
            print(f"❌ Skipping run because of error checking run configuration in file {yaml_file}:\n\t{e}")
            continue
        
        
if __name__ == '__main__':
    main()