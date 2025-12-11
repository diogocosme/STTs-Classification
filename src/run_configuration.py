import sys
from pathlib import Path

# Add the project root to Python path
project_root = Path(".").resolve()
sys.path.append(str(project_root))

import yaml
import argparse
import hashlib
from utils.mlflow_tracker import MLflowTracker
from utils.model import OpenRouterModel
from utils.stt_classification import STTClassification
from utils.multi_label_evaluator import MultiLabelEvaluator
from utils.possible_stts_evaluator import PossibleSTTsEvaluator
import pandas as pd
import dvc.api
import json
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
    ground_truth_identifier_path = dataset_config['ground_truth_identifier_path']
    dvc_tag = dataset_config['dvc_tag']
    
    catalog_url = fetch_dvc_file(catalog_path, dvc_tag)
    ground_truth_url = fetch_dvc_file(ground_truth_path, dvc_tag)
    ground_truth_identifier_url = fetch_dvc_file(ground_truth_identifier_path, dvc_tag)
    
    dataset_config['catalog_url'] = catalog_url
    dataset_config['ground_truth_url'] = ground_truth_url
    dataset_config['ground_truth_identifier_url'] = ground_truth_identifier_url
    
    return dvc_tag, dataset_config
    

def _compute_run_signature(run_config, dataset_config, model_config):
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
    
    dvc_tag, dataset_config = load_dataset_config_file(dataset_config_path)
    
    tracking_uri = check_mlflow_tracking_uri()
        
    mlflow_tracker = MLflowTracker(
        experiment_name=f'STT_Classification_{dvc_tag}_{prompt_major_version}',
        tags = {
            'catalog_path': dataset_config['catalog_url'],
            'ground_truth_path': dataset_config['ground_truth_url'],
            'ground_truth_identifier_path': dataset_config['ground_truth_identifier_url'],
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
    
    hash_signature = _compute_run_signature(
        run_config,
        dataset_config=dataset_config,
        model_config=model_config
    )
    
    runs_found = mlflow_tracker.search_runs_by_tag('run_signature', hash_signature)
    
    return len(runs_found) > 0, model_config, hash_signature

def start_new_run(mlflow_tracker: MLflowTracker, run_config, model_config, hash_signature):
    
    print("\n" + "-"*20 + " MLflow print messages " + "-"*20)
    identifier_prompt, identifier_prompt_uri, classifier_prompt, classifier_prompt_uri, system_prompt, system_prompt_uri = check_if_prompts_exist(mlflow_tracker, run_config)
    
    temperature = check_temperature_value(model_config)
    
    run_id = mlflow_tracker.start_run(
        model_name=model_config['name'],
        tags={
            'run_description': run_config['description'],
            'run_signature': hash_signature,
            'git_commit_hash': get_git_commit_hash()
        }    
    )
    
    mlflow_tracker.log_model_config(
        model_name=model_config['name'], 
        temperature=temperature,
        identifier_prompt_uri=identifier_prompt_uri,
        classifier_prompt_uri=classifier_prompt_uri,
        identifier_prompt_version=run_config['prompts']['identifier_prompt_version'],
        classifier_prompt_version=run_config['prompts']['classifier_prompt_version'],
        system_prompt_uri=system_prompt_uri,
        system_prompt_version=run_config['prompts']['system_prompt_version'],
        model_provider=model_config['provider']
    )
    
    mlflow_tracker.log_artifact(identifier_prompt, artifact_path="prompts", artifact_name=run_config['prompts']['identifier_prompt_path'].split('/')[-1])
    
    mlflow_tracker.log_artifact(classifier_prompt, artifact_path="prompts", artifact_name=run_config['prompts']['classifier_prompt_path'].split('/')[-1])
    
    mlflow_tracker.log_artifact(system_prompt, artifact_path="prompts", artifact_name=run_config['prompts']['system_prompt_path'].split('/')[-1])

    run_config["identifier_prompt"] = identifier_prompt
    run_config["classifier_prompt"] = classifier_prompt
    run_config["system_prompt"] = system_prompt
    
    return run_id, run_config


def check_model_provider(model_config):
    model_provider = model_config['provider'].lower()
    if model_provider == 'openrouter':
        return OpenRouterModel(model_config['name'], temperature=float(model_config['parameters'].get('temperature', 0.0)))

def load_dataset(dataset_config):
    catalog_df, ground_truth_df = None, None
    if dataset_config['catalog_path'].endswith('.csv'):
        catalog_df = pd.read_csv(dataset_config['catalog_url'])
    if dataset_config['ground_truth_path'].endswith('.csv'):
        ground_truth_df = pd.read_csv(dataset_config['ground_truth_url'])
    if dataset_config['ground_truth_identifier_path'].endswith('.csv'):
        ground_truth_identifier_df = pd.read_csv(dataset_config['ground_truth_identifier_url'])
        
    if catalog_df is None or ground_truth_df is None:
        raise ValueError("⚠️ Unsupported dataset file format. Only CSV files are supported currently.")
    
    if len(catalog_df) != len(ground_truth_df):
        raise ValueError("⚠️ Catalog and ground truth file have different number of entries.")
    
    return catalog_df, ground_truth_df, ground_truth_identifier_df

def execute_run(run_config, dataset_config, model_config):
    # Checking the model provider
    model = check_model_provider(model_config)
    
    # Load dataset
    catalog_df, ground_truth_df, ground_truth_identifier_df = load_dataset(dataset_config)
    
    col_solution_name = dataset_config['columns']['solution_name']
    col_solution_description = dataset_config['columns']['solution_description']
    col_identifier = dataset_config['columns']['ID']
    
    classification = STTClassification(
        model=model,
        identifier_prompt=run_config["identifier_prompt"],
        classifier_prompt=run_config["classifier_prompt"],
        system_prompt=run_config["system_prompt"]
    )
    
    result_df = pd.DataFrame(columns=['solution_name', 'solution_description', 'parent_ID', 'ID', 'classification_result', 'trace_id'])
    possible_stts_df = pd.DataFrame(columns=['original_name', 'original_description', 'parent_ID', 'ID', 'stt', 'name', 'description', 'trace_id'])  
    
    print("ℹ️ The output format is:", run_config['prompts']['output_format'])
    
    for index, row in catalog_df.iterrows():
        solution_name = row[col_solution_name]
        solution_description = row[col_solution_description]
        identifier = row[col_identifier]
        
        try:
        
            possible_stts, results, trace_id = classification.classify(
                solution_name=solution_name,
                solution_description=solution_description,
                solution_id=index,
                output_format=run_config['prompts']['output_format']
            )
            
            for i, result in enumerate(results):
                result_df.loc[len(result_df)] = {
                    'solution_name': possible_stts[i]['name'],
                    'solution_description': possible_stts[i]['description'],
                    'parent_ID': identifier,
                    'ID': len(result_df), # For i==0 the identifier will be the same
                    'classification_result': json.dumps(result),
                    'trace_id': trace_id
                }
            
            for i, possible_stt in enumerate(possible_stts):    
                possible_stts_df.loc[len(possible_stts_df)] = {
                    'original_name': solution_name,
                    'original_description': solution_description,
                    'parent_ID': identifier, # In most cases parent_ID is equal to ID
                    'ID': len(possible_stts_df), # For i==0 the identifier will be the same
                    'stt': possible_stt['stt'],
                    'name': possible_stt['name'] if 'name' in possible_stt else None,
                    'description': possible_stt['description'] if 'description' in possible_stt else None,
                    'trace_id': trace_id
                }
        except Exception as e:
            print(f"❌ Error classifying solution '{solution_name}': {e}")
            continue
            
    return result_df, ground_truth_df, ground_truth_identifier_df, possible_stts_df
        

def main():
    print("Setting up experiment...")
    
    parser = argparse.ArgumentParser(description='Run experiment configuration')
    parser.add_argument('--config', required=True, help='Path to experiment configuration file')
    args = parser.parse_args()
    
    mlflow_tracker, runs_directory, dataset_config = setup_experiment(args.config)

    if not isinstance(mlflow_tracker, MLflowTracker): 
        raise ValueError("Failed to set up MLflow tracker.")
    
    runs_path = Path(runs_directory)

    for yaml_file in runs_path.glob('*.yaml'):
        print("\n" + "#"*60)
        print(f"ℹ️ Processing the run: {yaml_file}")
        run_config = load_config(yaml_file)
        try:
            run_exists, model_config, hash_signature= check_run_exists(mlflow_tracker, run_config, dataset_config)
            
            if run_exists:
                print(f"ℹ️ Run with an existing signature. Skipping execution.\nDescription: {run_config['description']}\n")
                continue
            
            print(f"ℹ️ No existing run found with the same signature. Proceeding with execution.\nDescription: {run_config['description']}\n")
            
            # If we reach here, the run does not exist and can be executed
            """
            Implement the logic to execute the run here.
            """
            
            run_id, run_config = start_new_run(mlflow_tracker, run_config, model_config, hash_signature)
            
            result_df, ground_truth_df, ground_truth_identifier_df, possible_stts_df = execute_run(run_config, dataset_config, model_config)
            
        except ValueError as e:
            mlflow_tracker.end_run()
            print(f"❌ Skipping run because of error checking run configuration in file {yaml_file}: {e}")
            continue
        
        try:
            mlflow_tracker.log_artifact(result_df, artifact_path="results", artifact_name=f"classification_results_run_{run_id}.csv")
            mlflow_tracker.log_artifact(possible_stts_df, artifact_path="results", artifact_name=f"possible_stts_run_{run_id}.csv")
        except Exception as e:
            mlflow_tracker.end_run()
            print(f"❌ Error logging artifacts to MLflow for run {run_id}: {e}")
            continue
            
        both_evaluations_successful = True
        try:
            # Evaluation section based on ground_truth_df
            multi_label_evaluator = MultiLabelEvaluator(mlflow_tracker=mlflow_tracker)
            multi_label_evaluator.evaluate(
                ground_truth_df=ground_truth_df,
                results_df=result_df
            )
        except Exception as e:
            print(f"❌ Error during multi label evaluation. Skipping evaluation step: {e}")
            both_evaluations_successful = False
        
        try:        
            multi_class_evaluator = PossibleSTTsEvaluator(mlflow_tracker=mlflow_tracker)
            multi_class_evaluator.evaluate(
                ground_truth_df=ground_truth_identifier_df,
                results_df=possible_stts_df
            )
        except Exception as e:
            print(f"❌ Error during multi class evaluation. Skipping evaluation step: {e}")
            both_evaluations_successful = False
                
        mlflow_tracker.set_tag("Evaluation Completed", both_evaluations_successful)
                
        mlflow_tracker.end_run()
            
        
if __name__ == '__main__':
    main()