import sys
from pathlib import Path

# Add the project root to Python path
script_dir = Path(__file__).resolve().parent  # This is the 'src' directory
project_root = script_dir.parent  # This is the project root
sys.path.insert(0, str(project_root / "src")) 

import yaml
import argparse
import hashlib
from utils import MLflowTracker, STTClassification
from utils.model import OpenRouterModel
from utils.evaluators import (
    MultiLabelEvaluator, 
    PossibleSTTsEvaluator, 
    MultiClassEvaluator
)
from utils.check_fields import (
    check_dataset_config_fields, 
    check_experiment_config_fields, 
    check_model_config_fields,
    check_run_config_fields, 
    check_mlflow_tracking_uri, 
    check_if_prompts_exist
)
import pandas as pd
import dvc.api
import json
import subprocess
from typing import Dict, Any, Optional, List, Tuple
from datetime import datetime
from mlflow.exceptions import MlflowException


"""
The script is invoked with a single command-line argument pointing to an experiment configuration file.

python src/run_configuration.py --config configs/experiments/<EXPERIMENT_CONFIG_FILE>.yaml
"""

def _fetch_dvc_file(file_path, rev):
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

def _load_config(config_path):
    """Loads a YAML configuration file."""
    try:
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        raise ValueError(f"Configuration file not found: {config_path}")
        
def _load_experiment_config_file(experiment_config_path):
    config = _load_config(experiment_config_path)
    
    check_experiment_config_fields(config)
    
    return config
    
    
def _load_dataset_config_file(dataset_config_path):
    dataset_config = _load_config(dataset_config_path)
    
    check_dataset_config_fields(dataset_config)
    
    for _, step_config in dataset_config['steps'].items():
        gt_url = _fetch_dvc_file(step_config['gt_path'], step_config['gt_dvc_tag'])
        step_config['gt_url'] = gt_url
        
        test_url = _fetch_dvc_file(step_config['test_path'], step_config['test_dvc_tag'])
        step_config['test_url'] = test_url
    
    return dataset_config
    

def _compute_run_signature(run_config: dict, dataset_config: dict) -> str:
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
        'prompt_path': run_config['prompt_path'],
        'prompt_version': run_config['prompt_version'],
        'output_format': run_config['output_format'],
        'system_prompt_path': run_config.get('system_prompt_path', None),
        'system_prompt_version': run_config.get('system_prompt_version', None)
    }
    
    run_config_str = yaml.dump(filtered_config, sort_keys=True)
    hasher.update(run_config_str.encode())
    
    dataset_config_str = yaml.dump(dataset_config, sort_keys=True)      
    hasher.update(dataset_config_str.encode())
    
    return hasher.hexdigest()

    
def _setup_experiment(config_path: str) -> Tuple[Dict[str, MLflowTracker], str, dict, dict]:
    #!TODO: check if prompt_major_version is needed
    config = _load_experiment_config_file(config_path)
    
    dataset_config = _load_dataset_config_file(config['dataset_config'])
    
    tracking_uri = check_mlflow_tracking_uri()
    
    data_steps = dataset_config['steps']
    
    # tags_step_1 = {
    #     'step_1_test_path': data_steps['step_1']['test_url'] if 'step_1' in data_steps else 'N/A', 
    #     'step_1_test_dvc_tag': data_steps['step_1']['test_dvc_tag'] if 'step_1' in data_steps else 'N/A',
    #     'step_1_gt_path': data_steps['step_1']['gt_url'] if 'step_1' in data_steps else 'N/A',
    #     'step_1_gt_dvc_tag': data_steps['step_1']['gt_dvc_tag'] if 'step_1' in data_steps else 'N/A'
    # }
    
    # tags_step_2 = {
    #     'step_2_test_path': data_steps['step_2']['test_url'] if 'step_2' in data_steps else 'N/A', 
    #     'step_2_test_dvc_tag': data_steps['step_2']['test_dvc_tag'] if 'step_2' in data_steps else 'N/A',
    #     'step_2_gt_path': data_steps['step_2']['gt_url'] if 'step_2' in data_steps else 'N/A',
    #     'step_2_gt_dvc_tag': data_steps['step_2']['gt_dvc_tag'] if 'step_2' in data_steps else 'N/A'
    # }
    
    # tags_step_3 = {
    #     'step_3_test_path': data_steps['step_3']['test_url'] if 'step_3' in data_steps else 'N/A', 
    #     'step_3_test_dvc_tag': data_steps['step_3']['test_dvc_tag'] if 'step_3' in data_steps else 'N/A',
    #     'step_3_gt_path': data_steps['step_3']['gt_url'] if 'step_3' in data_steps else 'N/A',
    #     'step_3_gt_dvc_tag': data_steps['step_3']['gt_dvc_tag'] if 'step_3' in data_steps else 'N/A'
    # }
    
    # Create shared tags for all experiments
    base_tags = {
        'pipeline_description': config['description'],
        'dataset_config': config['dataset_config']
    }
        
    # Create separate trackers for each step
    trackers = {}
    experiment_configs = config['experiments']
    
    for step_num in ['step_1', 'step_2', 'step_3']:
        if step_num in data_steps and step_num in experiment_configs:
            step_tags = {
                **base_tags,
                f'{step_num}_test_path': data_steps[step_num]['test_url'],
                f'{step_num}_test_dvc_tag': data_steps[step_num]['test_dvc_tag'],
                f'{step_num}_gt_path': data_steps[step_num]['gt_url'],
                f'{step_num}_gt_dvc_tag': data_steps[step_num]['gt_dvc_tag']
            }
            
            trackers[step_num] = MLflowTracker(
                experiment_name=experiment_configs[step_num],
                tags=step_tags,
                tracking_uri=tracking_uri
            )
    
    return trackers, config['runs_directory'], dataset_config, config['metrics']

def _get_git_commit_hash():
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

def _check_step_run_exists(mlflow_tracker: MLflowTracker, step_config: dict, dataset_config: dict) -> Tuple[bool, str]:
    
    hash_signature = _compute_run_signature(
        step_config,
        dataset_config
    )
    
    step_runs_found = mlflow_tracker.search_runs_by_tag('run_signature', hash_signature)
    
    return len(step_runs_found) > 0, hash_signature

def _start_new_step_run(mlflow_tracker: MLflowTracker, step_num: str, run_config: dict, hash_signature: str) -> Tuple[str, Dict[str, Any]]:
    
    print("\n" + "-"*20 + " MLflow print messages " + "-"*20)
    
    step_config = run_config['steps'][step_num]
    
    try:
        step_prompt, step_prompt_uri, step_3_system_prompt, step_3_system_prompt_uri = check_if_prompts_exist(mlflow_tracker, step_config)
        step_config['prompt'] = step_prompt
        step_config['prompt_uri'] = step_prompt_uri
    except MlflowException as _:
        raise ValueError(f"Prompt {step_config['prompt_path']} does not exists in MLflow Prompt Registry.")
        
    exists_system_prompt = False
    if step_num == 'step_3':
        step_config['system_prompt'] = step_3_system_prompt
        step_config['system_prompt_uri'] = step_3_system_prompt_uri
        exists_system_prompt = True    
        
    # step_config['model_config'] = _load_config(step_config['model'])
    # check_model_config_fields(step_config['model_config'])
        
    # After all checks the run can be started
    run_id = mlflow_tracker.start_run(
        step_config=step_config,
        tags={
            'run_description': run_config['description'],
            'run_signature': hash_signature,
            'git_commit_hash': _get_git_commit_hash()
        }    
    )
    
    mlflow_tracker.log_model_config(step_num = step_num, step_config = step_config)
    
    if exists_system_prompt:
        mlflow_tracker.log_artifact(step_config['system_prompt'], artifact_path="prompts", artifact_name=step_config['system_prompt_path'].split('/')[-1])
        
    mlflow_tracker.log_artifact(step_config['prompt'], artifact_path="prompts", artifact_name=step_config['prompt_path'].split('/')[-1])
    
    return run_id, step_config


def check_model_provider(model_config):
    model_provider = model_config['provider'].lower()
    if model_provider == 'openrouter':
        return OpenRouterModel(model_config['name'], temperature=float(model_config['parameters'].get('temperature', 0.0)))

def load_dataset(data_step_config: dict, step_num: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    dataset_df, gt_df = None, None
    
    if data_step_config['test_path'].endswith('.csv'):
        dataset_df = pd.read_csv(data_step_config['test_url'])
        
    if data_step_config['gt_path'].endswith('.csv'):
        gt_df = pd.read_csv(data_step_config['gt_url'])
        
    if dataset_df is None or gt_df is None:
        raise ValueError(f"⚠️ Unsupported dataset file format for step run {step_num}. Only CSV files are supported currently.")
    
    if step_num != 'step_2' and len(dataset_df) != len(gt_df):
        raise ValueError(f"⚠️ Catalog and ground truth file have different number of entries for Step {step_num}.")
    
    return dataset_df, gt_df

def _check_if_columns_exist(df: pd.DataFrame, required_columns: List[str], df_name: str):
    # print("Required columns: ", required_columns)
    # print("DataFrame columns: ", df.columns.tolist())
    for col in required_columns:
        if col not in df.columns:
            raise ValueError(f"⚠️ Required column '{col}' not found in {df_name} DataFrame.")

def execute_run(step_num: str, step_config: dict, data_step_config: dict):
    # Checking the model provide
    model = check_model_provider(step_config['model_config'])
    
    # Load dataset
    dataset_df, gt_df = load_dataset(data_step_config, step_num)
    
    col_solution_name = data_step_config['columns']['solution_name']
    col_solution_description = data_step_config['columns']['solution_description']
    col_identifier = data_step_config['columns']['ID']
    
    classification = STTClassification(
        model = model,
        prompt = step_config['prompt'],
        step_num = step_num,
        system_prompt = step_config["system_prompt"] if step_num == 'step_3' else None
    )
    
    if step_num == 'step_1':
        columns = ['original_name', 'original_description', 'id', 'class', 'trace_id']
    elif step_num == 'step_2':
        columns = ['original_name', 'original_description', 'id', 'name', 'description', 'trace_id']
    else:
        columns = ['solution_name', 'solution_description', 'id', 'classes', 'trace_id']
    
    results_df = pd.DataFrame(columns=columns)
    
    print("ℹ️ The output format is:", step_config['output_format'])
    
    for _, row in dataset_df.iterrows():
        _check_if_columns_exist(dataset_df, [col_solution_name, col_solution_description, col_identifier], data_step_config['test_path'])
        solution_name = row[col_solution_name]
        solution_description = row[col_solution_description]
        identifier = row[col_identifier]
        
        try:
        
            output, trace_id = classification.classify(
                solution_name=solution_name,
                solution_description=solution_description,
                output_format=step_config['output_format']
            )
            
            if step_num == 'step_1':
                results_df.loc[len(results_df)] = {
                        'original_name': solution_name,
                        'original_description': solution_description,
                        'id': f'{identifier}', # For i==0 the identifier will be the same
                        'class': output,
                        'trace_id': trace_id
                    }
            elif step_num == 'step_2' and isinstance(output, list):
                for i, possible_stt in enumerate(output):    
                    results_df.loc[len(results_df)] = {
                        'original_name': solution_name,
                        'original_description': solution_description,
                        'id': f'{identifier}.{i}', # For i==0 the identifier will be the same
                        'name': possible_stt['name'],
                        'description': possible_stt['description'],
                        'trace_id': trace_id
                    }
            else:
                results_df.loc[len(results_df)] = {
                    'solution_name': solution_name,
                    'solution_description': solution_description,
                    'id': f'{identifier}', # For i==0 the identifier will be the same
                    'classes': json.dumps(output),
                    'trace_id': trace_id
                }
                
        except Exception as e:
            print(f"❌ Error classifying solution '{solution_name}': {e}")
            continue
            
    return results_df, gt_df
        

def main():
    print("Setting up experiment...")
    
    parser = argparse.ArgumentParser(description='Run experiment configuration')
    parser.add_argument('--config', required=True, help='Path to experiment configuration file')
    args = parser.parse_args()
    
    mlflow_trackers, runs_directory, dataset_config, metrics = _setup_experiment(args.config)

    if not all(isinstance(mlflow_tracker, MLflowTracker) for _, mlflow_tracker in mlflow_trackers.items()): 
        raise ValueError("Failed to set up MLflow trackers.")
    
    runs_path = Path(runs_directory)

    for yaml_file in runs_path.glob('*.yaml'):
        print("\n" + "#"*80)
        print(f"ℹ️ Processing the run: {yaml_file}")
        run_config = _load_config(yaml_file)
        print(f"ℹ️ Description: {run_config['description']}")
        
        try:
            check_run_config_fields(run_config, dataset_config)
        except Exception as e:
            print(f"❌ Skipping invalid run configuration in {yaml_file}: {e}")
            continue
        
        for step_num, step_config in run_config['steps'].items():
            print(f"\n{'='*40}")
            print(f"Processing Step {step_num}")
            
            try:
                step_config['model_config'] = _load_config(step_config['model'])
                check_model_config_fields(step_config['model_config'])
            except Exception as e:
                print(f"❌ Skipping Step {step_num} due to invalid model configuration: {e}")
                continue
            
            data_step_config = dataset_config['steps'][step_num]
            mlflow_tracker = mlflow_trackers[step_num]
            
            results_df, gt_df = None, None
            try:
                mlflow_tracker.set_experiment()
                step_run_exists, hash_signature = _check_step_run_exists(mlflow_tracker, step_config, data_step_config)
                
                if step_run_exists:
                    print(f"ℹ️ Step run with an existing signature. Skipping execution.\n")
                    continue
                
                print(f"ℹ️ No existing step run found with the same signature. Proceeding with execution.\n")
                
                # If we reach here, the run does not exist and can be executed
                
                run_id, run_config['steps'][step_num] = _start_new_step_run(mlflow_tracker, step_num, run_config, hash_signature)
                
                results_df, gt_df = execute_run(step_num, run_config['steps'][step_num], data_step_config)
                
            except ValueError as e:
                mlflow_tracker.end_run()
                print(f"❌ Skipping {step_num} run because of error: {e}")
                continue
            
            """
                SAVE THE ARTIFACTS GENERATED
            """
            
            try:
                mlflow_tracker.log_artifact(results_df, artifact_path="results", artifact_name=f"results_{step_num}_run_{run_id}.csv")
            except Exception as e:
                mlflow_tracker.end_run()
                print(f"❌ Error logging artifacts to MLflow for run {run_id}: {e}")
                continue
            
        
            """
                PROCEED WITH EVALUATION
            """ 
            evaluation_successful = True
            try:
                
                if step_num == 'step_1':
                    multi_class_evaluator = MultiClassEvaluator(mlflow_tracker=mlflow_tracker)
                    multi_class_evaluator.evaluate(
                        ground_truth_df=gt_df,
                        results_df=results_df
                    )
                    
                elif step_num == 'step_2':
                    possible_stts_evaluator = PossibleSTTsEvaluator(
                        mlflow_tracker=mlflow_tracker,
                        similarity_threshold = metrics['similarity_threshold'],
                        name_weight = metrics['name_weight'],
                        description_weight = metrics['description_weight']
                    )
                    possible_stts_evaluator.evaluate(
                        ground_truth_df=gt_df,
                        results_df=results_df
                    )
                else:
                    # Evaluation section based on ground_truth_df
                    multi_label_evaluator = MultiLabelEvaluator(mlflow_tracker=mlflow_tracker)
                    multi_label_evaluator.evaluate(
                        ground_truth_df=gt_df,
                        results_df=results_df
                    )
                    
            except Exception as e:
                print(f"❌ Error during evaluation for {step_num}. Skipping evaluation step: {e}")
                evaluation_successful = False
                    
            mlflow_tracker.set_tag("evaluation_completed", evaluation_successful)
                    
            mlflow_tracker.end_run()
            
        
if __name__ == '__main__':
    main()