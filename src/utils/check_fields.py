import yaml
import os
from dotenv import load_dotenv
from utils.mlflow_tracker import MLflowTracker

def check_field_exists(config, field_name, config_type):
    if field_name not in config or config[field_name] is None:
        raise ValueError(f"{config_type} configuration missing '{field_name}' field: {yaml.dump(config)}")


def check_run_config_fields(run_config):
    check_field_exists(run_config, 'description', 'Run')
    check_field_exists(run_config, 'model', 'Run')
    check_field_exists(run_config, 'prompts', 'Run')
    check_field_exists(run_config['prompts'], 'identifier_prompt_path', 'Run prompts')
    check_field_exists(run_config['prompts'], 'identifier_prompt_version', 'Run prompts')
    check_field_exists(run_config['prompts'], 'classifier_prompt_path', 'Run prompts')
    check_field_exists(run_config['prompts'], 'classifier_prompt_version', 'Run prompts')
    check_field_exists(run_config['prompts'], 'output_format', 'Run prompts')

def check_model_config_fields(model_config):
    check_field_exists(model_config, 'name', 'Model')
    check_field_exists(model_config, 'provider', 'Model')
    check_field_exists(model_config, 'parameters', 'Model')
    
def check_dataset_config_fields(dataset_config):
    check_field_exists(dataset_config, 'catalog_path', 'Dataset')
    check_field_exists(dataset_config, 'ground_truth_path', 'Dataset')
    check_field_exists(dataset_config, 'ground_truth_identifier_path', 'Dataset')
    check_field_exists(dataset_config, 'columns', 'Dataset')
    check_field_exists(dataset_config, 'dvc_tag', 'Dataset')
    
def check_experiment_config_fields(experiment_config):
    check_field_exists(experiment_config, 'prompt_major_version', 'Experiment')
    check_field_exists(experiment_config, 'dataset_config', 'Experiment')
    check_field_exists(experiment_config, 'runs_directory', 'Experiment')
    check_field_exists(experiment_config, 'description', 'Experiment')
    
def check_mlflow_tracking_uri() -> str:
    load_dotenv()
    tracking_uri = os.getenv("TRACKING_URI", None)
    if tracking_uri is None:
        raise ValueError("⚠️ TRACKING_URI environment variable not set.")
    else:
        print(f"Using MLflow tracking URI: {tracking_uri}")
        
    return tracking_uri

def check_if_prompts_exist(mlflow_tracker: MLflowTracker, run_config):
    identifier_prompt, identifier_prompt_uri = mlflow_tracker.check_if_prompt_exists(
        prompt_name= run_config['prompts']['identifier_prompt_path'].split('/')[-1], 
        version= run_config['prompts']['identifier_prompt_version']
    )
    
    if identifier_prompt is None:
        raise ValueError(f"⚠️ Identifier prompt not found in MLflow: {run_config['prompts']['identifier_prompt_path']} (version: {run_config['prompts']['identifier_prompt_version']})")
    
    classifier_prompt, classifier_prompt_uri = mlflow_tracker.check_if_prompt_exists(
        prompt_name= run_config['prompts']['classifier_prompt_path'].split('/')[-1],
        version= run_config['prompts']['classifier_prompt_version']
    )
    
    if classifier_prompt is None:
        raise ValueError(f"⚠️ Classifier prompt not found in MLflow: {run_config['prompts']['classifier_prompt_path']} (version: {run_config['prompts']['classifier_prompt_version']})")
    
    system_prompt, system_prompt_uri = mlflow_tracker.check_if_prompt_exists(
        prompt_name= run_config['prompts']['system_prompt_path'].split('/')[-1],
        version= run_config['prompts']['system_prompt_version']
    )
    
    if system_prompt is None:
        raise ValueError(f"⚠️ System prompt not found in MLflow: {run_config['prompts']['system_prompt_path']} (version: {run_config['prompts']['system_prompt_version']})")
    
    return identifier_prompt, identifier_prompt_uri, classifier_prompt, classifier_prompt_uri, system_prompt, system_prompt_uri

def check_temperature_value(model_config):
    temperature = model_config['parameters'].get('temperature', None)
    if isinstance(temperature, (float, int)) and 0.0 <= temperature <= 1.0:
        temperature = str(temperature)
    else:
        raise ValueError(f"⚠️ Invalid temperature value in model configuration: {temperature}. Must be a float between 0.0 and 1.0.")

    return temperature