import yaml
import os
from dotenv import load_dotenv
from utils import MLflowTracker

def _check_field_exists(config, field_name, config_type='', raise_error=True):
    if field_name not in config or config[field_name] is None:
        if raise_error:
            raise ValueError(f"{config_type} configuration missing '{field_name}' field: {yaml.dump(config)}")
        else:
            return False
    return True

def _check_temperature_value(model_config):
    temperature = model_config['parameters'].get('temperature', None)
    if isinstance(temperature, (float, int)) and 0.0 <= temperature <= 1.0:
        temperature = str(temperature)
    else:
        raise ValueError(f"⚠️ Invalid temperature value in model configuration: {temperature}. Must be a float between 0.0 and 1.0.")

    return temperature

def _check_step_run_config_fields(step_config, step_num):
    _check_field_exists(step_config, 'model', f'Step {step_num}')
    # check_model_config_fields(step_config['model'])
    
    _check_field_exists(step_config, 'prompt_path', f'Run Step {step_num}')
    _check_field_exists(step_config, 'prompt_version', f'Run Step {step_num}')
    _check_field_exists(step_config, 'output_format', f'Run Step {step_num}')
    
    if step_num == 3:
        _check_field_exists(step_config, 'system_prompt_path', f'Run Step {step_num}')
        _check_field_exists(step_config, 'system_prompt_version', f'Run Step {step_num}')
        
def _check_step_data_config_fields(step_config, step_num):
    _check_field_exists(step_config, 'gt_path', f'Dataset Step {step_num}')
    _check_field_exists(step_config, 'gt_dvc_tag', f'Dataset Step {step_num}')
    _check_field_exists(step_config, 'test_path', f'Dataset Step {step_num}')
    _check_field_exists(step_config, 'test_dvc_tag', f'Dataset Step {step_num}')
    _check_field_exists(step_config, 'columns', f'Dataset Step {step_num}')
    _check_field_exists(step_config['columns'], 'solution_name', f'Dataset Step {step_num}')
    _check_field_exists(step_config['columns'], 'solution_description', f'Dataset Step {step_num}')
    _check_field_exists(step_config['columns'], 'ID', f'Dataset Step {step_num}')

def check_run_config_fields(run_config, dataset_config):
    _check_field_exists(run_config, 'description', 'Run')
    _check_field_exists(run_config, 'steps', 'Run')
    
    if not all(k in dataset_config['steps'] for k in run_config['steps']):
        raise ValueError("⚠️  Run configuration contains steps not defined in dataset configuration.")
    
    # Check each step and collect which ones exist
    for step_num in [1, 2, 3]:
        step_key = f'step_{step_num}'
        if _check_field_exists(run_config['steps'], step_key, raise_error=False):
            _check_step_run_config_fields(run_config['steps'][step_key], step_num)
    
    if not run_config['steps']:
        raise ValueError("⚠️ Run configuration must have at least one step defined (step_1, step_2, or step_3).")
    

def check_model_config_fields(model_config):
    _check_field_exists(model_config, 'name', 'Model')
    _check_field_exists(model_config, 'provider', 'Model')
    _check_field_exists(model_config, 'parameters', 'Model')
    _check_temperature_value(model_config)
    
def check_dataset_config_fields(dataset_config):
    _check_field_exists(dataset_config, 'steps', 'Dataset')
    
    # Check each step and collect which ones exist
    for step_num in [1, 2, 3]:
        step_key = f'step_{step_num}'
        if _check_field_exists(dataset_config['steps'], step_key, raise_error=False):
            _check_step_data_config_fields(dataset_config['steps'][step_key], step_num)
    
    if not dataset_config['steps']:
        raise ValueError("⚠️ Dataset configuration must have at least one step defined (step_1, step_2, or step_3).")
    
def check_experiment_config_fields(experiment_config):
    _check_field_exists(experiment_config, 'prompt_major_version', 'Experiment')
    _check_field_exists(experiment_config, 'dataset_config', 'Experiment')
    _check_field_exists(experiment_config, 'runs_directory', 'Experiment')
    _check_field_exists(experiment_config, 'description', 'Experiment')
    _check_field_exists(experiment_config, 'metrics', 'Experiment')
    _check_field_exists(experiment_config['metrics'], 'similarity_threshold', 'Experiment Metrics')
    _check_field_exists(experiment_config['metrics'], 'name_weight', 'Experiment Metrics')
    _check_field_exists(experiment_config['metrics'], 'description_weight', 'Experiment Metrics')
    _check_field_exists(experiment_config, 'experiments', 'Experiment')
    if not any(step_num in ['step_1', 'step_2', 'step_3'] for step_num in experiment_config['experiments']):
        raise ValueError("⚠️ Experiment configuration must have at least one step defined in 'experiments' (step_1, step_2, or step_3).")
    
def check_mlflow_tracking_uri() -> str:
    load_dotenv()
    tracking_uri = os.getenv("TRACKING_URI", None)
    if tracking_uri is None:
        raise ValueError("⚠️ TRACKING_URI environment variable not set.")
    else:
        print(f"Using MLflow tracking URI: {tracking_uri}")
        
    return tracking_uri

def check_if_prompts_exist(mlflow_tracker: MLflowTracker, step_confing):
    prompt, prompt_uri = mlflow_tracker.check_if_prompt_exists(
        prompt_name= step_confing['prompt_path'].split('/')[-1], 
        version= step_confing['prompt_version']
    )
    
    if prompt is None:
        raise ValueError(f"⚠️ Identifier prompt not found in MLflow: {step_confing['prompt_path']} (version: {step_confing['prompt_version']})")
    
    if 'system_prompt_path' in step_confing:
        system_prompt, system_prompt_uri = mlflow_tracker.check_if_prompt_exists(
            prompt_name= step_confing['system_prompt_path'].split('/')[-1],
            version= step_confing['system_prompt_version']
        )
        
        if system_prompt is None:
            raise ValueError(f"⚠️ System prompt not found in MLflow: {step_confing['system_prompt_path']} (version: {step_confing['system_prompt_version']})")
        
        return prompt, prompt_uri, system_prompt, system_prompt_uri
        
    return prompt, prompt_uri, None, None

def check_api_config_fields(api_config):
    _check_field_exists(api_config, 'description', 'API')
    _check_field_exists(api_config, 'steps', 'API')
    
    for step_num in api_config['steps']:
        step_config = api_config['steps'][step_num]
        _check_field_exists(step_config, 'experiment', f'API Step {step_num}')
        _check_field_exists(step_config, 'prompt_path', f'API Step {step_num}')
        _check_field_exists(step_config, 'prompt_version', f'API Step {step_num}')
        _check_field_exists(step_config, 'output_format', f'API Step {step_num}')
        _check_field_exists(step_config, 'model_config', f'API Step {step_num}')
        check_model_config_fields(step_config['model_config'])

