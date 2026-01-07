# Check Fields Module Documentation

## Overview

The [`check_fields.py`](../src/utils/check_fields.py) module provides validation functions for configuration files used in the STT Classification project. It ensures that all required fields are present and properly formatted before running experiments.

## Module Location

`src/utils/check_fields.py`

## Dependencies

- `yaml`: For dumping configuration data in error messages
- `os`: For environment variable access
- `dotenv`: For loading environment variables from `.env` file
- [`MLflowTracker`](../src/utils/mlflow_tracker.py): For validating prompt existence in MLflow

## Functions

### Private Helper Functions

#### `_check_field_exists(config, field_name, config_type='', raise_error=True)`

Validates that a required field exists in a configuration dictionary.

**Parameters:**
- `config` (dict): The configuration dictionary to check
- `field_name` (str): The name of the required field
- `config_type` (str, optional): Description of the configuration type for error messages
- `raise_error` (bool, optional): Whether to raise an exception if field is missing (default: `True`)

**Returns:**
- `bool`: `True` if field exists, `False` if missing and `raise_error=False`

**Raises:**
- `ValueError`: If field is missing and `raise_error=True`

**Example:**
```python
_check_field_exists(config, 'experiment_name', 'Experiment')
# Raises: ValueError: Experiment configuration missing 'experiment_name' field: ...
```

---

#### `_check_temperature_value(model_config)`

Validates that the temperature parameter in a model configuration is within valid range (0.0 to 1.0).

**Parameters:**
- `model_config` (dict): Model configuration dictionary containing a `parameters` field with `temperature`

**Returns:**
- `str`: The temperature value as a string

**Raises:**
- `ValueError`: If temperature is not a float/int or is outside the range [0.0, 1.0]

**Example:**
```python
model_config = {
    'parameters': {
        'temperature': 0.7
    }
}
temp = _check_temperature_value(model_config)  # Returns "0.7"
```

---

#### `_check_step_run_config_fields(step_config, step_num)`

Validates required fields for a step in a run configuration.

**Parameters:**
- `step_config` (dict): Step configuration dictionary
- `step_num` (int): Step number (1, 2, or 3)

**Required Fields:**
- `model`: Path to model configuration file
- `prompt_path`: Path to the prompt file
- `prompt_version`: Version of the prompt
- `output_format`: Format for model output
- `system_prompt_path`: (Step 3 only) Path to system prompt file
- `system_prompt_version`: (Step 3 only) Version of system prompt

**Raises:**
- `ValueError`: If any required field is missing

**Example:**
```python
step_config = {
    'model': 'configs/models/llama.yaml',
    'prompt_path': 'prompts/classifier.txt',
    'prompt_version': '1.0.0',
    'output_format': 'json'
}
_check_step_run_config_fields(step_config, 1)
```

---

#### `_check_step_data_config_fields(step_config, step_num)`

Validates required fields for a step in a dataset configuration.

**Parameters:**
- `step_config` (dict): Step dataset configuration dictionary
- `step_num` (int): Step number (1, 2, or 3)

**Required Fields:**
- `gt_path`: Path to ground truth file
- `gt_dvc_tag`: DVC tag for ground truth version
- `test_path`: Path to test dataset file
- `test_dvc_tag`: DVC tag for test dataset version
- `columns`: Dictionary containing column mappings:
  - `solution_name`: Column name for solution names
  - `solution_description`: Column name for solution descriptions
  - `ID`: Column name for identifiers

**Raises:**
- `ValueError`: If any required field is missing

---

### Public Validation Functions

#### `check_run_config_fields(run_config, dataset_config)`

Validates all fields in a run configuration file against the dataset configuration.

**Parameters:**
- `run_config` (dict): Run configuration loaded from YAML
- `dataset_config` (dict): Dataset configuration loaded from YAML

**Required Fields:**
- `description`: Description of the run
- `steps`: Dictionary containing step configurations (at least one of `step_1`, `step_2`, or `step_3`)

**Validation Logic:**
1. Checks for `description` and `steps` fields
2. Verifies that all steps in run config exist in dataset config
3. Validates each step configuration using [`_check_step_run_config_fields`](#_check_step_run_config_fieldsstep_config-step_num)
4. Ensures at least one step is defined

**Raises:**
- `ValueError`: If validation fails

**Example:**
```python
run_config = {
    'description': 'Test run',
    'steps': {
        'step_1': {
            'model': 'configs/models/llama.yaml',
            'prompt_path': 'prompts/classifier.txt',
            'prompt_version': '1.0.0',
            'output_format': 'json'
        }
    }
}
check_run_config_fields(run_config, dataset_config)
```

---

#### `check_model_config_fields(model_config)`

Validates all required fields in a model configuration.

**Parameters:**
- `model_config` (dict): Model configuration loaded from YAML

**Required Fields:**
- `name`: Model name/identifier
- `provider`: Model provider (e.g., 'openrouter')
- `parameters`: Dictionary containing model parameters
  - `temperature`: Must be between 0.0 and 1.0

**Raises:**
- `ValueError`: If any required field is missing or temperature is invalid

**Example:**
```python
model_config = {
    'name': 'meta-llama/llama-3.1-8b-instruct',
    'provider': 'openrouter',
    'parameters': {
        'temperature': 0.7
    }
}
check_model_config_fields(model_config)
```

---

#### `check_dataset_config_fields(dataset_config)`

Validates all fields in a dataset configuration file.

**Parameters:**
- `dataset_config` (dict): Dataset configuration loaded from YAML

**Required Fields:**
- `steps`: Dictionary containing step configurations (at least one of `step_1`, `step_2`, or `step_3`)

**Validation Logic:**
1. Checks for `steps` field
2. Validates each step using [`_check_step_data_config_fields`](#_check_step_data_config_fieldsstep_config-step_num)
3. Ensures at least one step is defined

**Raises:**
- `ValueError`: If validation fails

**Example:**
```python
dataset_config = {
    'steps': {
        'step_1': {
            'gt_path': 'data/ground_truth.csv',
            'gt_dvc_tag': 'v1.0.0',
            'test_path': 'data/test.csv',
            'test_dvc_tag': 'v1.0.0',
            'columns': {
                'solution_name': 'name',
                'solution_description': 'description',
                'ID': 'id'
            }
        }
    }
}
check_dataset_config_fields(dataset_config)
```

---

#### `check_experiment_config_fields(experiment_config)`

Validates all fields in an experiment configuration file.

**Parameters:**
- `experiment_config` (dict): Experiment configuration loaded from YAML

**Required Fields:**
- `prompt_major_version`: Major version for prompts
- `dataset_config`: Path to dataset configuration file
- `runs_directory`: Directory containing run configuration files
- `description`: Description of the experiment
- `metrics`: Dictionary containing evaluation metrics configuration
  - `similarity_threshold`: Threshold for similarity calculations
  - `name_weight`: Weight for name matching
  - `description_weight`: Weight for description matching
- `experiments`: List of step identifiers to run (must include at least one of `step_1`, `step_2`, or `step_3`)

**Raises:**
- `ValueError`: If any required field is missing

**Example:**
```python
experiment_config = {
    'prompt_major_version': '1',
    'dataset_config': 'configs/datasets/test.yaml',
    'runs_directory': 'configs/runs',
    'description': 'Test experiment',
    'metrics': {
        'similarity_threshold': 0.8,
        'name_weight': 0.5,
        'description_weight': 0.5
    },
    'experiments': ['step_1', 'step_2']
}
check_experiment_config_fields(experiment_config)
```

---

#### `check_mlflow_tracking_uri() -> str`

Validates that the MLflow tracking URI is set in environment variables and returns it.

**Returns:**
- `str`: The MLflow tracking URI from the `TRACKING_URI` environment variable

**Raises:**
- `ValueError`: If `TRACKING_URI` environment variable is not set

**Side Effects:**
- Loads environment variables from `.env` file
- Prints the tracking URI to console

**Example:**
```python
tracking_uri = check_mlflow_tracking_uri()
# Output: Using MLflow tracking URI: http://localhost:5000
```

---

#### `check_if_prompts_exist(mlflow_tracker, step_config)`

Validates that specified prompts exist in the MLflow Prompt Registry.

**Parameters:**
- `mlflow_tracker` ([`MLflowTracker`](../src/utils/mlflow_tracker.py)): MLflow tracker instance for querying prompts
- `step_config` (dict): Step configuration containing prompt paths and versions

**Required Fields in `step_config`:**
- `prompt_path`: Path to the main prompt file
- `prompt_version`: Version of the main prompt
- `system_prompt_path`: (Optional) Path to system prompt file
- `system_prompt_version`: (Optional) Version of system prompt

**Returns:**
- `tuple`: 
  - For steps without system prompt: `(prompt, prompt_uri, None, None)`
  - For steps with system prompt: `(prompt, prompt_uri, system_prompt, system_prompt_uri)`

**Raises:**
- `ValueError`: If any specified prompt is not found in MLflow

**Example:**
```python
step_config = {
    'prompt_path': 'prompts/classifier.txt',
    'prompt_version': '1.0.0',
    'system_prompt_path': 'prompts/system.txt',
    'system_prompt_version': '1.0.0'
}
prompt, prompt_uri, sys_prompt, sys_prompt_uri = check_if_prompts_exist(
    mlflow_tracker, 
    step_config
)
```

---

## Usage in Main Workflow

The validation functions in this module are called by [`run_configuration.py`](../src/run_configuration.py) at different stages:

1. **Experiment Setup**: [`check_experiment_config_fields`](#check_experiment_config_fieldsexperiment_config) validates the main experiment configuration
2. **Dataset Loading**: [`check_dataset_config_fields`](#check_dataset_config_fieldsdataset_config) validates dataset configuration
3. **Run Processing**: [`check_run_config_fields`](#check_run_config_fieldsrun_config-dataset_config) validates each run configuration
4. **Model Validation**: [`check_model_config_fields`](#check_model_config_fieldsmodel_config) validates model configurations
5. **MLflow Setup**: [`check_mlflow_tracking_uri`](#check_mlflow_tracking_uri---str) ensures tracking URI is configured
6. **Prompt Validation**: [`check_if_prompts_exist`](#check_if_prompts_existmlflow_tracker-step_config) verifies prompts exist before execution

## Error Handling

All validation functions raise `ValueError` with descriptive messages when validation fails. Error messages include:
- The configuration type being validated
- The missing or invalid field name
- The complete configuration dump (for field existence checks)

**Example Error:**
```
ValueError: Run Step 1 configuration missing 'prompt_version' field:
description: Test run
steps:
  step_1:
    model: configs/models/llama.yaml
    prompt_path: prompts/classifier.txt
    output_format: json
```

## Related Files

- [`run_configuration.py`](../src/run_configuration.py): Main orchestration script that uses these validators
- [`mlflow_tracker.py`](../src/utils/mlflow_tracker.py): MLflow tracking utilities
- Configuration files:
  - `configs/experiments/*.yaml`: Experiment configurations
  - `configs/datasets/*.yaml`: Dataset configurations
  - `configs/runs/*.yaml`: Run configurations
  - `configs/models/*.yaml`: Model configurations