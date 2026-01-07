# Run Configuration Module Documentation

## Overview

The [`run_configuration.py`](../src/run_configuration.py) module is the main orchestration script for running STT classification experiments. It manages the entire workflow including configuration validation, dataset loading, model execution, result logging, and evaluation using MLflow for experiment tracking.

## Module Location

`src/run_configuration.py`

## Dependencies

- `sys`, `pathlib`: For path management and Python path configuration
- `yaml`: For loading YAML configuration files
- `argparse`: For command-line argument parsing
- `hashlib`: For computing run signatures
- `pandas`: For data manipulation
- `dvc.api`: For versioned data retrieval
- `json`: For JSON serialization
- `subprocess`: For git operations
- `mlflow.exceptions`: For MLflow-specific error handling
- Custom modules:
  - [`MLflowTracker`](../src/utils/mlflow_tracker.py): MLflow experiment tracking
  - [`STTClassification`](../src/utils/stt_classification.py): Classification logic
  - [`OpenRouterModel`](../src/utils/model.py): Model interface
  - [`MultiLabelEvaluator`](../src/utils/evaluators.py): Multi-label evaluation
  - [`PossibleSTTsEvaluator`](../src/utils/evaluators.py): STT candidates evaluation
  - [`MultiClassEvaluator`](../src/utils/evaluators.py): Multi-class evaluation
  - [`check_fields`](../src/utils/check_fields.py): Configuration validation functions

## Usage

The script is invoked with a single command-line argument pointing to an experiment configuration file:

```bash
python src/run_configuration.py --config configs/experiments/<EXPERIMENT_CONFIG_FILE>.yaml
```

## Functions

### Data Loading Functions

#### `_fetch_dvc_file(file_path, rev)`

Fetches the URL for a DVC-tracked file at a specific revision.

**Parameters:**
- `file_path` (str): Path to the DVC-tracked file relative to project root
- `rev` (str): DVC tag/revision to fetch

**Returns:**
- `str`: URL to the versioned file

**Raises:**
- `ValueError`: If file is not found or DVC operation fails

**Example:**
```python
url = _fetch_dvc_file('data/ground_truth.csv', 'v1.0.0')
```

---

#### `_load_config(config_path)`

Loads a YAML configuration file.

**Parameters:**
- `config_path` (str): Path to the YAML configuration file

**Returns:**
- `dict`: Parsed configuration dictionary

**Raises:**
- `ValueError`: If configuration file is not found

**Example:**
```python
config = _load_config('configs/experiments/test.yaml')
```

---

#### `_load_experiment_config_file(experiment_config_path)`

Loads and validates an experiment configuration file.

**Parameters:**
- `experiment_config_path` (str): Path to experiment configuration YAML file

**Returns:**
- `dict`: Validated experiment configuration

**Validation:**
- Calls [`check_experiment_config_fields`](../src/utils/check_fields.py) for validation

**Example:**
```python
config = _load_experiment_config_file('configs/experiments/experiment_1.yaml')
```

---

#### `_load_dataset_config_file(dataset_config_path)`

Loads and validates a dataset configuration file, fetching DVC URLs for all datasets.

**Parameters:**
- `dataset_config_path` (str): Path to dataset configuration YAML file

**Returns:**
- `dict`: Validated dataset configuration with added `gt_url` and `test_url` fields for each step

**Validation:**
- Calls [`check_dataset_config_fields`](../src/utils/check_fields.py) for validation
- Fetches DVC URLs for ground truth and test datasets

**Side Effects:**
- Modifies the dataset configuration by adding URL fields

**Example:**
```python
dataset_config = _load_dataset_config_file('configs/datasets/dataset_1.yaml')
# dataset_config['steps']['step_1']['gt_url'] now contains the DVC URL
```

---

#### `load_dataset(data_step_config, step_num)`

Loads dataset and ground truth files for a specific step.

**Parameters:**
- `data_step_config` (dict): Step configuration from dataset config containing URLs
- `step_num` (str): Step identifier ('step_1', 'step_2', or 'step_3')

**Returns:**
- `tuple`: `(dataset_df, gt_df)` - DataFrames for test dataset and ground truth

**Raises:**
- `ValueError`: If file format is unsupported or DataFrames have mismatched lengths (except for step_2)

**Supported Formats:**
- Currently only CSV files (`.csv`)

**Example:**
```python
dataset_df, gt_df = load_dataset(data_step_config, 'step_1')
```

---

### Configuration and Setup Functions

#### `_compute_run_signature(run_config, dataset_config)`

Computes a SHA256 hash signature uniquely identifying a run configuration.

**Parameters:**
- `run_config` (dict): Run configuration dictionary
- `dataset_config` (dict): Dataset configuration dictionary

**Returns:**
- `str`: Hex digest of SHA256 hash

**Hashed Components:**
- Model configuration path
- Prompt path and version
- Output format
- System prompt path and version (if present)
- Complete dataset configuration

**Example:**
```python
signature = _compute_run_signature(run_config, dataset_config)
# Returns: 'a3f2b1c9d8e7f6...'
```

---

#### `_setup_experiment(config_path)`

Sets up MLflow trackers and loads configurations for an experiment.

**Parameters:**
- `config_path` (str): Path to experiment configuration file

**Returns:**
- `tuple`: `(trackers, runs_directory, dataset_config, metrics)`
  - `trackers` (dict): Dictionary of MLflowTracker instances keyed by step
  - `runs_directory` (str): Path to directory containing run configurations
  - `dataset_config` (dict): Complete dataset configuration
  - `metrics` (dict): Evaluation metrics configuration

**Setup Steps:**
1. Loads and validates experiment configuration
2. Loads and validates dataset configuration
3. Verifies MLflow tracking URI
4. Creates separate MLflow trackers for each step with appropriate tags

**Tags Added:**
- `pipeline_description`: Experiment description
- `dataset_config`: Path to dataset configuration
- `{step}_test_path`: Test dataset URL for each step
- `{step}_test_dvc_tag`: Test dataset DVC tag for each step
- `{step}_gt_path`: Ground truth URL for each step
- `{step}_gt_dvc_tag`: Ground truth DVC tag for each step

**Example:**
```python
trackers, runs_dir, dataset_config, metrics = _setup_experiment(
    'configs/experiments/exp1.yaml'
)
```

---

#### `_get_git_commit_hash()`

Retrieves the current git commit hash.

**Returns:**
- `str`: Git commit hash or "unknown" if retrieval fails

**Example:**
```python
commit_hash = _get_git_commit_hash()
# Returns: 'a3f2b1c9d8e7f6a5b4c3d2e1f0'
```

---

### Run Management Functions

#### `_check_step_run_exists(mlflow_tracker, step_config, dataset_config)`

Checks if a run with the same configuration signature already exists in MLflow.

**Parameters:**
- `mlflow_tracker` ([`MLflowTracker`](../src/utils/mlflow_tracker.py)): MLflow tracker instance
- `step_config` (dict): Step configuration from run config
- `dataset_config` (dict): Complete dataset configuration

**Returns:**
- `tuple`: `(exists, hash_signature)`
  - `exists` (bool): Whether a matching run exists
  - `hash_signature` (str): Computed configuration signature

**Example:**
```python
exists, signature = _check_step_run_exists(tracker, step_config, dataset_config)
if exists:
    print(f"Run with signature {signature} already exists")
```

---

#### `_start_new_step_run(mlflow_tracker, step_num, run_config, hash_signature)`

Initializes and starts a new MLflow run for a step.

**Parameters:**
- `mlflow_tracker` ([`MLflowTracker`](../src/utils/mlflow_tracker.py)): MLflow tracker instance
- `step_num` (str): Step identifier ('step_1', 'step_2', or 'step_3')
- `run_config` (dict): Complete run configuration
- `hash_signature` (str): Configuration signature for the run

**Returns:**
- `tuple`: `(run_id, step_config)`
  - `run_id` (str): MLflow run ID
  - `step_config` (dict): Updated step configuration with prompts loaded

**Operations:**
1. Validates and loads prompts from MLflow Prompt Registry
2. Starts MLflow run with appropriate tags
3. Logs model configuration
4. Logs prompt artifacts

**Tags Added:**
- `run_description`: Run description
- `run_signature`: Configuration signature
- `git_commit_hash`: Current git commit

**Raises:**
- `ValueError`: If prompts don't exist in MLflow Prompt Registry

**Example:**
```python
run_id, updated_config = _start_new_step_run(
    tracker, 
    'step_1', 
    run_config, 
    signature
)
```

---

### Execution Functions

#### `check_model_provider(model_config)`

Instantiates the appropriate model class based on provider configuration.

**Parameters:**
- `model_config` (dict): Model configuration containing provider and parameters

**Returns:**
- Model instance (e.g., [`OpenRouterModel`](../src/utils/model.py))

**Supported Providers:**
- `openrouter`: Returns [`OpenRouterModel`](../src/utils/model.py) instance

**Example:**
```python
model = check_model_provider({
    'provider': 'openrouter',
    'name': 'meta-llama/llama-3.1-8b-instruct',
    'parameters': {'temperature': 0.7}
})
```

---

#### `_check_if_columns_exist(df, required_columns, df_name)`

Validates that required columns exist in a DataFrame.

**Parameters:**
- `df` (pd.DataFrame): DataFrame to validate
- `required_columns` (list): List of required column names
- `df_name` (str): Name of the DataFrame for error messages

**Raises:**
- `ValueError`: If any required column is missing

**Example:**
```python
_check_if_columns_exist(
    dataset_df, 
    ['solution_name', 'solution_description', 'id'],
    'test_dataset'
)
```

---

#### `execute_run(step_num, step_config, data_step_config)`

Executes classification for a complete dataset and returns results.

**Parameters:**
- `step_num` (str): Step identifier ('step_1', 'step_2', or 'step_3')
- `step_config` (dict): Step configuration with model and prompts
- `data_step_config` (dict): Dataset configuration for the step

**Returns:**
- `tuple`: `(results_df, gt_df)`
  - `results_df` (pd.DataFrame): Classification results
  - `gt_df` (pd.DataFrame): Ground truth data

**Results DataFrame Structure:**

**Step 1:**
- `original_name`: Solution name
- `original_description`: Solution description
- `id`: Identifier
- `class`: Predicted class
- `trace_id`: MLflow trace ID

**Step 2:**
- `original_name`: Solution name
- `original_description`: Solution description
- `id`: Identifier with suffix for multiple candidates
- `name`: Proposed STT name
- `description`: Proposed STT description
- `trace_id`: MLflow trace ID

**Step 3:**
- `solution_name`: Solution name
- `solution_description`: Solution description
- `id`: Identifier
- `classes`: JSON-serialized list of predicted classes
- `trace_id`: MLflow trace ID

**Processing Flow:**
1. Instantiates model
2. Loads datasets
3. Creates classification instance
4. Iterates through dataset, classifying each entry
5. Handles errors gracefully, continuing with next entry on failure

**Example:**
```python
results_df, gt_df = execute_run('step_1', step_config, data_step_config)
```

---

### Main Function

#### `main()`

Main orchestration function that coordinates the entire experiment workflow.

**Command-Line Arguments:**
- `--config`: Path to experiment configuration file (required)

**Workflow:**

1. **Argument Parsing**: Parses command-line arguments
2. **Experiment Setup**: Calls [`_setup_experiment`](#_setup_experimentconfig_path)
3. **Run Processing**: Iterates through all YAML files in runs directory
4. **Step Execution**: For each step in each run:
   - Validates model configuration
   - Checks if run already exists (via signature)
   - Starts new run if needed
   - Executes classification
   - Logs results to MLflow
   - Runs evaluation
   - Ends MLflow run

**Evaluation by Step:**

**Step 1 - Binary Classification:**
- Uses [`MultiClassEvaluator`](../src/utils/evaluators.py)

**Step 2 - STT Candidates:**
- Uses [`PossibleSTTsEvaluator`](../src/utils/evaluators.py)
- Requires similarity threshold and weights from metrics config

**Step 3 - Multi-label Classification:**
- Uses [`MultiLabelEvaluator`](../src/utils/evaluators.py)

**Error Handling:**
- Skips invalid run configurations
- Skips invalid model configurations
- Continues with next step/run on errors
- Logs evaluation failures but completes run
- Sets `evaluation_completed` tag to indicate evaluation status

**Console Output:**
- Progress indicators with decorative separators
- Information messages (ℹ️)
- Warning messages (⚠️)
- Error messages (❌)

**Example Output:**
```
Setting up experiment...

################################################################################
ℹ️ Processing the run: configs/runs/run_001.yaml
ℹ️ Description: Test classification with LLaMA model

========================================
Processing Step step_1

ℹ️ No existing step run found with the same signature. Proceeding with execution.

-------------------- MLflow print messages --------------------
...

ℹ️ The output format is: json
```

---

## Configuration File Structures

### Experiment Configuration

**Required Fields:**
- `prompt_major_version`: Major version for prompts
- `dataset_config`: Path to dataset configuration
- `runs_directory`: Directory containing run configurations
- `description`: Experiment description
- `metrics`: Evaluation metrics configuration
  - `similarity_threshold`: Threshold for similarity (0.0-1.0)
  - `name_weight`: Weight for name matching (0.0-1.0)
  - `description_weight`: Weight for description matching (0.0-1.0)
- `experiments`: Dictionary mapping step names to experiment names

**Example:**
```yaml
prompt_major_version: "1"
dataset_config: configs/datasets/eurostit_v1.yaml
runs_directory: configs/runs/experiment_1
description: "Baseline experiment with LLaMA models"
metrics:
  similarity_threshold: 0.8
  name_weight: 0.5
  description_weight: 0.5
experiments:
  step_1: "Binary Classification - LLaMA"
  step_2: "STT Candidates - LLaMA"
  step_3: "Multi-label Classification - LLaMA"
```

---

### Dataset Configuration

**Required Fields:**
- `steps`: Dictionary of step configurations

**Step Configuration:**
- `gt_path`: Path to ground truth file
- `gt_dvc_tag`: DVC tag for ground truth
- `test_path`: Path to test dataset file
- `test_dvc_tag`: DVC tag for test dataset
- `columns`: Column mapping
  - `solution_name`: Name column
  - `solution_description`: Description column
  - `ID`: Identifier column

**Example:**
```yaml
steps:
  step_1:
    gt_path: data/step_1/ground_truth.csv
    gt_dvc_tag: v1.0.0
    test_path: data/step_1/test.csv
    test_dvc_tag: v1.0.0
    columns:
      solution_name: name
      solution_description: description
      ID: id
```

---

### Run Configuration

**Required Fields:**
- `description`: Run description
- `steps`: Dictionary of step configurations

**Step Configuration:**
- `model`: Path to model configuration file
- `prompt_path`: Path to prompt file
- `prompt_version`: Prompt version
- `output_format`: Output format ('json', 'text', etc.)
- `system_prompt_path`: (Step 3 only) System prompt path
- `system_prompt_version`: (Step 3 only) System prompt version

**Example:**
```yaml
description: "LLaMA 3.1 8B with temperature 0.7"
steps:
  step_1:
    model: configs/models/llama-3.1-8b.yaml
    prompt_path: prompts/binary_classifier.txt
    prompt_version: "1.0.0"
    output_format: json
  step_3:
    model: configs/models/llama-3.1-8b.yaml
    prompt_path: prompts/multi_label_classifier.txt
    prompt_version: "1.0.0"
    output_format: json
    system_prompt_path: prompts/system_prompt.txt
    system_prompt_version: "1.0.0"
```

---

### Model Configuration

**Required Fields:**
- `name`: Model identifier
- `provider`: Model provider
- `parameters`: Model parameters
  - `temperature`: Temperature (0.0-1.0)

**Example:**
```yaml
name: meta-llama/llama-3.1-8b-instruct
provider: openrouter
parameters:
  temperature: 0.7
```

---

## MLflow Tracking

### Experiment Organization

- Separate MLflow experiments for each step
- Experiment names defined in experiment configuration
- Runs grouped by configuration signature

### Logged Information

**Run Tags:**
- `run_description`: Description from run config
- `run_signature`: SHA256 hash of configuration
- `git_commit_hash`: Current git commit
- `pipeline_description`: Experiment description
- `dataset_config`: Path to dataset config
- Step-specific dataset tags

**Artifacts:**
- `results/{step}_run_{run_id}.csv`: Classification results
- `prompts/{prompt_name}.txt`: Prompt files

**Parameters:**
- Model configuration parameters
- Prompt versions
- Output format

**Metrics:**
- Evaluation metrics (step-specific)

---

## Error Handling Strategy

### Configuration Errors
- Invalid configurations are skipped with error messages
- Processing continues with next configuration

### Execution Errors
- Classification errors for individual entries are logged
- Processing continues with next entry
- Run completes even if some entries fail

### Evaluation Errors
- Evaluation failures are logged
- Run completes without evaluation
- `evaluation_completed` tag set to `False`

### MLflow Errors
- Run is ended gracefully on MLflow logging errors
- Error message includes run ID for debugging

---

## Related Files

- [`check_fields.py`](../src/utils/check_fields.py): Configuration validation
- [`mlflow_tracker.py`](../src/utils/mlflow_tracker.py): MLflow operations
- [`stt_classification.py`](../src/utils/stt_classification.py): Classification logic
- [`model.py`](../src/utils/model.py): Model interfaces
- [`evaluators.py`](../src/utils/evaluators.py): Evaluation implementations

## Best Practices

1. **Version Control**: Always commit configurations before running experiments
2. **DVC Tags**: Use semantic versioning for DVC tags
3. **Prompt Versioning**: Register prompts in MLflow before running
4. **Descriptive Names**: Use clear, descriptive names for experiments and runs
5. **Configuration Reuse**: Keep model configurations separate for reusability
6. **Error Review**: Review error messages to identify configuration issues
7. **Signature Checking**: Leverage signature checking to avoid duplicate runs