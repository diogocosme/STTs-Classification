# MLflow Tracker Module Documentation

## Overview

The [`mlflow_tracker.py`](../src/utils/mlflow_tracker.py) module provides a comprehensive wrapper around MLflow for tracking LLM classification experiments. It handles experiment tracking, metrics logging, artifact management, and prompt registry operations for the STT Classification project.

## Module Location

`src/utils/mlflow_tracker.py`

## Dependencies

- `mlflow`: Core MLflow library for experiment tracking
- `pathlib`: For file path operations
- `logging`: For logging operations
- `datetime`: For timestamp generation
- `json`: For JSON serialization
- `tempfile`: For temporary file creation
- `os`: For file system operations
- `numpy`: For numerical operations
- `matplotlib.pyplot`: For confusion matrix visualization
- `seaborn`: For enhanced confusion matrix plotting

## Class: MLflowTracker

Main class for managing MLflow tracking operations throughout the experiment lifecycle.

### Constructor

#### `__init__(experiment_name='STT_Classification', tags=None, tracking_uri=None)`

Initializes the MLflow tracker with experiment configuration.

**Parameters:**
- `experiment_name` (str, optional): Name of the MLflow experiment (default: `'STT_Classification'`)
- `tags` (dict, optional): Dictionary of experiment-level tags
- `tracking_uri` (str, optional): MLflow tracking URI. If not provided, uses local file store at `<project_root>/mlruns`

**Attributes:**
- `tracking_uri` (str): The MLflow tracking URI
- `experiment_name` (str): Name of the current experiment
- `current_run_id` (str): ID of the currently active run
- `traces` (list): List of trace data for the current run

**Side Effects:**
- Creates `mlruns` directory if using local tracking
- Sets the MLflow tracking URI
- Creates or sets the MLflow experiment
- Applies experiment-level tags if provided

**Example:**
```python
tracker = MLflowTracker(
    experiment_name="STT_Classification_Test",
    tags={"project": "EUROSTIT", "version": "v1.0"},
    tracking_uri="http://localhost:5000"
)
```

---

### Private Helper Methods

#### `_log_confusion_matrix_artifact(metrics)`

Logs confusion matrix as both JSON and image artifacts.

**Parameters:**
- `metrics` (dict): Dictionary containing:
  - `confusion_matrix`: 2D array/list of confusion matrix values
  - `categories`: List of category names

**Side Effects:**
- Creates temporary JSON file with confusion matrix data
- Creates temporary PNG file with confusion matrix visualization
- Logs both files as artifacts under `images/` directory
- Removes temporary files after logging

**Raises:**
- Logs error if artifact logging fails

**Example:**
```python
metrics = {
    "confusion_matrix": [[50, 10], [5, 35]],
    "categories": ["STI", "STT"]
}
tracker._log_confusion_matrix_artifact(metrics)
```

---

### Run Management Methods

#### `start_run(step_config, tags=None)`

Starts a new MLflow run with automatic naming.

**Parameters:**
- `step_config` (dict): Step configuration containing:
  - `model_config`: Dictionary with model configuration including `name`
- `tags` (dict, optional): Additional tags for the run

**Returns:**
- `str`: The ID of the newly created run

**Side Effects:**
- Creates new MLflow run
- Sets `current_run_id` attribute
- Resets `traces` list

**Run Naming Format:**
- `{model_name}_{timestamp}`
- Timestamp format: `YYYYMMDD_HHMMSS`

**Example:**
```python
step_config = {
    'model_config': {
        'name': 'meta-llama/llama-3.1-8b-instruct'
    }
}
run_id = tracker.start_run(step_config, tags={"step": "step_1"})
# Creates run named: "meta-llama/llama-3.1-8b-instruct_20260105_143022"
```

---

#### `end_run()`

Ends the current MLflow run and performs cleanup.

**Side Effects:**
- Ends the active MLflow run
- Logs total number of traces
- Resets `current_run_id` to `None`
- Clears `traces` list

**Example:**
```python
tracker.end_run()
# Logs: "Ended MLflow run: {run_id} with {trace_count} traces"
```

---

### Configuration Logging Methods

#### `log_model_config(step_num, step_config)`

Logs model configuration parameters for a specific step.

**Parameters:**
- `step_num` (str): Step identifier (e.g., `'step_1'`, `'step_2'`, `'step_3'`)
- `step_config` (dict): Step configuration containing:
  - `model_config`: Model configuration with `name`, `provider`, and `parameters`
  - `prompt_uri`: URI of the prompt
  - `prompt_version`: Version of the prompt
  - `system_prompt_uri`: (Step 3 only) URI of system prompt
  - `system_prompt_version`: (Step 3 only) Version of system prompt

**Logged Parameters:**
- `{step_num}_model_name`: Full model name
- `{step_num}_temperature`: Temperature parameter
- `{step_num}_model_size`: Model size (tiny/small/medium/large) if available
- `{step_num}_prompt_uri`: Prompt URI
- `{step_num}_prompt_version`: Prompt version
- `{step_num}_system_prompt_uri`: System prompt URI (Step 3 only)
- `{step_num}_system_prompt_version`: System prompt version (Step 3 only)
- `model_family`: Detected model family (llama/gpt/claude/gemini/unknown)
- `model_provider`: Model provider name

**Example:**
```python
step_config = {
    'model_config': {
        'name': 'meta-llama/llama-3.1-8b-instruct',
        'provider': 'openrouter',
        'parameters': {
            'temperature': 0.7,
            'model_size': 'small'
        }
    },
    'prompt_uri': 'prompts:/classifier/1',
    'prompt_version': '1.0.0'
}
tracker.log_model_config('step_1', step_config)
```

---

### Interaction Logging Methods

#### `log_classification_interaction(solution_name, solution_description, final_prompt, response, result)`

Logs individual classification interactions as traces (for manual tracing).

**Parameters:**
- `solution_name` (str): Name of the solution being classified
- `solution_description` (str): Description of the solution
- `final_prompt` (str): The complete prompt sent to the model
- `response` (str): Raw response from the model
- `result` (list): Parsed classification results

**Stored Trace Data:**
- `solution_name`: Solution identifier
- `solution_description`: Solution details
- `prompt`: Full prompt text
- `response`: Model's raw output
- `result`: Processed classification
- `timestamp`: ISO format timestamp
- `trace_id`: Unique trace ID (`{run_id}_{trace_index}`)

**Example:**
```python
tracker.log_classification_interaction(
    solution_name="AI-powered chatbot",
    solution_description="Customer service automation",
    final_prompt="Classify this solution: ...",
    response='{"category": "STT"}',
    result=["digital_transformation"]
)
```

---

### Metrics Logging Methods

#### `log_classification_metrics(metrics)`

Logs evaluation metrics from MultiLabelEvaluator (Step 3: Multi-label classification).

**Parameters:**
- `metrics` (dict): Dictionary containing:
  - `hamming_loss`: Hamming loss value
  - `exact_match_accuracy`: Exact match accuracy
  - `classification_report`: Detailed classification report with per-category metrics
  - `categories`: List of category names
  - `format_compliance`: Format compliance statistics

**Logged Metrics:**
- `hamming_loss`: Overall hamming loss
- `exact_match_accuracy`: Exact match accuracy
- `macro_avg/precision`: Macro-averaged precision
- `macro_avg/recall`: Macro-averaged recall
- `macro_avg/f1`: Macro-averaged F1-score
- `micro_avg/precision`: Micro-averaged precision
- `micro_avg/recall`: Micro-averaged recall
- `micro_avg/f1`: Micro-averaged F1-score
- `weighted_avg/precision`: Weighted-averaged precision
- `weighted_avg/recall`: Weighted-averaged recall
- `weighted_avg/f1`: Weighted-averaged F1-score
- `{category}/precision`: Per-category precision
- `{category}/recall`: Per-category recall
- `{category}/f1`: Per-category F1-score
- `{category}/support`: Per-category support count
- `format_compliance_rate`: Rate of format-compliant responses

**Artifacts:**
- `metrics/evaluation_results.json`: Complete metrics dictionary

**Example:**
```python
metrics = {
    "hamming_loss": 0.15,
    "exact_match_accuracy": 0.82,
    "classification_report": {
        "category1": {"precision": 0.85, "recall": 0.80, "f1-score": 0.82, "support": 50},
        "macro avg": {"precision": 0.83, "recall": 0.81, "f1-score": 0.82}
    },
    "categories": ["category1", "category2"],
    "format_compliance": {"compliant": 95, "total": 100}
}
tracker.log_classification_metrics(metrics)
```

---

#### `log_possible_stts_metrics(metrics)`

Logs evaluation metrics from PossibleSTTsEvaluator (Step 2: STT identification).

**Parameters:**
- `metrics` (dict): Dictionary containing:
  - `overall_precision`: Overall precision score
  - `overall_recall`: Overall recall score
  - `overall_f1`: Overall F1-score
  - `avg_similarity`: Average similarity score
  - `total_gt_stts`: Total ground truth STTs
  - `total_pred_stts`: Total predicted STTs
  - `total_matches`: Total matches found
  - `total_fn`: Total false negatives
  - `total_fp`: Total false positives
  - `num_solutions`: Number of solutions evaluated
  - `similarity_threshold`: Similarity threshold used
  - `name_weight`: Weight for name matching
  - `description_weight`: Weight for description matching
  - `solution_details`: Per-solution statistics
  - `format_compliance`: Format compliance statistics

**Logged Metrics:**
- `overall_precision`: Overall precision
- `overall_recall`: Overall recall
- `overall_f1`: Overall F1-score
- `avg_similarity`: Average similarity
- `total_gt_stts`: Ground truth count
- `total_pred_stts`: Prediction count
- `total_matches`: Match count
- `total_false_negatives`: False negative count
- `total_false_positives`: False positive count
- `num_solutions`: Solution count
- `avg_solution_precision`: Average per-solution precision
- `avg_solution_recall`: Average per-solution recall
- `avg_solution_f1`: Average per-solution F1
- `avg_solution_similarity`: Average per-solution similarity
- `std_solution_precision`: Standard deviation of precision
- `std_solution_recall`: Standard deviation of recall
- `std_solution_f1`: Standard deviation of F1
- `format_compliance_rate`: Format compliance rate

**Logged Parameters:**
- `similarity_threshold`: Threshold value
- `name_weight`: Name matching weight
- `description_weight`: Description matching weight

**Artifacts:**
- `metrics/evaluation_results.json`: Complete metrics dictionary

**Example:**
```python
metrics = {
    "overall_precision": 0.85,
    "overall_recall": 0.80,
    "overall_f1": 0.82,
    "avg_similarity": 0.78,
    "total_gt_stts": 100,
    "total_pred_stts": 95,
    "total_matches": 80,
    "total_fn": 20,
    "total_fp": 15,
    "num_solutions": 50,
    "similarity_threshold": 0.75,
    "name_weight": 0.5,
    "description_weight": 0.5,
    "solution_details": [
        {"precision": 0.9, "recall": 0.85, "f1": 0.87, "avg_similarity": 0.8}
    ],
    "format_compliance": {"compliant": 48, "total": 50}
}
tracker.log_possible_stts_metrics(metrics)
```

---

#### `log_multiclass_metrics(metrics)`

Logs evaluation metrics from MultiClassEvaluator (Step 1: STI vs STT classification).

**Parameters:**
- `metrics` (dict): Dictionary containing:
  - `accuracy`: Overall accuracy
  - `classification_report`: Classification report with per-category metrics
  - `categories`: List of category names
  - `confusion_matrix`: Confusion matrix data (optional)
  - `format_compliance`: Format compliance statistics

**Logged Metrics:**
- `accuracy`: Overall accuracy
- `macro_avg/precision`: Macro-averaged precision
- `macro_avg/recall`: Macro-averaged recall
- `macro_avg/f1`: Macro-averaged F1-score
- `weighted_avg/precision`: Weighted-averaged precision
- `weighted_avg/recall`: Weighted-averaged recall
- `weighted_avg/f1`: Weighted-averaged F1-score
- `{category}/precision`: Per-category precision
- `{category}/recall`: Per-category recall
- `{category}/f1`: Per-category F1-score
- `{category}/support`: Per-category support count
- `format_compliance_rate`: Format compliance rate

**Artifacts:**
- `metrics/evaluation_results.json`: Complete metrics dictionary
- `images/confusion_matrix_*.json`: Confusion matrix data (if available)
- `images/confusion_matrix_*.png`: Confusion matrix visualization (if available)

**Example:**
```python
metrics = {
    "accuracy": 0.92,
    "classification_report": {
        "STI": {"precision": 0.90, "recall": 0.88, "f1-score": 0.89, "support": 50},
        "STT": {"precision": 0.94, "recall": 0.96, "f1-score": 0.95, "support": 50},
        "macro avg": {"precision": 0.92, "recall": 0.92, "f1-score": 0.92}
    },
    "categories": ["STI", "STT"],
    "confusion_matrix": [[44, 6], [2, 48]],
    "format_compliance": {"compliant": 98, "total": 100}
}
tracker.log_multiclass_metrics(metrics)
```

---

### Utility Methods

#### `get_run_url()`

Gets the URL to view the current run in MLflow UI.

**Returns:**
- `str`: MLflow UI URL for the current run, or `None` if no active run

**Example:**
```python
url = tracker.get_run_url()
# Returns: "http://localhost:5000/#/experiments/1/runs/abc123..."
```

---

#### `search_runs_by_tag(tag_key, tag_value)`

Searches for MLflow runs by tag values.

**Parameters:**
- `tag_key` (str): The tag key to filter by
- `tag_value` (str): The tag value to match

**Returns:**
- `list`: List of dictionaries containing run information

**Example:**
```python
runs = tracker.search_runs_by_tag("model_family", "llama")
# Returns: [{'run_id': '...', 'metrics': {...}, 'params': {...}, ...}, ...]
```

---

#### `log_param(param, value)`

Logs a parameter to the current MLflow run.

**Parameters:**
- `param` (str): Parameter name
- `value`: Parameter value

**Example:**
```python
tracker.log_param("batch_size", 32)
```

---

#### `set_tag(tag, value)`

Sets a tag for the current MLflow run.

**Parameters:**
- `tag` (str): Tag name
- `value` (str): Tag value

**Example:**
```python
tracker.set_tag("environment", "production")
```

---

#### `set_experiment()`

Sets the MLflow experiment (creates if not exists).

**Side Effects:**
- Creates experiment if it doesn't exist
- Sets the experiment as active

**Example:**
```python
tracker.set_experiment()
```

---

#### `set_active_run(run_id)`

Sets an existing run as the active MLflow run.

**Parameters:**
- `run_id` (str): ID of the run to activate

**Example:**
```python
tracker.set_active_run("abc123def456...")
```

---

### Prompt Registry Methods

#### `load_prompt(prompt_name, version='1', alias='development', version_or_alias=True)`

Loads a prompt from MLflow Prompt Registry.

**Parameters:**
- `prompt_name` (str): Name of the prompt (with or without `.md`/`.txt` extension)
- `version` (str, optional): Version number (default: `'1'`)
- `alias` (str, optional): Version alias (default: `'development'`)
- `version_or_alias` (bool, optional): If `True`, use version; if `False`, use alias (default: `True`)

**Returns:**
- `tuple`: `(prompt, uri)` where:
  - `prompt`: The prompt object, or `None` if not found
  - `uri`: The URI used to load the prompt

**Example:**
```python
# Load by version
prompt, uri = tracker.load_prompt("classifier", version="2")
# Returns: (prompt_object, "prompts:/classifier/2")

# Load by alias
prompt, uri = tracker.load_prompt("classifier", alias="production", version_or_alias=False)
# Returns: (prompt_object, "prompts:/classifier@production")
```

---

#### `check_if_prompt_exists(prompt_name, version='1.0.0', alias='development', version_or_alias=True)`

Checks if a prompt exists in MLflow Prompt Registry with specific version.

**Parameters:**
- `prompt_name` (str): Name of the prompt
- `version` (str, optional): Semantic version (default: `'1.0.0'`)
- `alias` (str, optional): Version alias (default: `'development'`)
- `version_or_alias` (bool, optional): If `True`, search by version; if `False`, search by alias (default: `True`)

**Returns:**
- `tuple`: `(prompt, uri)` where:
  - `prompt`: The prompt object matching the criteria, or `None`
  - `uri`: The URI of the prompt

**Raises:**
- `ValueError`: If multiple prompts have the same semantic version tag

**Version Matching Logic:**
- When `version_or_alias=True`: Iterates through all MLflow versions (1, 2, 3...) to find one with matching `version` tag
- When `version_or_alias=False`: Directly loads by alias

**Example:**
```python
# Check by semantic version
prompt, uri = tracker.check_if_prompt_exists("classifier", version="1.0.0")

# Check by alias
prompt, uri = tracker.check_if_prompt_exists("classifier", alias="production", version_or_alias=False)
```

---

### Artifact Logging Methods

#### `log_artifact(content, artifact_path=None, artifact_name=None)`

Logs content as an artifact in MLflow with support for multiple formats.

**Parameters:**
- `content`: Content to log (supports: string, DataFrame, list, dict, prompt object)
- `artifact_path` (str, optional): Path within MLflow artifacts directory
- `artifact_name` (str, optional): Name of the artifact file (determines format from extension)

**Supported Formats:**
- `.txt`: Plain text files
- `.md`: Markdown files
- `.csv`: CSV files (supports DataFrame, string, list of dicts, or dict)

**Content Types:**
- `str`: Written directly
- `pd.DataFrame`: Converted to CSV
- `list`/`dict`: Handled based on file extension
- Prompt objects: Template extracted automatically

**Example:**
```python
# Log text file
tracker.log_artifact("This is the prompt content", 
                     artifact_path="prompts", 
                     artifact_name="classifier.txt")

# Log CSV from DataFrame
import pandas as pd
df = pd.DataFrame({'col1': [1, 2], 'col2': [3, 4]})
tracker.log_artifact(df, 
                     artifact_path="data", 
                     artifact_name="results.csv")

# Log prompt object
tracker.log_artifact(prompt_object, 
                     artifact_path="prompts", 
                     artifact_name="system_prompt.md")
```

---

## Usage in Main Workflow

The MLflowTracker is used throughout the experiment workflow in [`run_configuration.py`](../src/run_configuration.py):

1. **Initialization**: Create tracker with experiment name and tracking URI
2. **Run Start**: Begin new run with model configuration
3. **Configuration Logging**: Log model, prompt, and experiment parameters
4. **Interaction Tracking**: Log individual classification calls (optional)
5. **Metrics Logging**: Log evaluation metrics after each step
6. **Artifact Management**: Store prompts, results, and visualizations
7. **Run Completion**: End run and cleanup

**Example Workflow:**
```python
# Initialize tracker
tracker = MLflowTracker(
    experiment_name="STT_Classification",
    tracking_uri="http://localhost:5000"
)

# Start run
run_id = tracker.start_run(step_config, tags={"step": "step_1"})

# Log configuration
tracker.log_model_config("step_1", step_config)

# Log prompts as artifacts
tracker.log_artifact(prompt, "prompts", "classifier.txt")

# After evaluation
tracker.log_multiclass_metrics(evaluation_results)

# End run
tracker.end_run()
```

## Integration with MLflow UI

The tracker creates runs that can be viewed in the MLflow UI with:
- **Parameters**: Model configuration, prompts, hyperparameters
- **Metrics**: Evaluation scores, performance metrics
- **Artifacts**: Confusion matrices, prompts, result files
- **Tags**: Experiment metadata, model families, steps

Access the UI at: `http://localhost:5000` (or configured tracking URI)

## Related Files

- [`run_configuration.py`](../src/run_configuration.py): Main orchestration script using the tracker
- [`check_fields.py`](../src/utils/check_fields.py): Configuration validation utilities
- Evaluator modules:
  - `src/evaluation/multilabel_evaluator.py`: Step 3 evaluation
  - `src/evaluation/possible_stts_evaluator.py`: Step 2 evaluation
  - `src/evaluation/multiclass_evaluator.py`: Step 1 evaluation