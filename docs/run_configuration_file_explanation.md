# Implementation Plan: `run_configuration.py`

This document provides a detailed plan for the `run_configuration.py` script, which serves as the central orchestrator for the STT classification experiments. It is designed to be executed by DVC and automates experiment execution, asset versioning, and results tracking.

## 1. Core Concepts

-   **Idempotency**: The script is designed to be safely re-run. It intelligently skips runs that have already been successfully completed, preventing redundant computation.
-   **Atomicity**: Each MLflow run is treated as an atomic unit. A unique signature, derived from all its dependencies (configs, prompts, data version), defines its identity.
-   **Automation**: The script automates the versioning of new datasets and the registration of prompts, reducing manual overhead and ensuring reproducibility.

## 2. Script Execution Flow

The script is invoked with a single command-line argument pointing to an experiment configuration file.

```bash
python src/run_configuration.py --config configs/experiments/exp_on_dataset_v1.yaml
```

The high-level execution flow is as follows:

1.  **Parse Arguments**: Read the `--config` argument.
2.  **Load Experiment Config**: Load and parse the main experiment YAML file.
3.  **Initialize MLflow**: Set the MLflow experiment using `experiment_name`.
4.  **Handle Dataset Versioning**: Check if the dataset files specified in `dataset_config` have been modified. If so, automatically version them with DVC, commit, and create a new Git tag.
5.  **Discover and Loop Runs**: Find all run configuration files in the `runs_directory`. For each run file:

    >a. **Load Configurations**: Load the run, model, and dataset YAML configurations.
    >
    >b. **Generate Run Signature**: Create a unique SHA256 hash from the content of all configuration files and associated prompt files.
    >
    >c. **Check for Existing Run**: Query MLflow for a successful run with a matching `run_signature` tag.
    >
    >d. **Execute or Skip**:
    >    - If found, print a "Skipping" message and continue to the next run.
    >    - If not found, execute the full run logic.
6.  **Execute Full Run**:
    >a. Start a new MLflow run.
    >
    >b. Log the `run_signature` and other metadata (Git commit, author, DVC tag) as tags.
    >
    >c. **Register Prompts**: For each prompt, use a "get-or-create" logic to register it in the MLflow Model Registry and log the resulting registry URI as a parameter.
    >
    >d. Load data using the paths from the dataset configuration.
    >
    >e. Execute the classification pipeline.
    >
    >f. Evaluate results and log all metrics, parameters, and artifacts to MLflow.
    >
    >g. End the MLflow run.

## 3. Detailed Implementation Snippets

Below are Python-style pseudocode snippets illustrating key functionalities.

### 3.1. Main Orchestration Logic

```python
# src/run_configuration.py

import argparse
import hashlib
import os
import mlflow
# ... other necessary imports (yaml, subprocess, etc.)

def get_file_hash(*file_paths):
    """Computes a SHA256 hash from the contents of one or more files."""
    hasher = hashlib.sha256()
    for path in file_paths:
        with open(path, 'rb') as f:
            hasher.update(f.read())
    return hasher.hexdigest()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to the experiment config file.")
    args = parser.parse_args()

    # 1. Load Experiment Config & Initialize MLflow
    exp_config = load_yaml(args.config)
    mlflow.set_experiment(exp_config['experiment_name'])
    
    # 2. Auto-version dataset if changed (logic to be implemented)
    # check_and_version_dataset(exp_config['dataset_config'])

    # 3. Discover and iterate through run configurations
    run_files = find_yaml_files(exp_config['runs_directory'])
    
    for run_file_path in run_files:
        # 4a. Load all related configs
        run_config = load_yaml(run_file_path)
        model_config_path = os.path.join(os.path.dirname(run_file_path), '..', '..', 'models', run_config['model'])
        dataset_config_path = exp_config['dataset_config']
        
        model_config = load_yaml(model_config_path)
        dataset_config = load_yaml(dataset_config_path)

        # 4b. Generate unique run signature
        prompt_paths = [
            run_config['prompts']['identifier_prompt_path'],
            run_config['prompts']['identifier_prompt_version'],
            run_config['prompts']['classifier_prompt_path'],
            run_config['prompts']['classifier_prompt_version'],
            run_config['prompts']['system_prompt_path'],
            run_config['prompts']['system_prompt_version']
        ]
        all_config_paths = [run_file_path, model_config_path, dataset_config_path]
        
        run_signature = get_file_hash(*(all_config_paths + prompt_paths))

        # 4c. Check for existing run
        existing_run = find_existing_run(exp_config['experiment_name'], run_signature)

        if existing_run:
            print(f"Skipping run with signature {run_signature[:10]}... as it already exists: {existing_run.info.run_id}")
            continue
        
        # 5. Execute the new run
        execute_new_run(run_signature, run_config, model_config, dataset_config)

if __name__ == "__main__":
    main()
```

### 3.2. New Run Execution

```python
# Part of src/run_configuration.py

def execute_new_run(signature, run_cfg, model_cfg, dataset_cfg):
    """Executes a single new MLflow run."""
    with mlflow.start_run() as run:
        print(f"Executing new run for signature {signature[:10]}...")
        
        # Log signature and metadata tags
        mlflow.set_tag("run_signature", signature)
        mlflow.set_tag("git_commit", get_git_commit_hash())
        mlflow.set_tag("dvc_tag", dataset_cfg['dvc_tag'])
        for key, value in run_cfg.get('tags', {}).items():
            mlflow.set_tag(key, value)

        # Register prompts and log URIs
        id_prompt_uri = get_or_create_prompt(run_cfg['prompts']['identifier_prompt_path'])
        cls_prompt_uri = get_or_create_prompt(run_cfg['prompts']['classifier_prompt_path'])
        sys_prompt_uri = get_or_create_prompt(run_cfg['prompts']['system_prompt_path'])
        mlflow.log_param("identifier_prompt_uri", id_prompt_uri)
        mlflow.log_param("classifier_prompt_uri", cls_prompt_uri)
        mlflow.log_param("system_prompt_uri", sys_prompt_uri)

        # Log parameters
        mlflow.log_params(model_cfg['parameters'])
        mlflow.log_param("model_name", model_cfg['name'])
        
        # Load data
        # data = load_data(dataset_cfg['catalog_path'], dataset_cfg['ground_truth_path'])
        
        # Execute pipeline
        # results, metrics, artifacts = run_classification_pipeline(data, model_cfg, id_prompt_uri, cls_prompt_uri)
        
        # Log results
        # mlflow.log_metrics(metrics)
        # mlflow.log_artifacts(artifacts_path)
        
        print(f"Run {run.info.run_id} completed successfully.")
```

### 3.3. Prompt Registration ("Get-or-Create")

This function ensures that a prompt is registered only if its content has changed.

```python
# src/utils/mlflow_helpers.py

import mlflow
import hashlib

def get_or_create_prompt(prompt_path):
    """
    Checks if a prompt with the same content is already registered.
    If not, it registers a new version.
    Returns the MLflow Model Registry URI of the prompt.
    """
    with open(prompt_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    content_hash = hashlib.sha256(content.encode('utf-8')).hexdigest()
    model_name = f"prompt_{os.path.basename(prompt_path).replace('.md', '')}"
    
    client = mlflow.tracking.MlflowClient()
    try:
        # Check if a version with this hash already exists
        versions = client.get_latest_versions(model_name, stages=["None"])
        for v in versions:
            if v.tags.get("content_hash") == content_hash:
                return v.source
    except mlflow.exceptions.RestException:
        # Model does not exist yet
        pass

    # If not found, register a new version
    logged_model = mlflow.pyfunc.log_model(
        artifact_path=model_name,
        python_model=SimplePromptModel(content),
        registered_model_name=model_name,
    )
    
    # Add the hash as a tag to the new version for future checks
    new_version = client.get_latest_versions(model_name, stages=["None"])[0].version
    client.set_model_version_tag(model_name, new_version, "content_hash", content_hash)
    
    return logged_model.model_uri

class SimplePromptModel(mlflow.pyfunc.PythonModel):
    """A simple wrapper to store prompt text in an MLflow model."""
    def __init__(self, prompt_text):
        self.prompt_text = prompt_text
    def predict(self, context, model_input):
        # Not intended for direct prediction, but for storage and retrieval
        return self.prompt_text
```

This structured approach ensures the `run_configuration.py` script will be robust, automated, and fully aligned with the MLOps principles outlined in the project documentation.