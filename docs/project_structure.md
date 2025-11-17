# Technical Specification: MLOps and Project Structure for STT Classification

## Table of Contents
- [Technical Specification: MLOps and Project Structure for STT Classification](#technical-specification-mlops-and-project-structure-for-stt-classification)
  - [Table of Contents](#table-of-contents)
  - [1. Introduction](#1-introduction)
  - [2. Core Principle: Configuration-Driven Experimentation](#2-core-principle-configuration-driven-experimentation)
  - [3. Proposed Project Directory Structure](#3-proposed-project-directory-structure)
  - [4. Configuration Schema](#4-configuration-schema)
    - [4.1 Experiment Configuration File](#41-experiment-configuration-file)
    - [4.2 Run Configuration (configs/runs/baseline.yaml)](#42-run-configuration-configsrunsbaselineyaml)
    - [4.3 Model Configuration (`configs/models/llama-3-8b.yaml`)](#43-model-configuration-configsmodelsllama-3-8byaml)
    - [4.4 Dataset Configuration (`configs/datasets/catalog_v1.yaml`)](#44-dataset-configuration-configsdatasetscatalog_v1yaml)
  - [5. Experiment Orchestration with DVC](#5-experiment-orchestration-with-dvc)
  - [6. Core Execution Logic (`run_configuration.py`)](#6-core-execution-logic-run_configurationpy)
  - [7. Alignment with MLOps Lifecycle](#7-alignment-with-mlops-lifecycle)


## 1. Introduction

This document specifies the MLOps strategy and project structure for the Smart Tourism Tools (STT) classification project. The primary objective is to establish a robust, scalable, and reproducible framework for systematic experimentation and model lifecycle management. The architecture is designed to align with the goals outlined in the [STT Classification Phases](STT%20Classification%20Phases.pdf) document, facilitating a seamless transition from initial baseline experiments to production monitoring.

## 2. Core Principle: Configuration-Driven Experimentation

The foundational principle of this architecture is **"Configuration as Code."** All experimental parameters—including dataset versions, model choices, and prompt definitions—are externalized into declarative configuration files. The core application logic remains static. This separation enables the execution of new experiments without code modification, ensuring consistency and reducing the risk of errors. New experiments are launched by creating new configuration files, which are then tracked under version control.

## 3. Proposed Project Directory Structure

A standardized directory structure will be adopted to support this configuration-driven approach and maintain a clear separation of concerns.

```txt
.
├── configs/
│   ├── datasets/
│   │   ├── baseline.yaml
│   │   ├── catalog_v1.yaml
│   │   └── catalog_v2_augmented.yaml
│   ├── experiments/
│   │   ├── baseline.yaml
│   │   └── exp_on_dataset_v1.yaml
│   ├── models/
│   │   ├── baseline.yaml
│   │   ├── gpt-4o-mini.yaml
│   │   └── llama-3-8b.yaml
│   └── runs/
│       └── dataset_baseline/
│           └── baseline.yaml
├── notebooks/
│   └── classification.ipynb
├── src/
│   ├── data/
│   │   ├── catalog_segittur_2023.csv.dvc
│   │   └── manual_classification.csv.dvc
│   ├── prompts/
│   │   ├── stt_identifier.md
│   │   └── stt_classifier.md
│   ├── utils/
│   │   ├── mlflow_tracker.py
│   │   ├── model.py
│   │   └── stt_classification.py
│   └── run_configuration.py
├── dvc.yaml
├── .dvc/
├── .mlruns/
└── README.md
```

## 4. Configuration Schema

A hierarchical YAML-based configuration system will be used. A primary `run` configuration file orchestrates the components of a given run by referencing dedicated `model` and `dataset` configurations.

### 4.1 Experiment Configuration File

This file defines the MLflow Experiment name, the dataset, and the list of run files to execute.

```yaml
# filepath: configs/experiments/exp_on_dataset_v1.yaml

# Defines the name of the MLflow Experiment
experiment_name: "STT_Classification_dataset-v1.0"

# Defines the dataset for all runs in this experiment
dataset_config: "configs/datasets/catalog_v1.yaml"

# Points to a directory containing all run configurations for this experiment
runs_directory: "configs/runs/dataset_v1/"

```

### 4.2 Run Configuration (configs/runs/baseline.yaml)

This file defines a single **MLflow Run**, linking all components and specifying run-level metadata. The `run_name` will be based on the model name and on the timestamp.

```yaml
description: "Baseline run with Llama 3.1 8B and initial prompts."

# References to component configurations
model: "models/llama-3-8b.yaml"

# MLflow Run-specific parameters
prompts:
  identifier_prompt_path: "src/prompts/stt_identifier.md"
  identifier_prompt_version: "1"
  classifier_prompt_path: "src/prompts/stt_classifier.md"
  classifier_prompt_version: "1"

tags:
  author: "diogo.cosme"
```

> The `git_commit` tag is logged automatically.
> ```python
>def get_git_commit_hash():
>    try:
>        commit_hash = subprocess.check_output(['git', 'rev-parse', 'HEAD']).strip().decode('utf-8')
>        return commit_hash
>    except Exception:
>        return "not_a_git_repo"
> ```

### 4.3 Model Configuration (`configs/models/llama-3-8b.yaml`)

This file isolates model-specific parameters.

```yaml
name: "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo"
provider: "openrouter"
parameters:
  temperature: 0.1
```
> With an open-source model, more configurations may need to be written.

### 4.4 Dataset Configuration (`configs/datasets/catalog_v1.yaml`)

This file points to the data files and associated versioning information. The paths reference the data files directly, while DVC ensures the correct version is present in the workspace.

```yaml
# The script reads these files directly. DVC ensures they are the correct version.
catalog_path: "src/data/catalog_segittur_2023.csv"
ground_truth_path: "src/data/manual_classification.csv"
# This tag is logged to MLflow to link the run to the Git/DVC version.
dvc_tag: "dataset-v1.0"
```

## 5. Experiment Orchestration with DVC

Data Version Control (DVC) pipelines will be used to automate experiment execution. The `dvc.yaml` file defines the stages of the pipeline, their dependencies, and the commands to execute. The `foreach` keyword enables the automatic execution of all **MLflow Experiments** defined in the `configs/experiments/` directory.

```yaml
# dvc.yaml
stages:
  run_configurations:
    # Use a glob pattern to automatically find all .yaml files in the directory
    foreach: glob("configs/experiments/*.yaml")
    do:
      cmd: >
        python src/run_configuration.py
        --config ${item}
      deps:
        - src/run_configuration.py
        - src/utils/
        - configs/
```

To execute all defined experiments, the following command will be used:

```bash
dvc exp run
```

DVC will manage the dependency graph, **ensuring that experiments are only re-run if their dependencies** (code, data, or configuration) **have changed.**

## 6. Core Execution Logic (`run_configuration.py`)

The `src/run_configuration.py` script is the intelligent orchestrator for all experiments. It is executed by DVC for each experiment configuration file. Its logic is divided into two main parts: experiment-level setup and a per-run execution loop that includes intelligent skipping to avoid re-running completed work.

Its responsibilities are as follows:

1.  **Parse Experiment Configuration**: The script ingests a single command-line argument: the path to an experiment configuration file (e.g., `configs/experiments/exp_on_dataset_v1.yaml`).


2.  **Initialize MLflow Experiment**: It reads the `experiment_name` from the configuration and sets the active MLflow experiment using `mlflow.set_experiment()`.

3.  **Discover Run Configurations**: It reads the `runs_directory` path and discovers all `*.yaml` run configuration files within it.

4.  **Execute Run Loop**: The script iterates through each discovered run configuration file and performs the following steps:

  a. **Generate Run Signature**: It generates a unique hash (e.g., SHA256) that serves as a "signature" for the run. This signature is created from the content of all dependencies: the run configuration file itself, the referenced model config, the experiment's dataset config, and the content of all specified prompt files.
    
  b. **Check for Existing Run (Intelligent Skipping)**: It queries the MLflow experiment for any successfully completed run that has a tag matching the generated `run_signature`.
    
  c. **Skip or Execute**: 
  
  >i.   **If a match is found**, the script prints a message indicating that the run is being skipped and proceeds to the next configuration file. 
  >
  >ii.   **If no match is found**, it proceeds to execute a new MLflow run.

  d. **Execute New Run**:
  >i. **Start Run**: A new MLflow run is started.
  >
  >ii. **Log Signature**: The unique `run_signature` is immediately logged as a tag. This is crucial for the skipping logic to work on subsequent executions.
  >
  >iii. **Prompt Management**: Implements the "get-or-create" pattern for each prompt, logging the resulting MLflow Registry URI as a parameter.
  >
  >iv. **Data Loading**: Loads the dataset specified in the experiment's `dataset_config`.
  >
  >v. **Pipeline Execution**: Instantiates and runs the two-step classification pipeline based on the model configuration.
  >
  >vi. **Evaluation & Logging**: Calculates all metrics and logs them to MLflow, along with all parameters, tags, and artifacts (e.g., misclassification reports).


## 7. Alignment with MLOps Lifecycle

This architecture directly supports the four-phase lifecycle:

- **Phase 1 (Baseline)**: The initial baseline is established by creating the first set of configuration files and executing `dvc exp run`.
- **Phase 2 (Experimentation)**: New models or prompts are tested by adding new configuration files. The `dvc exp run` command executes only the new experiments, and results can be compared side-by-side in the MLflow UI.
- **Phase 3 (Human Feedback)**: When the ground-truth dataset is updated and tagged (e.g., `dataset-v1.1`), a corresponding `dataset` configuration file is created. New experiments can then be run against this updated data to measure model improvement, creating a new MLflow experiment to track progress on the new dataset version.
- **Phase 4 (Production)**: The best-performing model pipeline, identified through experimentation, can be logged to the MLflow Model Registry. The configuration-driven design ensures that the exact parameters, prompts, and model used are perfectly reproducible.