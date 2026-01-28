![alt text](docs/images/Eurostit_Horizontal_03.png)

# Smart Tourism Tools (STT) Classification

This repository contains a Python-based project for classifying Smart Tourism Tools (STTs) using Language Models (LMs). This work was conducted in the scope of the [EUROSTIT](https://sites.google.com/iscte-iul.pt/eurostit/home?authuser=0) research project.

> **Disclaimer:** The ground truth dataset used for evaluation is mocked data that and therefore the results registered in the MLflow *Runs* do not reflect real-world performance. It was only to verify the end-to-end functionality of the classification pipeline.
> 
> A scientific publication with real-world results is forthcoming.

## Who is this for?
This project is designed for AI Engineers focused on the operational side of research. It bridges the gap between experimentation and production by covering the full lifecycle: from prompt and data versioning to the deployment of customized API endpoints. To ensure full reproducibility and observability, all LLM interactions are integrated and tracked via MLflow.

> **⚠️ Note:** This is a "first-build" project using this specific stack. While functional and documented, it is as much a learning exercise as it is a technical showcase.

## Project Environments

This project operates in two distinct environments:

| Environment    | Purpose                                       | Key File            |
| -------------- | --------------------------------------------- | ------------------- |
| **Training**   | Experiment with models, prompts, and datasets | `run.py`            |
| **Deployment** | Production API with best configuration        | `run_production.py` | 

### 🛠️ Technologies Used

**Training:**

[![mlflow](https://img.shields.io/badge/mlflow-%23d9ead3.svg?style=for-the-badge&logo=mlflow&logoColor=blue)](https://mlflow.org/)
[![DVC](https://img.shields.io/badge/dvc-13ADC7?style=for-the-badge&logo=dvc&logoColor=fff)](https://dvc.org/)

**Deployment:**

[![mlflow](https://img.shields.io/badge/mlflow-%23d9ead3.svg?style=for-the-badge&logo=mlflow&logoColor=blue)](https://mlflow.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=for-the-badge&logo=fastapi)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-%23FE4B4B.svg?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![MongoDB](https://img.shields.io/badge/MongoDB-%234ea94b.svg?style=for-the-badge&logo=mongodb&logoColor=white)](https://www.mongodb.com/)


## Quickstart

1. This project uses the `uv` Python package manager, which is much faster than `pip`. Check its [installation guide](https://docs.astral.sh/uv/getting-started/installation/) to install it. 
2. Create a virtual environment with `uv`:
    ```bash
    uv venv
    ```
3. Set up your `.env` file: copy or rename `.env.example` to `.env` and fill in the missing values.
4. Install the required Python packages:

    ```bash 
    uv pip sync requirements.txt
    ```

    > If you don't want to remove libraries already installed in your current virtual environment, run:
    >```bash
    > uv pip install -r requirements.txt
    >```   
5. For training:
   1. Version your dataset with DVC.
   2. Register the prompts to be used in the MLflow Prompt Registry ([see notebook](notebooks/utils/register_prompts.ipynb)).
   3. Create the required configuration files for dataset, model, and run settings in `configs/` (excluding `configs/api/`).
   4. Start the training pipeline with:

      ```bash
      python run.py --config configs/experiments/<THE_EXPERIMENT>.yaml
      ```
6. For deployment:
   1. Configure your environment in `configs/api/api_config.yaml`.
   2. Start all production services with:
    ```bash
    python run_production.py
    ```
 
# Project Structure

- `src/` (API, UI, classification logic)
- `configs/` (datasets, experiments, models, runs, api)
- `docs/` (developer‑oriented explanations)
- `notebooks/` (analysis and utilities like prompt registration)
- `mlruns/` and `mlartifacts/` (local MLflow storage, optional to keep in repo or not)
- `tmp/dvc-storage/` (local DVC remote storage for demonstration purposes)


# 🧪 Training Environment

The Training environment is used to experiment with different model configurations, prompts, and datasets. All experiments are tracked using MLflow for reproducibility.

## Prerequisites

1. Version your dataset with Data Version Control (DVC).
2. Register the prompts to be used in the MLflow Prompt Registry ([see notebook](notebooks/utils/register_prompts.ipynb)).
3. Set up the required API keys in the `.env` file.
4. Install the required Python packages from `requirements.txt`.
5. Check if your model has an associated Python Class that implements the abstract `Model` class.
6. Create the required configuration files for dataset, model, and run settings in `configs/` (excluding `configs/api/`).

## How to Run

Start the training pipeline with:

```bash
python run.py --config configs/experiments/<THE_EXPERIMENT>.yaml
```

> This will start the MLflow server, set up the MLflow experiment, and execute the classification pipeline according to the specified configurations.

The `run.py` script orchestrates the training environment by:

1. Starting the MLflow tracking server
2. Executing `src/run_configuration.py` which reads YAML configurations from `configs/` (datasets, experiments, models, runs)
3. Logging all experiment results, metrics, and artifacts to MLflow

## Configuration Files

Training configurations are organized in the `configs/` folder:

```
configs/
├── experiments/    # Experiment configurations
├── datasets/       # Dataset configurations
├── runs/           # Run configurations
└── models/         # Model configurations
```

# 🚀 Deployment Environment

The Deployment environment uses the best configuration identified during Training, specified in [`configs/api/api_config.yaml`](configs/api/api_config.yaml). It provides a production-ready API and user interface.

## Components

- **FastAPI**: REST API endpoints for classification ([API Documentation](src/api/README.md))
- **Streamlit UI**: Web interface for managing and classifying STTs ([UI Documentation](src/ui/README.md))
- **MongoDB**: Database for storing solutions and classification results
- **MLflow**: Tracking all production classifications

## How to Run

Start all production services with:

```bash
python run_production.py
```

This script starts:

1. MLflow tracking server
2. FastAPI backend (default: `http://localhost:8000`)
3. Streamlit UI (default: `http://localhost:8501`)

## API Endpoints

Once running, access:

- **API Documentation**: http://localhost:8000/docs
- **Streamlit UI**: http://localhost:8501

## Configuration

Production settings are defined in:

```
configs/
└── api/
    └── api_config.yaml    # Best model/prompt configuration for production
```

---

# Documentation

## Core Modules

- **[`model.py`](docs/model.md)**: Defines the abstract `Model` interface and implements `OpenRouterModel` for interacting with LLMs through the OpenRouter API.
- **[`stt_classification.py`](docs/stt_classification.md)**: Contains the `STTClassification` class that handles the three-step classification logic.
- **[`run_configuration.py`](docs/run_configuration.md)**: Main orchestration script for training experiments.
- **[`check_fields.py`](docs/check_fields.md)**: Validation functions for all configuration files.
- **[`mlflow_tracker.py`](docs/mlflow_tracker.md)**: Wrapper for MLflow operations.

## Evaluators

- **[Step 1 Evaluator](docs/evaluators/step_1.md)**: Multi-class evaluation (STI vs STT vs STTs vs Consulting Service vs Unknown).
- **[Step 2 Evaluator](docs/evaluators/step_2.md)**: STT candidate identification using similarity-based matching (BERTscore).
- **[Step 3 Evaluator](docs/evaluators/step_3.md)**: Multi-label evaluation for taxonomy-based classification.

---

# LLMOps

[https://www.databricks.com/glossary/llmops](https://www.databricks.com/glossary/llmops)

![LLMOps](https://www.databricks.com/sites/default/files/inline-images/development-to-production-workflow-for-llms.png)

---

# MLflow Tracking

<a href="https://mlflow.org/" target="_blank"><img src="https://mlflow.org/docs/latest/api_reference/_static/MLflow-logo-final-black.png" alt="MLflow Logo" width="300" height="100"></a>

MLflow is used for experiment tracking, prompt management, and model evaluation in both Training and Deployment environments.

## Tracking Structure

1. **Experiments**: Each dataset version gets its own MLflow Experiment (e.g., `STT_Classification_Step1_dataset-v1.0.0`).
2. **Runs**: Within each experiment, multiple Runs represent different model configurations.
3. **Traces**: Each Run contains Traces for individual classifications.

```
Experiment: STT_Classification_Step1_dataset-v1.0.0
├── Run 1: llama-3.3-8b_temp0.7_prompt_v1
│   ├── Trace 1: Classification of "TOWN APP"
│   ├── Trace 2: Classification of "Smart Tourism Platform"
│   └── ... (one trace per STT classified)
├── Run 2: gpt-4o-mini_temp0.3_prompt_v1
│   └── ... (same STTs, different model)
└── Run 3: claude-3-sonnet_temp0.5_prompt_v2
    └── ... (same pattern)
```

## Experiment Naming Convention

```
STT_Classification_Step{step_number}_dataset-{dataset_version}
```

**Examples:**

- `STT_Classification_Step1_dataset-v1.0.0`
- `STT_Classification_Step2_dataset-v2.0.0`

## Prompt Versioning

All prompts are versioned using MLflow Prompt Registry with semantic versioning: `vMAJOR.MINOR.PATCH`

Use MLflow Model Aliases (`v1`, `v1-latest`, `production`, `staging`, `champion`) for version tracking.

For detailed information, see the [`mlflow_tracker.py` documentation](docs/mlflow_tracker.md).

---

# Data Versioning with DVC

<a href="https://dvc.org/" target="_blank"><img src="https://dvc.org/wp-content/uploads/2025/10/logo.svg" alt="DVC Logo" width="200" height="100"></a>

Data Version Control (DVC) is used in the **Training environment** to manage and version datasets.

> **Disclaimer:** Although DVC remote storage should be located outside the repository — even locally, but in a different directory — for demonstration purposes, we are using a local folder within the repository (`tmp/dvc-storage`). Our datasets are small enough that cloud storage solutions are unnecessary.

## How DVC is Used

- The folder `tmp/dvc-storage` represents the DVC remote storage (can be AWS S3, Google Drive, etc.).
- Datasets are tracked using DVC commands, with only `.dvc` metafiles pushed to GitHub.
- Dataset versions are tagged with `git tag` (e.g., `v1.0.0`, `manual_v1`).
- Each MLflow experiment is linked to a specific dataset version for reproducibility.

## Important Commands

```bash
# Initialize DVC
dvc init
git commit -m "Initialize DVC"

# Set up remote storage
dvc remote add -d dvc-storage .\tmp\dvc-storage\

# Add datasets to DVC tracking
dvc add ./data/dataset.csv
git add ./data/dataset.csv.dvc ./data/.gitignore
git commit -m "Added dataset"
git tag -a 'v1.0.0' -m 'Dataset version 1.0.0'

# Push/pull data
dvc push  # Upload to remote storage
dvc pull  # Download from remote storage
```

For more details: [Git Tags Documentation](https://git-scm.com/book/en/v2/Git-Basics-Tagging)