# Smart Tourism Tools (STT) Classification

This repository contains a Python-based project for classifying Smart Tourism Tools (STTs) using Language Models (LMs). The system takes a dataset of tourism solutions, uses a LM to classify them according to a predefined taxonomy, and evaluates the performance of the classification against a manually labeled ground truth dataset.

## Before running the code
1. Version your dataset with Data Version Control (DVC).
2. Register the prompts to be used in the MLflow Prompt Registry ([see notebook](notebooks/register_prompts.ipynb)).
3. Set up the required API keys in the `.env` file.
4. Install the required Python packages from `requirements.txt`.
5. Check if your model has an associated Python Class that implements the abstract `Model` class.
6. Create the required configuration files for dataset, model, and run settings.

## How to Run the Classification Pipeline

Run the following command in your terminal (replace `<THE_EXPERIMENT>` with the desired experiment configuration file):

```bash 
python src/run_configuration.py --config configs/experiments/<THE_EXPERIMENT>.yaml
```
> This will start the MLflow server, set up the MLflow experiment, and execute the classification pipeline according to the specified configurations.

## Documentation

### Core Modules

- **[`model.py`](docs/model.md)**: Defines the abstract `Model` interface and implements `OpenRouterModel` for interacting with LLMs through the OpenRouter API.
- **[`stt_classification.py`](docs/stt_classification.md)**: Contains the `STTClassification` class that handles the three-step classification logic (STI/STT determination, STT decomposition, and category classification).
- **[`run_configuration.py`](docs/run_configuration.md)**: Main orchestration script that manages the entire experiment workflow including configuration loading, dataset processing, model execution, and evaluation.
- **[`check_fields.py`](docs/check_fields.md)**: Provides validation functions for all configuration files (experiment, dataset, run, model) ensuring required fields are present and properly formatted.
- **[`mlflow_tracker.py`](docs/mlflow_tracker.md)**: Wrapper for MLflow operations including experiment tracking, metrics logging, artifact management, and prompt registry interactions.

### Evaluators

- **[Step 1 Evaluator](docs/evaluators/step_1.md)**: Multi-class evaluation for binary classification (STI vs STT vs STTs vs Unknown).
- **[Step 2 Evaluator](docs/evaluators/step_2.md)**: Evaluation for STT candidate identification using similarity-based matching with configurable weights.
- **[Step 3 Evaluator](docs/evaluators/step_3.md)**: Multi-label evaluation for taxonomy-based classification with support for multiple output formats.

## OpenRouter API Key

To use the OpenRouter model for classification, you need to set up an API key. Follow these steps:

1. Rename the `.env.example` file to `.env` (which is ignored by `.gitignore`).
2. Open the `.env` file and replace `your_openrouter_api_key_here` with your actual OpenRouter API key.
3. Also, set the `OPENROUTER_BASE_URL` to the appropriate base URL for the OpenRouter service you are using.

## Project Structure

```
.
├── docs/                               # Documentation files
│   ├── model.md                        # Model module documentation
│   ├── stt_classification.md           # Classification module documentation
│   ├── run_configuration.md            # Main script documentation
│   ├── check_fields.md                 # Validation utilities documentation
│   ├── mlflow_tracker.md               # MLflow tracker documentation
│   └── evaluators/                     # Evaluator documentation
│       ├── step_1.md                   # Step 1 evaluator
│       ├── step_2.md                   # Step 2 evaluator
│       └── step_3.md                   # Step 3 evaluator
├── notebooks/
│   └── utils/
│       ├── register_prompts.ipynb      # Notebook for registering prompts in MLflow
│       └── ...
├── src/
│   ├── run_configuration.py            # Main orchestration script
│   ├── prompts/                        # Prompts templates
│   ├── data/                           # Data files (tracked with DVC)
│   └── utils/
│       ├── evaluators/                 # Evaluator classes
│       ├── model.py                    # Model interface and implementations
│       ├── stt_classification.py       # Classification logic
│       ├── mlflow_tracker.py           # MLflow tracking wrapper
│       └── check_fields.py             # Configuration validation
├── configs/
│   ├── experiments/                    # Experiment configurations
│   ├── datasets/                       # Dataset configurations
│   ├── runs/                           # Run configurations
│   └── models/                         # Model configurations
├── .env.example                        # Example environment file
├── README.md                           # This file
├── run.py                              # Entry point script
└── requirements.txt                    # Python dependencies
```

## 🧪 Experiments that may be worth trying

- Compare the classification performance in providing the solutions descriptions to be classified in markdown format vs html format.
  - In HTML format may consume more tokens.
- Experiment with randomized subsets of training examples in few-shot learning to see if it affects the classification metrics.
- Test different prompt templates and system prompts to optimize classification metrics.
- Evaluate the impact of varying the number of few-shot examples provided in the prompt on classification performance.
- Analyze misclassified instances to identify common patterns or characteristics that could inform prompt engineering or model selection.
- Instead of creating a single framework and model for the taxonomy categories, create specialized models for each category and combine their outputs. Here testing `encoder-only` models or tiny `decoder-only` LMs may be interesting, e.g., `BERT`.
  - A model leaderboard for different metrics is [Artificial Analysis](https://artificialanalysis.ai/). It is possible to filter the models by open-source and size.

---

# LLMOps

[https://www.databricks.com/glossary/llmops](https://www.databricks.com/glossary/llmops)

![LLMOps](https://www.databricks.com/sites/default/files/inline-images/development-to-production-workflow-for-llms.png)

# MLflow Tracking Structure for STT Classification Experiments

<a href="https://mlflow.org/" target="_blank"><img src="https://mlflow.org/docs/latest/api_reference/_static/MLflow-logo-final-black.png" alt="MLflow Logo" width="300" height="100"></a>

MLflow is used for experiment tracking, prompt management, and model evaluation throughout this project.

1. **Experiments**: Each dataset version gets its own MLflow Experiment (e.g., `STT_Classification_Step1_dataset-v1.0.0`).
2. **Runs**: Within each experiment, multiple Runs represent different model configurations (model name, temperature, prompts).
3. **Traces**: Each Run contains Traces for individual dataset entry classifications, enabling detailed performance analysis.

The overall structure:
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

### MLflow Experiment Creation Guidelines

Following MLflow best practices, experiments should group **related runs that you want to compare**. Create a new experiment when you have:

| Change Type | New Experiment? | Reason |
|-------------|----------------|---------|
| **New dataset version** | ✅ YES | Different data = different evaluation context |
| **Major prompt overhaul** | ✅ YES | Fundamentally different classification approach |
| **Major code refactor** | ✅ YES | Changed classification logic (e.g., new evaluation metrics, pipeline restructure) |
| **New model** | ❌ NO | Track as a Run parameter for comparison |
| **Minor prompt adjustments** | ❌ NO | Track via git tags and run parameters |
| **Hyperparameter changes** | ❌ NO | Track as Run parameters |
| **Bug fixes** | ❌ NO | Tag with git commit hash |

>**Note:** Currently, when a new major prompt version or major code refactoring is released, a new experiment is not created. This may be implemented in future versions.

### Experiment Naming Convention

Use a hierarchical naming structure that reflects major version boundaries:

```
STT_Classification_Step{step_number}_dataset-{dataset_version}
```

**Examples:**
- `STT_Classification_Step1_dataset-v1.0.0`
- `STT_Classification_Step2_dataset-v2.0.0` 
- `STT_Classification_Step2_dataset-v1.0.0`

### Prompt Versioning with MLflow Prompt Registry

All prompts are versioned using MLflow Prompt Registry to leverage MLflow's prompt optimization tools and maintain centralized experiment tracking.

**Versioning Strategy**: Use semantic versioning in descriptions/tags: `vMAJOR.MINOR.PATCH`

**Using Aliases for Major Version Tracking**: Use MLflow Model Aliases (`v1`, `v1-latest`, `production`, `staging`, `champion`) to avoid clutter and enable easy navigation.

For detailed information on MLflow operations, see the [`mlflow_tracker.py` documentation](docs/mlflow_tracker.md).

---

# Data Versioning with Data Version Control (DVC)

<a href="https://dvc.org/" target="_blank"><img src="https://dvc.org/wp-content/uploads/2025/10/logo.svg" alt="DVC Logo" width="200" height="100"></a>

Data Version Control (DVC) is used to manage and version datasets. DVC allows tracking changes to data files, sharing datasets across team members, and reproducing experiments with specific versions.

How DVC is used in this project:
- The folder `tmp/dvc-storage` represents the DVC remote storage (can be AWS S3, Google Drive, etc.).
- Datasets are tracked using DVC commands (similar to Git), with only DVC metafiles (`.dvc`) pushed to GitHub.
- When changes are made to a dataset, a new `git tag` is created representing the new version (e.g., `v1.0.0`, `manual_v1`).
- Each MLflow experiment is linked to a specific dataset version for reproducibility.

## Important DVC Commands

- Initialize DVC:
```bash
dvc init
git commit -m "Initialize DVC"
```

- Set up remote storage:
```bash
dvc remote add -d dvc-storage .\tmp\dvc-storage\ 
```

- Add datasets to DVC tracking:
```bash
dvc add ./data/dataset.csv
git add ./data/dataset.csv.dvc ./data/.gitignore
git commit -m "Added dataset"
git tag -a 'v1.0.0' -m 'Dataset version 1.0.0'
```

- Push/pull data:
```bash
dvc push  # Upload to remote storage
dvc pull  # Download from remote storage
```

For more details on Git tagging: [Git Tags Documentation](https://git-scm.com/book/en/v2/Git-Basics-Tagging)

---

## BERTScore

List of supported models: [BERTScore Models](https://docs.google.com/spreadsheets/d/1RKOVpselB98Nnh_EOC4A2BYn8_201tmPODpNWu4w7xI/edit?gid=0#gid=0)