# Configs Folder Documentation

This folder contains all configuration files for the STT Classification project, following a configuration-driven experimentation approach. All experimental parameters—including dataset versions, model choices, and prompt definitions—are externalized into declarative YAML files.

## 📁 Directory Structure
```txt
configs/
├── README.md
├── api/                    # Production API configuration
│   └── api_config.yaml
├── datasets/               # Dataset configurations
│   ├── baseline.yaml
│   └── test.yaml
├── experiments/            # Experiment configurations
│   ├── baseline.yaml
│   ├── test_all_steps.yaml
│   ├── test_step_1_only.yaml
│   ├── test_with_step_3.yaml
│   └── test.yaml
├── models/                 # Model configurations
│   ├── baseline.yaml
│   ├── meta-llama_llama-3.1-8b-instruct.yaml
│   ├── mistral_ministral_3_3b.yaml
│   └── mistral_ministral_3_8b.yaml
└── runs/                   # Run configurations (grouped by experiment)
    ├── dataset_baseline/
    ├── manual_with_step_3/
    ├── step_1_only/
    ├── test_all_steps/
    └── v1.0.0/
```

---

## 📂 Configuration Types
### 1. Experiments (`experiments/`)

Defines the MLflow experiment setup, linking datasets and runs together.

Required Fields:

- `prompt_major_version`: Major version for prompts
- `dataset_config`: Path to dataset configuration
- `runs_directory`: Directory containing run configurations
- `description`: Experiment description
- `metrics`: Evaluation metrics configuration
- `experiments`: Dictionary mapping step names to MLflow experiment names

**Example:**
```yaml
dataset_config: configs/datasets/baseline.yaml
runs_directory: configs/runs/dataset_baseline
description: "Baseline experiment with LLaMA models"
metrics:
    similarity_threshold: 0.8
    name_weight: 0.5
    description_weight: 0.5
experiments:
    step_1: "STT_Classification_Step1_dataset-<VERSION>"
    step_2: "STT_Classification_Step2_dataset-<VERSION>"
    step_3: "STT_Classification_Step3_dataset-<VERSION>"
```
---

### 2. Datasets (`datasets/`)
Points to data files and their DVC versioning information.

**Required Fields per Step:**
- `gt_path`: Path to ground truth file
- `gt_dvc_tag`: DVC tag for ground truth version
- `test_path`: Path to test dataset file
- `test_dvc_tag`: DVC tag for test dataset version
- `columns`: Column mapping (solution_name, solution_description, ID)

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

### 3. Models (`models/`)
Isolates model-specific parameters for reusability.

**Required Fields:**
- `name`: Model identifier (e.g., `meta-llama/Meta-Llama-3.1-8B-Instruct`)
- `provider`: Model provider (e.g., openrouter)
- `parameters`: Model parameters
  - `temperature`: Sampling temperature (0.0-1.0)

**Example:**
```yaml
name: meta-llama/llama-3.1-8b-instruct
provider: openrouter
parameters:
  temperature: 0.1
```

---

### 4. Runs (`runs/`)
Defines individual MLflow runs, linking models and prompts. Organized into subdirectories by experiment.

**Required Fields:**

- `description`: Run description
- `steps`: Dictionary of step configurations
  - `model`: Path to model configuration file
  - `prompt_path`: MLflow prompt registry path
  - `prompt_version`: Prompt version
  - `output_format`: Output format (json, text)
  - `system_prompt_path` / `system_prompt_version`: (Step 3 only)
- `tags`: Key-value pairs for run metadata

**Example:**
```yaml
description: "LLaMA 3.1 8B with temperature 0.7"
steps:
  step_1:
    model: configs/models/meta-llama_llama-3.1-8b-instruct.yaml
    prompt_path: prompts/step_1_prompt
    prompt_version: "1.0.0"
    output_format: json
  step_3:
    model: configs/models/meta-llama_llama-3.1-8b-instruct.yaml
    prompt_path: prompts/step_3_prompt
    prompt_version: "1.0.0"
    output_format: json
    system_prompt_path: prompts/system_prompt
    system_prompt_version: "1.0.0"
tags:
  author: "Diogo Cosme" # e.g., "Diogo Cosme"
  # More tags as needed can be added here.
```

---

### 5. API (`api/`)

Production configuration for the FastAPI deployment. Contains the best model/prompt configuration identified during training.

**Required Fields per Step:**
- **experiment**: MLflow experiment name
- **prompt_path**: MLflow prompt registry path
- **prompt_version**: Prompt version
- **output_format**: Output format
- **model_config**: Inline model configuration
  
**Example:**
```yaml
description: "Production API configuration"
steps:
  step_1:
    experiment: "STT_Classification_Step_1_Deployment"
    prompt_path: prompts/step_1_prompt
    prompt_version: "1.0.0"
    output_format: json
    model_config:
      name: meta-llama/llama-3.1-8b-instruct
      provider: openrouter
      parameters:
        temperature: 0.1
    step_2:
        ...
    step_3:
        ...

metrics:
  similarity_threshold: 0.6 # Minimum similarity to consider a match (0-1)
  name_weight: 0.4 # Weight for name similarity in combined score
  description_weight: 0.6 # Weight for description similarity in combined score

```

---

## 🔄 Workflow
**Training Environment**
```bash
python run.py --config configs/experiments/<EXPERIMENT>.yaml
```
The script reads the experiment config → loads dataset config → iterates through run configs → logs to MLflow.

**Production Environment**
```bash
python run_production.py
```
Uses [`api_config.yaml`](api/api_config.yaml) for the FastAPI backend.

## ✅ Best Practices
- **Version Control:** Always commit configurations before running experiments
- **DVC Tags:** Use semantic versioning for DVC tags (e.g., v1.0.0)
- **Prompt Versioning:** Register prompts in MLflow before running experiments
- **Descriptive Names:** Use clear, descriptive names for experiments and runs
- **Configuration Reuse:** Keep model configurations separate for reusability
- **Organize Runs:** Group run configurations by experiment in subdirectories