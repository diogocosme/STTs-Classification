# Notebooks

## Utils Folder Overview

The `utils/` folder contains Jupyter notebooks for managing the STT classification pipeline, including prompt registration, classification execution, and evaluation.

### Notebooks

#### `register_prompts.ipynb`
Handles MLflow prompt versioning and registration. Features:
- Starts local MLflow tracking server
- Registers new prompts or updates existing ones with semantic versioning (MAJOR.MINOR.PATCH)
- Supports version bumping based on change type (bug fixes, new features, breaking changes)
- Stores prompts for `system_prompt`, `step_1_prompt`, `step_2_prompt`, and `classification_template`

#### `classify_from_mongo.ipynb`
Orchestrates the full classification pipeline by connecting to MongoDB and the FastAPI classification service:
- **Step 1**: Identifies solution type (STT, Consulting Service, or other)
- **Step 2**: Extracts possible STTs from solutions classified as "STTs" (multi-product solutions)
- **Step 3**: Classifies STTs into taxonomy categories (Design/Management/Operations, Marketing, Tourism Fruition)

Includes utilities to start both MLflow server and FastAPI application, and tracks classification results with trace IDs.

#### `run_evaluation_step_1.ipynb`
Evaluates Step 1 classification results (multi-class evaluation):
- Downloads result artifacts from MLflow
- Compares predictions against DVC-versioned ground truth
- Uses `MultiClassEvaluator` to compute metrics

#### `run_evaluation_step_2.ipynb`
Evaluates Step 2 classification results (possible STTs identification):
- Uses `PossibleSTTsEvaluator` with configurable similarity thresholds
- Weights name similarity (40%) and description similarity (60%)

#### `run_evaluation_step_3.ipynb`
Evaluates Step 3 classification results (multi-label taxonomy classification):
- Uses `MultiLabelEvaluator` for taxonomy category evaluation
- Logs evaluation metrics to the corresponding MLflow run