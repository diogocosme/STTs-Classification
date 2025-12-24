# Smart Tourism Tools (STT) Classification

This repository contains a Python-based project for classifying Smart Tourism Tools (STTs) using Language Models (LMs). The system takes a dataset of tourism solutions, uses a LM to classify them according to a predefined taxonomy, and evaluates the performance of the classification against a manually labeled ground truth dataset.

## Before running the code
1. Version your dataset with Data Version Control (DVC).
2. Register the prompts to be used in the MLflow Prompt Registry ([see notebook](notebooks/register_prompts.ipynb)).
3. Set up the required API keys in the `.env` file.
4. Install the required Python packages from `requirements.txt`.
5. Check if your model as an associated Python Class that implements the abstract `Model` class.
6. Create the required configuration files for dataset, model, and run settings.

## How to Run the Classification Pipeline

Run the following command in your terminal (replace `<THE_EXPERIMENT>` with the desired experiment configuration file):

```bash 
python run.py configs/experiments/<THE_EXPERIMENT>.yaml
```
> This will start the MLflow server, set up the MLflow experiment, and execute the classification pipeline according to the specified configurations.


## Updates to the Classification Pipeline

- If you need to modify the classification logic, edit the `STTClassification` class in [`src/stt_classification.py`](src/utils/stt_classification.py).
- To add support for a new language model, create a new class that inherits from the abstract `Model` class in [`src/model.py`](src/utils/model.py) and implement the required methods.
- To change the prompts used for classification, update the prompt templates in the `prompts/` directory and register the new versions in the MLflow Prompt Registry ([see notebook](notebooks/register_prompts.ipynb)).
- To adjust the dataset or run configurations, modify the corresponding YAML files in the `configs/` directory.
- To change the experiment preparation logic, edit the [`src/run_configuration.py`](src/utils/run_configuration.py) file.
- To change the MLflow logging logic, edit the [`src/utils/mlflow_tracker.py`](src/utils/mlflow_tracker.py) file.

## MLflow Experiment Creation Guidelines

### When to Create a New Experiment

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

> Documentation link of how to create and manage Git tags: [Git Tags](https://git-scm.com/book/en/v2/Git-Basics-Tagging). Use Git tags to version datasets managed with DVC.

### Experiment Naming Convention

Use a hierarchical naming structure that reflects major version boundaries:

```
STT_Classification_{dataset_version}_{prompt_major_version}
```

**Examples:**
- `STT_Classification_v1_prompt_v1`
- `STT_Classification_v1_prompt_v2` (major prompt redesign)
- `STT_Classification_v2_prompt_v1` (new dataset)

### Prompt Versioning with MLflow Prompt Registry

All prompts are versioned using MLflow Prompt Registry to leverage MLflow's prompt optimization tools and maintain centralized experiment tracking.

#### Versioning Strategy

**Format**: Use semantic versioning in descriptions/tags: `vMAJOR.MINOR.PATCH`
- **Major** (v1.0.0 → v2.0.0): Complete prompt restructure, different classification strategy
- **Minor** (v1.0.0 → v1.1.0): Refined wording, added examples, format adjustments
- **Patch** (v1.1.0 → v1.1.1): Typo fixes, clarifications (rare in prompts)

#### Using Aliases for Major Version Tracking

To avoid clutter and enable easy navigation, use **MLflow Model Aliases**:

| Alias | Purpose | Example |
|-------|---------|---------|
| `v1`, `v2`, `v3` | Points to first version of major release | `v1` → version 1 (v1.0.0) |
| `v1-latest`, `v2-latest` | Points to most recent minor within major | `v1-latest` → version 3 (v1.2.0) |
| `production` | Currently deployed version | `production` → version 5 (v2.1.0) |
| `staging` | Version being tested | `staging` → version 6 (v3.0.0) |
| `champion` | Best performing version | `champion` → version 4 (v2.0.0) |


## MLflow Run Setup

Each MLflow Run in this project has as:
- **Parameters:** model name, temperature, model size (i.e., tiny, small, or large), the mlflow uri and semantic version of each prompt (identifier and classification), the model family (e.g., `llama`, `gpt-4o`, `claude`), and model provider (e.g., `openrouter`, `open-source`, etc.). Check the function `log_model_config` in [`src/utils/mlflow_tracker.py`](src/utils/mlflow_tracker.py) for more details.
- **Tags:** the run description (i.e., which dataset and prompts used), the run signature (i.e., a HASH code representing the configuration files. Check the function `_compute_run_signature` in [`src/run_configuration.py`](src/run_configuration.py) for more details), the last git commit hash (to track the exact code version used).
- **Artifacts:** the prompt templates used (in case they are accidentaly removed from the MLflow Prompt Registry), the classification first step results in CSV format, and the final classification in JSON format.
- **Metrics:** evaluation metrics such as Hamming Loss, Exact Match Accuracy, Precision, Recall, and F1-Score (micro, macro, and weighted averages).

## Python Classes Created

- `Model` (in `src/model.py`): An abstract base class defining the interface for language models used in the classification process. The goal is to **abstract away the specifics of different LMs**, allowing for easy integration of various models in diverse testing environments (i.e., the classification pipeline must be agnostic to the underlying model).
  - `OpenRouterModel` (in `src/model.py`): A concrete implementation of the `Model` class that interacts with the OpenRouter API to perform text classification.
  - Other model implementations can be added in the future by subclassing the `Model` class (e.g., other provider or even open-source models).
- `STTClassifier` (in `src/stt_classification.py`): A class that encapsulates the logic for classifying STTs using a specified `Model` object. It handles loading prompts, preparing input data, invoking the model for classification, and storing results.

## OpenRouter API Key

To use the OpenRouter model for classification, you need to set up an API key. Follow these steps:

1. Rename the `.env.example` file to `.env` (which is ignored by `.gitignore`).
2. Open the `.env` file and replace `your_openrouter_api_key_here` with your actual OpenRouter API key.
3. Also, set the `OPENROUTER_BASE_URL` to the appropriate base URL for the OpenRouter service you are using.

## Project Structure (NEEDS TO BE UPDATED)

```
.
├── notebooks/
│   └── stt-classification.ipynb      # Main notebook for running the classification and evaluation pipeline.
├── prompts/
│   ├── classification_template.md    # Template for classifying a single STT.
│   └── system_prompt.md              # System prompt defining the LLM's persona and task.
├── src/
│   ├── model.py                      # Abstract Model class and OpenRouterModel implementation.
│   └── stt_classification.py         # Core logic for the classification process.
├── src/data/
│   ├── catalog_segittur_2023.csv     # The main dataset of STTs to be classified.
│   └── manual_classification.csv     # The ground truth data for evaluation.
├── results/
│   └── ...                           # Output directory for classification and evaluation JSON files.
├── config.yaml                       # Configuration file for model and paths.
├── .env.example                      # Example environment file.
├── README.md                         # This file.
└── requirements.txt                  # Python dependencies.
```

## 📈 Evaluation

The evaluation script provides a comprehensive report on the model's performance. The key metrics are:

- **Hamming Loss**: The fraction of labels that are incorrectly predicted. Lower is better. For a given instance, it's the number of misclassified labels (either predicted when they shouldn't be, or not predicted when they should be) divided by the total number of labels. The final metric is the average over all instances. A value closer to 0 is better. It represents the probability that a random label is incorrectly predicted.
- **Exact Match Accuracy**: The percentage of samples where the predicted set of labels exactly matches the true set of labels.
- **Precision, Recall, F1-Score**: Standard metrics calculated for each category and averaged using different methods (`micro`, `macro`, `weighted`) to provide a holistic view of performance. [https://towardsdatascience.com/evaluating-multi-label-classifiers-a31be83da6ea/](https://towardsdatascience.com/evaluating-multi-label-classifiers-a31be83da6ea/)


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


Here I explain how the MLflow tracking structure is organized for the STT classification experiments.

1. Firstly, for each dataset version we create a new MLflow Experiment. For example, if we have a dataset version `v1`, we create an experiment named `STT_Classification_v1`. This experiment will contain all the runs related to that specific dataset version.
    > **An MLflow *experiment* for each dataset version.**

    We can save the metadata of an experiment to a JSON file by doing `experiment.__dict__`. `experiment` is the object returned by `mlflow.set_experiment(...)`.
2. Within each experiment, we create multiple Runs. Each Run corresponds to a specific configuration of the language model used for classification. The configuration includes parameters such as:
   - Model name (e.g., `llama-3.3-8b`, `gpt-4o-mini`, `claude-3-sonnet`)
   - Prompt version used (e.g., `v1`, `v2`)

   > **A *Run* for each model configuration.**
3. Each Run contains multiple Traces, where each Trace represents the classification results for a single entry from the dataset. This allows us to track the performance of the model on individual STTs and analyze the results in detail.

   > **A *Trace* for each dataset entry classified.**

The overall structure looks like this:
```
Experiment: STT_Classification_v1
├── Run 1: llama-3.3-8b_temp0.7_prompt_v1
│   ├── Trace 1: Classification of "TOWN APP"
│   ├── Trace 2: Classification of "Smart Tourism Platform"
│   ├── Trace 3: Classification of "Digital Guide System"
│   └── ... (one trace per STT classified)
├── Run 2: gpt-4o-mini_temp0.3_prompt_v1
│   ├── Trace 1: Classification of "TOWN APP"
│   ├── Trace 2: Classification of "Smart Tourism Platform"
│   └── ... (same STTs, different model)
└── Run 3: claude-3-sonnet_temp0.5_prompt_v2
    └── ... (same pattern)
```

### When to use MLflow Parameters vs Tags

**Model Configuration:** Use **`Parameters`** for fixed configuration elements of your run: `mlflow.log_param("model_name", "llama-3.3-8b")`, `mlflow.log_param("prompt_version_resolved", "v1")` $\rightarrow$ Critical for reproducibility!

**Contextual Information:** Use **`Tags`** for environmental or organizational data: `mlflow.set_tag("user", "data_scientist_A")`, `mlflow.set_tag("git_commit", "a1b2c3d4")`. This separation ensures that your primary configuration settings are immutable and easily comparable, while contextual information remains flexible.

--- 

# Data Versioning with Data Version Control (DVC)

<a href="https://dvc.org/" target="_blank"><img src="https://dvc.org/wp-content/uploads/2025/10/logo.svg" alt="DVC Logo" width="200" height="100"></a>

Data Version Control (DVC) is used in this project to manage and version the datasets used for STT classification. DVC allows us to track changes to data files, share datasets across team members, and reproduce experiments with specific versions of the data.

How DVC is used in this project:
- The folder `tmp/dvc-storage` **is representing the DVC remote storage** where the actual data files are stored. Instead of a local folder, this can be a remote storage location (e.g., AWS S3, Google Drive, etc.).
- The **datasets are tracked using DVC commands** (similar to Git commands), allowing us to create different versions of the datasets as needed. **In the GitHub project, we only push the DVC metafiles** (e.g., `.dvc` files) and not the actual data files, keeping the repository lightweight.
  > In reality, we are also pushing the actual data files to the GitHub repository for simplicity, but in a real-world scenario, these files should be stored in the DVC remote storage outside the root project.
- When a **change is made to a dataset**, we create a new `git tag` representing the **new version** of the dataset (e.g., `v1`, `manual_v1`). This is useful for retrieving the specific version of the dataset used instead the specific commit hash.
- **Each MLflow experiment is linked to a specific dataset version**, allowing us to track which dataset version was used for each classification run. Check each experiment tags in MLflow for DVC dataset version information.

# Important commands to know for this project

- Initialize the DVC repository:
```bash
dvc init
```
- After each DVC change, we shuould commit it:
```bash
git commit -m "Initialize DVC"
```

- Setting up the remote DVC storage:
```bash
dvc remote add -d dvc-storage .\tmp\dvc-storage\ 
```
> Here we created a remote storage named `dvc-storage` pointing to the local folder `tmp/dvc-storage`. This can be changed to a remote storage location as needed (e.g., AWS S3, Google Drive, etc.).

- Adding a dataset, or more, to DVC tracking:
```bash
dvc add ./src/data/manual_classification_15_examples.csv ./src/data/segittur_manual_15_examples_identifier_gt.csv ./src/data/segittur_manual_15_examples.csv
```
Then commit the changes to Git:
```bash
git add .\src\data\manual_classification_15_examples.csv.dvc .\src\data\segittur_manual_15_examples.csv.dvc .\src\data\segittur_manual_15_examples_identifier_gt.csv.dvc .\src\data\.gitignore
```
> Don't forget the `./src/data/.gitignore` file, which is updated by DVC to ignore the actual data files.

```bash
git commit -m "Added the datasets for the 15 examples manually classified"
```

Finally, create a git tag to be easily reference this dataset version:
```bash
git tag -a 'v1.0.0' -m 'Dataset version 1.0.0 with 15 manually classified examples'
```
> Use semantic versioning for the dataset versions.

- Pushing the data files to the DVC remote storage:
```bash
dvc push
```

- Pulling the data files from the DVC remote storage:
```bash
dvc pull
```


## BERTScore

list of models suported - [https://docs.google.com/spreadsheets/d/1RKOVpselB98Nnh_EOC4A2BYn8_201tmPODpNWu4w7xI/edit?gid=0#gid=0](https://docs.google.com/spreadsheets/d/1RKOVpselB98Nnh_EOC4A2BYn8_201tmPODpNWu4w7xI/edit?gid=0#gid=0)
