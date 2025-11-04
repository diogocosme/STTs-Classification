# Smart Tourism Tools (STT) Classification

This repository contains a Python-based project for classifying Smart Tourism Tools (STTs) using Language Models (LMs). The system takes a dataset of tourism solutions, uses a LM to classify them according to a predefined taxonomy, and evaluates the performance of the classification against a manually labeled ground truth dataset.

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

## Project Structure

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

## Configuration

The main behavior of the application is controlled by the [`config.yaml`](config.yaml) file.

```yaml
# Classification configuration
classification:
  system_prompt_path: prompts/system_prompt.md
  prompt_template_path: prompts/classification_template.md
```

- **`classification.system_prompt_path`**: Path to the system prompt file.
- **`classification.prompt_template_path`**: Path to the classification template file.

## Usage

The primary way to run the classification and evaluation is through the Jupyter Notebook.

1. **Open the notebook:**
   Navigate to [`notebooks/stt-classification.ipynb`](notebooks/stt-classification.ipynb).

2. **Run the cells**

## Evaluation

The evaluation script provides a comprehensive report on the model's performance. The key metrics are:

- **Hamming Loss**: The fraction of labels that are incorrectly predicted. Lower is better. For a given instance, it's the number of misclassified labels (either predicted when they shouldn't be, or not predicted when they should be) divided by the total number of labels. The final metric is the average over all instances. A value closer to 0 is better. It represents the probability that a random label is incorrectly predicted.
- **Exact Match Accuracy**: The percentage of samples where the predicted set of labels exactly matches the true set of labels.
- **Precision, Recall, F1-Score**: Standard metrics calculated for each category and averaged using different methods (`micro`, `macro`, `weighted`) to provide a holistic view of performance. [https://towardsdatascience.com/evaluating-multi-label-classifiers-a31be83da6ea/](https://towardsdatascience.com/evaluating-multi-label-classifiers-a31be83da6ea/)

## Next Steps ⌛

- Gather more manual classification examples to improve the training dataset (with STT classified examples and non-STT).
- Integrate the MLFlow tracking system to log experiments, prompt and model versions, and results.
- Experiment with different language models by implementing new subclasses of the `Model` class.

## Experiments that may be worth trying

- Compare the classification performance in providing the solutions descriptions to be classified in markdown format vs html format.
  - In HTML format may consume more tokens.
- Experiment with randomized subsets of training examples in few-shot learning to see if it affects the classification metrics.
- Test different prompt templates and system prompts to optimize classification metrics.
- Evaluate the impact of varying the number of few-shot examples provided in the prompt on classification performance.
- Analyze misclassified instances to identify common patterns or characteristics that could inform prompt engineering or model selection.
- Instead of creating a single framework and model for the taxonomy categories, create specialized models for each category and combine their outputs. Here testing `encoder-only` models or tiny `decoder-only` LMs may be interesting, e.g., `BERT`.
  - A model leaderboard for different metrics is [Artificial Analysis](https://artificialanalysis.ai/). It is possible to filter the models by open-source and size.



---

# MLflow Tracking Structure for STT Classification Experiments

<img src="https://mlflow.org/docs/latest/api_reference/_static/MLflow-logo-final-black.png" alt="MLflow Logo" width="300" height="100">


Here I explain how the MLflow tracking structure is organized for the STT classification experiments.

1. Firstly, for each dataset version we create a new MLflow Experiment. For example, if we have a dataset version `v1`, we create an experiment named `STT_Classification_v1`. This experiment will contain all the runs related to that specific dataset version.
    > **An MLflow *experiment* for each dataset version.**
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