# MultiLabelEvaluator Class Documentation

## Overview

The [`MultiLabelEvaluator`](../src/utils/multi_label_evaluator.py) class is a comprehensive evaluation tool designed for multi-label classification tasks in the Smart Tourism Tools (STT) classification project. It provides detailed metrics and analysis for comparing predicted classifications against ground truth labels.

## Purpose

This class evaluates the performance of STT classification models by:
- Calculating standard multi-label classification metrics
- Providing detailed per-product predictions
- Integrating with MLflow for experiment tracking
- Supporting various output formats for results

## Key Features

### 1. Multi-Label Evaluation Metrics
- **Hamming Loss**: Measures the fraction of incorrectly predicted labels
- **Exact Match Accuracy**: Percentage of samples where predicted labels exactly match ground truth
- **Per-category metrics**: Precision, Recall, F1-Score for each STT category
- **Averaged metrics**: Micro, macro, weighted, and samples averages

### 2. Data Preparation
- Handles mismatched product names between ground truth and predictions
- Converts categorical labels to binary format using `MultiLabelBinarizer`
- Extracts all unique categories from both datasets

### 3. Integration Capabilities
- Optional MLflow integration for experiment tracking
- JSON export functionality for results persistence
- Console output with formatted tables

## Class Structure

### Constructor
```python
def __init__(self, mlflow_tracker: MLflowTracker = None)
```
- Accepts optional [`MLflowTracker`](src/utils/mlflow_tracker.py) for logging metrics
- Initializes instance variables for storing evaluation state

### Core Methods

#### `prepare_evaluation_data()`
Prepares ground truth and prediction data for evaluation:
- Extracts all unique categories from both datasets
- Matches products between ground truth and results
- Handles name variations and missing products
- Returns structured data ready for metric calculation

#### `evaluate()`
Main evaluation method that:
- Calls data preparation
- Converts labels to binary format
  - The difference between `fit_transform` and `transform` in the `MultiLabelBinarizer` relates to the training vs. inference pattern in scikit-learn:

    `fit_transform(y_true)`
    - Fits the binarizer to learn the complete set of possible categories from the ground truth data
    - Transforms the ground truth labels into binary format
    - This establishes the "vocabulary" of categories and their positions in the binary matrix
  
    `transform(y_pred)`
    - Only transforms the predictions using the already-fitted binarizer
    - Uses the same category mapping that was learned from the ground truth
    - Ensures predictions are encoded with the same binary structure
    
    ### Why This Matters
    This approach ensures consistent binary encoding:
    ```python
    # Example with categories: ["Deployment", "Operation", "Pre Consumption"]
    ground_truth = [["Deployment"], ["Operation", "Pre Consumption"]]
    predictions = [["Operation"], ["Deployment", "New Category"]]

    # fit_transform on ground_truth creates the binary mapping:
    # Deployment=0, Operation=1, Pre Consumption=2
    y_true_binary = [[1,0,0], [0,1,1]]

    # transform on predictions uses the SAME mapping:
    # "New Category" is ignored (not in fitted vocabulary)
    y_pred_binary = [[0,1,0], [1,0,0]]
    ```
- Calculates all metrics using scikit-learn
  - For the `exact_match_accuracy`:
  
    **Breaking it down:**
    1. `zip(self.y_true_binary, self.y_pred_binary)`
        - Pairs each ground truth binary vector with its corresponding prediction binary vector
        - Example: `([1,0,1], [1,1,0])` for one product
    2. np.array_equal(yt, yp)
        - Compares two binary arrays element-wise
        - Returns `True` only if all elements match exactly
        - Returns `False` if any element differs
    3. List comprehension `[...]`
        - Creates a list of boolean values (True/False) for each product
        - Each boolean indicates whether that product's prediction exactly matches ground truth
    4. `np.mean([...])`
        - Converts booleans to numbers (True=1, False=0)
        - Calculates the average, giving the fraction of exact matches
- Creates detailed prediction records
- Logs to MLflow if tracker is available
- Returns comprehensive results dictionary

#### `print_results()`
Outputs formatted evaluation metrics to console:
- Summary metrics (Hamming Loss, Exact Match Accuracy)
- Per-category performance table
- Averaged metrics across different aggregation methods

#### `print_detailed_predictions()`
Shows individual product predictions vs ground truth:
- Product name
- True categories
- Predicted categories  
- Exact match status

#### `save_results()`
Persists evaluation results to JSON file:
- Creates output directory if needed
- Includes optional model name in results
- Saves with UTF-8 encoding and readable formatting

#### `get_metric()`
Retrieves specific metric values programmatically:
- Supports main metrics (hamming_loss, exact_match_accuracy)
- Per-category metrics with category specification
- Defaults to macro averages for aggregate metrics

## Usage Example

```python
from src.utils.multi_label_evaluator import MultiLabelEvaluator
from src.utils.mlflow_tracker import MLflowTracker

# Initialize with MLflow tracking
tracker = MLflowTracker(experiment_name="STT_Classification")
evaluator = MultiLabelEvaluator(mlflow_tracker=tracker)

# Perform evaluation
results = evaluator.evaluate(
    ground_truth=ground_truth_dict,
    results=model_predictions,
    verbose=True
)

# Save results
evaluator.save_results(Path("results/evaluation.json"), model_name="llama-3.3-8b")

# Get specific metrics
hamming_loss = evaluator.get_metric("hamming_loss")
deployment_f1 = evaluator.get_metric("f1-score", "Deployment")
```

## Data Formats

### Input Format
```python
# Ground truth: Product name -> List of true categories
ground_truth = {
    "TOWN APP": ["Not applicable"],
    "MEASURING CO": ["Operation"],
    "DESTINATION MANAGEMENT TOOLS": ["Deployment", "Operation", "Pre Consumption"]
}

# Results: Product name -> List of predicted categories  
results = {
    "TOWN APP": ["Consultant Service"],
    "MEASURING CO": ["Operation", "Partial Digital Experience"],
    "DESTINATION MANAGEMENT TOOLS": ["Operation", "Partial Digital Experience"]
}
```

### Output Format
```python
evaluation_results = {
    "hamming_loss": 0.0867,
    "exact_match_accuracy": 0.4000,
    "classification_report": {
        "Deployment": {"precision": 1.0, "recall": 0.33, "f1-score": 0.50},
        "macro avg": {"precision": 0.57, "recall": 0.50, "f1-score": 0.50}
    },
    "detailed_predictions": [
        {
            "product_name": "TOWN APP",
            "ground_truth": ["Not applicable"],
            "predicted": ["Consultant Service"],
            "exact_match": False
        }
    ],
    "categories": ["Consultant Service", "Deployment", "Operation", ...],
    "num_products": 15
}
```

## Dependencies

- **scikit-learn**: For classification metrics and label binarization
- **numpy**: For numerical operations and array comparisons
- **json**: For results serialization
- **pathlib**: For file path handling
- **typing**: For type hints

## Integration with Project

The [`MultiLabelEvaluator`](src/utils/multi_label_evaluator.py) integrates with:
- [`STTClassification`](src/utils/stt_classification.py): Receives classification results for evaluation
- [`MLflowTracker`](src/utils/mlflow_tracker.py): Logs metrics for experiment tracking
- [Classification notebooks](notebooks/classification.ipynb): Used in evaluation pipelines

This class is essential for measuring the performance of different language models and prompt configurations in the STT classification task, providing both quantitative metrics and qualitative insights through detailed predictions.