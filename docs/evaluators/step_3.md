# MultiLabelEvaluator

## Overview

The `MultiLabelEvaluator` class evaluates the performance of Step 3 in the STT classification pipeline: classifying STTs into predefined categories using multi-label classification. It assesses how accurately the model assigns multiple categories to each solution, providing comprehensive metrics for classification performance.

## Purpose

This evaluator assesses how well the model:
- Correctly assigns multiple categories to each solution
- Balances precision (avoiding false positive categories) and recall (avoiding missed categories)
- Handles the multi-label nature of the classification task
- Complies with expected output format

## Key Features

- **Multi-Label Classification Metrics**: Calculates precision, recall, and F1-score for each category
- **Format Validation**: Validates predicted output format compliance
- **Binary Matrix Transformation**: Converts multi-label predictions to binary format for evaluation
- **Comprehensive Metrics**: Includes Hamming loss, exact match accuracy, and category-level performance
- **MLflow Integration**: Logs evaluation metrics for experiment tracking
- **Detailed Predictions**: Provides per-solution prediction details

## Class Parameters

### `__init__`

```python
MultiLabelEvaluator(
    mlflow_tracker: MLflowTracker = None
)
```

**Parameters:**
- `mlflow_tracker` (MLflowTracker, optional): MLflow tracker instance for logging metrics

## Expected Data Format

### Ground Truth DataFrame
Required columns:
- `id`: Solution identifier
- `name`: Solution name
- `description`: Solution description
- `page`: Page reference
- `[category_1]`, `[category_2]`, ...: One column per category with "yes"/"no" values indicating category membership

### Results DataFrame
Required columns:
- `id`: Solution identifier
- `solution_name`: Solution name
- `classes`: JSON string containing predicted categories (list of strings or dict with 'categories' key)

### Prediction Format
Predicted categories must be one of:
```python
# Format 1 (preferred): List of category names
["category1", "category2", "category3"]

# Format 2 (acceptable): Dictionary with categories key
{
    'categories': ["category1", "category2", "category3"]
}
```

## Evaluation Process

### 1. Format Validation
For each solution, the evaluator validates that predictions comply with the expected format:
- Must be a list of strings OR a dictionary with `categories` key
- All category names must be strings
- Non-empty predictions expected

Non-compliant entries are tracked and reported with empty predictions assigned.

### 2. Data Preparation
The evaluator:
1. Extracts ground truth categories from DataFrame columns (columns with "yes" values)
2. Parses predicted categories from JSON strings
3. Creates unified category set from both ground truth and predictions
4. Aligns solutions present in both datasets

### 3. Binary Matrix Transformation
Uses `MultiLabelBinarizer` to convert multi-label data:
- Transforms category lists into binary matrices
- Ensures consistent category ordering
- Handles missing categories gracefully

```
Example:
Categories: [cat1, cat2, cat3]
["cat1", "cat3"] → [1, 0, 1]
["cat2"] → [0, 1, 0]
```

### 4. Metrics Calculation

#### Overall Metrics
- **Hamming Loss**: Fraction of wrong labels (lower is better)
  ```
  hamming_loss = (incorrect_predictions / total_predictions)
  ```
- **Exact Match Accuracy**: Percentage of solutions with all categories correctly predicted

#### Per-Category Metrics
For each category:
- **Precision**: `TP / (TP + FP)` - Accuracy of positive predictions
- **Recall**: `TP / (TP + FN)` - Coverage of actual positive cases
- **F1-Score**: `2 × (precision × recall) / (precision + recall)` - Harmonic mean
- **Support**: Number of ground truth instances for the category

#### Aggregate Metrics
- **Micro Average**: Aggregates contributions of all classes to compute average
- **Macro Average**: Unweighted mean across all classes
- **Weighted Average**: Weighted mean by support (number of true instances)
- **Samples Average**: Average per sample (solution)

## Main Methods

### `evaluate`

```python
evaluate(
    ground_truth_df: pd.DataFrame,
    results_df: pd.DataFrame,
    verbose: bool = True
) -> Dict[str, Any]
```

Evaluates predicted categories against ground truth.

**Parameters:**
- `ground_truth_df`: DataFrame with ground truth category assignments
- `results_df`: DataFrame with predicted categories
- `verbose`: Whether to print detailed results (default: True)

**Returns:**
Dictionary containing:
- `hamming_loss`: Overall Hamming loss score
- `exact_match_accuracy`: Exact match accuracy score
- `classification_report`: Detailed per-category metrics
- `detailed_predictions`: List of per-solution prediction details
- `categories`: List of all categories evaluated
- `num_products`: Number of solutions evaluated
- `format_compliance`: Format validation statistics

### `_validate_output_format`

```python
_validate_output_format(result: Any) -> Tuple[bool, List[str], str]
```

Validates if model output complies with expected format.

**Returns:**
- Tuple of (is_valid, categories, error_message)

### `_prepare_evaluation_data`

```python
_prepare_evaluation_data(
    ground_truth_df: pd.DataFrame,
    results_df: pd.DataFrame
) -> Tuple[List[List[str]], List[List[str]], List[str], List[str]]
```

Prepares ground truth and predictions for evaluation.

**Returns:**
- Tuple of (y_true, y_pred, all_categories, solution_names)

## Usage Example

```python
from src.utils.evaluators import MultiLabelEvaluator
from src.utils import MLflowTracker
import pandas as pd

# Initialize evaluator
mlflow_tracker = MLflowTracker(experiment_name="STT_Classification")
evaluator = MultiLabelEvaluator(mlflow_tracker=mlflow_tracker)

# Load data
ground_truth_df = pd.read_csv("ground_truth_step3.csv")
results_df = pd.read_csv("predictions_step3.csv")

# Evaluate
results = evaluator.evaluate(
    ground_truth_df=ground_truth_df,
    results_df=results_df,
    verbose=True
)

# Access specific metrics
print(f"Hamming Loss: {results['hamming_loss']:.4f}")
print(f"Exact Match Accuracy: {results['exact_match_accuracy']:.4f}")
print(f"Format Compliance: {results['format_compliance']['compliant']}/{results['format_compliance']['total']}")
```

## Output Example

```
==================================================
OUTPUT FORMAT COMPLIANCE
==================================================
Total predictions: 50
Compliant: 48 (96.0%)
Non-compliant: 2 (4.0%)

Non-compliant outputs:
  - Smart Parking System: List contains non-string elements: ['parking', 123]
  - Traffic Monitor: Unexpected format (type: <class 'str'>): "traffic,monitoring"

==================================================
CLASSIFICATION METRICS
==================================================

Hamming Loss: 0.0234
Exact Match Accuracy: 0.7600

Category                  Precision  Recall     F1-Score   Support   
---------------------------------------------------------------------------
agriculture               0.8500     0.8095     0.8293     21        
energy                    0.9200     0.8846     0.9020     26        
mobility                  0.8750     0.9333     0.9032     15        
tourism                   0.9000     0.8571     0.8780     28        
waste management          0.8333     0.7692     0.8000     13        
---------------------------------------------------------------------------
micro avg                 0.8756     0.8534     0.8644     103       
macro avg                 0.8757     0.8507     0.8625     103       
weighted avg              0.8759     0.8534     0.8640     103       
samples avg               0.8800     0.8600     0.8690     50        
```

## Performance Considerations

- **Binary Matrix Storage**: O(n×m) space complexity where n is number of solutions and m is number of categories
- **Efficient Transformation**: MultiLabelBinarizer provides optimized binary encoding
- **Memory Usage**: Proportional to number of solutions and categories
- **JSON Parsing**: Each prediction requires JSON deserialization

## Limitations

- Assumes category names are case-insensitive (converts to lowercase)
- Non-compliant outputs receive empty predictions, affecting metrics
- Does not handle hierarchical category relationships
- Equal weight given to all categories regardless of frequency
- Requires exact category name matches (no fuzzy matching)

## Related Components

- **Step 2 (PossibleSTTsEvaluator)**: Identifies individual STTs before classification
- **MLflowTracker**: Logs all metrics for experiment tracking and comparison
- **MultiLabelBinarizer**: Sklearn component for binary encoding