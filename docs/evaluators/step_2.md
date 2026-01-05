# PossibleSTTsEvaluator

## Overview

The `PossibleSTTsEvaluator` class evaluates the performance of Step 2 in the STT classification pipeline: identifying and matching possible STTs (Smart Tourism Tools) for each description. It uses similarity-based matching to compare predicted STTs against ground truth, accounting for over-identification, under-identification, and partial matches.

## Purpose

This evaluator assesses how well the model:
- Identifies the correct number of STTs for each solution
- Matches predicted STTs to ground truth STTs based on semantic similarity
- Balances precision (avoiding false positives) and recall (avoiding false negatives)

## Key Features

- **Similarity-Based Matching**: Uses BERTScore to compare STT names and descriptions
- **Weighted Scoring**: Combines name and description similarities with configurable weights
- **Greedy Matching Algorithm**: Finds optimal one-to-one matches between predicted and ground truth STTs
- **Format Validation**: Validates predicted STT format compliance
- **Comprehensive Metrics**: Calculates precision, recall, F1-score at both solution and overall levels
- **MLflow Integration**: Logs evaluation metrics for experiment tracking

## Class Parameters

### `__init__`

```python
PossibleSTTsEvaluator(
    mlflow_tracker: MLflowTracker = None,
    similarity_threshold: float = 0.6,
    name_weight: float = 0.4,
    description_weight: float = 0.6
)
```

**Parameters:**
- `mlflow_tracker` (MLflowTracker, optional): MLflow tracker instance for logging metrics
- `similarity_threshold` (float, default=0.6): Minimum similarity score (0-1) to consider a prediction-ground truth pair as a match
- `name_weight` (float, default=0.4): Weight for name similarity in combined score
- `description_weight` (float, default=0.6): Weight for description similarity in combined score

## Expected Data Format

### Ground Truth DataFrame
Required columns:
- `ID`: Solution identifier (format: "base_id.index" for multiple STTs, e.g., "123.0", "123.1")
- `original_name`: Original solution name
- `original_description`: Original solution description
- `name`: STT name
- `description`: STT description

### Results DataFrame
Required columns:
- `ID`: Solution identifier (same format as ground truth)
- `original_name`: Original solution name
- `original_description`: Original solution description
- `name`: Predicted STT name
- `description`: Predicted STT description

### STT Format
Each STT (both ground truth and predicted) must be a dictionary with:
```python
{
    'name': str,        # Non-empty string
    'description': str  # Non-empty string
}
```

## Evaluation Process

### 1. Format Validation
For each solution, the evaluator validates that predicted STTs comply with the expected format:
- Must be a list of dictionaries
- Each dictionary must have `name` and `description` keys
- Both values must be non-empty strings

Non-compliant entries are tracked and reported but partially validated STTs are still evaluated.

### 2. Similarity Calculation
The evaluator uses **BERTScore** (with RoBERTa-large model) to calculate semantic similarity between texts:

- **Name Similarity**: Compares STT names using BERTScore F1 score
- **Description Similarity**: Compares STT descriptions using BERTScore F1 score
- **Combined Similarity**: Weighted average of name and description similarities

```
combined_similarity = (name_sim × name_weight) + (desc_sim × description_weight)
```

### 3. Greedy Matching Algorithm
For each solution, the evaluator performs greedy matching:

1. For each ground truth STT:
   - Calculate combined similarity with all unmatched predicted STTs (batch processing)
   - Find the best match (highest similarity)
   - If similarity ≥ threshold, record as a match
   - Mark the predicted STT as used

2. Identify false negatives: Ground truth STTs without matches
3. Identify false positives: Predicted STTs without matches

### 4. Metrics Calculation

#### Per-Solution Metrics
For each solution:
- **Precision**: `matches / predicted_STTs`
- **Recall**: `matches / ground_truth_STTs`
- **F1-Score**: `2 × (precision × recall) / (precision + recall)`
- **Average Similarity**: Mean similarity of matched STTs

#### Overall Metrics
Aggregated across all solutions:
- **Overall Precision**: `total_matches / total_predicted_STTs`
- **Overall Recall**: `total_matches / total_ground_truth_STTs`
- **Overall F1-Score**: Harmonic mean of overall precision and recall
- **Average Similarity**: Mean similarity of all matched STTs

## Main Methods

### `evaluate`

```python
evaluate(
    ground_truth_df: pd.DataFrame, 
    results_df: pd.DataFrame,
    verbose: bool = True
) -> Dict[str, Any]
```

Evaluates predicted STTs against ground truth.

**Parameters:**
- `ground_truth_df`: DataFrame with ground truth STTs
- `results_df`: DataFrame with predicted STTs
- `verbose`: Whether to print detailed results (default: True)

**Returns:**
Dictionary containing:
- `num_solutions`: Number of solutions evaluated
- `total_gt_stts`: Total ground truth STTs
- `total_pred_stts`: Total predicted STTs
- `total_matches`: Total successful matches
- `total_fn`: Total false negatives (missed STTs)
- `total_fp`: Total false positives (extra predictions)
- `overall_precision`: Overall precision score
- `overall_recall`: Overall recall score
- `overall_f1`: Overall F1-score
- `avg_similarity`: Average similarity of matches
- `solution_details`: List of per-solution results
- `similarity_method`: "BERTScore"
- `similarity_threshold`: Threshold used
- `name_weight`: Name weight used
- `description_weight`: Description weight used
- `format_compliance`: Format validation statistics

## Usage Example

```python
from src.utils.evaluators import PossibleSTTsEvaluator
from src.utils import MLflowTracker
import pandas as pd

# Initialize evaluator
mlflow_tracker = MLflowTracker(experiment_name="STT_Classification")
evaluator = PossibleSTTsEvaluator(
    mlflow_tracker=mlflow_tracker,
    similarity_threshold=0.6,
    name_weight=0.4,
    description_weight=0.6
)

# Load data
ground_truth_df = pd.read_csv("ground_truth_step2.csv")
results_df = pd.read_csv("predictions_step2.csv")

# Evaluate
results = evaluator.evaluate(
    ground_truth_df=ground_truth_df,
    results_df=results_df,
    verbose=True
)

# Access specific metrics
print(f"Overall F1-Score: {results['overall_f1']:.4f}")
print(f"Format Compliance: {results['format_compliance']['compliant']}/{results['format_compliance']['total']}")
```

## Output Example

```
==============================================================
OUTPUT FORMAT COMPLIANCE
==============================================================
Total solutions: 50
Compliant: 48 (96.0%)
Non-compliant: 2 (4.0%)

==============================================================
POSSIBLE STTs EVALUATION RESULTS (Step 2)
==============================================================

Similarity Method: BERTScore
Similarity Threshold: 0.60
Name Weight: 0.40, Description Weight: 0.60

OVERALL METRICS
------------------------------------------------------------
Total Solutions: 50
Overall Precision: 0.8542
Overall Recall: 0.8234
Overall F1-Score: 0.8385
Average Similarity (matched STTs): 0.7823

AGGREGATE COUNTS
------------------------------------------------------------
Total Ground Truth STTs: 156
Total Predicted STTs: 162
Total Matches: 128
Total False Negatives (missed GT STTs): 28
Total False Positives (extra predictions): 34

PER-SOLUTION DETAILS
------------------------------------------------------------
Solution                       GT    Pred  Match  FN    FP    Prec   Rec    F1    
------------------------------------------------------------
Solar Panel Installation       3     3     3      0     0     1.000  1.000  1.000
Smart Grid System             4     5     4      0     1     0.800  1.000  0.889
...
```

## Performance Considerations

- **Batch Processing**: Uses BERTScore batch mode for efficiency when comparing multiple STT pairs
- **Greedy Algorithm**: O(n×m) complexity where n is ground truth STTs and m is predicted STTs per solution
- **GPU Acceleration**: BERTScore can leverage GPU if available for faster similarity calculations

## Limitations

- Greedy matching may not find globally optimal matches (but is computationally efficient)
- BERTScore requires significant computational resources for large datasets
- Threshold selection affects precision-recall tradeoff
- Non-compliant format entries may reduce evaluation accuracy