from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional
from .. import MLflowTracker
import seaborn as sns
import matplotlib.pyplot as plt


class MultiClassEvaluator:
    """
    A class for evaluating multi-class classification results (single label per instance).
    Used for Step 1: STI vs STT(s) classification.
    """
    
    def __init__(self, mlflow_tracker: MLflowTracker = None):
        self.y_true = None
        self.y_pred = None
        self.all_categories = None
        self.solution_names = None
        self.evaluation_results = None
        self.mlflow_tracker = mlflow_tracker
        self.format_compliance_stats = {
            "total": 0,
            "compliant": 0,
            "non_compliant": 0,
            "errors": []
        }
        
    def _validate_output_format(self, result: Any) -> Tuple[bool, str, str]:
        """
        Validate if the model output complies with expected format for multi-class classification.
        
        Args:
            result: The classification result to validate
            solution_name: Name of the solution being validated
            
        Returns:
            Tuple of (is_valid, class_label, error_message)
        """
        # Expected format: single string (class label)
        if isinstance(result, str):
            # Check if it's one of the valid categories
            valid_categories = {'STI', 'STT', 'STTs', 'Unknown'}
            if result in valid_categories:
                return True, result, ""
            else:
                return False, "", f"Invalid category '{result}' (valid: {valid_categories})"
        
        # Alternative format: dict with 'class' key
        elif isinstance(result, dict):
            if 'class' in result:
                class_label = result['class']
                if isinstance(class_label, str):
                    valid_categories = {'STI', 'STT', 'STTs', 'Unknown'}
                    if class_label in valid_categories:
                        return True, class_label, "Dict format (acceptable)"
                    else:
                        return False, "", f"Invalid category '{class_label}' (valid: {valid_categories})"
                else:
                    return False, "", f"'class' value is not a string: {class_label}"
            else:
                return False, "", f"Dict missing 'class' key: {result}"
        
        # Unexpected format
        else:
            return False, "", f"Unexpected format (type: {type(result)}): {result}"
    
    
    def _prepare_evaluation_data(
        self, 
        ground_truth_df: pd.DataFrame,
        results_df: pd.DataFrame
    ) -> Tuple[List[str], List[str], List[str], List[str]]:
        """
        Prepare data for multi-class evaluation (STI vs STT).
        
        Returns:
            Tuple of (y_true, y_pred, all_categories, solution_names)
        """
        
        # Reset format compliance stats
        self.format_compliance_stats = {
            "total": 0,
            "compliant": 0,
            "non_compliant": 0,
            "errors": []
        }
        
        # Expected categories: 'STI', 'STT'
        all_categories = {'STI', 'STT', 'STTs', 'Unknown'}
        
        y_true = []
        y_pred = []
        solution_names = []
        
        results_cols_list = results_df.columns.tolist()
        print("GT columns: ", ground_truth_df.columns.tolist())
        print("Results columns: ", results_cols_list)
        
        for _, gt_row in ground_truth_df.iterrows():
            solution_id = gt_row['id']
            result_row = results_df[results_df['id'] == solution_id]
            
            if len(result_row) == 0:
                raise ValueError(f"No matching result found for solution with ID: {solution_id}")
            if len(result_row) > 1:
                raise ValueError(f"Multiple matching results found for solution with ID: {solution_id}")
                
            result_row = result_row.values[0]  # numpy.ndarray
            
            self.format_compliance_stats["total"] += 1
            
            solution_name = result_row[results_cols_list.index('original_name')]
            solution_names.append(solution_name)
            
            # Get ground truth classification
            y_true.append(gt_row['class'])
            
            # Get predicted classification
            pred_class = result_row[results_cols_list.index('class')]  # Should be 'STI' or 'STT'
            is_valid, validated_class, error_msg = self._validate_output_format(pred_class)
            
            if is_valid:
                self.format_compliance_stats["compliant"] += 1
                y_pred.append(validated_class)
            else:
                self.format_compliance_stats["non_compliant"] += 1
                self.format_compliance_stats["errors"].append({
                    "solution_name": solution_name,
                    "error": error_msg
                })
                y_pred.append("Unknown")  # Default to Unknown for non-compliant outputs
        
        
        return y_true, y_pred, list(all_categories), solution_names
    
    def _print_format_compliance(self):
        """Print format compliance statistics."""
        stats = self.format_compliance_stats
        total = stats["total"]
        compliant = stats["compliant"]
        non_compliant = stats["non_compliant"]
        
        print(f"\n{'='*50}")
        print("OUTPUT FORMAT COMPLIANCE")
        print(f"{'='*50}")
        print(f"Total predictions: {total}")
        print(f"Compliant: {compliant} ({compliant/total*100:.1f}%)" if total > 0 else "No predictions")
        print(f"Non-compliant: {non_compliant} ({non_compliant/total*100:.1f}%)" if total > 0 else "")
        
        if non_compliant > 0:
            print(f"\nNon-compliant outputs:")
            for error in stats["errors"][:10]:  # Show first 10 errors
                print(f"  - {error['solution_name']}: {error['error']}")
            if len(stats["errors"]) > 10:
                print(f"  ... and {len(stats['errors']) - 10} more")
    
    def _print_results(self):
        """Print detailed evaluation results to console."""
        if self.evaluation_results is None:
            print("No evaluation results available. Run evaluate() first.")
            return
        
        # Print format compliance first
        self._print_format_compliance()
        
        accuracy = self.evaluation_results["accuracy"]
        report = self.evaluation_results["classification_report"]
        
        print(f"\n{'='*50}")
        print("MULTI-CLASS CLASSIFICATION METRICS (Step 1)")
        print(f"{'='*50}")
        
        print(f"\nAccuracy: {accuracy:.4f}")
        
        print(f"\n{'Category':<15} {'Precision':<10} {'Recall':<10} {'F1-Score':<10} {'Support':<10}")
        print("-" * 65)
        
        for category in self.all_categories:
            if category in report:
                p = report[category]['precision']
                r = report[category]['recall']
                f1 = report[category]['f1-score']
                s = report[category]['support']
                print(f"{category:<15} {p:<10.4f} {r:<10.4f} {f1:<10.4f} {s:<10.0f}")
        
        print("-" * 65)
        
        # Averages
        averages = ['macro avg', 'weighted avg']
        for avg_type in averages:
            if avg_type in report:
                p = report[avg_type]['precision']
                r = report[avg_type]['recall']
                f1 = report[avg_type]['f1-score']
                s = report[avg_type]['support']
                print(f"{avg_type:<15} {p:<10.4f} {r:<10.4f} {f1:<10.4f} {s:<10.0f}")
    
    def _print_confusion_matrix(self, figsize=(8, 6)):
        """Print and optionally plot the confusion matrix."""
        if self.evaluation_results is None:
            print("No evaluation results available. Run evaluate() first.")
            return
        
        conf_matrix = np.array(self.evaluation_results["confusion_matrix"])
        
        print(f"\n{'='*50}")
        print("CONFUSION MATRIX")
        print(f"{'='*50}")
        
        # Print text version
        print(f"\n{'Predicted →':<15}", end="")
        for cat in self.all_categories:
            print(f"{cat:<12}", end="")
        print()
        
        print("Actual ↓" + " " * 8, end="")
        for _ in self.all_categories:
            print("-" * 12, end="")
        print()
        
        for i, true_cat in enumerate(self.all_categories):
            print(f"{true_cat:<15}", end="")
            for j in range(len(self.all_categories)):
                print(f"{conf_matrix[i][j]:<12}", end="")
            print()
        
        # Plot heatmap
        try:
            plt.figure(figsize=figsize)
            sns.heatmap(conf_matrix, 
                       annot=True, 
                       fmt='d', 
                       cmap='Blues',
                       xticklabels=self.all_categories,
                       yticklabels=self.all_categories)
            plt.title('Confusion Matrix - Step 1 (STI vs STT)')
            plt.xlabel('Predicted')
            plt.ylabel('Actual')
            plt.tight_layout()
            plt.show()
        except ImportError:
            print("\nNote: Install matplotlib and seaborn to display confusion matrix plot")

    def evaluate(
        self, 
        ground_truth_df: pd.DataFrame, 
        results_df: pd.DataFrame,
        verbose: bool = True
    ) -> Dict[str, Any]:
        """
        Perform complete evaluation of multi-class classification results.
        
        Args:
            ground_truth_df: DataFrame with ground truth classifications
            results_df: DataFrame with prediction results
            verbose: Whether to print detailed results
            
        Returns:
            Dictionary containing all evaluation metrics
        """
        # Prepare the data
        y_true, y_pred, all_categories, solution_names = self._prepare_evaluation_data(
            ground_truth_df, 
            results_df
        )
        
        # Store for later use
        self.y_true = y_true
        self.y_pred = y_pred
        self.all_categories = sorted(all_categories)
        self.solution_names = solution_names
        
        if verbose:
            print(f"Evaluating {len(solution_names)} solutions")
            print(f"Categories: {self.all_categories}")
        
        # Calculate metrics
        accuracy = accuracy_score(y_true, y_pred)
        
        # Calculate detailed classification metrics
        report = classification_report(
            y_true, 
            y_pred, 
            labels=self.all_categories,
            output_dict=True,
            zero_division=0
        )
        
        # Calculate confusion matrix
        conf_matrix = confusion_matrix(y_true, y_pred, labels=self.all_categories)
        
        # Create detailed predictions
        detailed_predictions = [
            {
                "solution_name": name,
                "ground_truth": gt,
                "predicted": pred,
                "correct": gt == pred
            }
            for name, gt, pred in zip(solution_names, y_true, y_pred)
        ]
        
        # Store evaluation results
        self.evaluation_results = {
            "accuracy": accuracy,
            "classification_report": report,
            "confusion_matrix": conf_matrix.tolist(),
            "detailed_predictions": detailed_predictions,
            "categories": self.all_categories,
            "num_solutions": len(solution_names),
            "format_compliance": self.format_compliance_stats
        }
        
        # Log to MLflow if tracker is available
        if self.mlflow_tracker:
            self.mlflow_tracker.log_multiclass_metrics(self.evaluation_results)
        
        if verbose:
            self._print_results()
        
        return self.evaluation_results