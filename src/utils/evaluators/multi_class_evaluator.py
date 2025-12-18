from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional
from utils import MLflowTracker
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
        # Expected categories: 'STI', 'STT'
        all_categories = {'STI', 'STT', 'STTs', 'Unknown'}
        
        y_true = []
        y_pred = []
        solution_names = []
        
        results_cols_list = results_df.columns.tolist()
        
        for _, gt_row in ground_truth_df.iterrows():
            solution_id = gt_row['ID']
            result_row = results_df[results_df['ID'] == solution_id]
            
            if len(result_row) == 0:
                raise ValueError(f"No matching result found for solution with ID: {solution_id}")
            if len(result_row) > 1:
                raise ValueError(f"Multiple matching results found for solution with ID: {solution_id}")
                
            result_row = result_row.values[0]  # numpy.ndarray
            
            solution_names.append(result_row[results_cols_list.index('original_name')])
            
            # Get ground truth classification
            y_true.append(gt_row['class'])
            
            # Get predicted classification
            pred_class = result_row[results_cols_list.index('class')]  # Should be 'STI' or 'STT'
            y_pred.append(pred_class)
        
        return y_true, y_pred, list(all_categories), solution_names
    
    def _print_results(self):
        """Print detailed evaluation results to console."""
        if self.evaluation_results is None:
            print("No evaluation results available. Run evaluate() first.")
            return
        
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
            "num_solutions": len(solution_names)
        }
        
        # Log to MLflow if tracker is available
        if self.mlflow_tracker:
            self.mlflow_tracker.log_multiclass_metrics(self.evaluation_results)
        
        if verbose:
            self._print_results()
        
        return self.evaluation_results