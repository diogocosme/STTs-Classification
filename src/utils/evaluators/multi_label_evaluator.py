from sklearn.metrics import classification_report, hamming_loss
from sklearn.preprocessing import MultiLabelBinarizer
import numpy as np
import json
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional
from .. import MLflowTracker
import pandas as pd


class MultiLabelEvaluator:
    """
    A class for evaluating multi-label classification results against ground truth data.
    """
    
    def __init__(self, mlflow_tracker: MLflowTracker = None):
        self.mlb = None
        self.y_true_binary = None
        self.y_pred_binary = None
        self.all_categories = None
        self.product_names = None
        self.evaluation_results = None
        self.mlflow_tracker = mlflow_tracker
        self.format_compliance_stats = {
            "total": 0,
            "compliant": 0,
            "non_compliant": 0,
            "errors": []
        }
        
    def _validate_output_format(self, result: Any) -> Tuple[bool, List[str], str]:
        """
        Validate if the model output complies with expected format.
        
        Args:
            result: The classification result to validate
            
        Returns:
            Tuple of (is_valid, categories, error_message)
        """
        # Expected format: list of strings (categories)
        if isinstance(result, list):
            # Check if all elements are strings
            if all(isinstance(cat, str) for cat in result):
                return True, result, ""
            else:
                return False, [], f"List contains non-string elements: {result}"
        
        # Alternative format: dict with 'categories' key
        elif isinstance(result, dict):
            if 'categories' in result and isinstance(result['categories'], list):
                categories = result['categories']
                if all(isinstance(cat, str) for cat in categories):
                    return True, categories, "Dict format (acceptable)"
                else:
                    return False, [], f"Categories list contains non-string elements: {categories}"
            else:
                return False, [], f"Dict missing 'categories' key or not a list: {result}"
        
        # Unexpected format
        else:
            return False, [], f"Unexpected format (type: {type(result)}): {result}"
    
    
    def _prepare_evaluation_data(self, ground_truth_df: pd.DataFrame, 
                              results_df: pd.DataFrame) -> Tuple[List[List[str]], List[List[str]], List[str], List[str]]:
        """
        Prepare ground truth and predictions for multi-label evaluation.
        
        Args:
            ground_truth: Dictionary mapping Solution Names to lists of true categories
            results: Dictionary mapping Solution Names to predicted categories
            
        Returns:
            Tuple of (y_true, y_pred, all_categories, product_names)
        """
        print("Preparing evaluation data...")
        
        # Reset format compliance stats
        self.format_compliance_stats = {
            "total": 0,
            "compliant": 0,
            "non_compliant": 0,
            "errors": []
        }
        
        # Get all unique categories from both ground truth and results
        ground_truth_cols = ground_truth_df.columns.to_list()[4:] # Skip first columns: id, name, description, page
        all_categories = set(ground_truth_cols)
        
        # Create lists of labels for products that exist in both datasets
        y_true = []
        y_pred = []
        solution_names = []
        
        results_cols_list = results_df.columns.tolist()
        
        for _, ground_row in ground_truth_df.iterrows():
            solution = results_df[results_df['id'] == ground_row['id']].values[0] # Now solution is numpy.ndarray
            solution_id = solution[results_cols_list.index('id')]
            
            if solution_id > 0:
                self.format_compliance_stats["total"] += 1
                
                solution_names.append(solution[results_cols_list.index('solution_name')])
                categories = [cat for cat in ground_truth_cols if ground_row[cat].strip().lower() == 'yes']
                y_true.append(categories)
                
                # Extract predicted categories
                result = json.loads(solution[results_cols_list.index('classes')])
                is_valid, predicted_categories, error_msg = self._validate_output_format(result)
                predicted_categories = [cat.lower() for cat in predicted_categories]
                
                if is_valid:
                    self.format_compliance_stats["compliant"] += 1
                    y_pred.append(predicted_categories)
                    all_categories.update(predicted_categories) # Extract categories from results not present in ground truth. Unrepresented categories in the ground truth but represented in the results
                else:
                    self.format_compliance_stats["non_compliant"] += 1
                    self.format_compliance_stats["errors"].append({
                        "solution_name": solution[results_cols_list.index('solution_name')],
                        "error": error_msg
                    })
                    y_pred.append([])  # Empty prediction for non-compliant outputs
            else:
                raise ValueError(f"⚠️ ID Solution '{id}' invalid, for {solution.str}.")
                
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
        
        hamming = self.evaluation_results["hamming_loss"]
        exact_match_accuracy = self.evaluation_results["exact_match_accuracy"]
        report = self.evaluation_results["classification_report"]
        
        print(f"\n{'='*50}")
        print("CLASSIFICATION METRICS")
        print(f"{'='*50}")
        
        print(f"\nHamming Loss: {hamming:.4f}")
        print(f"Exact Match Accuracy: {exact_match_accuracy:.4f}")
        
        print(f"\n{'Category':<25} {'Precision':<10} {'Recall':<10} {'F1-Score':<10} {'Support':<10}")
        print("-" * 75)
        
        for category in self.mlb.classes_:
            if category in report:
                p = report[category]['precision']
                r = report[category]['recall']
                f1 = report[category]['f1-score']
                s = report[category]['support']
                print(f"{category:<25} {p:<10.4f} {r:<10.4f} {f1:<10.4f} {s:<10.0f}")
        
        print("-" * 75)
        
        # Averages
        averages = ['micro avg', 'macro avg', 'weighted avg', 'samples avg']
        for avg_type in averages:
            if avg_type in report:
                p = report[avg_type]['precision']
                r = report[avg_type]['recall']
                f1 = report[avg_type]['f1-score']
                s = report[avg_type]['support'] if 'support' in report[avg_type] else len(self.product_names)
                print(f"{avg_type:<25} {p:<10.4f} {r:<10.4f} {f1:<10.4f} {s:<10.0f}")
    

    def evaluate(self, ground_truth_df: pd.DataFrame, 
                results_df: pd.DataFrame,
                verbose: bool = True) -> Dict[str, Any]:
        """
        Perform complete evaluation of multi-label classification results.
        
        Args:
            ground_truth: Dictionary mapping Solution Names to lists of true categories
            results: Dictionary mapping Solution Names to predicted categories
            verbose: Whether to print detailed results
            
        Returns:
            Dictionary containing all evaluation metrics and detailed predictions
        """
        # Prepare the data
        ground_truth_df.columns = [col.lower() for col in ground_truth_df.columns]
        results_df.columns = [col.lower() for col in results_df.columns]
        
        y_true, y_pred, all_categories, product_names = self._prepare_evaluation_data(ground_truth_df, results_df)
        
        # Store for later use
        self.all_categories = all_categories
        self.product_names = product_names
        
        if verbose:
            print(f"Evaluating {len(product_names)} products")
            print(f"Categories: {all_categories}")
            print(f"Products: {product_names}")
        
        # Convert to binary format using MultiLabelBinarizer
        self.mlb = MultiLabelBinarizer(classes=sorted(all_categories))
        self.y_true_binary = self.mlb.fit_transform(y_true)
        self.y_pred_binary = self.mlb.transform(y_pred)
        
        if verbose:
            print(f"\nBinary matrix shape: {self.y_true_binary.shape}")
            print(f"Categories order: {list(self.mlb.classes_)}")
        
        # Calculate metrics
        hamming = hamming_loss(self.y_true_binary, self.y_pred_binary)
        exact_match_accuracy = np.mean([np.array_equal(yt, yp) for yt, yp in zip(self.y_true_binary, self.y_pred_binary)])
        
        # Calculate detailed classification metrics
        report = classification_report(
            self.y_true_binary, 
            self.y_pred_binary, 
            target_names=self.mlb.classes_,
            output_dict=True,
            zero_division=0
        )
        
        # Create detailed predictions
        detailed_predictions = [
            {
                "product_name": name,
                "ground_truth": gt,
                "predicted": pred,
                "exact_match": np.array_equal(self.y_true_binary[i], self.y_pred_binary[i])
            }
            for i, (name, gt, pred) in enumerate(zip(product_names, y_true, y_pred))
        ]
        
        # Store evaluation results
        self.evaluation_results = {
            "hamming_loss": hamming,
            "exact_match_accuracy": exact_match_accuracy,
            "classification_report": report,
            "detailed_predictions": detailed_predictions,
            "categories": list(self.mlb.classes_),
            "num_products": len(product_names),
            "format_compliance": self.format_compliance_stats
        }
        
        # Log to MLflow if tracker is available
        if self.mlflow_tracker:
            self.mlflow_tracker.log_classification_metrics(self.evaluation_results)
        
        if verbose:
            self._print_results()
        
        return self.evaluation_results