from sklearn.metrics import classification_report, hamming_loss
from sklearn.preprocessing import MultiLabelBinarizer
import numpy as np
import json
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional
from .mlflow_tracker import MLflowTracker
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
    
    def _prepare_evaluation_data(self, ground_truth_df: pd.DataFrame, 
                              results_df: pd.DataFrame) -> Tuple[List[List[str]], List[List[str]], List[str], List[str]]:
        """
        Prepare ground truth and predictions for multi-label evaluation.
        
        Args:
            ground_truth: Dictionary mapping product names to lists of true categories
            results: Dictionary mapping product names to predicted categories
            
        Returns:
            Tuple of (y_true, y_pred, all_categories, product_names)
        """
        # Get all unique categories from both ground truth and results
        ground_truth_cols = ground_truth_df.columns.to_list()[2:]
        all_categories = set(ground_truth_cols) # Removes the Product Name and Page columns
        
        # Extract categories from results
        for _, row in results_df.iterrows():
            classification_result = json.loads(row['classification_result'])
            if isinstance(classification_result, list):
                all_categories.update(classification_result)
            else:
                print(f"Warning: Unexpected result format for product '{row['solution_name']}': {classification_result}")
        
        # Create lists of labels for products that exist in both datasets
        y_true = []
        y_pred = []
        product_names = []
        
        for product_name in ground_truth_df['Product Name'].to_list():
            name = ""
            for n in results_df['solution_name'].to_list():
                if product_name in n:
                    name = n
                    break
            
            if name != "":
                product_names.append(product_name)
                categories = [cat for cat in ground_truth_cols if ground_truth_df.loc[ground_truth_df['Product Name'] == product_name, cat].values[0].strip().lower() == 'yes']
                y_true.append(categories)
                
                # Extract predicted categories
                result = results_df.loc[results_df['solution_name'] == name, 'classification_result'].values[0]
                result = json.loads(result)
                if isinstance(result, list):
                    predicted_categories = result
                else:
                    print(f"Warning: Unexpected result format for product '{name}': {result}")
                    predicted_categories = []

                y_pred.append(predicted_categories)
        
        return y_true, y_pred, list(all_categories), product_names
    
    def evaluate(self, ground_truth: Dict[str, List[str]], 
                results: Dict[str, Any],
                verbose: bool = True) -> Dict[str, Any]:
        """
        Perform complete evaluation of multi-label classification results.
        
        Args:
            ground_truth: Dictionary mapping product names to lists of true categories
            results: Dictionary mapping product names to predicted categories
            verbose: Whether to print detailed results
            
        Returns:
            Dictionary containing all evaluation metrics and detailed predictions
        """
        # Prepare the data
        y_true, y_pred, all_categories, product_names = self._prepare_evaluation_data(ground_truth, results)
        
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
            "num_products": len(product_names)
        }
        
        # Log to MLflow if tracker is available
        if self.mlflow_tracker:
            self.mlflow_tracker.log_evaluation_metrics(self.evaluation_results)
        
        if verbose:
            self.print_results()
        
        return self.evaluation_results
    
    def print_results(self):
        """Print detailed evaluation results to console."""
        if self.evaluation_results is None:
            print("No evaluation results available. Run evaluate() first.")
            return
        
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
    
    def print_detailed_predictions(self):
        """Print detailed predictions for each product."""
        if self.evaluation_results is None:
            print("No evaluation results available. Run evaluate() first.")
            return
        
        print(f"\n{'='*50}")
        print("DETAILED PREDICTIONS")
        print(f"{'='*50}")
        
        for prediction in self.evaluation_results["detailed_predictions"]:
            print(f"\n{prediction['product_name']}:")
            print(f"  Ground Truth: {prediction['ground_truth']}")
            print(f"  Predicted:    {prediction['predicted']}")
            print(f"  Exact Match:  {prediction['exact_match']}")
    
    def save_results(self, file_path: Path, model_name: Optional[str] = None):
        """
        Save evaluation results to a JSON file.
        
        Args:
            file_path: Path where to save the results
            model_name: Optional model name to include in filename
        """
        if self.evaluation_results is None:
            print("No evaluation results available. Run evaluate() first.")
            return
        
        # Create results directory if it doesn't exist
        file_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Add model name to results if provided
        if model_name:
            self.evaluation_results["model_name"] = model_name
        
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(self.evaluation_results, f, ensure_ascii=False, indent=2, default=str)
        
        print(f"\nEvaluation results saved to: {file_path}")
    
    def get_metric(self, metric_name: str, category: Optional[str] = None) -> float:
        """
        Get a specific metric value.
        
        Args:
            metric_name: Name of the metric ('hamming_loss', 'exact_match_accuracy', 
                        'precision', 'recall', 'f1-score')
            category: Optional category name for per-category metrics
            
        Returns:
            The metric value
        """
        if self.evaluation_results is None:
            raise ValueError("No evaluation results available. Run evaluate() first.")
        
        if metric_name in ['hamming_loss', 'exact_match_accuracy']:
            return self.evaluation_results[metric_name]
        
        if category:
            return self.evaluation_results["classification_report"][category][metric_name]
        else:
            # Return macro average by default
            return self.evaluation_results["classification_report"]['macro avg'][metric_name]