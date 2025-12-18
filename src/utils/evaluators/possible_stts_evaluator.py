from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import numpy as np
import pandas as pd
import json
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional
from ..mlflow_tracker import MLflowTracker
import seaborn as sns
import matplotlib.pyplot as plt
from difflib import SequenceMatcher
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class PossibleSTTsEvaluator:
    """
    A class for evaluating multi-class classification results against ground truth data.
    """
    
    def __init__(self, mlflow_tracker: MLflowTracker = None):
        self.y_true = None
        self.y_pred = None
        self.all_categories = None
        self.product_names = None
        self.evaluation_results = None
        self.mlflow_tracker = mlflow_tracker
        
    def _get_category(self, stt_type, num_stts):
        if stt_type == 'False':
            return 'STI'
        elif stt_type is None:
            return 'Unknown'
        else:  # STT case
            return f'{num_stts}_STT'
    
    def _prepare_evaluation_data_count_based(
        self, 
        ground_truth_df: pd.DataFrame,
        results_df: pd.DataFrame
    ) -> Tuple[List[str], List[str], List[str], List[str]]:
        """
        Prepare data for count-based evaluation (how many STTs were identified).
        """
        # Categories based on count: '0_STTs', '1_STT', '2_STTs', '3+_STTs', 'STI', 'Unknown'
        all_categories = {'0_STTs', '1_STT', '2_STTs', '3+_STTs', 'STI', 'Unknown'}
        
        y_true = []
        y_pred = []
        solution_names = []
        
        # Assuming ground truth has columns: 'Solution Name', 'num_stts' (0, 1, 2, 3+), 'type' (STT/STI/Unknown)
        cols_list = ground_truth_df.columns.tolist()
        parent_ids_counts = ground_truth_df['parent_ID'].value_counts().to_dict()
        results_parent_ids_counts = results_df['parent_ID'].value_counts().to_dict()
        
        for parent_id, gt_num_stts in parent_ids_counts.items():
                        
            if len(gt_num_stts) == 0:
                raise ValueError(f"No matching result found for product with parent_ID: {parent_id}")

            row = ground_truth_df[ground_truth_df['parent_ID'] == parent_id].values[0] # numpy.ndarray
            solution_names.append(row[cols_list.index('Solution Name')])
                
            # Get ground truth
            gt_type = row[cols_list.index('stt')]
                
            true_category = self._get_category(gt_type, gt_num_stts)
                
            y_true.append(true_category)
                
            stt_type = row[cols_list.index('stt')]

            predicted_category = self._get_category(stt_type, results_parent_ids_counts[parent_id])
                
            y_pred.append(predicted_category)
                
        return y_true, y_pred, list(all_categories), solution_names
    
    def _calculate_text_similarity(self, text1: str, text2: str, method: str = 'sequence') -> float:
        """
        Calculate similarity between two texts.
        
        Args:
            text1: First text
            text2: Second text
            method: 'sequence' for SequenceMatcher or 'tfidf' for TF-IDF cosine similarity
            
        Returns:
            Similarity score between 0 and 1
        """
        if not text1 or not text2:
            return 0.0
        
        if method == 'sequence':
            return SequenceMatcher(None, text1.lower(), text2.lower()).ratio()
        elif method == 'tfidf':
            try:
                vectorizer = TfidfVectorizer()
                tfidf_matrix = vectorizer.fit_transform([text1, text2])
                return cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
            except:
                return 0.0
        else:
            raise ValueError(f"Unknown similarity method: {method}")
    
    def _match_stts(
        self, 
        ground_truth_stts: List[Dict], 
        predicted_stts: List[Dict], 
        similarity_method: str = 'sequence', 
        threshold: float = 0.5
    ) -> Dict[str, Any]:
        """
        Match ground truth STTs with predicted STTs based on name and description similarity.
        
        Args:
            ground_truth_stts: List of ground truth STT dictionaries with 'name' and 'description'
            predicted_stts: List of predicted STT dictionaries with 'name' and 'description'
            similarity_method: Method for text similarity calculation
            threshold: Minimum similarity threshold to consider a match
            
        Returns:
            Dictionary with matching statistics and similarity scores
        """
        if not ground_truth_stts or not predicted_stts:
            return {
                'avg_similarity': 0.0,
                'matched_count': 0,
                'total_gt': len(ground_truth_stts) if ground_truth_stts else 0,
                'total_pred': len(predicted_stts) if predicted_stts else 0,
                'precision': 0.0,
                'recall': 0.0,
                'matches': []
            }
        
        matches = []
        used_pred_indices = set()
        
        for _, gt_stt in enumerate(ground_truth_stts):
            gt_name = gt_stt.get('name', '')
            gt_desc = gt_stt.get('description', '')
            
            best_match = None
            best_score = 0.0
            best_pred_idx = -1
            
            for pred_idx, pred_stt in enumerate(predicted_stts):
                if pred_idx in used_pred_indices:
                    continue
                
                pred_name = pred_stt.get('name', '')
                pred_desc = pred_stt.get('description', '')
                
                # Calculate similarities for name and description
                name_sim = self._calculate_text_similarity(gt_name, pred_name, similarity_method)
                desc_sim = self._calculate_text_similarity(gt_desc, pred_desc, similarity_method)
                
                # Combined score (you can adjust weights)
                combined_score = (name_sim * 0.6 + desc_sim * 0.4)
                
                if combined_score > best_score:
                    best_score = combined_score
                    best_match = pred_stt
                    best_pred_idx = pred_idx
            
            if best_score >= threshold:
                used_pred_indices.add(best_pred_idx)
                matches.append({
                    'ground_truth': gt_stt,
                    'predicted': best_match,
                    'similarity': best_score
                })
        
        matched_count = len(matches)
        avg_similarity = np.mean([m['similarity'] for m in matches]) if matches else 0.0
        precision = matched_count / len(predicted_stts) if predicted_stts else 0.0
        recall = matched_count / len(ground_truth_stts) if ground_truth_stts else 0.0
        
        return {
            'avg_similarity': avg_similarity,
            'matched_count': matched_count,
            'total_gt': len(ground_truth_stts),
            'total_pred': len(predicted_stts),
            'precision': precision,
            'recall': recall,
            'matches': matches
        }
        
    def _evaluate_content_similarity(
        self, 
        ground_truth_df: pd.DataFrame,
        results_df: pd.DataFrame,
        similarity_method: str,
        similarity_threshold: float
    ) -> Dict[str, Any]:
        """
        Evaluate content similarity between ground truth and predicted STTs.
        
        Returns:
            Dictionary with content similarity metrics
        """
        parent_ids = ground_truth_df['parent_ID'].unique()
        
        all_similarities = []
        all_precisions = []
        all_recalls = []
        product_details = []
        
        for parent_id in parent_ids:
            gt_rows = ground_truth_df[ground_truth_df['parent_ID'] == parent_id]
            pred_rows = results_df[results_df['parent_ID'] == parent_id]
            
            # Extract STT information from dataframes
            # Adjust column names based on your actual dataframe structure
            gt_stts = [
                {'name': row.get('stt_name', ''), 'description': row.get('stt_description', '')}
                for _, row in gt_rows.iterrows()
            ]
            
            pred_stts = [
                {'name': row.get('stt_name', ''), 'description': row.get('stt_description', '')}
                for _, row in pred_rows.iterrows()
            ]
            
            match_results = self._match_stts(gt_stts, pred_stts, similarity_method, similarity_threshold)
            
            all_similarities.append(match_results['avg_similarity'])
            all_precisions.append(match_results['precision'])
            all_recalls.append(match_results['recall'])
            
            product_details.append({
                'parent_id': parent_id,
                'solution_name': gt_rows.iloc[0]['Solution Name'],
                'avg_similarity': match_results['avg_similarity'],
                'matched_count': match_results['matched_count'],
                'total_gt': match_results['total_gt'],
                'total_pred': match_results['total_pred'],
                'precision': match_results['precision'],
                'recall': match_results['recall']
            })
        
        return {
            'overall_avg_similarity': np.mean(all_similarities) if all_similarities else 0.0,
            'overall_avg_precision': np.mean(all_precisions) if all_precisions else 0.0,
            'overall_avg_recall': np.mean(all_recalls) if all_recalls else 0.0,
            'product_details': product_details,
            'similarity_method': similarity_method,
            'similarity_threshold': similarity_threshold
        }
    
    
    def _print_content_similarity_results(self):
        """Print content similarity evaluation results."""
        if self.evaluation_results is None or 'content_similarity' not in self.evaluation_results:
            print("No content similarity results available.")
            return
        
        cs = self.evaluation_results['content_similarity']
        
        print(f"\n{'='*50}")
        print("CONTENT SIMILARITY METRICS")
        print(f"{'='*50}")
        print(f"Similarity Method: {cs['similarity_method']}")
        print(f"Similarity Threshold: {cs['similarity_threshold']}")
        print(f"\nOverall Average Similarity: {cs['overall_avg_similarity']:.4f}")
        print(f"Overall Average Precision: {cs['overall_avg_precision']:.4f}")
        print(f"Overall Average Recall: {cs['overall_avg_recall']:.4f}")
        
        print(f"\n{'Product':<30} {'Similarity':<12} {'Matched':<10} {'GT/Pred':<10} {'Prec':<8} {'Rec':<8}")
        print("-" * 88)
        
        for detail in cs['product_details']:
            name = detail['solution_name'][:28]
            sim = detail['avg_similarity']
            matched = detail['matched_count']
            total = f"{detail['total_gt']}/{detail['total_pred']}"
            prec = detail['precision']
            rec = detail['recall']
            print(f"{name:<30} {sim:<12.4f} {matched:<10} {total:<10} {prec:<8.4f} {rec:<8.4f}")
    
    def _print_results(self):
        """Print detailed evaluation results to console."""
        
        if self.evaluation_results is None:
            print("No evaluation results available. Run evaluate() first.")
            return
        
        self._print_content_similarity_results()
        
        accuracy = self.evaluation_results["accuracy"]
        report = self.evaluation_results["classification_report"]
        
        print(f"\n{'='*50}")
        print("CLASSIFICATION METRICS")
        print(f"{'='*50}")
        
        print(f"\nAccuracy: {accuracy:.4f}")
        
        print(f"\n{'Category':<25} {'Precision':<10} {'Recall':<10} {'F1-Score':<10} {'Support':<10}")
        print("-" * 75)
        
        for category in self.all_categories:
            if category in report:
                p = report[category]['precision']
                r = report[category]['recall']
                f1 = report[category]['f1-score']
                s = report[category]['support']
                print(f"{category:<25} {p:<10.4f} {r:<10.4f} {f1:<10.4f} {s:<10.0f}")
        
        print("-" * 75)
        
        # Averages
        averages = ['micro avg', 'macro avg', 'weighted avg']
        for avg_type in averages:
            if avg_type in report:
                p = report[avg_type]['precision']
                r = report[avg_type]['recall']
                f1 = report[avg_type]['f1-score']
                s = report[avg_type]['support']
                print(f"{avg_type:<25} {p:<10.4f} {r:<10.4f} {f1:<10.4f} {s:<10.0f}")
    
    def _print_confusion_matrix(self, figsize=(10, 8)):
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
            print(f"{cat[:10]:<12}", end="")
        print()
        
        print("Actual ↓" + " " * 8, end="")
        for _ in self.all_categories:
            print("-" * 12, end="")
        print()
        
        for i, true_cat in enumerate(self.all_categories):
            print(f"{true_cat[:12]:<15}", end="")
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
            plt.title('Confusion Matrix')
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
            Dictionary containing all evaluation metrics and detailed predictions
        """
        # Prepare the data
        y_true, y_pred, all_categories, product_names = self._prepare_evaluation_data_count_based(ground_truth_df, results_df)
        
        # Store for later use
        self.y_true = y_true
        self.y_pred = y_pred
        self.all_categories = sorted(all_categories)
        self.product_names = product_names
        
        if verbose:
            print(f"Evaluating {len(product_names)} products")
            print(f"Categories: {self.all_categories}")
            print(f"Products: {product_names}")
        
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
                "product_name": name,
                "ground_truth": gt,
                "predicted": pred,
                "correct": gt == pred
            }
            for name, gt, pred in zip(product_names, y_true, y_pred)
        ]
        
        # Store evaluation results
        self.evaluation_results = {
            "accuracy": accuracy,
            "classification_report": report,
            "confusion_matrix": conf_matrix.tolist(),
            "detailed_predictions": detailed_predictions,
            "categories": self.all_categories,
            "num_products": len(product_names)
        }
        
        content_similarity_results = self._evaluate_content_similarity(
            ground_truth_df, 
            results_df,
            'sequence',
            0.5
        )
        self.evaluation_results["content_similarity"] = content_similarity_results
        
        # Log to MLflow if tracker is available
        if self.mlflow_tracker:
            self.mlflow_tracker.log_classification_metrics(self.evaluation_results)
        
        if verbose:
            self._print_results()
        
        return self.evaluation_results