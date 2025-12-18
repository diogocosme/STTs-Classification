from sklearn.metrics import precision_recall_fscore_support
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional
from utils import MLflowTracker
import seaborn as sns
import matplotlib.pyplot as plt
from difflib import SequenceMatcher
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from bert_score import score


class PossibleSTTsEvaluator:
    """
    Evaluator for Step 2: Possible STTs identification and matching.
    
    Uses similarity-based matching to compare predicted STTs against ground truth,
    accounting for over-identification, under-identification, and partial matches.
    """
    
    def __init__(
        self, 
        mlflow_tracker: MLflowTracker = None,
        similarity_threshold: float = 0.6,
        name_weight: float = 0.4,
        description_weight: float = 0.6
    ):
        """
        Args:
            mlflow_tracker: MLflow tracker instance
            similarity_threshold: Minimum similarity to consider a match (0-1)
            name_weight: Weight for name similarity in combined score
            description_weight: Weight for description similarity in combined score
        """
        self.mlflow_tracker = mlflow_tracker
        self.similarity_threshold = similarity_threshold
        self.name_weight = name_weight
        self.description_weight = description_weight
        self.evaluation_results = None
        
    def _calculate_text_similarity(self, text1: str, text2: str) -> float:
        """
        Calculate similarity between two texts using configured method.
        
        Returns:
            Similarity score between 0 and 1
        """
        if (not text1 or isinstance(text1, str) or not text2 or isinstance(text2, str)):
            return 0.0
        
        text1 = str(text1).strip().lower()
        text2 = str(text2).strip().lower()
                
        try: 
            # BERTScore
            precision, recall, f1 = score(
                [text1], 
                [text2], 
                lang="en", 
                rescale_with_baseline=True,
                return_hash=True
            )
            return f1.item()
        except Exception as e:
            raise ValueError(f"Error calculating BERTScore similarity: {e}")
    
    def _calculate_combined_similarity(
        self, 
        gt_name: str, 
        gt_desc: str, 
        pred_name: str, 
        pred_desc: str
    ) -> float:
        """
        Calculate weighted combined similarity between two STTs.
        
        Returns:
            Combined similarity score between 0 and 1
        """
        try: 
            name_sim = self._calculate_text_similarity(gt_name, pred_name)
            desc_sim = self._calculate_text_similarity(gt_desc, pred_desc)
        except ValueError as e:
            raise ValueError(f"Error calculating combined similarity for\n- {gt_name}\n- {gt_desc}: {e}")
        
        combined = (name_sim * self.name_weight + desc_sim * self.description_weight)
        return combined
    
    def _match_stts_for_solution(
        self, 
        gt_stts: List[Dict[str, str]], 
        pred_stts: List[Dict[str, str]]
    ) -> Dict[str, Any]:
        """
        Match predicted STTs against ground truth for a single solution using greedy matching.
        
        Strategy:
        1. For each GT STT, find the best matching predicted STT (if any above threshold)
        2. Track matched, unmatched GT (false negatives), and unmatched predictions (false positives)
        
        Args:
            gt_stts: List of ground truth STTs with 'name' and 'description'
            pred_stts: List of predicted STTs with 'name' and 'description'
            
        Returns:
            Dictionary with matching results and metrics
        """
        num_gt = len(gt_stts)
        num_pred = len(pred_stts)
        
        if num_gt == 0 and num_pred == 0:
            return {
                'matches': [],
                'false_negatives': [],
                'false_positives': [],
                'num_gt': 0,
                'num_pred': 0,
                'num_matches': 0,
                'num_fn': 0,
                'num_fp': 0,
                'avg_similarity': 0.0,
                'precision': 1.0,
                'recall': 1.0,
                'f1': 1.0
            }
        
        if num_gt == 0:
            return {
                'matches': [],
                'false_negatives': [],
                'false_positives': pred_stts,
                'num_gt': 0,
                'num_pred': num_pred,
                'num_matches': 0,
                'num_fn': 0,
                'num_fp': num_pred,
                'avg_similarity': 0.0,
                'precision': 0.0,
                'recall': 0.0,
                'f1': 0.0
            }
        
        if num_pred == 0:
            return {
                'matches': [],
                'false_negatives': gt_stts,
                'false_positives': [],
                'num_gt': num_gt,
                'num_pred': 0,
                'num_matches': 0,
                'num_fn': num_gt,
                'num_fp': 0,
                'avg_similarity': 0.0,
                'precision': 0.0,
                'recall': 0.0,
                'f1': 0.0
            }
        
        # Greedy matching: for each GT, find best prediction
        matches = []
        used_pred_indices = set()
        
        for gt_idx, gt_stt in enumerate(gt_stts):
            gt_name = gt_stt.get('name', '')
            gt_desc = gt_stt.get('description', '')
            
            best_similarity = 0.0
            best_pred_idx = -1
            
            for pred_idx, pred_stt in enumerate(pred_stts):
                if pred_idx in used_pred_indices:
                    continue
                
                pred_name = pred_stt.get('name', '')
                pred_desc = pred_stt.get('description', '')
                
                similarity = self._calculate_combined_similarity(
                    gt_name, gt_desc, pred_name, pred_desc
                )
                
                if similarity > best_similarity:
                    best_similarity = similarity
                    best_pred_idx = pred_idx
            
            # If best match exceeds threshold, record it
            if best_similarity >= self.similarity_threshold and best_pred_idx >= 0:
                used_pred_indices.add(best_pred_idx)
                matches.append({
                    'gt_stt': gt_stt,
                    'pred_stt': pred_stts[best_pred_idx],
                    'similarity': best_similarity,
                    'gt_index': gt_idx,
                    'pred_index': best_pred_idx
                })
        
        # Identify false negatives (GT STTs not matched)
        matched_gt_indices = {m['gt_index'] for m in matches}
        false_negatives = [gt_stts[i] for i in range(num_gt) if i not in matched_gt_indices]
        
        # Identify false positives (predicted STTs not matched)
        false_positives = [pred_stts[i] for i in range(num_pred) if i not in used_pred_indices]
        
        num_matches = len(matches)
        num_fn = len(false_negatives)
        num_fp = len(false_positives)
        
        avg_similarity = np.mean([m['similarity'] for m in matches]) if matches else 0.0
        
        # Calculate precision, recall, F1
        precision = num_matches / num_pred if num_pred > 0 else 0.0
        recall = num_matches / num_gt if num_gt > 0 else 0.0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        return {
            'matches': matches,
            'false_negatives': false_negatives,
            'false_positives': false_positives,
            'num_gt': num_gt,
            'num_pred': num_pred,
            'num_matches': num_matches,
            'num_fn': num_fn,
            'num_fp': num_fp,
            'avg_similarity': avg_similarity,
            'precision': precision,
            'recall': recall,
            'f1': f1
        }
    
    def _extract_base_id(self, full_id: str) -> str:
        """
        Extract base ID from full ID format (e.g., '123.0' -> '123').
        
        Args:
            full_id: ID in format 'base_id.index' or just 'base_id'
            
        Returns:
            Base ID without the index suffix
        """
        return str(full_id).split('.')[0]
    
    def _extract_stts_from_dataframe(
        self, 
        df: pd.DataFrame, 
        base_id: str
    ) -> List[Dict[str, str]]:
        """
        Extract STT information for a given base ID from dataframe.
        Handles the ID format where rows with same base solution have IDs like 'base_id.0', 'base_id.1', etc.
        
        Args:
            df: DataFrame with columns 'ID', 'name', 'description'
            base_id: Base ID to match (without the index suffix)
            
        Returns:
            List of STT dictionaries with 'name' and 'description'
        """
        # Filter rows where the base ID matches
        matching_rows = df[df['ID'].apply(lambda x: self._extract_base_id(x) == base_id)]
        
        stts = []
        for _, row in matching_rows.iterrows():
            stt = {
                'name': row.get('name', ''),
                'description': row.get('description', '')
            }
            stts.append(stt)
        
        return stts
    
    def _print_results(self):
        """Print detailed evaluation results."""
        if self.evaluation_results is None:
            print("No evaluation results available. Run evaluate() first.")
            return
        
        results = self.evaluation_results
        
        print(f"\n{'='*60}")
        print("POSSIBLE STTs EVALUATION RESULTS (Step 2)")
        print(f"{'='*60}")
        
        print(f"\nSimilarity Method: {self.similarity_method}")
        print(f"Similarity Threshold: {self.similarity_threshold:.2f}")
        print(f"Name Weight: {self.name_weight:.2f}, Description Weight: {self.description_weight:.2f}")
        
        print(f"\n{'OVERALL METRICS'}")
        print(f"{'-'*60}")
        print(f"Total Solutions: {results['num_solutions']}")
        print(f"Overall Precision: {results['overall_precision']:.4f}")
        print(f"Overall Recall: {results['overall_recall']:.4f}")
        print(f"Overall F1-Score: {results['overall_f1']:.4f}")
        print(f"Average Similarity (matched STTs): {results['avg_similarity']:.4f}")
        
        print(f"\n{'AGGREGATE COUNTS'}")
        print(f"{'-'*60}")
        print(f"Total Ground Truth STTs: {results['total_gt_stts']}")
        print(f"Total Predicted STTs: {results['total_pred_stts']}")
        print(f"Total Matches: {results['total_matches']}")
        print(f"Total False Negatives (missed GT STTs): {results['total_fn']}")
        print(f"Total False Positives (extra predictions): {results['total_fp']}")
        
        print(f"\n{'PER-SOLUTION DETAILS'}")
        print(f"{'-'*60}")
        print(f"{'Solution':<30} {'GT':<5} {'Pred':<5} {'Match':<6} {'FN':<5} {'FP':<5} {'Prec':<6} {'Rec':<6} {'F1':<6}")
        print(f"{'-'*60}")
        
        for detail in results['solution_details']:
            name = detail['solution_name'][:28]
            print(f"{name:<30} {detail['num_gt']:<5} {detail['num_pred']:<5} "
                  f"{detail['num_matches']:<6} {detail['num_fn']:<5} {detail['num_fp']:<5} "
                  f"{detail['precision']:<6.3f} {detail['recall']:<6.3f} {detail['f1']:<6.3f}")
    
    def evaluate(
        self, 
        ground_truth_df: pd.DataFrame, 
        results_df: pd.DataFrame,
        verbose: bool = True
    ) -> Dict[str, Any]:
        """
        Evaluate predicted STTs against ground truth using similarity-based matching.
        
        Args:
            ground_truth_df: DataFrame with columns: ID, original_name, original_description, name, description
            results_df: DataFrame with columns: ID, original_name, original_description, name, description, trace_id
            verbose: Whether to print results
            
        Returns:
            Dictionary with evaluation metrics
        """
        # Get unique base IDs from ground truth
        base_ids = ground_truth_df['ID'].apply(self._extract_base_id).unique()
        
        if len(base_ids) != len(ground_truth_df):
            non_unique_ids = [id if id not in base_ids else None for id in ground_truth_df['ID'].apply(self._extract_base_id)]
            raise ValueError("There are duplicate base IDs in the ground truth data: " + ", ".join(filter(None, non_unique_ids)))
        
        
        solution_details = []
        all_similarities = []
        
        total_gt_stts = 0
        total_pred_stts = 0
        total_matches = 0
        total_fn = 0
        total_fp = 0
        
        for base_id in base_ids:
            # Get solution name (from first row with this base ID)
            gt_first_row = ground_truth_df[ground_truth_df['ID'].apply(lambda x: self._extract_base_id(x) == base_id)].iloc[0]
            solution_name = gt_first_row['original_name']
            
            # Extract STTs for this solution
            gt_stts = self._extract_stts_from_dataframe(ground_truth_df, base_id)
            pred_stts = self._extract_stts_from_dataframe(results_df, base_id)
            
            # Match STTs
            match_result = self._match_stts_for_solution(gt_stts, pred_stts)
            
            # Accumulate metrics
            total_gt_stts += match_result['num_gt']
            total_pred_stts += match_result['num_pred']
            total_matches += match_result['num_matches']
            total_fn += match_result['num_fn']
            total_fp += match_result['num_fp']
            
            if match_result['num_matches'] > 0:
                all_similarities.extend([m['similarity'] for m in match_result['matches']])
            
            # Store solution-level details
            solution_details.append({
                'base_id': base_id,
                'solution_name': solution_name,
                'num_gt': match_result['num_gt'],
                'num_pred': match_result['num_pred'],
                'num_matches': match_result['num_matches'],
                'num_fn': match_result['num_fn'],
                'num_fp': match_result['num_fp'],
                'precision': match_result['precision'],
                'recall': match_result['recall'],
                'f1': match_result['f1'],
                'avg_similarity': match_result['avg_similarity'],
                'matches': match_result['matches'],
                'false_negatives': match_result['false_negatives'],
                'false_positives': match_result['false_positives']
            })
        
        # Calculate overall metrics
        overall_precision = total_matches / total_pred_stts if total_pred_stts > 0 else 0.0
        overall_recall = total_matches / total_gt_stts if total_gt_stts > 0 else 0.0
        overall_f1 = (2 * overall_precision * overall_recall / 
                     (overall_precision + overall_recall)) if (overall_precision + overall_recall) > 0 else 0.0
        avg_similarity = np.mean(all_similarities) if all_similarities else 0.0
        
        self.evaluation_results = {
            'num_solutions': len(base_ids),
            'total_gt_stts': total_gt_stts,
            'total_pred_stts': total_pred_stts,
            'total_matches': total_matches,
            'total_fn': total_fn,
            'total_fp': total_fp,
            'overall_precision': overall_precision,
            'overall_recall': overall_recall,
            'overall_f1': overall_f1,
            'avg_similarity': avg_similarity,
            'solution_details': solution_details,
            'similarity_method': self.similarity_method,
            'similarity_threshold': self.similarity_threshold,
            'name_weight': self.name_weight,
            'description_weight': self.description_weight
        }
        
        # Log to MLflow
        if self.mlflow_tracker:
            self.mlflow_tracker.log_possible_stts_metrics(self.evaluation_results)
        
        if verbose:
            self._print_results()
        
        return self.evaluation_results