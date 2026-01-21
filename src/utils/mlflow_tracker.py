import mlflow
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
import logging
from datetime import datetime
import json
import tempfile
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
        

logger = logging.getLogger(__name__)

class MLflowTracker:
    """
    MLflow tracker for LLM classification experiments
    """
    
    def __init__(
        self, 
        experiment_name: str = "STT_Classification", 
        tags: Optional[Dict[str, str]] = None,
        tracking_uri: Optional[str] = None
    ):
        """
        Initialize MLflow tracker
        
        Args:
            experiment_name: Name of the MLflow experiment
            tracking_uri: MLflow tracking URI (default: local file store)
        """
        if tracking_uri:
            self.tracking_uri = tracking_uri
            mlflow.set_tracking_uri(tracking_uri)
        else:
            # Set local tracking URI
            project_root = Path(__file__).parent.parent
            mlflow_dir = project_root / "mlruns"
            mlflow_dir.mkdir(exist_ok=True)
            self.tracking_uri = f"file://{mlflow_dir.resolve()}"
            mlflow.set_tracking_uri(self.tracking_uri)
            

        # self.client = MlflowClient(tracking_uri=self.tracking_uri)
        self.experiment_name = experiment_name
        mlflow.set_experiment(self.experiment_name)
        
        if tags:
            for key, value in tags.items():
                mlflow.set_experiment_tag(key, value)
        self.current_run_id = None
        self.traces = [] # Store traces for this run
        
    def _log_confusion_matrix_artifact(self, metrics: Dict[str, Any]):
            
        # Save confusion matrix as JSON
        confusion_matrix_data = {
            "matrix": metrics["confusion_matrix"],
            "categories": metrics["categories"]
        }
            
        # Create JSON file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', prefix='confusion_matrix_', delete=False) as tmp_json_file:
            json.dump(confusion_matrix_data, tmp_json_file, indent=2)
            tmp_json_path = tmp_json_file.name
            
        # Create confusion matrix visualization
        conf_matrix = np.array(metrics["confusion_matrix"])
        categories = metrics["categories"]
            
        # Create the plot
        plt.figure(figsize=(10, 8))
        sns.heatmap(conf_matrix, 
            annot=True, 
            fmt='d', 
            cmap='Blues',
            xticklabels=categories,
            yticklabels=categories,
            cbar_kws={'label': 'Count'})
            
        plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
        plt.xlabel('Predicted', fontsize=12)
        plt.ylabel('Actual', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
            
        # Save plot to temporary file
        with tempfile.NamedTemporaryFile(suffix='.png', prefix='confusion_matrix_', delete=False) as tmp_img_file:
            tmp_img_path = tmp_img_file.name
            plt.savefig(tmp_img_path, dpi=300, bbox_inches='tight')
            plt.close()  # Close the plot to free memory
            
        try:
            # Log both JSON and image artifacts
            mlflow.log_artifact(tmp_json_path, artifact_path="images")
            mlflow.log_artifact(tmp_img_path, artifact_path="images")
            logger.info("Logged confusion matrix JSON and image as artifacts")
        except Exception as e:
            logger.error(f"Failed to log confusion matrix artifacts: {e}")
        finally:
            # Clean up temporary files
            os.remove(tmp_json_path)
            os.remove(tmp_img_path)
            
        
    def start_run(self, step_config: dict, tags: Optional[Dict[str, str]], include_timestamp: bool = True) -> str:
        """Start a new MLflow run"""
        # Build run name from step models
        model_name = step_config['model_config']['name']
        
        if mlflow.active_run() is not None:
            logger.warning("An MLflow run is already active. Ending the current run before starting a new one.")
            mlflow.end_run()

        if include_timestamp:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            run_name = f"{model_name}_{timestamp}"
            run = mlflow.start_run(run_name=run_name, tags=tags)
        else:
            run_name = model_name
            search_results = mlflow.search_runs(filter_string=f"run_name='{run_name}'")
        
            if search_results.empty:
                logger.warning(f"No existing run found with name '{run_name}'. Creating new run.")
                run = mlflow.start_run(run_name=run_name, tags=tags)
            else:
                run_id = search_results['run_id'].iloc[0]  # Get first result as Series
                run = mlflow.start_run(run_id=run_id, tags=tags)
        
        self.current_run_id = run.info.run_id
        self.traces = [] # Reset traces for new run
        
        # logger.info(f"Started MLflow run: {run_name} (ID: {self.current_run_id})")
        return self.current_run_id  
    
    def log_model_config(
        self,
        step_num: str, 
        step_config: dict,
    ):
        """
        Log model configuration with enhanced tagging
        
        Args:
            - model_size: it can be `tiny`, `small`, `medium`, `large`
        """
        model_name = step_config['model_config']['name']
        mlflow.log_param(f"{step_num}_model_name", model_name)
        mlflow.log_param(f"{step_num}_temperature", step_config['model_config']['parameters']['temperature'])
        mlflow.log_param(f"{step_num}_model_size", step_config['model_config']['parameters']['model_size'] if 'model_size' in step_config['model_config']['parameters'] else "unknown")
        mlflow.log_param(f"{step_num}_prompt_uri", step_config['prompt_uri'])
        mlflow.log_param(f"{step_num}_prompt_version", step_config['prompt_version'])
        
        if step_num == 'step_3' and 'system_prompt_uri' in step_config:
            mlflow.log_param("step_3_system_prompt_uri", step_config['system_prompt_uri'])
            mlflow.log_param("step_3_system_prompt_version", step_config['system_prompt_version'])
                
        # Extract model provider and family
        model_family = "unknown"
        if "llama" in model_name.lower():
            model_family = "llama"
        elif "gpt" in model_name.lower():
            model_family = "gpt"
        elif "claude" in model_name.lower():
            model_family = "claude"
        elif "gemini" in model_name.lower():
            model_family = "gemini"
        # Add more model families/providers as needed
            
        mlflow.log_param("model_family", model_family)
        mlflow.log_param("model_provider", step_config['model_config']['provider'])
        
    def log_classification_interaction(
        self, 
        solution_name: str, 
        solution_description: str, 
        final_prompt: str, 
        response: str, 
        result: List[str]
        ):
        """
            Log individual classification interaction as trace
            This should be only for manual tracing.    
        """
        
        trace_data = {
            "solution_name": solution_name,
            "solution_description": solution_description,
            "prompt": final_prompt,
            "response": response,
            "result": result,
            "timestamp": datetime.now().isoformat(),
            "trace_id": f"{self.current_run_id}_{len(self.traces)}"
        }
        
        # Store trace locally
        self.traces.append(trace_data)
        
        # Try to use automatic trace logging if available
        
        
    def log_classification_metrics(
        self, 
        metrics: Dict[str, Any]
    ):
        """Log evaluation metrics from MultiLabelEvaluator"""
        # Log main metrics
        mlflow.log_metric("hamming_loss", metrics["hamming_loss"])
        mlflow.log_metric("exact_match_accuracy", metrics["exact_match_accuracy"])
        
        mlflow.log_dict(metrics, "metrics/evaluation_results.json")
        
        # Log classification report metrics
        report = metrics["classification_report"]
        
        # Log macro averages
        if "macro avg" in report:
            mlflow.log_metric("macro_avg/precision", report["macro avg"]["precision"])
            mlflow.log_metric("macro_avg/recall", report["macro avg"]["recall"])
            mlflow.log_metric("macro_avg/f1", report["macro avg"]["f1-score"])

        # Log micro averages
        if "micro avg" in report:
            mlflow.log_metric("micro_avg/precision", report["micro avg"]["precision"])
            mlflow.log_metric("micro_avg/recall", report["micro avg"]["recall"])
            mlflow.log_metric("micro_avg/f1", report["micro avg"]["f1-score"])

        # Log weighted averages
        if "weighted avg" in report:
            mlflow.log_metric("weighted_avg/precision", report["weighted avg"]["precision"])
            mlflow.log_metric("weighted_avg/recall", report["weighted avg"]["recall"])
            mlflow.log_metric("weighted_avg/f1", report["weighted avg"]["f1-score"])

        # Log per-category metrics
        if "categories" in metrics:
            for category in metrics["categories"]:
                if category in report:
                    mlflow.log_metric(f"{category}/precision", report[category]["precision"])
                    mlflow.log_metric(f"{category}/recall", report[category]["recall"])
                    mlflow.log_metric(f"{category}/f1", report[category]["f1-score"])
                    mlflow.log_metric(f"{category}/support", report[category]["support"])
                    
        else:
            logger.warning("No per-category metrics found in classification results.")
            
        # Log format compliance rate
        compliance_rate = metrics['format_compliance']["compliant"] / metrics['format_compliance']["total"] if metrics['format_compliance']["total"] > 0 else 0
        mlflow.log_metric("format_compliance_rate", compliance_rate)
        
        logger.info("Logged Step 3 evaluation metrics to MLflow")
    
    
    def log_possible_stts_metrics(
        self, 
        metrics: Dict[str, Any]
    ):
        """Log evaluation metrics from PossibleSTTsEvaluator (Step 2: STT identification)"""
        
        # Log main overall metrics
        mlflow.log_metric("overall_precision", metrics["overall_precision"])
        mlflow.log_metric("overall_recall", metrics["overall_recall"])
        mlflow.log_metric("overall_f1", metrics["overall_f1"])
        mlflow.log_metric("avg_similarity", metrics["avg_similarity"])
        
        # Log aggregate counts
        mlflow.log_metric("total_gt_stts", metrics["total_gt_stts"])
        mlflow.log_metric("total_pred_stts", metrics["total_pred_stts"])
        mlflow.log_metric("total_matches", metrics["total_matches"])
        mlflow.log_metric("total_false_negatives", metrics["total_fn"])
        mlflow.log_metric("total_false_positives", metrics["total_fp"])
        mlflow.log_metric("num_solutions", metrics["num_solutions"])
        
        # Log similarity configuration as parameters
        mlflow.log_param("similarity_threshold", metrics["similarity_threshold"])
        mlflow.log_param("name_weight", metrics["name_weight"])
        mlflow.log_param("description_weight", metrics["description_weight"])
        
        # Save full results as JSON artifact
        mlflow.log_dict(metrics, "metrics/evaluation_results.json")
        
        # Log per-solution statistics as aggregates
        if "solution_details" in metrics and metrics["solution_details"]:
            solution_precisions = [s["precision"] for s in metrics["solution_details"]]
            solution_recalls = [s["recall"] for s in metrics["solution_details"]]
            solution_f1s = [s["f1"] for s in metrics["solution_details"]]
            solution_similarities = [s["avg_similarity"] for s in metrics["solution_details"] if s["avg_similarity"] > 0]
            
            mlflow.log_metric("avg_solution_precision", np.mean(solution_precisions))
            mlflow.log_metric("avg_solution_recall", np.mean(solution_recalls))
            mlflow.log_metric("avg_solution_f1", np.mean(solution_f1s))
            
            if solution_similarities:
                mlflow.log_metric("avg_solution_similarity", np.mean(solution_similarities))
            
            # Log distribution statistics
            mlflow.log_metric("std_solution_precision", np.std(solution_precisions))
            mlflow.log_metric("std_solution_recall", np.std(solution_recalls))
            mlflow.log_metric("std_solution_f1", np.std(solution_f1s))
        
        # Log format compliance rate
        compliance_rate = metrics['format_compliance']["compliant"] / metrics['format_compliance']["total"] if metrics['format_compliance']["total"] > 0 else 0
        mlflow.log_metric("format_compliance_rate", compliance_rate)

        logger.info("Logged Step 2 evaluation metrics to MLflow")
            
    def log_multiclass_metrics(
        self, 
        metrics: Dict[str, Any]
    ):
        """Log evaluation metrics from MultiClassEvaluator (Step 1: STI vs STT)"""
        # Log main metric
        mlflow.log_metric("accuracy", metrics["accuracy"])
        
        # Save full results as JSON
        mlflow.log_dict(metrics, "metrics/evaluation_results.json")
        
        # Log classification report metrics
        report = metrics["classification_report"]
        
        # Log macro averages
        if "macro avg" in report:
            mlflow.log_metric("macro_avg/precision", report["macro avg"]["precision"])
            mlflow.log_metric("macro_avg/recall", report["macro avg"]["recall"])
            mlflow.log_metric("macro_avg/f1", report["macro avg"]["f1-score"])
        
        # Log weighted averages
        if "weighted avg" in report:
            mlflow.log_metric("weighted_avg/precision", report["weighted avg"]["precision"])
            mlflow.log_metric("weighted_avg/recall", report["weighted avg"]["recall"])
            mlflow.log_metric("weighted_avg/f1", report["weighted avg"]["f1-score"])
        
        # Log per-category metrics
        if "categories" in metrics:
            for category in metrics["categories"]:
                if category in report:
                    mlflow.log_metric(f"{category}/precision", report[category]["precision"])
                    mlflow.log_metric(f"{category}/recall", report[category]["recall"])
                    mlflow.log_metric(f"{category}/f1", report[category]["f1-score"])
                    mlflow.log_metric(f"{category}/support", report[category]["support"])
        else:
            logger.warning("No per-category metrics found in classification results.")
        
        # Log confusion matrix as artifact if available
        if "confusion_matrix" in metrics:
            self._log_confusion_matrix_artifact(metrics)
            
        # Log format compliance rate
        compliance_rate = metrics['format_compliance']["compliant"] / metrics['format_compliance']["total"] if metrics['format_compliance']["total"] > 0 else 0
        mlflow.log_metric("format_compliance_rate", compliance_rate)
        
        logger.info("Logged Step 1 evaluation metrics to MLflow")
    
    def end_run(self):
        """End the current MLflow run"""
        if self.current_run_id:
            # Log final summary
            # mlflow.log_metric("total_traces", len(self.traces))
            mlflow.end_run()
            logger.info(f"Ended MLflow run: {self.current_run_id} with {len(self.traces)} traces")
            self.current_run_id = None
            self.traces = []
    
    def get_run_url(self) -> str:
        """Get the URL to view the current run in MLflow UI"""
        if self.current_run_id:
            return f"{mlflow.get_tracking_uri()}/#/experiments/{mlflow.active_run().info.experiment_id}/runs/{self.current_run_id}"
        return None
    
    def search_runs_by_tag(self, tag_key: str, tag_value: str) -> List[Dict[str, Any]]:
        """
        Search MLflow runs by tag
        
        Args:
            tag_key: The tag key to filter by
            tag_value: The tag value to match
            
        Returns:
            List of runs matching the tag filter
        """
        runs = mlflow.search_runs(
            experiment_names=[self.experiment_name],
            filter_string=f"""
            tags."{tag_key}" = "{tag_value}"
            """
        )
        
        return runs.to_dict(orient="records") # Converts the returned DataFrame to list of dicts
    
    def load_prompt(self, prompt_name: str, version: str = "1", alias: str = "development", version_or_alias: bool = True) -> Tuple[Optional[Any], str]:
        """
        Load a prompt from MLflow Prompt Registry
        
        Args:
            prompt_name: Name of the prompt to load
            version: Version of the prompt (default: "1")
            alias: Alias of the prompt version (default: "development")
            version_or_alias: If True, use version to load prompt; if False, use alias
            
        Returns:
            Tuple containing:
                - prompt: The prompt object, or None if not found
                - uri: The URI used to load the prompt
        """
        if '.md' in prompt_name:
            prompt_name = prompt_name.replace('.md', '')
        elif 'txt' in prompt_name:
            prompt_name = prompt_name.replace('.txt', '')
            
        uri = ''
        try:
            if version_or_alias:
                uri = f"prompts:/{prompt_name}/{version}"
                prompt = mlflow.genai.load_prompt(name_or_uri=uri)
                logger.info(f"Loaded prompt '{prompt_name}' with version '{version}'")
            else:
                uri = f"prompts:/{prompt_name}@{alias}"
                prompt = mlflow.genai.load_prompt(name_or_uri=uri)
                logger.info(f"Loaded prompt '{prompt_name}' with alias '{alias}'")
            return prompt, uri
        
        except mlflow.exceptions.MlflowException:
            if version_or_alias:
                logger.warning(f"Prompt '{prompt_name}' with version '{version}' not found in registry")
            else:
                logger.warning(f"Prompt '{prompt_name}' with alias '{alias}' not found in registry")
            return None, uri
        
    def check_if_prompt_exists(self, prompt_name: str, version: str = "1.0.0", alias: str = "development", version_or_alias: bool = True) -> Tuple[str, str]:
        """
        Check if a prompt exists in MLflow Prompt Registry
        
        Args:
            prompt_name: Name of the prompt to check
            version: Version of the prompt (default: "1.0.0")
            alias: Alias of the prompt version (default: "development")
            version_or_alias: If True, use version to check; if False, use alias
            
        Returns:
            Tuple containing:
                - template: The prompt template content (str)
                - uri: The URI of the prompt (str)
        """
        prompt_name = prompt_name.replace('.md', '').replace('.txt', '')
        
        prompt, uri = None, ""
        
        if not version_or_alias: # Search for alias
            prompt, uri = self.load_prompt(
                prompt_name=prompt_name,
                version=version,
                alias=alias,
                version_or_alias=version_or_alias
            )
        else:
            latest_prompt = mlflow.genai.load_prompt(name_or_uri=f"prompts:/{prompt_name}@latest")
            is_version_unique = False
            
            """
            Searching for "@latest" retrieves the most recent version. Then, we iterate over all the MLflow prompt versions (e.g. 1, 2, 3, 4, etc.) to check which one has version x.x.x.
            """
            for i in range(1, int(latest_prompt._version) + 1):
                i_prompt, i_uri = self.load_prompt(
                    prompt_name=prompt_name,
                    version=str(i),
                    version_or_alias=True
                )
                
                if i_prompt and i_prompt.tags['version'] == version and is_version_unique:
                    # It means that there are at least two prompts with the same version
                    raise ValueError(f"⚠️ Multiple prompts found with the same version: {prompt_name} (version: {version})")
                elif i_prompt and i_prompt.tags['version'] == version:
                    prompt, uri, is_version_unique = i_prompt, i_uri, True
        
        return prompt, uri
    
    
    def log_artifact(self, content, artifact_path: str = None, artifact_name: str = None):
        """
        Log prompt content as an artifact in MLflow
        
        Args:
            prompt_content: The prompt template content (string)
            artifact_path: Path where to store the artifact in MLflow (e.g., "prompts/identifier")
            artifact_name: Name of the artifact file (e.g., "step_2_prompt.txt"). If None, uses random name.
        """
        try:
            if content is None:
                logger.warning("Prompt content is None, skipping artifact logging")
                return
            
            # Create temporary file to store the prompt content
            import tempfile
            import os
            import csv
            import pandas as pd
            
            # Determine prefix and suffix from artifact_name
            if artifact_name:
                if '.txt' in artifact_name:
                    prefix = artifact_name.replace('.txt', '') + "_"
                    suffix = '.txt'
                elif '.md' in artifact_name:
                    prefix = artifact_name.replace('.md', '') + "_"
                    suffix = '.md'
                elif '.csv' in artifact_name:
                    prefix = artifact_name.replace('.csv', '') + "_"
                    suffix = '.csv'
                elif '.yaml' in artifact_name:
                    prefix = artifact_name.replace('.yaml', '') + "_"
                    suffix = '.yaml'
                else:
                    prefix = artifact_name
                    suffix = '.txt'
            else:
                prefix = 'prompt_'
                suffix = '.md'
                
            # Handle CSV files differently
            if type(content) == dict and artifact_path and artifact_name:
                # logger.info(f"Artifact to be logged is a dict'")
                mlflow.log_dict(content, f"{artifact_path}/{artifact_name}")
                logger.info(f"Logged dict artifact to '{artifact_path}'")
                return
            if suffix == '.csv':
                with tempfile.NamedTemporaryFile(mode='w', suffix=suffix, prefix=prefix, delete=False, encoding='utf-8', newline='') as tmp_file:
                    if isinstance(content, pd.DataFrame):
                        # If DataFrame, use pandas to_csv
                        content.to_csv(tmp_file, index=False)
                    elif isinstance(content, str):
                        # If string, write directly
                        tmp_file.write(content)
                    elif isinstance(content, (list, dict)):
                        # If list of dicts or dict, use csv.DictWriter
                        csv_writer = csv.DictWriter(tmp_file, fieldnames=content[0].keys() if isinstance(content, list) else content.keys())
                        csv_writer.writeheader()
                        if isinstance(content, list):
                            csv_writer.writerows(content)
                        else:
                            csv_writer.writerow(content)
                    else:
                        raise ValueError(f"Unsupported content type for CSV: {type(content)}")
                    tmp_file_path = tmp_file.name
            else:
                with tempfile.NamedTemporaryFile(mode='w', suffix=suffix, prefix=prefix, delete=False, encoding='utf-8') as tmp_file:
                    # Write the prompt content directly
                    content = content.template if hasattr(content, 'template') else str(content)
                    tmp_file.write(content)
                    tmp_file_path = tmp_file.name
            
            logger.info(f"Logging artifact with suffix {suffix} to path '{artifact_path}'")
            mlflow.log_artifact(tmp_file_path, artifact_path=artifact_path)
            
            # Clean up temporary file
            os.remove(tmp_file_path)
            
            logger.info(f"Logged prompt artifact to '{artifact_path}'")
            
        except Exception as e:
            logger.error(f"Failed to log artifact to '{artifact_path}': {e}")
            raise
        
    def log_param(self, param, value):
        """Log a parameter to the current MLflow run"""
        mlflow.log_param(param, value)
        
    def set_tag(self, tag, value):
        """Set a tag for the current MLflow run"""
        mlflow.set_tag(tag, value)
        
    def set_experiment(self):
        """Set the MLflow experiment (creates if not exists)"""
        mlflow.set_experiment(self.experiment_name)
        
    def set_active_run(self, run_id: str):
        """Set the active MLflow run by ID"""
        mlflow.start_run(run_id=run_id)
        
    def set_trace_tag(self, trace_id, key, value):
        """Set the tag to the specific trace"""
        mlflow.set_trace_tag(trace_id=trace_id, key=key, value=value)
        
    def list_artifacts(self, run_id: str, path: str = "") -> list[mlflow.entities.FileInfo]:
        """List artifacts in the current MLflow run at the specified path"""
        return mlflow.artifacts.list_artifacts(run_id=run_id, artifact_path=path)
    
    def download_artifacts(self, run_id: str, artifact_path: str, dst_path: str) -> str:
        """Download artifacts from the current MLflow run to the specified local path"""
        return mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path=artifact_path, dst_path=dst_path)