import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
import json
import hashlib
from pathlib import Path
from typing import Dict, Any, Optional, List
import logging
from datetime import datetime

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
        
    def start_run(self, model_name: Optional[str], tags: Optional[Dict[str, str]]) -> str:
        """Start a new MLflow run"""
        if not model_name:
            raise ValueError("Model name must be provided to start a run.")
        
        run_name = f"{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        run = mlflow.start_run(run_name=run_name, tags=tags)
        self.current_run_id = run.info.run_id
        self.traces = [] # Reset traces for new run
        
        logger.info(f"Started MLflow run: {run_name} (ID: {self.current_run_id})")
        return self.current_run_id
    
    def register_system_prompt(self, system_prompt: str, prompt_name: str = "stt_classification_system_prompt", 
                              commit_message: str = None) -> str:
        """Register system prompt in MLflow Prompt Registry"""
        if commit_message is None:
            commit_message = f"System prompt for STT classification - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
        
        try:
            _ = mlflow.genai.load_prompt(name_or_uri=f"prompts:/{prompt_name}@development")
            logger.info(f"Prompt \"{prompt_name}\" is already registered.")
        except mlflow.exceptions.MlflowException:
            try:
                prompt_version = mlflow.genai.register_prompt(
                    name=prompt_name,
                    template=system_prompt,
                    commit_message=commit_message,
                    tags={
                        "prompt_type": "system",
                        "use_case": "stt_classification",
                        "created_at": datetime.now().isoformat()
                    }
                )
                
                # Log the prompt version used in this run
                mlflow.log_param("system_prompt_name", prompt_name)
                mlflow.log_param("system_prompt_version", prompt_version.version)
                
                alias = "development"
                mlflow.genai.set_prompt_alias(name=prompt_name, version=prompt_version.version, alias=alias)
                
                logger.info(f"Registered system prompt '{prompt_name}' version {prompt_version.version}")
                return f"{prompt_name}:{prompt_version.version} ({alias})"

            except Exception as e:
                raise RuntimeError(f"Failed to register system prompt: {e}.")
       
            
    def register_prompt_template(self, template: str, template_name: str = "stt_classification_template",
                                commit_message: str = None) -> str:
        """Register prompt template in MLflow Prompt Registry"""
        if commit_message is None:
            commit_message = f"Classification template - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
        
        try:
            _ = mlflow.genai.load_prompt(name_or_uri=f"prompts:/{template_name}@development")
            logger.info(f"Prompt \"{template_name}\" is already registered.")
        except mlflow.exceptions.MlflowException:
            try:
                prompt_version = mlflow.genai.register_prompt(
                    name=template_name,
                    template=template,
                    commit_message=commit_message,
                    tags={
                        "prompt_type": "template",
                        "use_case": "stt_classification",
                        "created_at": datetime.now().isoformat()
                    }
                )
                
                # Log the template version used in this run
                mlflow.log_param("template_name", template_name)
                mlflow.log_param("template_version", prompt_version.version)
                
                alias = "development"
                mlflow.genai.set_prompt_alias(name=template_name, version=prompt_version.version, alias=alias)
                
                logger.info(f"Registered template '{template_name}' version {prompt_version.version}")
                return f"{template_name}:{prompt_version.version} ({alias})"
                
            except Exception as e:
                raise RuntimeError(f"Failed to register template prompt: {e}.")
        
    
    def log_model_config(self, model_name: str, temperature: float, system_prompt: str, model_size: str):
        """
        Log model configuration with enhanced tagging
        
        Args:
            - model_size: it can be `tiny`, `small`, `medium`, `large`
        """
        mlflow.log_param("model_name", model_name)
        mlflow.log_param("temperature", temperature)
        mlflow.log_param("model_size", model_size)
        
        # Extract model provider and family
        model_family, model_provider = "unknown", "unknown"
        if "llama" in model_name.lower():
            model_family, model_provider = "llama", "meta"
        elif "gpt" in model_name.lower():
            model_family, model_provider = "gpt", "openai"
        elif "claude" in model_name.lower():
            model_family, model_provider = "claude", "anthropic"
        elif "gemini" in model_name.lower():
            model_family, model_provider = "gemini", "google"
        # Add more model families/providers as needed
        
        mlflow.log_param("model_family", model_family)
        mlflow.log_param("model_provider", model_provider)
        
        # Register system prompt if provided
        if system_prompt:
            self.register_system_prompt(system_prompt)
        
    def log_classification_interaction(self, solution_name: str, solution_description: str, 
                                     final_prompt: str, response: str, result: List[str]):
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
        
        
    def log_evaluation_metrics(self, evaluation_results: Dict[str, Any]):
        """Log evaluation metrics from MultiLabelEvaluator"""
        # Log main metrics
        mlflow.log_metric("hamming_loss", evaluation_results["hamming_loss"])
        mlflow.log_metric("exact_match_accuracy", evaluation_results["exact_match_accuracy"])
        
        # Log classification report metrics
        report = evaluation_results["classification_report"]
        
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
        if "categories" in evaluation_results:
            for category in evaluation_results["categories"]:
                if category in report:
                    mlflow.log_metric(f"{category}/precision", report[category]["precision"])
                    mlflow.log_metric(f"{category}/recall", report[category]["recall"])
                    mlflow.log_metric(f"{category}/f1", report[category]["f1-score"])
                    mlflow.log_metric(f"{category}/support", report[category]["support"])
        else:
            logger.warning("No per-category metrics found in evaluation results.")
            
    
    # def log_dataset_info(self, ground_truth_path: str, num_samples: int, dvc_data_url: str, dvc_data_version: str):
    #     """
    #         Log dataset information
    #         Args:   
    #         - dvc_data_url: URL to the Data Version Control (DVC) remote storage
    #         - dvc_data_version: Version of the data in DVC
    #     """
    #     mlflow.log_param("ground_truth_path", ground_truth_path)
    #     mlflow.log_param("num_samples", num_samples)
    #     mlflow.log_param("dvc_data_url", dvc_data_url)
    #     mlflow.log_param("dvc_data_version", dvc_data_version)
        
    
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