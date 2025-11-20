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
        
        # logger.info(f"Started MLflow run: {run_name} (ID: {self.current_run_id})")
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
        
    
    def log_model_config(
        self, 
        model_name: str, 
        identifier_prompt_uri: str,
        classifier_prompt_uri: str,
        identifier_prompt_version: str,
        classifier_prompt_version: str,
        temperature: float=0.1,
        system_prompt: str=None, 
        model_size: str='small'
    ):
        """
        Log model configuration with enhanced tagging
        
        Args:
            - model_size: it can be `tiny`, `small`, `medium`, `large`
        """
        mlflow.log_param("model_name", model_name)
        mlflow.log_param("temperature", temperature)
        mlflow.log_param("model_size", model_size)
        mlflow.log_param("identifier_prompt_uri", identifier_prompt_uri)
        mlflow.log_param("classifier_prompt_uri", classifier_prompt_uri)
        mlflow.log_param("identifier_prompt_version", identifier_prompt_version)
        mlflow.log_param("classifier_prompt_version", classifier_prompt_version)
        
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
    
    def load_prompt(self, prompt_name: str, version: str = "1", alias: str = "development", version_or_alias: bool = True) -> Optional[str]:
        """
        Load a prompt from MLflow Prompt Registry
        
        Args:
            prompt_name: Name of the prompt to load
            version: Version of the prompt (default: "1")
            alias: Alias of the prompt version (default: "development")
            version_or_alias: If True, use version to load prompt; if False, use alias
            
        Returns:
            The prompt template as string, or None if not found
            The URI used to load the prompt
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
        
    def check_if_prompt_exists(self, prompt_name: str, version: str = "1.0.0", alias: str = "development", version_or_alias: bool = True) -> bool:
        """
        Check if a prompt exists in MLflow Prompt Registry
        
        Args:
            prompt_name: Name of the prompt to check
            version: Version of the prompt (default: "1")
            alias: Alias of the prompt version (default: "development")
            version_or_alias: If True, use version to check; if False, use alias
            
        Returns:
            True if the prompt exists, False otherwise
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
                
                if i_prompt.tags['version'] == version and is_version_unique:
                    # It means that there are at least two prompts with the same version
                    raise ValueError(f"⚠️ Multiple prompts found with the same version: {prompt_name} (version: {version})")
                elif i_prompt.tags['version'] == version:
                    prompt, uri, is_version_unique = i_prompt, i_uri, True
        
        return prompt.template, uri
    
    
    def log_artifact(self, prompt_content: str, artifact_path: str = None, artifact_name: str = None):
        """
        Log prompt content as an artifact in MLflow
        
        Args:
            prompt_content: The prompt template content (string)
            artifact_path: Path where to store the artifact in MLflow (e.g., "prompts/identifier")
            artifact_name: Name of the artifact file (e.g., "identifier_prompt.txt"). If None, uses random name.
        """
        try:
            if prompt_content is None:
                logger.warning("Prompt content is None, skipping artifact logging")
                return
            
            # Create temporary file to store the prompt content
            import tempfile
            import os
            
            # Determine prefix and suffix from artifact_name
            if artifact_name:
                if '.txt' in artifact_name:
                    prefix = artifact_name.replace('.txt', '') + "_"
                    suffix = '.txt'
                elif '.md' in artifact_name:
                    prefix = artifact_name.replace('.md', '') + "_"
                    suffix = '.md'
                else:
                    prefix = artifact_name
                    suffix = '.txt'
            else:
                prefix = 'prompt_'
                suffix = '.md'
            
            with tempfile.NamedTemporaryFile(mode='w', suffix=suffix, prefix=prefix, delete=False) as tmp_file:
                # Write the prompt content directly
                content = prompt_content.template if hasattr(prompt_content, 'template') else str(prompt_content)
                tmp_file.write(content)
                tmp_file_path = tmp_file.name
            
            # Log the temporary file as an artifact
            mlflow.log_artifact(tmp_file_path, artifact_path=artifact_path)
            
            # Clean up temporary file
            os.remove(tmp_file_path)
            
            logger.info(f"Logged prompt artifact to '{artifact_path}'")
            
        except Exception as e:
            logger.error(f"Failed to log artifact to '{artifact_path}': {e}")
            raise
        