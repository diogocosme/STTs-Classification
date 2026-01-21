from functools import lru_cache
from pathlib import Path
import os
from typing import Optional, Dict, Any, Tuple
import yaml
from datetime import datetime
import re
import tempfile
import logging


logger = logging.getLogger(__name__)

# Add project root to path
import sys
project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root / "src"))

from utils.model import Model, OpenRouterModel
from utils import MLflowTracker
from utils.check_fields import (
    check_mlflow_tracking_uri, 
    check_if_prompts_exist, 
    check_api_config_fields
)

class Settings:
    """Application settings loaded from environment"""
    def __init__(self):
        self.tracking_uri: str = check_mlflow_tracking_uri()
        # Load API config
        self.config_path: Path = project_root / "configs" / "api" / "api_config.yaml"
        self.config: Dict[str, Any] = self._load_config()
        check_api_config_fields(self.config)
        
    def _load_config(self) -> Dict[str, Any]:
        """Load the API configuration file"""
        if not self.config_path.exists():
            raise FileNotFoundError(f"API config not found: {self.config_path}")
        
        with open(self.config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
        
    def get_step_config(self, step_num: str) -> dict[str, Any]:
        """Get configuration for a specific step"""
        steps = self.config.get('steps', {})
        if step_num not in steps:
            raise ValueError(f"Step '{step_num}' not found in API configuration")
        
        if '2' in step_num:
            steps[step_num].update(self.config.get('metrics', {}))
        return steps[step_num]
    
    def get_model_step_config(self, step_num: str) -> dict[str, Any]:
        """Get configuration for a specific step"""
        step = self.get_step_config(step_num)
        return step['model_config']
    
    def get_experiment_name(self, step_num: str) -> str:
        """Get MLflow experiment name for a step"""
        steps = self.config.get('steps', {})
        if step_num in steps:
            return steps[step_num].get('experiment', f"STT_Classification_{step_num}_Deployment")
        return "STT_Classification_Deployment"


@lru_cache()
def get_settings() -> Settings:
    """Cached settings instance"""
    return Settings()

class MLflowPromptLoader:
    """Handles loading prompts from MLflow Prompt Registry"""
    
    def __init__(self, settings: Settings):
        self.settings = settings
        self._mlflow_trackers: Dict[str, MLflowTracker] = {}
        self._loaded_prompts: Dict[str, Dict[str, Any]] = {}
        self._loaded_models: Dict[str, Model] = {}
        self._current_config_artifact: Dict[str, str] = {}
        
    def _values_equal(self, val1: Any, val2: Any) -> bool:
        """
        Compare two values with type coercion for common YAML issues.
        """
        # Handle None/null
        if val1 is None and val2 is None:
            return True
        if val1 is None or val2 is None:
            return False
        
        # Handle numeric comparisons (int vs float, string numbers)
        if isinstance(val1, (int, float)) and isinstance(val2, (int, float)):
            return float(val1) == float(val2)
        
        # Handle string-to-number comparisons
        if isinstance(val1, str) and isinstance(val2, (int, float)):
            try:
                return float(val1) == float(val2)
            except ValueError:
                return False
        if isinstance(val2, str) and isinstance(val1, (int, float)):
            try:
                return float(val1) == float(val2)
            except ValueError:
                return False
        
        # Handle boolean vs string comparisons
        if isinstance(val1, bool) and isinstance(val2, str):
            return str(val1).lower() == val2.lower()
        if isinstance(val2, bool) and isinstance(val1, str):
            return str(val2).lower() == val1.lower()
        
        # Handle list comparisons
        if isinstance(val1, list) and isinstance(val2, list):
            if len(val1) != len(val2):
                return False
            return all(self._values_equal(v1, v2) for v1, v2 in zip(val1, val2))
        
        # Default comparison
        return val1 == val2
    
    def _compare_configs(
        self, 
        local: Dict[str, Any], 
        remote: Dict[str, Any], 
        path: str = ""
    ) -> Dict[str, Any]:
        """
        Recursively compare two config dictionaries.
        
        Returns:
            Dict with differences in format:
            {'path.to.key': {'local': value1, 'remote': value2}}
        """
        differences = {}
        
        all_keys = set(local.keys()) | set(remote.keys())
        
        for key in all_keys:
            current_path = f"{path}.{key}" if path else key
            
            local_value = local.get(key)
            remote_value = remote.get(key)
            
            if key not in local:
                differences[current_path] = {'local': None, 'remote': remote_value}
            elif key not in remote:
                differences[current_path] = {'local': local_value, 'remote': None}
            elif isinstance(local_value, dict) and isinstance(remote_value, dict):
                nested_diff = self._compare_configs(local_value, remote_value, current_path)
                differences.update(nested_diff)
            elif not self._values_equal(local_value, remote_value):
                differences[current_path] = {'local': local_value, 'remote': remote_value}
        
        return differences
        
    def check_config_artifact_sync(self, step_num: str, step_config: dict) -> Dict[str, Any]:
        """
        Check artifacts in the active MLflow run, find the most recent one by timestamp,
        and compare its content with the local config.
        
        Args:
            step_num: The step number to check artifacts for
            
        Returns:
            Dict with keys:
                - 'in_sync': bool indicating if configs match
                - 'most_recent_artifact': name of the most recent artifact
                - 'artifact_timestamp': datetime of the most recent artifact
                - 'differences': dict of differences if not in sync (empty if in sync)
        """
        def _error_dict(message: str) -> Dict[str, Any]:
            return {
                'in_sync': False,
                'most_recent_artifact': None,
                'artifact_timestamp': None,
                'differences': {'error': message}
            }
        
        import mlflow
        
        tracker = self.get_tracker(step_num)
        
        # Get the active run
        active_run = mlflow.active_run()
        if active_run is None:
            return _error_dict('No active MLflow run')
        
        run_id = active_run.info.run_id
        # artifact_uri = active_run.info.artifact_uri
        
        try:
            artifacts = tracker.list_artifacts(run_id, path="configs")
        except Exception as e:
            return _error_dict(f'Failed to list artifacts: {str(e)}')
        
        if not artifacts:
            return _error_dict('No artifacts found in configs/ folder')
        
        # Parse timestamps from artifact names (format: name_timestamp.ext)
        timestamp_pattern = re.compile(r'(.+)_(\d{8}_\d{6})(\.\w+)?$')
        
        artifacts_with_timestamps = []
        for artifact in artifacts:
            filename = Path(artifact.path).stem  # Get filename without extension
            ext = Path(artifact.path).suffix
            
            match = timestamp_pattern.match(filename + ext)
            if match:
                name = match.group(1)
                timestamp_str = match.group(2)
                try:
                    timestamp = datetime.strptime(timestamp_str, '%Y%m%d_%H%M%S')
                    artifacts_with_timestamps.append({
                        'path': artifact.path,
                        'name': name,
                        'timestamp': timestamp,
                        'is_dir': artifact.is_dir
                    })
                except ValueError:
                    continue
        
        if not artifacts_with_timestamps:
            return _error_dict('No artifacts with valid timestamps found in configs/ folder')
        
        # Find the most recent artifact
        most_recent = max(artifacts_with_timestamps, key=lambda x: x['timestamp'])
        
        # Download and load the most recent artifact
        with tempfile.TemporaryDirectory() as tmpdir:
            
            artifact_path = tracker.download_artifacts(
                run_id, 
                most_recent['path'], 
                tmpdir
            )
            
            with open(artifact_path, 'r', encoding='utf-8') as f:
                artifact_content = yaml.safe_load(f)
        
        # Compare with local config
        differences = self._compare_configs(step_config, artifact_content)
        
        return {
            'in_sync': len(differences) == 0,
            'most_recent_artifact': most_recent['path'],
            'artifact_timestamp': most_recent['timestamp'],
            'differences': differences
        }
        
    def get_tracker(self, step_num: str) -> MLflowTracker:
        """Get or create MLflow tracker for a step"""
        if step_num not in self._mlflow_trackers:
            experiment_name = self.settings.get_experiment_name(step_num)
            self._mlflow_trackers[step_num] = MLflowTracker(
                experiment_name=experiment_name,
                tags={'api_mode': 'true'},
                tracking_uri=self.settings.tracking_uri
            )
        return self._mlflow_trackers[step_num]
    
    def get_model(self, step_num: str) -> Tuple[str, Model]:
        """Get an initialized model instance"""
        model_config = self.settings.get_model_step_config(step_num)
        if step_num not in self._loaded_models:
            provider = model_config.get('provider', 'openrouter').lower()
        
            if provider != 'openrouter':
                raise ValueError(f"Unsupported model provider: {provider}")
            
            self._loaded_models[step_num] = OpenRouterModel(
                model_name=model_config['name'],
                temperature=float(model_config.get('parameters', {}).get('temperature', 0.0))
            )
        return model_config['name'], self._loaded_models[step_num] 
    
    def set_trace_tags(self, step_num: str, trace_id: str, success: bool) -> None:
        """Set tags on a trace including the config artifact name"""
        tracker = self.get_tracker(step_num)
        tracker.set_trace_tag(trace_id, "success", str(success))
        
        config_artifact = self._current_config_artifact.get(step_num)
        if config_artifact:
            tracker.set_trace_tag(trace_id, "config_artifact", config_artifact)
    

    def load_prompts_for_step(self, step_num: str) -> Dict[str, Any]:
        """
        Load prompts from MLflow registry for a specific step.
        Returns dict with 'prompt', 'prompt_uri', and optionally 'system_prompt', 'system_prompt_uri'
        """
        # Check cache first
        if step_num in self._loaded_prompts:
            return self._loaded_prompts[step_num]
        
        step_config = self.settings.get_step_config(step_num)
        tracker = self.get_tracker(step_num)
        
        # Use the same check function as run_configuration.py
        prompt, prompt_uri, system_prompt, system_prompt_uri = check_if_prompts_exist(
            tracker, step_config
        )
        
        result = {
            'prompt': prompt,
            'prompt_uri': prompt_uri,
            'output_format': step_config.get('output_format', 'json')
        }
        
        if step_num == 'step_3' and system_prompt:
            result['system_prompt'] = system_prompt
            result['system_prompt_uri'] = system_prompt_uri
        
        # Cache the result
        self._loaded_prompts[step_num] = result
        
        # Set the respective MLflow experiment active
        tracker.set_experiment()
        
        tracker.start_run(step_config, tags={}, include_timestamp=False)
        
        comparison = self.check_config_artifact_sync(step_num, step_config)
        
        if not comparison['in_sync']:
            print(f"Local config for step '{step_num}' is NOT in sync with the most recent artifact.")
            print("Differences found:", comparison['differences'])
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            artifact_name = f"api_config_{timestamp}.yaml"
            tracker.log_artifact(step_config, artifact_path = "configs/", artifact_name=artifact_name)
            self._current_config_artifact[step_num] = artifact_name
        else:
            print(f"Local config for step '{step_num}' is in sync with the most recent artifact.")
            self._current_config_artifact[step_num] = Path(comparison['most_recent_artifact']).name
        
        return result

# Global prompt loader instance
_prompt_loader: Optional[MLflowPromptLoader] = None

def get_prompt_loader() -> MLflowPromptLoader:
    """Get the global prompt loader instance"""
    global _prompt_loader
    if _prompt_loader is None:
        _prompt_loader = MLflowPromptLoader(get_settings())
    return _prompt_loader
