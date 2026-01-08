from functools import lru_cache
from pathlib import Path
import os
from typing import Optional, Dict, Any, Tuple
import yaml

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
        
    def get_step_config(self, step_num: str) -> Dict[str, Any]:
        """Get configuration for a specific step"""
        steps = self.config.get('steps', {})
        if step_num not in steps:
            raise ValueError(f"Step '{step_num}' not found in API configuration")
        return steps[step_num]
    
    def get_model_step_config(self, step_num: str) -> Dict[str, Any]:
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
        
        return result

# Global prompt loader instance
_prompt_loader: Optional[MLflowPromptLoader] = None

def get_prompt_loader() -> MLflowPromptLoader:
    """Get the global prompt loader instance"""
    global _prompt_loader
    if _prompt_loader is None:
        _prompt_loader = MLflowPromptLoader(get_settings())
    return _prompt_loader
