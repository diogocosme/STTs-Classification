import yaml
import json
import logging
from pathlib import Path
from .model import Model
from .mlflow_tracker import MLflowTracker
import re


logger = logging.getLogger(__name__)

class STTClassification:
    
    def __init__(self, model: Model, mlflow_tracker: MLflowTracker = None):
        self.model = model
        self.mlflow_tracker = mlflow_tracker
        self._load_config()
        self._load_prompts()
        
        # Log prompts to MLflow if tracker is available
        if self.mlflow_tracker:
            self.mlflow_tracker.log_model_config(
                model.model_name, 
                model.temperature, 
                self.system_prompt
            )
            self.mlflow_tracker.log_prompt_template(self.prompt_template) # TODO: This needs to be checked
        
    def _load_config(self):
        """Load configuration from config.yaml"""
        project_root = Path(__file__).parent.parent
        config_path = project_root / "config.yaml"
        
        try:
            if not config_path.exists():
                raise FileNotFoundError(f"Configuration file '{config_path}' not found.")
            
            with config_path.open("r", encoding="utf-8") as f:
                self.config_data = yaml.safe_load(f)
                logger.info("Configuration loaded successfully.")
                
        except yaml.YAMLError as e:
            raise ValueError(f"Error parsing 'config.yaml': {e}")
        
        # Validate configuration structure
        if not isinstance(self.config_data, dict):
            raise ValueError("Configuration file must contain a valid YAML dictionary")
        
        if 'classification' not in self.config_data:
            raise KeyError("'classification' section is missing in config.yaml.")
        
    def _load_prompts(self):
        """Load system prompt and template from files"""
        classification_config = self.config_data['classification']
        project_root = Path(__file__).parent.parent 
        
        # Load system prompt
        system_prompt_path = classification_config.get('system_prompt_path')
        if not system_prompt_path:
            raise KeyError("'system_prompt_path' is missing in classification config.")
        
        system_prompt_path = project_root / system_prompt_path
        
        try:
            with system_prompt_path.open("r", encoding="utf-8") as f:
                self.system_prompt = f.read()
                logger.info("System prompt loaded successfully.")
        except FileNotFoundError:
            raise FileNotFoundError(f"System prompt file not found at: {system_prompt_path}")
        
        # Load prompt template
        template_path = project_root / classification_config.get('prompt_template_path')
        
        if not template_path:
            raise KeyError("'prompt_template_path' is missing in classification config.")
        
        template_path = Path(template_path)
        try:
            with template_path.open("r", encoding="utf-8") as f:
                self.prompt_template = f.read()
                logger.info("Prompt template loaded successfully.")
        except FileNotFoundError:
            raise FileNotFoundError(f"Prompt template file not found at: {template_path}")
        
    def _build_classification_prompt(self, solution_name: str, solution_description: str) -> str:
        """Build the final prompt by replacing placeholders in the template"""
        prompt = self.prompt_template.replace("{{solution_name}}", solution_name)
        prompt = prompt.replace("{{solution_description}}", solution_description)
        
        return prompt
        
    def _extract_output(self, response: str) -> str:
        """Extract the relevant output from the model's response"""
        try:
            # Try to find JSON in the response
            json_match = re.search(r'\[.*?\]', response, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
            else:
                logger.warning("No JSON array found in response, returning raw response")
                return {"categories": [], "raw_response": response}
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse JSON from response: {e}")
            return {"categories": [], "raw_response": response, "error": str(e)}
        
    def classify(self, solution_name: str, solution_description: str) -> str:
        """Classify a Smart Tourism Tool"""
        try:
            # 1. Set the system prompt
            self.model.set_system_prompt(self.system_prompt)
            
            # 2. Build the classification prompt
            classification_prompt = self._build_classification_prompt(solution_name, solution_description)
            
            # 3. Send the prompt and get response
            response = self.model.send_prompt(classification_prompt)
            
            # 4. Extract and return the classification result
            result = self._extract_output(response)
            
            # 5. Log interaction to MLflow
            if self.mlflow_tracker:
                self.mlflow_tracker.log_classification_interaction(
                    solution_name, 
                    solution_description, 
                    classification_prompt, 
                    response, 
                    result
                )
                
            logger.info(f"Classification completed for: {solution_name}")
            
            return result
            
        except Exception as e:
            logger.error(f"Classification failed for {solution_name}: {e}")
            raise RuntimeError(f"Classification failed: {e}")
    
    