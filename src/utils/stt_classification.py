import yaml
import json
import logging
from pathlib import Path
from .model import Model
# from .mlflow_tracker import MLflowTracker
import re

logger = logging.getLogger(__name__)

class STTClassification:
    
    def __init__(self, model: Model, system_prompt, prompt_template):
        self.model = model
        self.system_prompt = system_prompt
        self.prompt_template = prompt_template

        
    def _build_classification_prompt(self, solution_name: str, solution_description: str) -> str:
        """Build the final prompt by replacing placeholders in the template"""
        prompt = self.prompt_template.format(
            solution_name=solution_name, 
            solution_description=solution_description
        )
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
        
    def classify(self, solution_name: str, solution_description: str, id: int) -> str:
        """Classify a Smart Tourism Tool"""
        try:
            # 1. Set the system prompt
            self.model.set_system_prompt(self.system_prompt)
            
            # 2. Build the classification prompt
            classification_prompt = self._build_classification_prompt(solution_name, solution_description)
            
            # 3. Send the prompt and get response
            response = self.model.send_prompt(classification_prompt, str(id))
            
            # 4. Extract and return the classification result
            result = self._extract_output(response)
            
            # # 5. Log interaction to MLflow
            # if self.mlflow_tracker:
            #     self.mlflow_tracker.log_classification_interaction(
            #         solution_name, 
            #         solution_description, 
            #         classification_prompt, 
            #         response, 
            #         result
            #     )
                
            logger.info(f"Classification completed for: {solution_name}")
            
            return result
            
        except Exception as e:
            logger.error(f"Classification failed for {solution_name}: {e}")
            raise RuntimeError(f"Classification failed: {e}")
    
    