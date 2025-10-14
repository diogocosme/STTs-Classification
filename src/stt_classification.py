import yaml
import json
from model import Model

class STTClassification:
    
    def __init__(self, model: Model):
        self.model = model
        self.config_data = yaml.load(open("config.yaml"), Loader=yaml.SafeLoader)
        # Initialize your model here (e.g., load a pre-trained model)
        
    def _extract_output(self, response: str) -> str:
        # Extract the relevant output from the model's response
        return json.loads(response)
        
    def classify(self, description: str) -> str:
        
        # 1. Create a new conversation with the LM
        self.model.new_conversation()
        
        # 2. Send the system prompt to the LM
        self.model.system_prompt(open(f"{self.config_data['system_prompt_path']}", "r").read())
        
        # 3. Classify the description using the model and return the classification
        response = self.model.send_prompt(description)
        
        # 4. Retrieve and return the classification result
        return self._extract_output(response)
    
    