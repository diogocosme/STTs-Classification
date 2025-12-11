import yaml
import json
import logging
from pathlib import Path
from .model import Model
# from .mlflow_tracker import MLflowTracker
import re
import mlflow
from enum import Enum
from mlflow.entities.model_registry import PromptVersion

logger = logging.getLogger(__name__)

class OutputFormat(Enum):
    JSON_ARRAY = "Array in JSON format"
    VSC = "Values separated by commas"
    TOON = "Token-Oriented Object Notation"
    

class STTClassification:
    
    def __init__(
        self, model: Model, 
        identifier_prompt: PromptVersion, 
        classifier_prompt: PromptVersion, 
        system_prompt: PromptVersion
    ):
        self.model = model
        self.identifier_prompt = identifier_prompt
        self.classifier_prompt = classifier_prompt
        self.system_prompt = system_prompt
        
    def _build_prompt(self, prompt, solution_name: str, solution_description: str) -> str:
        """Build the final prompt by replacing placeholders in the template"""
        prompt = prompt.format(
            solution_name=solution_name, 
            solution_description=solution_description
        )
        return prompt
    
    def _parse_json_array(self, response: str) -> dict:
        """Parse JSON array format"""
        json_match = re.search(r'\[.*?\]', response, re.DOTALL)
        if json_match:
            return {"categories": json.loads(json_match.group())}
        else:
            logger.warning("No JSON array found in response")
            return {"categories": [], 'error': 'No JSON array found'}

    def _parse_comma_separated(self, response: str) -> dict:
        """Parse comma-separated values format"""
        categories = [cat.strip() for cat in response.split(",") if cat.strip()]
        return {"categories": categories}

    def _parse_toon(self, response: str) -> dict:
        """Parse Token-Oriented Object Notation format"""
        try:
            lines = response.strip().splitlines()
            if not lines:
                logger.warning("Empty TOON response")
                return {"categories": [], 'error': 'Empty TOON response'}
            
            # Parse header: products[3]{id,name,price}:
            header = lines[0].rstrip(':')
            header_match = re.match(r'(\w+)\[(\d+)\]\{(.*?)\}', header)
            
            if not header_match:
                logger.warning("Invalid TOON header format")
                return {"categories": [], 'error': 'Invalid TOON header format'}
            
            # collection_name = header_match.group(1)
            fields = [f.strip() for f in header_match.group(3).split(',')]
            
            # Parse data rows
            categories = []
            for line in lines[1:]:
                if line.strip():
                    values = [v.strip() for v in line.split(',')]
                    if len(values) == len(fields):
                        category = dict(zip(fields, values))
                        categories.append(category)
                    else:
                        logger.warning(f"Row has mismatched field count: {line}")
            
            return {"categories": categories}
            
        except Exception as e:
            logger.warning(f"Failed to parse TOON format: {e}")
            return {"categories": [], 'error': str(e)}
        
    @mlflow.trace
    def _extract_output(self, response: str, output_format: OutputFormat) -> dict:
        """Extract the relevant output from the model's response based on the specified format"""
        try:
            if output_format == OutputFormat.JSON_ARRAY:
                return self._parse_json_array(response)
            elif output_format == OutputFormat.VSC:
                return self._parse_comma_separated(response)
            elif output_format == OutputFormat.TOON:
                return self._parse_toon(response)
            else:
                logger.warning(f"Unknown output format: {output_format}")
                return {"categories": [], 'error': 'Unknown output format'}
                
        except Exception as e:
            logger.error(f"Failed to extract output in format {output_format.value}: {e}")
            return {"categories": [], 'error': str(e)}
        
    
    @mlflow.trace
    def _extract_identifier_output(self, identifier_response: str, solution_name: str) -> list:
        possible_stts = []
            
        for line in identifier_response.splitlines():
            cols = line.split(",")
                
            if cols[0].strip().lower() == "false": # STI and STT are very identitical so probably it is better to use true and false
                logger.info(f"Solution {solution_name} identified as non-STT. Skipping classification.")
                return [{'stt': False}]
            elif cols[0].strip().lower() == "true" and len(cols) == 3:
                possible_stts.append({
                    'stt': True,
                    'name': cols[1].strip(),
                    'description': cols[2].strip()                              
                })
            else:
                logger.warning(f"Unrecognized line in identifier response: {line}")
                return [{'stt': None}]
            
        return possible_stts
    
    def _check_output_format(self, format_str: str) -> OutputFormat:
        format_str = format_str.lower()
        if format_str == 'json_array':
            return OutputFormat.JSON_ARRAY
        elif format_str == 'vsc':
            return OutputFormat.VSC
        elif format_str == 'toon':
            return OutputFormat.TOON
        else:
            raise ValueError(f"Unsupported output format: {format_str}")
        
    @mlflow.trace(name="Classification_Trace")
    def classify(self, solution_name: str, solution_description: str, solution_id: int, output_format: str = 'json_array') -> str:
        """Classify a Smart Tourism Tool"""
        
        print("\n" + "-"*50 + "\n")
        
        logger.info(f"Classifying solution: {solution_name}")
        
        output_format = self._check_output_format(output_format)
        results = []
        try:
            # 1. Run the identifier prompt to know if is a STT, a STI, or several STTs
            prompt_1 = self._build_prompt(self.identifier_prompt, solution_name, solution_description)
            identifier_response = self.model.send_prompt(prompt_1)
            
            # possible_stts = self._extract_identifier_output(identifier_response, solution_name)
            print(identifier_response)
            possible_stts = json.loads(identifier_response.replace("```json", "").replace("```", "").strip())
            
            if possible_stts and possible_stts[0].get('stt') is not True:
                return possible_stts, results, None
                
            # 2. Run the classification process
            
            for possible_stt in possible_stts:
                logger.info(f" Possible STT identified: {possible_stt['name']}")
                prompt_2 = self._build_prompt(
                    self.classifier_prompt,
                    possible_stt['name'],
                    possible_stt['description']
                )
                classification_response = self.model.send_prompt(prompt_2, self.system_prompt)
                
                # 4. Extract and return the classification result
                result = self._extract_output(classification_response, output_format)
                
                logger.info(f" Classification result: {result}")
                
                results.append(result)
            
            # logger.info(f"Classification completed for: {solution_name}")
            
            return possible_stts, results, mlflow.get_active_trace_id()
            
        except Exception as e:
            logger.error(f"Classification failed for {solution_name}: {e}")
            raise RuntimeError(f"Classification failed: {e}")
    
    