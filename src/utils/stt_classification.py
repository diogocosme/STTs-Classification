import yaml
import json
import logging
from pathlib import Path
from .model import Model
import re
import mlflow
from enum import Enum
from mlflow.entities.model_registry import PromptVersion
from typing import Dict, Any, Optional, List, Tuple

logger = logging.getLogger(__name__)

class OutputFormat(Enum):
    JSON_ARRAY = "Array in JSON format"
    VSC = "Values separated by commas"
    TOON = "Token-Oriented Object Notation"
    

class STTClassification:
    
    def __init__(
        self, 
        model,
        prompt,
        step_num: str,
        system_prompt = None,
    ):
        if not step_num in ['step_1', 'step_2', 'step_3']:
            raise ValueError(f"Unsupported step number: {step_num}")
        
        if not isinstance(model, Model):
            raise ValueError("model must be an instance of Model class")
        self.model = model
        self.step_num = step_num
        
        if not isinstance(prompt, PromptVersion):
            raise ValueError("prompt must be an instance of PromptVersion")
        self.prompt = prompt
        
        if system_prompt is not None and not isinstance(system_prompt, PromptVersion):
            raise ValueError("system_prompt must be an instance of PromptVersion or None")
        self.system_prompt = system_prompt
        
        if self.system_prompt is not None:
            self.model.set_system_prompt(self.system_prompt)
            
        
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
    def _extract_output_step_3(self, response: str, output_format: OutputFormat) -> dict:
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
    def _extract_output_step_2(self, answer: str, solution_name: str) -> list:
        answer = json.loads(answer.replace("```json", "").replace("```", "").strip())
        possible_stts = []
        
        valid_format = True
        
        if answer and isinstance(answer, list):
            # Normalize keys to lowercase
            normalized_answer = []
            for stt in answer:
                if isinstance(stt, dict):
                    normalized_stt = {k.lower(): v for k, v in stt.items()}
                    normalized_answer.append(normalized_stt)
                    
            if all('name' in stt and 'description' in stt for stt in normalized_answer):
                possible_stts = [{'name': stt['name'], 'description': stt['description']} for stt in normalized_answer]
            else:
                valid_format = False
                        
        if not possible_stts or not valid_format:
            logger.error(f"Invalid classification from step 2 for {solution_name}: {answer}")
            possible_stts = [{'name': 'error', 'description': 'Invalid classification format from step 2'}]
        
        return possible_stts
    
    @mlflow.trace
    def _extract_output_step_1(self, answer: str, solution_name: str) -> str:
        s1_class = json.loads(answer.replace("```json", "").replace("```", "").strip())
        print(s1_class)
            
        if not (s1_class and isinstance(s1_class, list) and s1_class[0] in ['STI', 'STT', 'STTs', 'Unknown']):
            logger.error(f"Invalid classification from step 1 for {solution_name}: {answer}")
            s1_class = ['error']
        
        return s1_class[0]
    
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
    def classify(self, solution_name: str, solution_description: str, output_format: str = 'json_array') -> Tuple[Any, str]:
        """Classify a Smart Tourism Tool"""
        
        print("\n" + "-"*50)
        
        logger.info(f"Classifying solution: {solution_name}")
        
        output_format = self._check_output_format(output_format)
        trace_id = mlflow.get_active_trace_id()
        
        try:
            step_prompt = self._build_prompt(self.prompt, solution_name, solution_description)
            
            # If step_num is step_3 the system_prompt will also be sent. Defined in the constructor of this class
            step_answer = self.model.send_prompt(step_prompt)
                        
            if self.step_num == 'step_1':
                extracted_output = self._extract_output_step_1(step_answer, solution_name)
            elif self.step_num == 'step_2':
                extracted_output = self._extract_output_step_2(step_answer, solution_name)
            else:
                extracted_output = self._extract_output_step_3(step_answer, output_format)
            
            return extracted_output, trace_id
        except Exception as e:
            raise RuntimeError(f"Classification failed in Step {self.step_num} for {solution_name}: {e}")
        
        
        # 1. Step 1. Check if the solution is an possible STI, STT, STTs or Unknown
        # try:
        #     s1_prompt = self._build_prompt(self.step_1_prompt, solution_name, solution_description)  
        #     s1_answer = self.model.send_prompt(s1_prompt)
            
        #     s1_class = json.loads(s1_answer.replace("```json", "").replace("```", "").strip())
        #     print(s1_class)
            
        #     if s1_class and isinstance(s1_class, list) and s1_class[0] in ['STI', 'STT', 'STTs', 'Unknown']:
        #         s1_class = s1_class[0]
        #     else:
        #         logger.error(f"Invalid classification from step 1 for {solution_name}: {s1_answer}")
        #         raise ValueError(f"Invalid classification from step 1: {s1_answer}")
            
        #     if s1_class in ['STI', 'Unknown']:
        #         logger.info(f"Solution {solution_name} classified as {s1_class}. Skipping further classification.")
        #         return [{'class': s1_class}], results, trace_id
            
        # except Exception as e:
        #     logger.error(f"Classification failed in Step 1 for {solution_name}: {e}")
        #     raise RuntimeError(f"Classification failed in Step 1: {e}")
        
        # # 2. Step 2. If STTs derive the name and description of each possible STTs
        # if s1_class == 'STTs':
        #     try:
        #         s2_prompt = self._build_prompt(self.step_2_prompt, solution_name, solution_description) 
        #         s2_answer = self.model.send_prompt(s2_prompt) 
                
        #         s2_answer = json.loads(s2_answer.replace("```json", "").replace("```", "").strip())
        #         possible_stts = []
                
        #         if s2_answer and isinstance(s2_answer, list):
        #             # Normalize keys to lowercase
        #             normalized_answer = []
        #             for stt in s2_answer:
        #                 if isinstance(stt, dict):
        #                     normalized_stt = {k.lower(): v for k, v in stt.items()}
        #                     normalized_answer.append(normalized_stt)
                    
        #             if all('name' in stt and 'description' in stt for stt in normalized_answer):
        #                 possible_stts = [{'class': s1_class, 'name': stt['name'], 'description': stt['description']} for stt in normalized_answer]
                        
        #         if not possible_stts:
        #             logger.error(f"Invalid classification from step 2 for {solution_name}: {s2_answer}")
        #             raise ValueError(f"Invalid classification from step 2: {s2_answer}")
                
        #     except Exception as e:
        #         logger.error(f"Classification failed in Step 2 for {solution_name}: {e}")
        #         raise RuntimeError(f"Classification failed in Step 2: {e}")
        # else:
        #     possible_stts = [{'class': s1_class, 'name': solution_name, 'description': solution_description}]

        # # 3. Step 3. For each possible STT run the classification prompt            
        # try:
            
        #     for possible_stt in possible_stts:
        #         logger.info(f" Possible STT identified: {possible_stt['name']}")
                
        #         s3_prompt = self._build_prompt(
        #             self.step_3_prompt,
        #             possible_stt['name'],
        #             possible_stt['description']
        #         )
        #         s3_answer = self.model.send_prompt(s3_prompt, self.system_prompt)
                
        #         # 4. Extract and return the classification result
        #         result = self._extract_output_step_3(s3_answer, output_format)
                
        #         logger.info(f" Classification result: {result}")
                
        #         results.append(result)
            
        #     # logger.info(f"Classification completed for: {solution_name}")
            
        #     return possible_stts, results, trace_id
            
        # except Exception as e:
        #     logger.error(f"Classification failed in Step 3 for {solution_name}: {e}")
        #     raise RuntimeError(f"Classification failed in Step 3: {e}")
    
    