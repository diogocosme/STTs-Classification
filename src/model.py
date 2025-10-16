import abc
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
import yaml
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class Model(abc.ABC):
    
    def __init__(self, model_name: str, temperature: float = 0.0):
        if not model_name:
            raise ValueError("Model name cannot be empty")
        if not 0.0 <= temperature <= 1.0:
            raise ValueError("Temperature must be between 0.0 and 1.0")
        
        self.model_name = model_name
        self.temperature = temperature
        
        self._load_config()
        
        self.system_prompt = None
        
    def _load_config(self):
        config_path = Path("config.yaml")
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
        
        # Robust check for mandatory key
        template_path = self.config_data.get('prompt_template_path')
        if not template_path:
            raise KeyError("'prompt_template_path' is missing in config.yaml.")
        
        template_path = Path(template_path)
        
        try:
            with template_path.open("r", encoding="utf-8") as f:
                self.template = f.read()
                
        except FileNotFoundError:
            self.template = None
            logger.warning(f"Prompt template file not found at: {template_path}")
    
    @abc.abstractmethod
    def set_system_prompt(self, prompt: str) -> None:
        # Send the system prompt to the model
        pass
    
    @abc.abstractmethod
    def send_prompt(self, prompt: str) -> str:
        # Send a prompt to the model and return the response
        pass
    

class OpenRouterModel(Model):
    
    def __init__(self, model_name: str):
        load_dotenv()
        
        super().__init__(model_name)
        
        if os.getenv("OPENROUTER_API_KEY") is None:
            raise ValueError("OPENROUTER_API_KEY environment variable not set.")
        
        self.base_url = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
        
        try:
            self.client = ChatOpenAI(
                api_key=os.getenv("OPENROUTER_API_KEY"),
                model_name=self.model_name,
                base_url=self.base_url,
                temperature=self.temperature
            )
        except Exception as e:
            raise ValueError(f"Failed to initialize OpenAI client: {e}")
        
        self.system_prompt = None
        logger.info(f"OpenRouterModel initialized with model: {self.model_name}")
    
    def set_system_prompt(self, prompt: str) -> None:
        if not prompt or not prompt.strip():
            raise ValueError("System prompt cannot be empty")
        
        self.system_prompt = prompt.strip()
        logger.info("System prompt set successfully.")
    
    def send_prompt(self, prompt: str) -> str:
        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty")
        
        if self.system_prompt is None:
            raise ValueError("System prompt not set. Please set it using set_system_prompt().")
        
        prompt = prompt.strip()
        
        if self.template:
            prompt = self.template.replace("{{user_prompt}}", prompt)
            logger.info("Prompt template applied successfully.")
        
        try: 
            conversation = ChatPromptTemplate.from_messages(
                [
                    (
                        "system", 
                        self.system_prompt
                    ),
                    (
                        "human", 
                        prompt
                    ),
                ]
            )
            
            """
            Since the model returns a AIMessage object, we add a StrOutputParser() to extract just the text content (.content) and return a clean string, matching the behavior of llm_chain.run().
            """
            chain = conversation | self.client | StrOutputParser()
            # By sending only the system and user prompts, we ensure a fresh context, i.e., a new conversation.
            response = chain.invoke()
            return response
        except Exception as e:
            logger.error(f"Error sending prompt to model: {e}")
            raise RuntimeError(f"Failed to get response from model: {e}")