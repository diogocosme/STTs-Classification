import abc
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
import yaml

#TODO: Address the Geminin suggestions to improve robustness and error handling

class Model(abc.ABC):
    
    def __init__(self, model_name: str, temperature: float = 0.0):
        self.model_name = model_name
        self.temperature = temperature
        
        self.config_data = yaml.load(open("config.yaml"), Loader=yaml.SafeLoader)
        self.template = open(f"{self.config_data['prompt_template_path']}", "r").read()
        
        self.system_prompt = None
        
        load_dotenv()
        
    def _load_config(self):
        try:
            with open("config.yaml", "r") as f: # Use context manager
                self.config_data = yaml.load(f, Loader=yaml.SafeLoader)
        except FileNotFoundError:
            raise FileNotFoundError("Configuration file 'config.yaml' not found.")
        except yaml.YAMLError as e:
            raise ValueError(f"Error parsing 'config.yaml': {e}")
        
        # Robust check for mandatory key
        template_path = self.config_data.get('prompt_template_path')
        if not template_path:
            raise KeyError("'prompt_template_path' is missing in config.yaml.")
        
        try:
            with open(template_path, "r") as f:
                self.template = f.read()
        except FileNotFoundError:
            raise FileNotFoundError(f"Prompt template file not found at: {template_path}")
    
    @abc.abstractmethod
    def set_system_prompt(self, prompt: str) -> None:
        # Send the system prompt to the model
        pass
    
    @abc.abstractmethod
    def send_prompt(self, prompt: str) -> str:
        # Send a prompt to the model and return the response
        return ""
    

class OpenRouterModel(Model):
    
    def __init__(self, model_name: str):
        super().__init__(model_name)
        
        self.api_key = os.getenv("OPENROUTER_API_KEY")
        
        self.base_url = os.getenv("OPENROUTER_BASE_URL")
        
        self.client = ChatOpenAI(
            api_key=self.api_key,
            model_name=self.model_name,
            base_url=self.base_url,
            temperature=self.temperature
        )
        
        self.system_prompt = None
    
    def set_system_prompt(self, prompt: str) -> None:
        self.system_prompt = prompt
    
    def send_prompt(self, prompt: str) -> str:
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