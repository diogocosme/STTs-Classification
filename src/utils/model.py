import abc
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
import yaml
import logging
import mlflow
from mlflow.entities.model_registry import PromptVersion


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
        self.system_prompt = None
        
        # Track last interaction for tracing
        self.last_prompt = None
        self.last_response = None
        
    @abc.abstractmethod
    def set_system_prompt(self, prompt: str) -> None:
        # Send the system prompt to the model
        pass
    
    @abc.abstractmethod
    def send_prompt(self, prompt: str, system_prompt: PromptVersion = None) -> str:
        # Send a prompt to the model and return the response
        pass
    

class OpenRouterModel(Model):
    
    def __init__(self, model_name: str, temperature: float = 0.0):
        load_dotenv()
        
        super().__init__(model_name, temperature)
        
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
        
        logger.info(f"OpenRouterModel initialized with model: {self.model_name}")
        
        mlflow.openai.autolog()
    
    def set_system_prompt(self, prompt: str) -> None:
        if not prompt:
            raise ValueError("System prompt cannot be empty")
        
        self.system_prompt = prompt
        logger.info("System prompt set successfully.")
        
    
    def send_prompt(self, prompt: str, system_prompt: PromptVersion = None) -> str:
        if not prompt:
            raise ValueError("Prompt cannot be empty")
        
        # if self.system_prompt is None:
        #     raise ValueError("System prompt not set. Please set it using set_system_prompt().")
        
        # Store for tracing
        self.last_prompt = prompt
        
        # if trace_id:
        #     # 1. Update the trace name dynamically
        #     mlflow.update_current_trace(
        #         metadata = {
        #             "mlflow.source.name": f"Classification_{trace_id}",  
        #         }
        #         # 2. Add the custom tag
        #         # tags={"classification_config": config_name}
        #     )
        
        try: 
            messages = []
            
            if system_prompt is not None:
                messages.append(SystemMessage(content=system_prompt.template))
            messages.append(HumanMessage(content=prompt))
            
            response = self.client.invoke(messages)
            self.last_response = response.content
            # """
            # Since the model returns a AIMessage object, we add a StrOutputParser() to extract just the text content (.content) and return a clean string, matching the behavior of llm_chain.run().
            # """
            # chain = conversation | self.client | StrOutputParser()
            # # By sending only the system and user prompts, we ensure a fresh context, i.e., a new conversation.
            # response = chain.invoke({})
            
            # Store response for tracing
            # self.last_response = response
            
            return response.content
        except Exception as e:
            logger.error(f"Error sending prompt to model: {e}")
            raise RuntimeError(f"Failed to get response from model: {e}")