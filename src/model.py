import abc

class Model(abc.ABC):
    
    def __init__(self, model_name: str):
        self.model_name = model_name
        # Initialize your model here (e.g., load a pre-trained model)
        
    @abc.abstractmethod
    def new_conversation(self) -> None:
        # Start a new conversation with the model
        pass
    
    @abc.abstractmethod
    def system_prompt(self, prompt: str) -> None:
        # Send the system prompt to the model
        pass
    
    @abc.abstractmethod
    def send_prompt(self, prompt: str) -> str:
        # Send a prompt to the model and return the response
        return ""
    
