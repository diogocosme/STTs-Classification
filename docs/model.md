# Model Module Documentation

## Overview

The [`model.py`](../src/utils/model.py) module provides an abstraction layer for interacting with Language Models (LMs). It defines a base `Model` class and implements an `OpenRouterModel` class for accessing models through the OpenRouter API. The module handles prompt management, response generation, and MLflow integration for tracking model interactions.

## Module Location

`src/utils/model.py`

## Dependencies

- `abc`: For abstract base class definitions
- `os`: For environment variable access
- `dotenv`: For loading environment variables from `.env` file
- `langchain_openai`: For ChatOpenAI integration
- `langchain_core.prompts`: For prompt template management
- `langchain_core.output_parsers`: For parsing model outputs
- `langchain_core.messages`: For message type definitions (SystemMessage, HumanMessage, AIMessage)
- `yaml`: For YAML configuration handling
- `logging`: For logging model interactions
- `mlflow`: For experiment tracking and autologging
- `mlflow.entities.model_registry`: For prompt version management

## Classes

### `Model` (Abstract Base Class)

Abstract base class that defines the interface for LLM interactions.

#### Constructor

```python
def __init__(self, model_name: str, temperature: float = 0.0)
```

**Parameters:**
- `model_name` (str): The name/identifier of the model to use
- `temperature` (float, optional): Temperature parameter for response randomness (default: `0.0`)

**Attributes:**
- `model_name` (str): Stored model name
- `temperature` (float): Stored temperature value
- `system_prompt` (str | None): Current system prompt
- `last_prompt` (str | None): Last user prompt sent to the model
- `last_response` (str | None): Last response received from the model

**Raises:**
- `ValueError`: If `model_name` is empty
- `ValueError`: If `temperature` is not between 0.0 and 1.0

**Example:**
```python
# Cannot instantiate abstract class directly
# model = Model("gpt-4", temperature=0.7)  # Will raise TypeError
```

---

#### Abstract Methods

##### `set_system_prompt(prompt: str) -> None`

Sets the system prompt for the model. Must be implemented by subclasses.

**Parameters:**
- `prompt` (str): The system prompt text to set

**Returns:**
- `None`

---

##### `send_prompt(prompt: str, system_prompt: PromptVersion = None) -> str`

Sends a user prompt to the model and returns the response. Must be implemented by subclasses.

**Parameters:**
- `prompt` (str): The user prompt to send
- `system_prompt` (PromptVersion, optional): MLflow prompt version object containing system prompt

**Returns:**
- `str`: The model's response text

---

### `OpenRouterModel`

Concrete implementation of the `Model` class for interacting with models through the OpenRouter API.

#### Constructor

```python
def __init__(self, model_name: str, temperature: float = 0.0)
```

**Parameters:**
- `model_name` (str): The name/identifier of the model to use (e.g., 'meta-llama/llama-3.1-8b-instruct')
- `temperature` (float, optional): Temperature parameter for response randomness (default: `0.0`)

**Environment Variables Required:**
- `OPENROUTER_API_KEY`: API key for OpenRouter authentication
- `OPENROUTER_BASE_URL` (optional): Base URL for OpenRouter API (default: 'https://openrouter.ai/api/v1')

**Attributes:**
- Inherits all attributes from `Model`
- `base_url` (str): OpenRouter API base URL
- `client` (ChatOpenAI): LangChain ChatOpenAI client instance

**Raises:**
- `ValueError`: If `OPENROUTER_API_KEY` environment variable is not set
- `ValueError`: If ChatOpenAI client initialization fails
- Inherits validation errors from `Model.__init__`

**Side Effects:**
- Loads environment variables from `.env` file
- Enables MLflow autologging for OpenAI models
- Logs initialization message

**Example:**
```python
model = OpenRouterModel(
    model_name="meta-llama/llama-3.1-8b-instruct",
    temperature=0.7
)
# Output: OpenRouterModel initialized with model: meta-llama/llama-3.1-8b-instruct
```

---

#### Methods

##### `set_system_prompt(prompt: str) -> None`

Sets the system prompt for the model.

**Parameters:**
- `prompt` (str): The system prompt text to set

**Returns:**
- `None`

**Raises:**
- `ValueError`: If prompt is empty

**Side Effects:**
- Updates `self.system_prompt` attribute
- Logs success message

**Example:**
```python
model = OpenRouterModel("meta-llama/llama-3.1-8b-instruct")
model.set_system_prompt("You are a helpful AI assistant specialized in classification tasks.")
# Output: System prompt set successfully.
```

---

##### `send_prompt(prompt: str, system_prompt: PromptVersion = None) -> str`

Sends a user prompt to the model and returns the response.

**Parameters:**
- `prompt` (str): The user prompt to send to the model
- `system_prompt` (PromptVersion, optional): MLflow prompt version object containing system prompt template

**Returns:**
- `str`: The model's response text

**Raises:**
- `ValueError`: If prompt is empty
- `RuntimeError`: If model invocation fails

**Side Effects:**
- Updates `self.last_prompt` with the sent prompt
- Updates `self.last_response` with the model's response
- Logs errors if invocation fails

**Message Flow:**
1. If `system_prompt` is provided, creates a `SystemMessage` with its template
2. Creates a `HumanMessage` with the user prompt
3. Invokes the model with the message list
4. Extracts and returns the text content from the response

**Example:**
```python
model = OpenRouterModel("meta-llama/llama-3.1-8b-instruct", temperature=0.7)

# Without system prompt from MLflow
response = model.send_prompt("What is the capital of France?")
print(response)  # "The capital of France is Paris."

# With system prompt from MLflow
from mlflow.entities.model_registry import PromptVersion
system_prompt_version = PromptVersion(template="You are a geography expert.")
response = model.send_prompt(
    "What is the capital of France?",
    system_prompt=system_prompt_version
)
print(response)  # More detailed geographical response
```

---

## Logging Configuration

The module configures logging at the INFO level:

```python
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
```

**Logged Events:**
- Model initialization
- System prompt setting
- Errors during prompt sending

---

## MLflow Integration

### Autologging

The module enables MLflow autologging for OpenAI models:

```python
mlflow.openai.autolog()
```

This automatically tracks:
- Model inputs (prompts)
- Model outputs (responses)
- Model parameters (temperature, model name)
- Latency and token usage

### Tracing Support

The module stores the last prompt and response for tracing purposes:

```python
self.last_prompt = prompt
self.last_response = response.content
```

These can be used for:
- Debugging
- Audit trails
- Performance analysis
- Custom MLflow trace metadata

---

## Usage in Main Workflow

The `OpenRouterModel` class is used throughout the project for:

1. **Classification Tasks**: Sending prompts to classify STT solutions
2. **Multi-Step Processing**: Chaining prompts across steps 1, 2, and 3
3. **Experiment Tracking**: Logging model interactions to MLflow
4. **Prompt Registry Integration**: Using versioned prompts from MLflow

**Typical Workflow:**
```python
from src.utils.model import OpenRouterModel
from src.utils.check_fields import check_model_config_fields
import yaml

# Load and validate model configuration
with open('configs/models/llama.yaml', 'r') as f:
    model_config = yaml.safe_load(f)
check_model_config_fields(model_config)

# Initialize model
model = OpenRouterModel(
    model_name=model_config['name'],
    temperature=model_config['parameters']['temperature']
)

# Send prompt with system context
response = model.send_prompt(
    prompt="Classify this STT solution...",
    system_prompt=system_prompt_version
)

# Process response
print(f"Model response: {response}")
```

---

## Error Handling

The module implements comprehensive error handling:

### Initialization Errors
- Empty model name validation
- Temperature range validation (0.0 to 1.0)
- Missing API key detection
- Client initialization failure handling

### Runtime Errors
- Empty prompt validation
- Model invocation error catching with detailed logging

**Example Error Messages:**
```python
# ValueError: Model name cannot be empty
model = OpenRouterModel("", temperature=0.7)

# ValueError: Temperature must be between 0.0 and 1.0
model = OpenRouterModel("llama-3", temperature=1.5)

# ValueError: OPENROUTER_API_KEY environment variable not set.
# (When .env file is missing or incomplete)

# RuntimeError: Failed to get response from model: [error details]
# (When model invocation fails)
```

---

## Environment Configuration

Required `.env` file structure:

```env
OPENROUTER_API_KEY=your_api_key_here
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1  # Optional
```

---

## Related Files

- [`run_configuration.py`](../src/run_configuration.py): Main script that uses Model for classifications
- [`check_fields.py`](../src/utils/check_fields.py): Validates model configuration files
- [`mlflow_tracker.py`](../src/utils/mlflow_tracker.py): MLflow tracking utilities
- Configuration files:
  - `configs/models/*.yaml`: Model configurations
  - `.env`: Environment variables for API keys

---

## Design Patterns

### Abstract Factory Pattern
The `Model` abstract base class allows for easy extension to support different LLM providers:

```python
class AzureOpenAIModel(Model):
    def __init__(self, model_name: str, temperature: float = 0.0):
        # Azure-specific initialization
        pass
    
    def set_system_prompt(self, prompt: str) -> None:
        # Azure-specific implementation
        pass
    
    def send_prompt(self, prompt: str, system_prompt: PromptVersion = None) -> str:
        # Azure-specific implementation
        pass
```
