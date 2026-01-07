# STT Classification Module Documentation

## Overview

The [`stt_classification.py`](../src/utils/stt_classification.py) module provides the core classification functionality for Smart Tourism Tools (STTs). It handles the three-step classification process using language models and MLflow tracking.

## Module Location

`src/utils/stt_classification.py`

## Dependencies

- `yaml`: For configuration file handling
- `json`: For JSON parsing and formatting
- `logging`: For logging classification progress and errors
- `pathlib.Path`: For file path handling
- `re`: For regular expression matching in output parsing
- `mlflow`: For experiment tracking and tracing
- `enum.Enum`: For output format enumeration
- `mlflow.entities.model_registry.PromptVersion`: For prompt version handling
- `typing`: For type hints
- [`Model`](../src/utils/model.py): For language model interaction

## Classes

### OutputFormat (Enum)

Enumeration of supported output formats for classification results.

**Values:**
- `JSON_ARRAY = "Array in JSON format"`: JSON array format
- `VSC = "Values separated by commas"`: Comma-separated values format
- `TOON = "Token-Oriented Object Notation"`: Token-oriented notation format

**Example:**
```python
format_type = OutputFormat.JSON_ARRAY
print(format_type.value)  # "Array in JSON format"
```

---

### STTClassification

Main class for handling Smart Tourism Tool classification.

#### Constructor

```python
def __init__(
    self, 
    model,
    prompt,
    step_num: str,
    system_prompt = None,
):
```

**Parameters:**
- `model` ([`Model`](../src/utils/model.py)): Instance of Model class for LLM interaction
- `prompt` (`PromptVersion`): Main prompt version from MLflow
- `step_num` (str): Step identifier, must be one of `'step_1'`, `'step_2'`, or `'step_3'`
- `system_prompt` (`PromptVersion`, optional): System prompt version from MLflow (used for Step 3)

**Raises:**
- `ValueError`: If `step_num` is not one of the valid values
- `ValueError`: If `model` is not an instance of `Model` class
- `ValueError`: If `prompt` is not an instance of `PromptVersion`
- `ValueError`: If `system_prompt` is provided but not an instance of `PromptVersion`

**Side Effects:**
- Sets system prompt on the model if `system_prompt` is provided

**Example:**
```python
from utils.model import Model
from mlflow.entities.model_registry import PromptVersion

model = Model(config)
prompt = mlflow_tracker.get_prompt('prompts/classifier.txt', '1.0.0')
classifier = STTClassification(
    model=model,
    prompt=prompt,
    step_num='step_1'
)
```

---

## Methods

### Private Helper Methods

#### `_build_prompt(prompt, solution_name: str, solution_description: str) -> str`

Builds the final prompt by replacing placeholders in the template.

**Parameters:**
- `prompt`: Prompt template with placeholders
- `solution_name` (str): Name of the solution to classify
- `solution_description` (str): Description of the solution to classify

**Returns:**
- `str`: Formatted prompt with placeholders replaced

**Example:**
```python
prompt = "Classify {solution_name}: {solution_description}"
final_prompt = classifier._build_prompt(prompt, "TourApp", "A mobile app for tourists")
# Result: "Classify TourApp: A mobile app for tourists"
```

---

#### `_parse_json_array(response: str) -> dict`

Parses JSON array format from model response.

**Parameters:**
- `response` (str): Raw model response containing JSON array

**Returns:**
- `dict`: Dictionary with `categories` key containing parsed list, or `error` key if parsing fails

**Behavior:**
- Uses regex to extract JSON array from response
- Logs warning if no JSON array is found
- Returns empty categories list with error message on failure

**Example:**
```python
response = "Here are the categories: ['Tourism', 'Navigation']"
result = classifier._parse_json_array(response)
# Returns: {"categories": ["Tourism", "Navigation"]}
```

---

#### `_parse_comma_separated(response: str) -> dict`

Parses comma-separated values format from model response.

**Parameters:**
- `response` (str): Raw model response with comma-separated values

**Returns:**
- `dict`: Dictionary with `categories` key containing list of trimmed values

**Example:**
```python
response = "Tourism, Navigation, Booking"
result = classifier._parse_comma_separated(response)
# Returns: {"categories": ["Tourism", "Navigation", "Booking"]}
```

--

#### `_extract_output_step_3(response: str, output_format: OutputFormat) -> dict` (MLflow Traced)

Extracts and parses output from Step 3 classification based on specified format.

**Parameters:**
- `response` (str): Raw model response
- `output_format` (`OutputFormat`): Expected output format

**Returns:**
- `dict`: Parsed categories dictionary or error dictionary

**Behavior:**
- Routes to appropriate parser based on `output_format`
- Logs warnings for unknown formats
- Catches and logs all parsing exceptions
- Returns error dictionary on failure

**MLflow Tracing:**
- Automatically traced by MLflow for experiment tracking

**Example:**
```python
response = "['Category1', 'Category2']"
result = classifier._extract_output_step_3(response, OutputFormat.JSON_ARRAY)
# Returns: {"categories": ["Category1", "Category2"]}
```

---

#### `_extract_output_step_2(answer: str, solution_name: str) -> list` (MLflow Traced)

Extracts and validates output from Step 2 classification (STTs decomposition).

**Parameters:**
- `answer` (str): Raw model response containing JSON array of STTs
- `solution_name` (str): Name of the solution being classified (for logging)

**Returns:**
- `list`: List of dictionaries with `name` and `description` keys, or error entry if invalid

**Expected Format:**
```json
[
  {"name": "STT1", "description": "Description 1"},
  {"name": "STT2", "description": "Description 2"}
]
```

**Behavior:**
- Strips markdown code blocks from response
- Normalizes dictionary keys to lowercase
- Validates that each entry has `name` and `description` fields
- Logs errors for invalid format
- Returns error entry if validation fails

**MLflow Tracing:**
- Automatically traced by MLflow for experiment tracking

**Example:**
```python
answer = '''```json
[
  {"Name": "TourApp", "Description": "Tourist navigation"},
  {"Name": "BookingModule", "Description": "Hotel booking"}
]
```'''
result = classifier._extract_output_step_2(answer, "TourismPlatform")
# Returns: [
#   {"name": "TourApp", "description": "Tourist navigation"},
#   {"name": "BookingModule", "description": "Hotel booking"}
# ]
```

---

#### `_extract_output_step_1(answer: str, solution_name: str) -> str` (MLflow Traced)

Extracts and validates output from Step 1 classification (STI/STT/STTs determination).

**Parameters:**
- `answer` (str): Raw model response containing classification
- `solution_name` (str): Name of the solution being classified (for logging)

**Returns:**
- `str`: Classification result ('STI', 'STT', 'STTs', 'Unknown', or 'error')

**Expected Format:**
```json
["STT"]
```

**Behavior:**
- Strips markdown code blocks from response
- Validates response is a list with valid classification
- Valid classifications: 'STI', 'STT', 'STTs', 'Unknown'
- Logs errors and returns 'error' for invalid format

**MLflow Tracing:**
- Automatically traced by MLflow for experiment tracking

**Example:**
```python
answer = '```json\n["STT"]\n```'
result = classifier._extract_output_step_1(answer, "TourApp")
# Returns: "STT"
```

---

#### `_check_output_format(format_str: str) -> OutputFormat`

Validates and converts output format string to OutputFormat enum.

**Parameters:**
- `format_str` (str): Output format string (case-insensitive)

**Returns:**
- `OutputFormat`: Corresponding enum value

**Supported Formats:**
- `'json_array'` → `OutputFormat.JSON_ARRAY`
- `'vsc'` → `OutputFormat.VSC`
- `'toon'` → `OutputFormat.TOON`

**Raises:**
- `ValueError`: If format string is not supported

**Example:**
```python
format_enum = classifier._check_output_format('json_array')
# Returns: OutputFormat.JSON_ARRAY
```

---

### Public Methods

#### `classify(solution_name: str, solution_description: str, output_format: str = 'json_array') -> Tuple[Any, str]` (MLflow Traced)

Main classification method that executes the classification step.

**Parameters:**
- `solution_name` (str): Name of the solution to classify
- `solution_description` (str): Description of the solution to classify
- `output_format` (str, optional): Expected output format, defaults to `'json_array'`

**Returns:**
- `tuple`:
  - First element: Classification result (format depends on step)
    - Step 1: `str` - Classification category
    - Step 2: `list[dict]` - List of STTs with names and descriptions
    - Step 3: `dict` - Categories dictionary
  - Second element: `str` - MLflow trace ID

**Raises:**
- `ValueError`: If output format is invalid
- `RuntimeError`: If classification fails at any point

**Behavior:**
1. Validates output format
2. Retrieves active MLflow trace ID
3. Builds prompt with solution details
4. Sends prompt to model
5. Extracts output based on step number
6. Returns result and trace ID

**MLflow Tracing:**
- Traced with name `"Classification_Trace"`
- Captures all classification operations for experiment tracking

**Example:**
```python
# Step 1 classification
result, trace_id = classifier.classify(
    solution_name="TourApp",
    solution_description="A mobile application for tourists"
)
# Returns: ("STT", "trace_abc123")

# Step 3 classification with specific format
result, trace_id = classifier.classify(
    solution_name="NavigationTool",
    solution_description="GPS navigation for tourists",
    output_format="json_array"
)
# Returns: ({"categories": ["Navigation", "Tourism"]}, "trace_def456")
```

---

## Usage in Main Workflow

The `STTClassification` class is used by [`run_configuration.py`](../src/run_configuration.py) in the following workflow:

1. **Initialization**: Create classifier instance for each step with appropriate model and prompts
2. **Step 1 Execution**: Classify solutions as STI/STT/STTs/Unknown
3. **Step 2 Execution**: Decompose STTs solutions into individual STTs
4. **Step 3 Execution**: Classify each STT into specific categories
5. **Result Collection**: Gather classification results and trace IDs for evaluation

## Classification Steps

### Step 1: Solution Type Classification

**Purpose**: Determine if a solution is a Smart Tourism Infrastructure (STI), Smart Tourism Tool (STT), multiple STTs (STTs), or Unknown.

**Input**: Solution name and description

**Output**: Single classification string (`'STI'`, `'STT'`, `'STTs'`, or `'Unknown'`)

**Process**:
1. Send solution details to model
2. Extract JSON array response
3. Validate classification is one of the valid types
4. Return classification result

---

### Step 2: STTs Decomposition

**Purpose**: Break down a solution containing multiple STTs into individual components.

**Input**: Solution name and description (for solutions classified as 'STTs' in Step 1)

**Output**: List of dictionaries, each containing:
- `name`: Name of individual STT
- `description`: Description of individual STT

**Process**:
1. Send solution details to model
2. Extract JSON array of STT objects
3. Validate each object has name and description
4. Normalize keys to lowercase
5. Return list of STTs

---

### Step 3: Category Classification

**Purpose**: Classify an STT into specific tourism categories.

**Input**: 
- STT name and description
- Optional system prompt for category definitions
- Output format specification

**Output**: Dictionary with categories (format depends on output_format parameter)

**Process**:
1. Set system prompt if provided
2. Send STT details to model
3. Parse response based on specified output format
4. Extract and validate categories
5. Return categories dictionary

---

## Output Format Examples

### JSON Array Format
```json
{
  "categories": ["Category1", "Category2", "Category3"]
}
```

### Values Separated by Commas Format
```json
{
  "categories": ["Category1", "Category2", "Category3"]
}
```

## Error Handling

The module includes comprehensive error handling:

- **Validation Errors**: Raised during initialization if invalid parameters provided
- **Format Errors**: Logged and returned in result dictionary with `error` key
- **Parsing Errors**: Caught and logged with empty categories list returned
- **Classification Errors**: Wrapped in `RuntimeError` with descriptive message

**Error Result Format:**
```python
{
  "categories": [],
  "error": "Error description"
}
```

## Logging

The module uses Python's `logging` module with logger name matching the module name.

**Log Levels:**
- `INFO`: Classification progress and results
- `WARNING`: Parsing issues and format problems
- `ERROR`: Classification failures and invalid responses

**Example Logs:**
```
INFO: Classifying solution: TourApp
WARNING: No JSON array found in response
ERROR: Invalid classification from step 1 for TourApp: ['Invalid']
```

## Related Files

- [`run_configuration.py`](../src/run_configuration.py): Main orchestration script using this classifier
- [`model.py`](../src/utils/model.py): Model wrapper for LLM interaction
- [`mlflow_tracker.py`](../src/utils/mlflow_tracker.py): MLflow tracking utilities
- [`check_fields.py`](../src/utils/check_fields.py): Configuration validation utilities

## Best Practices

1. **Always validate output format** before calling `classify()`
2. **Check for error keys** in returned dictionaries
3. **Log trace IDs** for debugging and experiment tracking
4. **Handle RuntimeErrors** appropriately in calling code
5. **Use system prompts** for Step 3 to provide category definitions
6. **Monitor MLflow traces** for performance analysis