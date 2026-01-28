# STT Classification API

A FastAPI-based REST API for classifying Smart Tourism Tools (STTs).

## Overview

This API provides endpoints for classifying tourism-related tools and applications using machine learning models. It's built with FastAPI for high performance and automatic API documentation.

## Project Structure

```
src/api/
├── main.py              # FastAPI application entry point
├── routers/             # API route handlers
│   └── classification.py
├── schemas/             # Pydantic models for request/response validation
├── services/            # Business logic and ML model integration
└── README.md           # This file
```

## Features

- **Health Check Endpoints**: Monitor API status
- **Classification Endpoints**: Classify STTs based on input data
- **CORS Support**: Cross-origin resource sharing enabled
- **Auto-generated Documentation**: Available at `/docs` and `/redoc`
- **Request Validation**: Automatic validation using Pydantic schemas

## Installation

1. Install dependencies:

```bash
un add fastapi uvicorn
```

## Running the API

### Production Mode

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

The API will be available at: `http://localhost:8000`

> **Note:** This command is executed within the [`run_production.py`](../../run_production.py) script.


## Interactive Documentation

Once the API is running, access the interactive documentation:

- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

## Configuration

### CORS Settings

The API currently allows all origins (`allow_origins=["*"]`). For production:

```python
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://yourdomain.com"],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)
```

## Error Handling

The API uses standard HTTP status codes:

- `200`: Success
- `400`: Bad Request
- `404`: Not Found
- `422`: Validation Error
- `500`: Internal Server Error

## Version

Current version: **1.0.0**

## Support

For issues and questions, please refer to the main project repository.

--- 

# API Endpoints

## Health Check

- **GET** `/` - Root health check
- **GET** `/health` - Health status endpoint

**Response:**

```json
{
  "status": "healthy",
  "version": "1.0.0",
  "timestamp": "2024-01-01T12:00:00"
}
```

## Classification

The API provides a comprehensive multi-step classification pipeline for Smart Tourism Tools (STTs). The classification process is divided into three distinct steps, each serving a specific purpose in identifying and categorizing STT solutions. All endpoints are prefixed with `/classify` and use POST methods for data submission.

---

### Endpoint: Step 1 - Multi-class Classification

**POST** `/classify/step_1`

This endpoint performs the initial classification to identify which broad STT categories apply to the given solution. It uses a multi-class approach, meaning a solution can belong to only one category at a time.

**Purpose:** Identifies the high-level solution type (`STI`, `STT`, `STTs`, `Consulting Service`, `Unknown`).

**Request Schema:**
- `solution_name` (string, required): The name/title of the STT solution
- `solution_description` (string, required): A detailed description of the solution's features and functionality

**Request Example:**
```json
{
  "solution_name": "Virtual Tour App",
  "solution_description": "An application that provides immersive virtual tours of tourist destinations using AR technology"
}
```

**Response Schema:**
- `predicted_label` (string): Single category label
- `raw_response` (string, optional): Raw output from the classification model
- `trace_id` (string): Unique identifier for tracking and debugging the request
- `model_used` (string): Name of the AI model used for classification

**Response Example:**
```json
{
  "predicted_label": "STT",
  "raw_response": "STT",
  "trace_id": "abc123-def456",
  "model_used": "gpt-4"
}
```

**Implementation Details:**
- Loads prompts dynamically from MLflow Prompt registry
- Uses the [`STTClassification`](../utils/stt_classification.py) utility class for inference
- Automatically tags traces with success/failure status
- Returns HTTP 500 with error details if classification fails

---

### Endpoint: Step 2 - Possible STTs Evaluation

**POST** `/classify/step_2`

This endpoint evaluates and returns a list of potential STTs that were in the same description.

**Purpose:** From a given description, identifies individual potential STTs that were described.

**Request Schema:**
- Same as Step 1 (`solution_name` and `solution_description`)

**Request Example:**
```json
{
  "solution_name": "Virtual Tour App",
  "solution_description": "An application that provides immersive virtual tours of tourist destinations using AR technology. Additionally, it offers personalized ads and travel recommendations."
}
```

**Response Schema:**
- `possible_stts` (array): List of applicable STT objects
  - `name` (string): Name of the STT type
  - `description` (string): Description of the STT (may be empty)
- `raw_response` (string, optional): Raw output from the model
- `trace_id` (string): Unique trace identifier
- `model_used` (string): AI model used for this step

**Response Example:**
```json
{
  "possible_stts": [
    {
      "name": "Virtual Reality Experience",
      "description": "Immersive VR tours of destinations"
    },
    {
      "name": "Personalized Advertising",
      "description": "Targeted ads based on user preferences"
    }
  ],
  "raw_response": "[{\"name\": \"Virtual Reality Experience\", \"description\": \"...\"}]",
  "trace_id": "xyz789-uvw012",
  "model_used": "gpt-4"
}
```

**Implementation Details:**
- Returns structured list of possible STT implementations
- Validates output structure; returns error object if classification fails
- Tags traces for monitoring and analytics

---

### Endpoint: Step 3 - Multi-label  Classification

**POST** `/classify/step_3`

This endpoint performs the final, granular classification by determining which specific sub-categories within three main contexts (Design_Management_Operations, Marketing, Tourism_Fruition) apply to the solution.

**Purpose:** Provides the most detailed classification across the STT taxonomy, mapping solutions to specific phases and contexts.

**Request Schema:**
- Same as Steps 1 and 2 (`solution_name` and `solution_description`)

**Request Example:**
```json
{
  "solution_name": "Virtual Tour App",
  "solution_description": "An application that provides immersive virtual tours of tourist destinations using AR technology"
}
```

**Response Schema:**
- `predicted_classes` (object): Dictionary mapping context names to arrays of sub-categories
  - `Design_Management_Operations` (array): Phases like Design, Deployment, Operation, Maintenance/Evolution
  - `Marketing` (array): Phases like Pre-Consumption, Consumption, Post-Consumption
  - `Tourism_Fruition` (array): Types like Fully Digital Experience, Partial Digital Experience
- `raw_response` (string, optional): Raw model output
- `trace_id` (string): Trace identifier for debugging
- `model_used` (string): Model name used for classification

**Response Example:**
```json
{
  "predicted_classes": {
    "Design_Management_Operations": ["Design", "Deployment"],
    "Marketing": ["Pre-Consumption", "Consumption"],
    "Tourism_Fruition": ["Fully Digital Experience"]
  },
  "raw_response": "{\"categories\": [\"Design\", \"Deployment\", \"Pre-Consumption\", \"Consumption\", \"Fully Digital Experience\"]}",
  "trace_id": "mno345-pqr678",
  "model_used": "gpt-4"
}
```

**Classification Contexts:**

1. **Design_Management_Operations**: Lifecycle phases
   - Design
   - Deployment
   - Operation
   - Maintenance/Evolution

2. **Marketing**: Customer journey phases
   - Pre-Consumption
   - Consumption
   - Post-Consumption

3. **Tourism_Fruition**: Digital experience types
   - Fully Digital Experience
   - Partial Digital Experience
