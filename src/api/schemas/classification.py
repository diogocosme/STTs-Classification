from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from enum import Enum


# class ModelProvider(str, Enum):
#     OPENROUTER = "openrouter"


class ClassificationRequest(BaseModel):
    """Request schema for classification endpoints"""
    solution_name: str = Field(..., description="Name of the STT solution")
    solution_description: str = Field(..., description="Description of the STT solution")
    

class Step1Response(BaseModel):
    """Response for Step 1: Multi-label classification"""
    predicted_label: str
    raw_response: Optional[str] = None
    model_used: str
    trace_id: str
    
class PossibleSTT(BaseModel):
    """A possible STT with name and description"""
    name: str
    description: str = ""
    

class Step2Response(BaseModel):
    """Response for Step 2: Possible STTs evaluation"""
    possible_stts: List[PossibleSTT]
    raw_response: Optional[str] = None
    model_used: str
    trace_id: str


class Step3Response(BaseModel):
    """Response for Step 3: Multi-class classification"""
    predicted_classes: Dict[str, Any]
    raw_response: Optional[str] = None
    model_used: str
    trace_id: str


class ClassificationResponse(BaseModel):
    """Full pipeline response"""
    step_1: Optional[Step1Response] = None
    step_2: Optional[Step2Response] = None
    step_3: Optional[Step3Response] = None


class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    version: str
    timestamp: str