from fastapi import APIRouter, HTTPException, Depends
from typing import Optional, Dict, Any

from ..schemas import (
    ClassificationRequest,
    Step1Response,
    Step2Response, 
    Step3Response,
    ClassificationResponse
)
from ..dependencies import (
    get_settings, 
    get_model, 
    get_prompt_loader,
    Settings,
    MLflowPromptLoader
)

# Import your existing classification logic
import sys
from pathlib import Path
project_root = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(project_root / "src"))

from utils import STTClassification

router = APIRouter(prefix="/classify", tags=["classification"])

@router.post("/step_1", response_model=Step1Response)
async def classify_step_1(
    request: ClassificationRequest,
    settings: Settings = Depends(get_settings),
    prompt_loader: MLflowPromptLoader = Depends(get_prompt_loader)
):
    """
    Step 1: Multi-label classification
    Identifies which STT categories apply to the solution.
    """
    try:
        # print("Loading config file")
        # Load prompts from MLflow registry
        prompt_config = prompt_loader.load_prompts_for_step('step_1')
        
        model_config = settings.get_model_step_config('step_1')
        model = get_model(model_config)
        
        # print("Preparing STT CLassification")
        classifier = STTClassification(
            model=model,
            prompt=prompt_config['prompt'],
            step_num='step_1'
        )
        
        # print("Before classification")
        # Execute classification
        output, trace_id = classifier.classify(
            solution_name=request.solution_name,
            solution_description=request.solution_description
        )
        
        success = False if output.startswith("error:") else True
            
        prompt_loader.get_tracker('step_1').set_trace_tag(trace_id, "success", str(success))
        
        return Step1Response(
            predicted_label=output,
            raw_response=str(output),
            trace_id=trace_id,
            model_used=model_config['name']
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/step_2", response_model=Step2Response)
async def classify_step_2(
    request: ClassificationRequest,
    settings: Settings = Depends(get_settings),
    prompt_loader: MLflowPromptLoader = Depends(get_prompt_loader)
):
    """
    Step 2: Possible STTs evaluation
    Evaluates which specific STTs are possible for the solution.
    """
    try:
        # Load prompts from MLflow registry
        prompt_config = prompt_loader.load_prompts_for_step('step_2')
        
        model_config = settings.get_model_step_config('step_2')
        model = get_model(model_config)
        
        classifier = STTClassification(
            model=model,
            prompt=prompt_config['prompt'],
            step_num='step_2'
        )
        
        # Execute classification
        output, trace_id = classifier.classify(
            solution_name=request.solution_name,
            solution_description=request.solution_description
        )
        
        success = False if output[0]['name'] == "error" else True
            
        prompt_loader.get_tracker('step_2').set_trace_tag(trace_id, "success", str(success))
        
        return Step2Response(
            possible_stts=output,
            raw_response=str(output),
            trace_id=trace_id,
            model_used=model_config['name']
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/step_3", response_model=Step3Response)
async def classify_step_3(
    request: ClassificationRequest,
    settings: Settings = Depends(get_settings),
    prompt_loader: MLflowPromptLoader = Depends(get_prompt_loader)
):
    """
    Step 3: Multi-class classification
    Determines the final STT classification.
    """
    try:
        # Load prompts from MLflow registry
        prompt_config = prompt_loader.load_prompts_for_step('step_3')
        
        model_config = settings.get_model_step_config('step_3')
        model = get_model(model_config)
        
        classifier = STTClassification(
            model=model,
            prompt=prompt_config['prompt'],
            step_num='step_3',
            system_prompt=prompt_config['system_prompt']
        )
        
        # Execute classification
        output, trace_id = classifier.classify(
            solution_name=request.solution_name,
            solution_description=request.solution_description
        )
        
        success = False if 'error' in output else True
            
        prompt_loader.get_tracker('step_3').set_trace_tag(trace_id, "success", str(success))
        
        return Step3Response(
            predicted_classes=output,
            raw_response=str(output),
            trace_id=trace_id,
            model_used=model_config['name']
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/full", response_model=ClassificationResponse)
async def classify_full_pipeline(
    request: ClassificationRequest,
    settings: Settings = Depends(get_settings),
    prompt_loader: MLflowPromptLoader = Depends(get_prompt_loader)
):
    """
    Run the complete classification pipeline (all 3 steps).
    """
    step1 = await classify_step_1(request, settings, prompt_loader)
    step2 = await classify_step_2(request, settings, prompt_loader)
    step3 = await classify_step_3(request, settings, prompt_loader)
    
    return ClassificationResponse(
        solution_name=request.solution_name,
        step_1=step1,
        step_2=step2,
        step_3=step3
    )