"""Host-installed Antigravity consultant; never exposes robot execution tools."""
import os
from pathlib import Path
import requests


def consult(prompt, history, schema):
    token=Path(os.environ['NARA_ADVISOR_TOKEN_FILE']).read_text().strip()
    response=requests.post('http://127.0.0.1:8767/consult',
        headers={'Authorization':'Bearer '+token},
        json={'prompt':prompt,'history':history,'schema':schema},timeout=(2,55))
    response.raise_for_status()
    return response.json()


def inspect_image(image_base64,*,task='scene',context_image_base64=None):
    """Camera image only; response has no actuation fields."""
    from backend.agent.visual_observation import VisualObservation,VisualHandleDetail,VisualDoorRegion
    schemas={'scene':VisualObservation,'door_handle':VisualHandleDetail,'door_region':VisualDoorRegion}
    if task not in schemas:raise ValueError('Unknown visual task')
    if context_image_base64 is not None and task not in {'door_handle','door_region'}:raise ValueError('Context image requires a focused visual task')
    token=Path(os.environ['NARA_ADVISOR_TOKEN_FILE']).read_text().strip()
    payload={'image_base64':image_base64,'task':task}
    if context_image_base64 is not None:payload['context_image_base64']=context_image_base64
    response=requests.post('http://127.0.0.1:8767/vision',
        headers={'Authorization':'Bearer '+token},json=payload,timeout=(2,45))
    response.raise_for_status();result=response.json()
    result['answer']=schemas[task].model_validate(result['answer']).model_dump()
    return result
