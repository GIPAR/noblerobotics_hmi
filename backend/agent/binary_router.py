"""Local Qwen binary routing, not Jev and not a calibrated probability.

The generated answer is constrained to integer 0 or 1. It only chooses whether
movement tools are available to the next interpretation; it never actuates.
"""
import json
import os
import time
from dataclasses import dataclass

import requests

from core.nara_pilot_contract import (
    DEFAULT_NARA_PILOT_NUM_CTX,
    DEFAULT_OLLAMA_NUM_CTX,
    ollama_num_ctx,
)

DEFAULT_OLLAMA_KEEP_ALIVE = '10m'
DEFAULT_OLLAMA_VLM_KEEP_ALIVE = '5m'


def ollama_keep_alive(*, vision: bool = False) -> str:
    """Unified Ollama keep_alive duration (10m text, 5m vision by default)."""
    if vision:
        return os.getenv('NARA_OLLAMA_VLM_KEEP_ALIVE', DEFAULT_OLLAMA_VLM_KEEP_ALIVE) or DEFAULT_OLLAMA_VLM_KEEP_ALIVE
    return os.getenv('NARA_OLLAMA_KEEP_ALIVE', DEFAULT_OLLAMA_KEEP_ALIVE) or DEFAULT_OLLAMA_KEEP_ALIVE


def extract_ollama_telemetry(payload) -> dict | None:
    """Extract bounded scalar timing/token metrics from an Ollama /api/chat JSON response."""
    if not isinstance(payload, dict):
        return None
    telemetry = {}
    for src, dst, scale in (
        ('load_duration', 'load_ms', 1e6),
        ('prompt_eval_duration', 'prompt_eval_ms', 1e6),
        ('eval_duration', 'eval_ms', 1e6),
        ('total_duration', 'total_ms', 1e6),
    ):
        val = payload.get(src)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and val >= 0:
            telemetry[dst] = round(val / scale, 2)
    for src, dst in (('prompt_eval_count', 'prompt_tokens'), ('eval_count', 'eval_tokens')):
        val = payload.get(src)
        if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
            telemetry[dst] = val
    return telemetry or None


_STATIC_ROUTER_PROMPT = (
    'Classify the FINAL communicative intent of the user message (Portuguese or English). Output ONLY 0 or 1. '
    '1 = physical robot action requested NOW: move, approach closer (chega mais perto / come closer), '
    'stand or position in front of a door (fique de frente à porta / para se posicionar de frente à porta / stand in front of the door / approach the door), '
    'turn/rotate, open/enter/cross a door, navigate to a table/chair/place, follow a corridor, or explore; '
    'also elliptical answers completing a pending/displayed door or object choice (1, 2, a da esquerda, the right one, essa, a outra, sim). '
    'Relative clauses ("onde não tem cadeira" / "where there are no chairs") or non-crossing qualifiers ("sem entrar" / "without crossing") stay 1. '
    'Infinitives, polite questions, and misspellings (fertente, esuqerda, fexada, frnot, clsoed) are still 1. '
    '0 = ordinary chat, greetings, language switches ("switch to English" / "fale em português"), '
    'questions about sensors/map/door counts ("quantas portas?" / "how many doors?"), explanations, '
    'hypothetical/quoted commands, or negated/withdrawn requests ("cancela", "do not move"). '
    'Classify ONLY the current user message; ignore past assistant refusals.'
)


@dataclass(frozen=True)
class BinaryDecision:
    value: int | None
    elapsed_ms: float
    output_tokens: int | None = None
    error: str = ''
    load_ms: float | None = None
    prompt_tokens: int | None = None


def classify_request(text, *, model, base_url, pending=False, history=None, dialogue_hint=None):
    start=time.perf_counter()
    system_prompt = _STATIC_ROUTER_PROMPT
    if pending:
        system_prompt += (
            '\nNARA is NOW waiting for a choice completing a physical request (which door to cross/approach, '
            'object to reach, or route to resume). A side, state, demonstrative (essa/a outra/it/other) or option '
            'number completes that request (1).'
        )
    elif dialogue_hint:
        # Compact structured dialogue state ONLY (e.g. displayed numbered doors/landmarks);
        # never forward historical assistant refusal prose into the router.
        system_prompt += f'\nActive discourse state: {str(dialogue_hint)[:160]}.'
    messages = [
        {'role':'system','content':system_prompt},
        {'role':'user','content':'Explique a frase "ande um metro à esquerda".'},
        {'role':'assistant','content':'0'},
        {'role':'user','content':'Estou cansado, acho melhor mudar de lugar. Por favor, ande um metro à esquerda.'},
        {'role':'assistant','content':'1'},
    ]
    if pending or dialogue_hint:
        messages.extend([
            {'role':'user','content':'Contexto: NARA listou portas observadas. Resposta: a da esquerda'},
            {'role':'assistant','content':'1'},
            {'role':'user','content':'Contexto: NARA perguntou qual porta atravessar. Resposta: 2'},
            {'role':'assistant','content':'1'},
            {'role':'user','content':'Contexto: NARA listou portas observadas. Resposta: the other one'},
            {'role':'assistant','content':'1'},
            {'role':'user','content':'Contexto: NARA perguntou qual porta atravessar. Resposta: sim'},
            {'role':'assistant','content':'1'},
        ])
    messages.append({'role':'user','content':text})
    try:
        response=requests.post(base_url.rstrip('/')+'/api/chat',json={
            'model':model,'stream':False,'think':False,'keep_alive':ollama_keep_alive(),
            'format':{'type':'integer','enum':[0,1]},
            # Match the interpreter's context size: changing it forces Ollama
            # to reload the same model between routing and tool interpretation.
            'options':{'temperature':0,'num_predict':4,'num_ctx':ollama_num_ctx(model)},
            'messages':messages,
        },timeout=(3,15))
        response.raise_for_status();payload=response.json()
        value=json.loads(payload['message']['content'])
        if payload.get('done') is False or type(value) is not int or value not in (0,1):
            raise ValueError('Invalid binary output')
        return BinaryDecision(value,round((time.perf_counter()-start)*1000,2),payload.get('eval_count'),
                              load_ms=round(payload.get('load_duration',0)/1e6,2),prompt_tokens=payload.get('prompt_eval_count'))
    except (requests.RequestException,ValueError,KeyError,TypeError):
        return BinaryDecision(None,round((time.perf_counter()-start)*1000,2),error='Roteamento local indisponível ou inválido; nenhum movimento autorizado.')
