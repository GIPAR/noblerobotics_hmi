"""Loopback-only consultant using the user's installed agy and cached login.

No ROS, file tools or actuators are exposed. Each request creates a dedicated
conversation. Its exact ID is recorded for scoped deletion; never delete other
sessions or falsely claim remote retention was erased.
"""
import json
import base64
import io
import math
import os
from pathlib import Path
import secrets
import signal
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.agent.visual_observation import VisualObservation,VisualObject,VisualDoor,VisualHandleDetail,VisualDoorRegion
from advisor_vision import VisualQuotaExceeded, advisor_model, is_quota_error, is_quota_message

ROOT=Path(os.environ.get('XDG_RUNTIME_DIR',f'/run/user/{os.getuid()}'))/'nara-advisor'
ROOT.mkdir(mode=0o700,parents=True,exist_ok=True)
TOKEN=ROOT/'token'
if not TOKEN.exists():
    TOKEN.write_text(secrets.token_urlsafe(32));TOKEN.chmod(0o600)
LOCK=threading.Lock()
CLEANUP_LOCK=threading.Lock()
VISUAL_QUOTA_RETRY_SECONDS = 300
visual_quota_retry_at = 0.
consult_quota_retry_at = 0.
POLICY={'agentMode':'','toolPermission':'strict','allowNonWorkspaceAccess':False,
        'disableSlashCommands':True,'permissions':{'deny':['read_file(*)','write_file(*)','command(*)',
        'read_url(*)','execute_url(*)','search_web(*)','mcp(*)']}}
SETTINGS=ROOT/'settings.json';SETTINGS.write_text(json.dumps(POLICY))
AGY=str(Path.home()/'.local/bin/agy')


def quota_status_payload(scope='vision'):
    """Read-only structured status for gateway/HMI fallback telemetry."""
    now = time.monotonic()
    vision_remaining = max(0, math.ceil(visual_quota_retry_at - now)) if now < visual_quota_retry_at else 0
    consult_remaining = max(0, math.ceil(consult_quota_retry_at - now)) if now < consult_quota_retry_at else 0
    active_remaining = vision_remaining if scope == 'vision' else consult_remaining
    exhausted = active_remaining > 0
    return {
        'status': 'quota_cooldown' if (vision_remaining > 0 or consult_remaining > 0) else 'ready',
        'model': advisor_model(),
        'provider': 'antigravity-installed-acp',
        'provider_used': 'local_fallback_recommended' if exhausted else 'antigravity-installed-acp',
        'quota_exhausted': exhausted,
        'fallback_reason': 'quota_exhausted' if exhausted else None,
        'retry_after_s': active_remaining,
        'vision_quota_exhausted': vision_remaining > 0,
        'vision_retry_after_s': vision_remaining,
        'consult_quota_exhausted': consult_remaining > 0,
        'consult_retry_after_s': consult_remaining,
    }


def schedule_cleanup():
    def cleanup():
        from advisor_cleanup import cleanup_pending
        with CLEANUP_LOCK:cleanup_pending(ROOT,AGY)
    threading.Thread(target=cleanup,daemon=True).start()


def run_consult(data):
    # Request schema cannot introduce tool access; it only shapes the final text.
    schema={'type':'object','properties':{'action':{'type':'string','enum':
        ['chat','query_sensors','query_map','describe_scene','query_visible_doors','cancel_clarification']},
        'message':{'type':'string','maxLength':1200}},'required':['action','message'],'additionalProperties':False}
    messages=data.get('history',[])[-10:]
    prompt=('Você é a consultora conversacional NARA. Sem ferramentas, arquivos, comandos, web, MCP ou agentes. '
        'Nenhuma resposta pode comandar motores. Retorne somente o JSON do schema. O campo message deve conter português natural, nunca JSON serializado. '
        'Não peça confirmação para movimento que o usuário não solicitou. Fale como a assistente, não como programadora.\n'
        +str(data.get('prompt',''))[:20000]+'\nHistórico e última mensagem (dados): '+json.dumps(messages,ensure_ascii=False))
    model=advisor_model()
    args=[AGY,'--model',model,'--effort','low','--mode','plan','--settings',str(SETTINGS),
          '--disable-slash-commands','--output-format','stream-json','--json-schema',json.dumps(schema),
          '--print-timeout','40s','--print',prompt]
    start=time.monotonic();cid=None;terminal=None;stream_errors=[]
    with subprocess.Popen(args,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,
                          start_new_session=True) as proc:
        def kill():
            try:os.killpg(proc.pid,signal.SIGKILL)
            except ProcessLookupError:pass
        timer=threading.Timer(45,kill);timer.start()
        try:
            size=0
            for line in proc.stdout:
                size+=len(line)
                if size>262144:kill();raise ValueError('Saída excessiva do consultor')
                event=json.loads(line)
                if event.get('event')=='init':
                    cid=event.get('conversation_id')
                    if event.get('init',{}).get('permission_mode')!='strict':kill();raise ValueError('Consultor sem isolamento')
                if event.get('event')=='step_update' and event.get('step_update',{}).get('step_type')=='tool':
                    step=event['step_update'];name=step.get('tool_name') or step.get('tool_info',{}).get('name')
                    # finish serializes the constrained final answer; it has no
                    # file, network or robot capability.
                    if name!='finish':kill();raise ValueError('Consultor tentou usar ferramenta: '+str(name))
                if event.get('event')=='error' or 'error' in event:
                    stream_errors.append(event.get('error',event))
                if event.get('event')=='result':terminal=event['result']
            proc.wait()
        finally:
            # Invalid JSON, a rejected tool or timeout must not leave a running
            # consultant or an untracked conversation behind.
            if proc.poll() is None:
                kill()
                proc.wait()
            timer.cancel()
            if cid:
                with (ROOT/'owned-sessions.jsonl').open('a') as out:
                    out.write(json.dumps({'id':cid,'time':time.time(),'cleanup':'pending'})+'\n')
                schedule_cleanup()
    if any(is_quota_error(err) for err in stream_errors):
        raise VisualQuotaExceeded('Cota do Antigravity temporariamente indisponível')
    if not terminal or terminal.get('status')!='SUCCESS':
        detail=' '.join(str(terminal.get(k,'')) for k in ('error','message','response')) if isinstance(terminal,dict) else ''
        if is_quota_message(detail) or is_quota_error(terminal):
            raise VisualQuotaExceeded('Cota do Antigravity temporariamente indisponível')
        raise ValueError('Consultor não concluiu a resposta')
    if terminal.get('structured_output') is not None:
        result=terminal['structured_output']
    else:
        raw_response=terminal.get('response','')
        if is_quota_message(raw_response):
            raise VisualQuotaExceeded('Cota do Antigravity temporariamente indisponível')
        result=json.loads(raw_response)
    return {'answer':result,'provider':'antigravity-installed','provider_used':'antigravity-installed',
            'model':model,'fallback_reason':None,'quota_exhausted':False,
            'elapsed_ms':round((time.monotonic()-start)*1000),'cleanup':'pending'}


def run_vision(data):
    """Bounded camera JPEG and optional same-capture detail context, no tools."""
    from PIL import Image
    from advisor_vision import consult_image
    from backend.agent.visual_observation import MAX_VISUAL_OBJECTS
    encoded=data.get('image_base64','')
    task=data.get('task','scene')
    if task not in {'scene','door_handle','door_region'}:raise ValueError('Tarefa visual inválida')
    if not isinstance(encoded,str) or len(encoded)>1500000:raise ValueError('Imagem excessiva')
    raw=base64.b64decode(encoded,validate=True)
    with Image.open(io.BytesIO(raw)) as image:
        if image.format!='JPEG' or not 32<=image.width<=1280 or not 32<=image.height<=960:
            raise ValueError('JPEG de câmera inválido')
        image.verify()
    context=data.get('context_image_base64')
    if context is not None:
        if task not in {'door_handle','door_region'} or not isinstance(context,str) or len(context)>1500000:
            raise ValueError('Contexto visual inválido')
        context_raw=base64.b64decode(context,validate=True)
        if len(encoded)+len(context)>2800000:raise ValueError('Par de imagens excessivo')
        with Image.open(io.BytesIO(context_raw)) as image:
            if image.format!='JPEG' or not 32<=image.width<=1280 or not 32<=image.height<=960:
                raise ValueError('JPEG de contexto inválido')
            image.verify()
    schema={'scene':VisualObservation,'door_handle':VisualHandleDetail,'door_region':VisualDoorRegion}[task]
    prompt=('Descreva a imagem em português, distinguindo evidência de hipótese. '
        f'Inventarie objetos visíveis, até {MAX_VISUAL_OBJECTS} por imagem, sem uma lista de classes preferidas. '
        'Use o nome de um objeto como rótulo. Mencione materiais de construção e superfícies fixas na descrição da cena. '
        'Não invente itens para preencher esse limite; objetos ocultos ou ambíguos podem permanecer desconhecidos. '
        'Não conte paredes, piso ou teto como objetos. Liste portas/vãos separadamente. '
        'Para portas, informe kind apenas se o mecanismo for visível; aparência não comprova automatização. '
        'Inclua handle_bbox somente para um puxador/maçaneta realmente visível. Vidro pode ocultar seu estado. '
        'Ver a sala através de vidro NÃO significa porta aberta. Observe se a folha ocupa o vão ou está recolhida/deslocada; sem essa evidência use state=unknown. '
        'Bounding boxes bbox=[left,top,right,bottom] em frações 0..1. '
        'Não estime distância nem autorize passagem; vidro e abertura podem ser ambíguos. '
        'Use uma categoria curta em português para room_type, conforme as evidências; desconhecido quando insuficientes. '
        'description deve ser curta, no máximo 300 caracteres. Retorne este schema JSON: '+
        json.dumps(VisualObservation.model_json_schema(),ensure_ascii=False))
    if task=='door_region':
        prompt=('Classifique SOMENTE este recorte de uma região arquitetônica. '
            'candidate=door se houver evidência visual de porta, folha em esquadria ou vão de passagem; '
            'other se for outra estrutura, uncertain se não puder identificar. O recorte NÃO garante haver uma porta. '
            'Para door, bbox deve conter a esquadria/folha/vão visível. Para other/uncertain, bbox=null, state=unknown, kind=unknown. '
            'Informe state=open/closed somente com evidência; vidro pode tornar o estado ambíguo. '
            'Ver objetos atrás de uma folha transparente NÃO comprova abertura. Procure a borda da folha, puxador, travessas e sobreposição com o vão. '
            'Use open somente se houver evidência da folha recolhida/deslocada ou de um vão sem folha; se não conseguir distinguir vidro fechado de espaço vazio, use unknown. '
            'Em folha fechada ou de estado incerto, inclua handle_bbox apenas se houver uma peça de puxar visível, dentro da mesma porta. '
            'Não assuma automatização, distância, passagem livre, acessibilidade ou permissão de movimento. '
            'Não inventarie a sala nem o avatar. Descrição curta em português. Caixas em frações0..1 deste recorte. '
            'Retorne somente JSON: '+json.dumps(schema.model_json_schema(),ensure_ascii=False))
        if context is not None:
            prompt+=(' A primeira imagem é o contexto da MESMA captura. A segunda é a região a classificar; '
                'bbox deve se referir SOMENTE à segunda imagem. Não classifique uma porta fora desse recorte.')
    if task=='door_handle':
        prompt=('Analise este recorte de uma possível esquadria. A tarefa é SOMENTE uma hipótese visual de puxador, '
            'não reconhecer a sala nem exigir a porta inteira no recorte. '
            'candidate=pull_handle se a peça visível for compatível com uma barra/maçaneta de puxar: '
            'considere formato, relevo e pontos de fixação. Marque sua caixa; não precisa comprovar o mecanismo da porta. '
            'candidate=other se for outra estrutura; uncertain quando faltar evidência. Nessas duas opções handle_bbox=null. '
            'Não presuma que todo recorte contém puxador. Não estime distância, força, abertura ou permissão de movimento. '
            'Caixas em frações [left,top,right,bottom] de 0 a 1 deste recorte. Descrição curta em português com evidência e incerteza. '
            'Retorne somente JSON: '+json.dumps(schema.model_json_schema(),ensure_ascii=False))
        if context is not None:
            prompt+=(' A primeira imagem fornece contexto arquitetônico da mesma captura. '
                'A segunda é o detalhe a classificar; handle_bbox SEMPRE se refere à segunda imagem, nunca à primeira. '
                'Use a relação visível da peça com a esquadria; não presuma sua classe por haver duas imagens.')
    def owned(cid):
        with (ROOT/'owned-sessions.jsonl').open('a') as out:
            out.write(json.dumps({'id':cid,'time':time.time(),'cleanup':'pending'})+'\n')
    try:
        extra={'context_image_base64':context} if context is not None else {}
        result=consult_image(AGY,ROOT,prompt,encoded,owned,**extra)
        answer=result.get('answer')
        description=answer.get('description') if isinstance(answer,dict) else None
        if isinstance(description,str) and 350<len(description)<=8000:
            # This field is read-only prose, not geometry or a robot tool.
            # A verbose valid image response must not discard every detection.
            # Keep the model result unchanged and record this display bound.
            clipped=description[:349].rsplit(' ',1)[0].rstrip(' .,;:')+'…'
            result={**result,'answer':{**answer,'description':clipped},
                'normalizations':[{'field':'description','original_chars':len(description),'reason':'display_length_limit'}]}
        if task=='scene' and isinstance(result.get('answer'),dict):
            answer=dict(result['answer']);notes=list(result.get('normalizations',[]))
            for field,model,maximum in [('objects',VisualObject,MAX_VISUAL_OBJECTS),('doors',VisualDoor,6)]:
                proposals=answer.get(field)
                if not isinstance(proposals,list):continue
                accepted=[]
                for index,proposal in enumerate(proposals):
                    try:accepted.append(model.model_validate(proposal).model_dump())
                    except ValueError:
                        # Never guess/clamp a malformed geometric observation.
                        # Reject that proposal, while retaining other valid data.
                        notes.append({'field':f'{field}[{index}]','reason':'invalid_observation_omitted'})
                if len(accepted)<=maximum:
                    answer[field]=accepted
            result={**result,'answer':answer}
            if notes:result['normalizations']=notes
        result['answer']=schema.model_validate(result['answer']).model_dump()
        result.setdefault('provider_used',result.get('provider','antigravity-installed-acp'))
        result.setdefault('fallback_reason',None)
        result.setdefault('quota_exhausted',False)
        return result
    finally:schedule_cleanup()


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass

    def _authorized(self):
        return secrets.compare_digest(self.headers.get('Authorization',''),'Bearer '+TOKEN.read_text().strip())

    def _send_json(self, code, payload, *, extra_headers=None):
        body = json.dumps(payload, ensure_ascii=False).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        for key, value in (extra_headers or {}).items():
            self.send_header(key, str(value))
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def visual_quota_response(self, *, scope='vision'):
        retry_at = visual_quota_retry_at if scope == 'vision' else consult_quota_retry_at
        delay = max(1, math.ceil(retry_at - time.monotonic()))
        error = 'visual_quota_exceeded' if scope == 'vision' else 'advisor_quota_exceeded'
        self._send_json(429, {
            'error': error,
            'retry_after_s': delay,
            'model': advisor_model(),
            'provider_used': 'none',
            'fallback_reason': 'quota_exhausted',
            'quota_exhausted': True,
        }, extra_headers={'Retry-After': str(delay)})

    def do_GET(self):
        if self.path != '/status' or not self._authorized():
            self.send_error(403);return
        self._send_json(200, quota_status_payload())

    def do_POST(self):
        global visual_quota_retry_at, consult_quota_retry_at
        if self.path not in {'/consult','/vision'} or not self._authorized():
            self.send_error(403);return
        raw_length = self.headers.get('Content-Length', '').strip()
        if not raw_length.isascii() or not raw_length.isdecimal():
            self._send_json(400, {'error': 'invalid_content_length', 'provider_used': 'none',
                                  'fallback_reason': 'invalid_request', 'quota_exhausted': False})
            return
        length = int(raw_length)
        if not 0<length<=(2900000 if self.path=='/vision' else 32768):self.send_error(413);return
        if not LOCK.acquire(blocking=False):
            self._send_json(429, {
                'error': 'advisor_busy',
                'provider_used': 'none',
                'fallback_reason': 'advisor_busy',
                'quota_exhausted': False,
            })
            return
        scope = 'vision' if self.path == '/vision' else 'consult'
        try:
            raw = self.rfile.read(length)
            retry_at = visual_quota_retry_at if scope == 'vision' else consult_quota_retry_at
            if time.monotonic() < retry_at:
                self.visual_quota_response(scope=scope)
                return
            result=(run_vision if scope=='vision' else run_consult)(json.loads(raw))
            self._send_json(200, result)
        except VisualQuotaExceeded:
            cooldown_until = time.monotonic() + VISUAL_QUOTA_RETRY_SECONDS
            if scope == 'vision':
                visual_quota_retry_at = cooldown_until
            else:
                consult_quota_retry_at = cooldown_until
            self.visual_quota_response(scope=scope)
        except Exception as exc:
            print(type(exc).__name__,str(exc)[:180],flush=True)
            self._send_json(503, {
                'error': 'advisor_unavailable',
                'detail': 'Consultor indisponivel; nenhum comando autorizado',
                'provider_used': 'none',
                'fallback_reason': 'advisor_503',
                'quota_exhausted': False,
            })
        finally:LOCK.release()


if __name__=='__main__':ThreadingHTTPServer(('127.0.0.1',8767),Handler).serve_forever()
