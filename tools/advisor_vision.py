"""Bounded ACP image consultation. No robot tools or client filesystem access.

Text print mode does not support images in installed agy 1.5.8. ACP carries
image blocks natively; model output is parsed by the caller's Pydantic schema.
"""
import json,os,select,signal,subprocess,time
import re


class VisualQuotaExceeded(ValueError):
    """The ACP returned a quota or rate-limit notice in place of the result."""


_QUOTA_RE = re.compile(
    r'RESOURCE_EXHAUSTED|\bquota\b|rate[\s_-]*limit|\btoo\s+many\s+requests\b|\b429\b'
    r'|(?:usage|credit|capacity)[\s_-]+(?:limit|exhausted)',
    re.IGNORECASE,
)


def is_quota_message(text):
    return bool(text) and bool(_QUOTA_RE.search(str(text)))


def is_quota_error(error):
    if not isinstance(error, dict):
        return is_quota_message(error)
    if error.get('code') == 429:
        return True
    parts = [str(error.get('message', ''))]
    if 'data' in error:
        try:
            parts.append(json.dumps(error['data'], ensure_ascii=False))
        except (TypeError, ValueError):
            parts.append(str(error['data']))
    return is_quota_message(' '.join(parts))


def advisor_model():
    return os.getenv('NARA_ADVISOR_MODEL', '').strip() or 'gemini-4-hydrogen-low'


def parse_visual_answer(answer):
    """Accept one JSON object with the wrappers observed in ACP output."""
    answer = re.sub(r'^\[[0-9]{1,3}\][ \t]*\r?\n', '', answer.strip(), count=1).strip()
    if answer.startswith('⚠') and is_quota_message(answer):
        raise VisualQuotaExceeded('Cota visual do Antigravity temporariamente indisponível')
    lines = answer.splitlines()
    if len(lines) >= 3 and lines[0].strip().lower() in {'```', '```json'} and lines[-1].strip() == '```':
        answer = '\n'.join(lines[1:-1])
    try:
        parsed = json.loads(answer)
    except json.JSONDecodeError:
        if is_quota_message(answer):
            raise VisualQuotaExceeded('Cota visual do Antigravity temporariamente indisponível') from None
        raise
    if not isinstance(parsed, dict):
        raise ValueError('A resposta visual deve conter um objeto JSON')
    return parsed


def consult_image(agy,root,prompt,image_base64,on_owned_session,timeout=40,*,context_image_base64=None):
    model = advisor_model()
    process=subprocess.Popen([agy,'acp','--stdio','--disable-telemetry'],cwd=root,
        stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,start_new_session=True)
    buffer=b'';serial=0;deadline=time.monotonic()+timeout;chunks=[];sid=None
    def send(message):
        process.stdin.write((json.dumps(message,ensure_ascii=False)+'\n').encode());process.stdin.flush()
    def request(method,params):
        nonlocal serial,buffer
        serial+=1;identifier=serial
        send({'jsonrpc':'2.0','id':identifier,'method':method,'params':params})
        while time.monotonic()<deadline:
            if b'\n' not in buffer:
                if not select.select([process.stdout],[],[],.2)[0]:continue
                chunk=os.read(process.stdout.fileno(),65536)
                if not chunk:raise ValueError('Antigravity ACP encerrou sem resposta')
                buffer+=chunk
                if len(buffer)>1048576:raise ValueError('Saída ACP excessiva')
            while b'\n' in buffer:
                line,buffer=buffer.split(b'\n',1)
                if not line:continue
                message=json.loads(line)
                if message.get('method')=='session/request_permission':
                    send({'jsonrpc':'2.0','id':message['id'],'result':{'outcome':{'outcome':'cancelled'}}})
                    raise ValueError('Consultor visual tentou usar ferramenta')
                if message.get('method') and 'id' in message:
                    send({'jsonrpc':'2.0','id':message['id'],'error':{'code':-32601,'message':'Client tools disabled'}})
                    raise ValueError('Consultor visual solicitou recurso externo')
                if message.get('method')=='session/update':
                    update=message['params']['update'];kind=update.get('sessionUpdate')
                    if kind in ('tool_call','tool_call_update'):raise ValueError('Ferramentas não permitidas na consulta visual')
                    if kind=='agent_message_chunk' and update.get('content',{}).get('type')=='text':
                        chunks.append(update['content']['text'])
                        if sum(map(len,chunks))>16384:raise ValueError('Resposta visual excessiva')
                if message.get('id')==identifier:
                    if 'error' in message:
                        if is_quota_error(message['error']):
                            raise VisualQuotaExceeded('Cota visual do Antigravity temporariamente indisponível')
                        raise ValueError('ACP: '+str(message['error'].get('message','erro'))[:180])
                    return message.get('result',{})
        raise TimeoutError('Prazo da consulta visual excedido')
    start=time.monotonic()
    try:
        capabilities=request('initialize',{'protocolVersion':1,'clientCapabilities':{
            'fs':{'readTextFile':False,'writeTextFile':False},'terminal':False},
            'clientInfo':{'name':'nara-vision','version':'1'}})
        if not capabilities.get('agentCapabilities',{}).get('promptCapabilities',{}).get('image'):
            raise ValueError('Antigravity sem suporte ACP a imagens')
        session=request('session/new',{'cwd':str(root),'mcpServers':[]});sid=session['sessionId'];on_owned_session(sid)
        request('session/set_model',{'sessionId':sid,'modelId':model})
        request('session/set_mode',{'sessionId':sid,'modeId':'plan'})
        blocks=[{'type':'text','text':'Analise SOMENTE as imagens anexadas. Sem ferramentas, arquivos, web ou comandos. Retorne apenas JSON válido. '+prompt}]
        if context_image_base64 is not None:
            blocks.extend([{'type':'text','text':'Imagem 1: contexto visual da MESMA captura; não retornar caixas nesta imagem.'},
                {'type':'image','mimeType':'image/jpeg','data':context_image_base64},
                {'type':'text','text':'Imagem 2: recorte de detalhe. Todas as caixas da resposta são frações desta segunda imagem.'}])
        blocks.append({'type':'image','mimeType':'image/jpeg','data':image_base64})
        result=request('session/prompt',{'sessionId':sid,'prompt':blocks})
        text_output=''.join(chunks)
        if result.get('stopReason')!='end_turn':
            if is_quota_message(text_output) or is_quota_error(result):
                raise VisualQuotaExceeded('Cota visual do Antigravity temporariamente indisponível')
            raise ValueError('Consulta visual incompleta')
        return {'answer':parse_visual_answer(text_output),'provider':'antigravity-installed-acp',
            'provider_used':'antigravity-installed-acp','model':model,
            'fallback_reason':None,'quota_exhausted':False,
            'elapsed_ms':round((time.monotonic()-start)*1000),'cleanup':'pending'}
    finally:
        if process.poll() is None:
            os.killpg(process.pid,signal.SIGTERM)
            try:process.wait(timeout=2)
            except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()
        for stream in (process.stdin,process.stdout):stream.close()
