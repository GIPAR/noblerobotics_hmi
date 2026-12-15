"""On-demand visual handle detail, remapped to the original calibrated image.

The full-scene model proposes a door ROI. This bounded refinement can improve
its handle hypothesis, never assert clearance, metric pose or permission.
"""
import base64,copy,hashlib,math
import json
import os
import cv2,numpy as np
import requests


def _box(value):
    if not isinstance(value,(list,tuple)) or len(value)!=4:return None
    if not all(isinstance(v,(float,int)) and not isinstance(v,bool) and math.isfinite(v) for v in value):return None
    l,t,r,b=map(float,value)
    return (l,t,r,b) if 0<=l<r<=1 and 0<=t<b<=1 else None


def _matches_component(proposed, measured):
    left,top,right,bottom=measured
    a,c,d,e=proposed
    overlap=max(0,min(right,d)-max(left,a))*max(0,min(bottom,e)-max(top,c))
    return overlap>=.4*(right-left)*(bottom-top)


def selected_jamb_region(frames,packet,target_id,frame_id,now,*,fallback_door=None):
    """Freeze the selected jamb ROI in THIS RGB-D packet, not a later image.

    This is only a visual question for the model. Depth-corroborated jambs do
    not establish a leaf, a handle, or clearance to move.
    """
    if not isinstance(target_id,str) or not target_id:return None
    from nara_detection_preview import project_measured_doors
    # Filter by identity before the overlay's spatial deduplication. A nearby
    # provisional contour must not hide the selected metric portal.
    selected = [
        {'received_at': frame['received_at'], 'doors': [
            door for field in ('doors', 'door_candidates') for door in frame.get(field, ())
            if door.get('id') == target_id and door.get('frame_id') == frame_id
        ]}
        for frame in frames
    ]
    door=next(iter(project_measured_doors(selected,packet,now)),None)
    if (door is None and isinstance(fallback_door, dict)
            and fallback_door.get('frame_id') == frame_id
            and fallback_door.get('frame_outline_3d') is not None):
        door=next(iter(project_measured_doors(
            [{'received_at': now, 'doors': [{**fallback_door, 'id': target_id}]}],
            packet, now)), None)
    if door is None or _box(door.get('bbox')) is None:return None
    return {'bbox':copy.deepcopy(door['bbox']),'support_polygon':copy.deepcopy(door.get('frame_outline')),
            'prior_observation_id':target_id,'proposal_origin':'current_rgbd_jamb',
            'capture_stamp_s':packet[4],'frame_id':frame_id}


def augment_door_proposals(proposals,prior_candidates):
    """Reobserved ROIs supplement omissions; never override a current door."""
    result=copy.deepcopy(proposals)
    for prior in prior_candidates:
        a=_box(prior.get('bbox'))
        if a is None:continue
        matches=False
        for proposal in result:
            b=_box(proposal.get('bbox'))
            if b is None:continue
            overlap=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
            if overlap/max(1e-9,min((a[2]-a[0])*(a[3]-a[1]),(b[2]-b[0])*(b[3]-b[1])))>.5:
                matches=True;break
        if not matches:result.append(copy.deepcopy(prior))
    return result


def support_door_regions(proposals,region):
    """Restrict a corresponding current visual box; no replacement or label."""
    result=copy.deepcopy(proposals);parent=_box(region.get('bbox'))
    if parent is None or region.get('support_polygon') is None:return result
    l,t,r,b=parent
    for proposal in result:
        box=_box(proposal.get('bbox'))
        if box is None or proposal.get('state') not in {'closed','unknown'}:continue
        if proposal.get('prior_observation_id') not in {None,region.get('prior_observation_id')}:continue
        a,c,d,e=box;cx,cy=(a+d)/2,(c+e)/2
        overlap=max(0,min(r,d)-max(l,a))*max(0,min(b,e)-max(t,c))
        if l<=cx<=r and t<=cy<=b and overlap>=.5*min((r-l)*(b-t),(d-a)*(e-c)):
            proposal['support_polygon']=copy.deepcopy(region['support_polygon'])
            proposal['prior_observation_id']=region['prior_observation_id']
    return result


def inspect_door_region(rgb,region,inspect_image,*,depth=None,k=None,transform=None):
    """One fresh classification of a measured ROI, remapped to sensor pixels.

    This does not carry a historical handle into a new view. The positive box
    still needs surface and handle support before any metric evidence is stored.
    """
    record={'proposal_origin':region.get('proposal_origin'),'prior_observation_id':region.get('prior_observation_id')}
    parent=_box(region.get('bbox'))
    if parent is None or region.get('proposal_origin') not in {'depth_corroborated_region_only','current_rgbd_jamb'}:return [],record
    h,w=rgb.shape[:2];l,t,r,b=parent
    dx=max((r-l)*.16,.05)
    dy_top=max((b-t)*.10,.04)
    dy_bottom=max((b-t)*.16,.06)
    x0,x1=max(0,int((l-dx)*w)),min(w,int(math.ceil((r+dx)*w)))
    y0,y1=max(0,int((t-dy_top)*h)),min(h,int(math.ceil((b+dy_bottom)*h)))
    if min(x1-x0,y1-y0)<16:return [],record
    record['crop_pixels']=[x0,y0,x1,y1]
    crop=rgb[y0:y1,x0:x1];scale=640/max(crop.shape[:2])
    crop=cv2.resize(crop,(round(crop.shape[1]*scale),round(crop.shape[0]*scale)))
    ok,encoded=cv2.imencode('.jpg',cv2.cvtColor(crop,cv2.COLOR_RGB2BGR))
    if not ok:return [],record
    record['image_sha256']=hashlib.sha256(encoded).hexdigest()
    try:
        from backend.agent.visual_observation import VisualDoorRegion
        reply=inspect_image(base64.b64encode(encoded).decode());record['reply']=reply
        answer=VisualDoorRegion.model_validate(reply.get('answer',{}))
        record['classification']=answer.model_dump(exclude_unset=True)
        if answer.candidate!='door':return [],record
        a,c,d,e=answer.bbox
        box=[(x0+a*(x1-x0))/w,(y0+c*(y1-y0))/h,(x0+d*(x1-x0))/w,(y0+e*(y1-y0))/h]
        cx,cy=(box[0]+box[2])/2,(box[1]+box[3])/2
        if not l<=cx<=r or not t<=cy<=b:
            record['rejected']='visual_box_outside_selected_region';return [],record
        proposal={'bbox':box,'state':answer.state,'kind':answer.kind,'handle_bbox':None,
            'proposal_origin':'target_region_visual_confirmation',
            'prior_observation_id':region['prior_observation_id']}
        for field in ('passage_class','floor_continues_unbroken','glass_cues_visible','interior_clearly_visible'):
            val=getattr(answer,field,None)
            if val is not None:
                proposal[field]=val
        if region.get('support_polygon') is not None:proposal['support_polygon']=copy.deepcopy(region['support_polygon'])
        if answer.handle_bbox is not None and depth is not None and k is not None and transform is not None:
            from nara_closed_doors import handle_candidates
            x0h,y0h,x1h,y1h=answer.handle_bbox
            proposed=((x0+x0h*(x1-x0))/w,(y0+y0h*(y1-y0))/h,
                      (x0+x1h*(x1-x0))/w,(y0+y1h*(y1-y0))/h)
            measured=handle_candidates(depth,k,transform,box,support_polygon=proposal.get('support_polygon'))
            if len(measured)==1 and _matches_component(proposed,measured[0]['bbox']):
                proposal.update(handle_bbox=measured[0]['bbox'],handle_evaluation='pull_handle')
                record['handle_confirmation']='current_rgbd_component'
        return [proposal],record
    except Exception as exc:
        record['error']=type(exc).__name__;return [],record


def _parse_int_box_1000(box, field_name):
    if box is None:
        return None
    if not isinstance(box, list) or len(box) != 4 or any(isinstance(v, bool) for v in box):
        raise ValueError(f'Expected integer {field_name} coordinates from 0 to 1000')
    if all(type(v) is int and 0 <= v <= 1000 for v in box):
        return [v / 1000.0 for v in box]
    if all(isinstance(v, (int, float)) and math.isfinite(v) and 0.0 <= float(v) <= 1.0 for v in box):
        return [float(v) for v in box]
    raise ValueError(f'Expected integer {field_name} coordinates from 0 to 1000')


def _extract_last_json_object(text):
    """Extract the final JSON object from either pure JSON or observe-then-JSON text."""
    if not isinstance(text, str):
        raise ValueError('Expected string content from local door region classifier')
    stripped = text.strip()
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    last_obj = None
    idx = 0
    n = len(stripped)
    while idx < n:
        pos = stripped.find('{', idx)
        if pos < 0:
            break
        try:
            obj, end = decoder.raw_decode(stripped, pos)
            if isinstance(obj, dict):
                last_obj = obj
            idx = max(pos + 1, end)
        except json.JSONDecodeError:
            idx = pos + 1
    if last_obj is None:
        raise ValueError('No JSON object found in local door region response')
    return last_obj


def _local_vlm_num_ctx(model):
    """Cap default local VLM context at 2048 unless explicitly overridden by env."""
    from backend.agent.binary_router import ollama_num_ctx

    raw_vlm = os.getenv('NARA_VLM_NUM_CTX', '').strip()
    if raw_vlm:
        try:
            val = int(raw_vlm)
            if val > 0:
                return max(1024, min(4096, val))
        except ValueError:
            pass
    if os.getenv('NARA_OLLAMA_NUM_CTX', '').strip():
        return ollama_num_ctx(model)
    return max(1024, min(2048, int(ollama_num_ctx(model))))


def inspect_local_door_region(image, model, *, base_url=None):
    """Classify a focused frontal doorway crop with local Ollama (qwen3.5:2b).

    Uses unconstrained observe-then-JSON decoding (avoiding grammar-lock visual
    blindness on 2B VLMs per Tam et al., 2024) followed by strict Pydantic
    validation. Cleanly distinguishes open_passage vs closed_solid vs
    closed_glass vs uncertain. Never outputs coordinates or motor authority
    outside normalized image boxes.
    """
    from backend.agent.binary_router import ollama_keep_alive, ollama_num_ctx
    from backend.agent.visual_observation import VisualFrontalDoorRegion

    prompt = (
        'Look at the doorway in this frontal camera crop.\n'
        'First, write 2 short sentences answering:\n'
        '1) Is there a closed door leaf or glass door/pane/inner frame/horizontal bar/bottom rail/handle '
        'blocking the doorway, or is it a completely empty open doorway?\n'
        '2) List specifically what you see inside the doorway opening.\n\n'
        'Then on a new line output ONLY one JSON object matching your observation with exact keys:\n'
        '{"candidate":"door"|"other"|"uncertain","bbox":[left,top,right,bottom],"handle_bbox":null|[l,t,r,b],'
        '"state":"open"|"closed"|"unknown","kind":"glass_sliding"|"solid"|"unknown",'
        '"passage_class":"open_passage"|"closed_solid"|"closed_glass"|"uncertain",'
        '"floor_continues_unbroken":true|false,"glass_cues_visible":true|false,"interior_clearly_visible":true|false,'
        '"description":"resumo curto em português"}\n'
        'Rules: Always set candidate="door" whenever a doorway/passage frame is visible '
        '(including empty open doorways without a leaf); set candidate="other" ONLY if there is no doorway at all. '
        'bbox and handle_bbox use integers 0..1000. '
        'Use passage_class="closed_glass", state="closed", kind="glass_sliding", glass_cues_visible=true '
        'whenever any glass pane, inner frame, horizontal bar, bottom rail, reflection, or pull handle is present. '
        'Use passage_class="closed_solid", state="closed", kind="solid" if an opaque solid door blocks the opening. '
        'Use passage_class="open_passage", state="open", kind="unknown", glass_cues_visible=false, '
        'floor_continues_unbroken=true, interior_clearly_visible=true, handle_bbox=null '
        'ONLY when the opening is completely empty and unobstructed. '
        'Use passage_class="uncertain", state="unknown", kind="unknown" if ambiguous.'
    )
    payload = {
        'model': model,
        'stream': False,
        'think': False,
        'keep_alive': ollama_keep_alive(vision=True),
        'options': {'temperature': 0, 'num_predict': 420, 'num_ctx': _local_vlm_num_ctx(model)},
        'messages': [{'role': 'user', 'images': [image], 'content': prompt}],
    }
    url = (base_url or os.getenv('OLLAMA_BASE_URL', 'http://localhost:11434')).rstrip('/')
    response = requests.post(f'{url}/api/chat', json=payload, timeout=(3, 25))
    response.raise_for_status()
    raw = response.json()
    if raw.get('done') is False or raw.get('done_reason') == 'length':
        raise ValueError('Local door region inference did not complete')
    answer = _extract_last_json_object(raw['message']['content'])
    if not isinstance(answer, dict):
        raise ValueError('Expected JSON object from local door region classifier')
    # Normalize non-door local VLM responses fail-closed: small 2B models often
    # emit a stray bbox when candidate != 'door'. Positive 'door' responses stay
    # strictly validated by VisualFrontalDoorRegion so contradictory cues fail closed.
    candidate = str(answer.get('candidate') or 'uncertain').strip().lower()
    if candidate not in {'door', 'other', 'uncertain'}:
        candidate = 'uncertain'
    answer['candidate'] = candidate
    if candidate != 'door':
        answer['bbox'] = None
        answer['handle_bbox'] = None
        answer['state'] = 'unknown'
        answer['kind'] = 'unknown'
        answer['passage_class'] = 'uncertain'
        answer['floor_continues_unbroken'] = False
        answer['interior_clearly_visible'] = False
        answer['glass_cues_visible'] = bool(answer.get('glass_cues_visible', False))
    else:
        answer['bbox'] = _parse_int_box_1000(answer.get('bbox'), 'bbox')
        answer['handle_bbox'] = _parse_int_box_1000(answer.get('handle_bbox'), 'handle_bbox')
    desc = answer.get('description')
    if isinstance(desc, str) and desc.strip():
        cleaned = desc.strip()
        if cleaned.lower().startswith('portuguese:'):
            cleaned = cleaned.split(':', 1)[1].strip()
        answer['description'] = cleaned or 'Observação visual local da porta.'
    else:
        answer['description'] = 'Observação visual local da porta.'
    validated = VisualFrontalDoorRegion.model_validate(answer)
    return {'provider': 'ollama', 'model': model, 'answer': validated.model_dump(exclude_unset=True)}


def classify_frontal_door_packet(
    packet,
    target_id,
    door_geom,
    *,
    frame_id=None,
    frames=(),
    model=None,
    inspect_fn=None,
    now=None,
):
    """Run one close-range frontal classification on a calibrated RGB-D packet.

    Pure perception helper (holds no locks, sends no motion). Returns a bounded
    verdict dict suitable for real-sensor opening confirmation.
    """
    import time as _time
    if packet is None or not isinstance(packet, tuple) or len(packet) < 6:
        return {'target_id': target_id, 'error': 'missing_packet', 'passage_class': 'uncertain', 'state': 'unknown'}
    rgb, depth, k, transform, stamp_s, received_at = packet[:6]
    resolved_frame = frame_id or (door_geom.get('frame_id') if isinstance(door_geom, dict) else None)
    check_now = _time.monotonic() if now is None else float(now)
    region = selected_jamb_region(frames, packet, target_id, resolved_frame, check_now, fallback_door=door_geom)
    if region is None:
        return {
            'target_id': target_id,
            'frame_id': resolved_frame,
            'stamp_s': stamp_s,
            'received_at': received_at,
            'error': 'missing_jamb_region',
            'passage_class': 'uncertain',
            'state': 'unknown',
        }
    if inspect_fn is None:
        vlm_model = model or os.getenv('NARA_VLM_MODEL', 'qwen3.5:2b')
        if os.getenv('NARA_VLM_PROVIDER', 'ollama') == 'antigravity':
            from backend.agent.advisor_client import inspect_image
            inspect_fn = lambda img: inspect_image(img, task='door_region')
        else:
            inspect_fn = lambda img: inspect_local_door_region(img, vlm_model)
    proposals, record = inspect_door_region(rgb, region, inspect_fn, depth=depth, k=k, transform=transform)
    classification = record.get('classification') or {}
    return {
        'target_id': target_id,
        'frame_id': resolved_frame,
        'stamp_s': float(stamp_s),
        'received_at': float(received_at),
        'candidate': classification.get('candidate', 'uncertain'),
        'state': classification.get('state', 'unknown'),
        'kind': classification.get('kind', 'unknown'),
        'passage_class': classification.get('passage_class', 'uncertain'),
        'floor_continues_unbroken': classification.get('floor_continues_unbroken'),
        'glass_cues_visible': classification.get('glass_cues_visible'),
        'interior_clearly_visible': classification.get('interior_clearly_visible'),
        'handle_bbox': proposals[0].get('handle_bbox') if proposals else classification.get('handle_bbox'),
        'description': classification.get('description', ''),
        'image_sha256': record.get('image_sha256'),
        'error': record.get('error') or record.get('rejected'),
        'proposals': proposals,
        'record': record,
    }


def inspect_local_handle(image, model):
    """Classify one crop with Ollama and return normalized image coordinates."""
    from backend.agent.binary_router import ollama_keep_alive, ollama_num_ctx
    from backend.agent.visual_observation import VisualHandleDetail

    schema = VisualHandleDetail.model_json_schema()
    schema['properties']['handle_bbox']['anyOf'][0]['items'] = {'type':'integer','minimum':0,'maximum':1000}
    prompt = ('Inspect this image crop near an observed doorway. Is there a visible pull handle used to '
              'slide or open a door? Distinguish a handle from frame edges, brackets and background. '
              'Only choose pull_handle if you see a distinct graspable bar or handle, mark a tight bounding '
              'box around just the handle. Use integer coordinates from 0 to 1000 relative to this image. '
              'If uncertain use uncertain and null box. Write a short description of the evidence.')
    payload = {'model':model,'stream':False,'think':False,'keep_alive':ollama_keep_alive(vision=True),'format':schema,
               'options':{'temperature':0,'num_predict':512,'num_ctx':_local_vlm_num_ctx(model)},
               'messages':[{'role':'user','images':[image],'content':prompt}]}
    url = os.getenv('OLLAMA_BASE_URL','http://localhost:11434').rstrip('/')
    response = requests.post(f'{url}/api/chat', json=payload, timeout=(3,20))
    response.raise_for_status()
    answer = json.loads(response.json()['message']['content'])
    if (box := answer.get('handle_bbox')) is not None:
        if not isinstance(box,list) or not all(type(value) is int and 0<=value<=1000 for value in box):
            raise ValueError('Expected integer image coordinates from 0 to 1000')
        answer['handle_bbox'] = [value/1000 for value in box]
    return {'provider':'ollama','model':model,'answer':VisualHandleDetail.model_validate(answer).model_dump()}


def refine_handles(rgb,proposals,inspect_image,*,max_calls=2,depth=None,k=None,transform=None,
                   require_unique_component=False):
    if not isinstance(max_calls,int) or isinstance(max_calls,bool) or not 0<=max_calls<=2:raise ValueError('At most two detail views')
    result=copy.deepcopy(proposals);evidence=[];h,w=rgb.shape[:2]
    for proposal in result:
        if len(evidence)>=max_calls:break
        parent=_box(proposal.get('bbox'))
        if parent is None or proposal.get('state') not in {'closed','unknown'}:continue
        l,t,r,b=parent;dx=(r-l)*.15;dy=(b-t)*.10
        x0,x1=max(0,int((l-dx)*w)),min(w,int(math.ceil((r+dx)*w)))
        y0,y1=max(0,int((t-dy)*h)),min(h,int(math.ceil((b+dy)*h)))
        candidate=None
        if depth is not None and k is not None and transform is not None:
            from nara_closed_doors import handle_candidates
            measured=handle_candidates(depth,k,transform,parent,support_polygon=proposal.get('support_polygon'))
            if not measured and proposal.get('prior_handle_position') is not None:
                measured=handle_candidates(depth,k,transform,parent,support_polygon=proposal.get('support_polygon'),
                                           prior_position=proposal['prior_handle_position'])
            # Multiple foreground candidates are ambiguous; retain the full
            # architectural context instead of guessing which one is a grip.
            if len(measured)==1:
                candidate=measured[0];a,c,d,e=candidate['bbox']
                # Square crops preserve the model's localization on a thin bar.
                # Shift the crop at image edges instead of changing its shape.
                span=max((d-a)*w,(e-c)*h)
                # Keep the model's centered square on a pixel boundary. An
                # even side gives the same amount of context on either side.
                context_side=2*round(1.15*span) if require_unique_component else math.ceil(2.3*span)
                side=min(w,h,max(48,context_side))
                if span < side:
                    x0=min(w-side,max(0,round((a+d)*w/2-side/2)))
                    y0=min(h-side,max(0,round((c+e)*h/2-side/2)))
                    x1,y1=x0+side,y0+side
        if require_unique_component and candidate is None:continue
        if x1-x0<12 or y1-y0<12:continue
        crop=rgb[y0:y1,x0:x1]
        # More model attention, no invented sensor resolution or changed K.
        scale=640/max(crop.shape[:2]);crop=cv2.resize(crop,(round(crop.shape[1]*scale),round(crop.shape[0]*scale)))
        ok,encoded=cv2.imencode('.jpg',cv2.cvtColor(crop,cv2.COLOR_RGB2BGR))
        if not ok:continue
        record={'crop_pixels':[x0,y0,x1,y1],'image_sha256':hashlib.sha256(encoded).hexdigest()}
        if candidate:record['geometric_candidate']=candidate
        evidence.append(record)
        try:
            reply=inspect_image(base64.b64encode(encoded).decode());record['reply']=reply
            handles=[]
            from backend.agent.visual_observation import VisualHandleDetail
            detail=VisualHandleDetail.model_validate(reply.get('answer',{}))
            proposal['handle_evaluation']=detail.candidate
            if detail.candidate=='other':
                # An explicit rejection must not leave the scene model's
                # earlier box available for metric handle support.
                proposal['handle_bbox']=None
            if detail.candidate=='pull_handle':
                handle=detail.handle_bbox
                remap=lambda box:[(x0+box[0]*(x1-x0))/w,(y0+box[1]*(y1-y0))/h,
                    (x0+box[2]*(x1-x0))/w,(y0+box[3]*(y1-y0))/h]
                mapped=remap(handle)
                if candidate:
                    cb=candidate['bbox']
                    if not _matches_component(mapped,cb):
                        proposal['handle_evaluation']='uncertain'
                        if proposal.get('proposal_origin')=='rgbd_reprojection':proposal['handle_bbox']=None
                        record['rejected']='visual_box_does_not_match_measured_component'
                        continue
                    record['visual_handle_bbox']=mapped
                    # Label the measured connected component. Clipping it to
                    # a variable VLM box moved the grip centre vertically when
                    # the model marked only the top half of the same bar.
                    mapped=list(cb)
                cx,cy=(mapped[0]+mapped[2])/2,(mapped[1]+mapped[3])/2
                if candidate or (l<=cx<=r and t<=cy<=b):handles.append(mapped)
            if len(handles)==1:
                proposal['handle_bbox']=handles[0];record['accepted_handle_bbox']=handles[0]
            # An abstention does not erase a hypothesis; explicit rejection does.
        except Exception as exc:record['error']=type(exc).__name__
    # Reprojection is a proposal to inspect, not a substitute model answer.
    # Budget exhaustion or abstention cannot renew its semantic timestamp.
    result=[p for p in result if p.get('proposal_origin')!='rgbd_reprojection'
            or p.get('handle_evaluation') in {'pull_handle','other'}]
    return result,evidence
