"""Memória de lugares com evidência multivista e passagens geométricas.

Tipos de sala são hipóteses, não verdade de referência. Uma porta visível não
muda o lugar corrente. Somente cruzar uma passagem medida cria uma transição.
"""
import base64
from contextlib import nullcontext
import copy
import json
import math
from pathlib import Path
import threading

ROOM_NAMES={
    'sala_de_aula':'Sala de aula',
    'laboratorio':'Laboratório',
    'galeria':'Galeria',
    'descanso':'Área de descanso',
    'sala_de_convivencia':'Sala de convivência',
    'cozinha':'Cozinha',
    'sala_da_rampa':'Sala da rampa',
    'banheiro':'Banheiro',
    'corredor':'Corredor',
    'deposito':'Depósito',
    'desconhecido':'Local em investigação',
}

ROOM_ALIASES={
    'sala_de_convivencia':('sala de convivência','área de descanso','descanso','sala social','lounge'),
    'descanso':('área de descanso','sala de convivência','descanso','sala social'),
    'cozinha':('cozinha','copa'),
    'sala_da_rampa':('sala da rampa','rampa','sala de rampas'),
    'sala_de_aula':('sala de aula','aula'),
    'laboratorio':('laboratório','lab'),
    'banheiro':('banheiro','sanitário','lavabo'),
    'galeria':('galeria','sala de exposição'),
    'corredor':('corredor','passagem'),
}


def room_display_name(kind):
    """Legacy display aliases do not constrain the observed room vocabulary."""
    return ROOM_NAMES.get(kind,str(kind).replace('_',' ').capitalize())


def _norm_room_token(label):
    import unicodedata
    text = unicodedata.normalize('NFD', str(label or '').strip().casefold())
    cleaned = ''.join(ch for ch in text if unicodedata.category(ch) != 'Mn')
    cleaned = cleaned.replace('_', ' ').strip()
    try:
        from nara_object_grounding import category_key
        mapped = category_key(label)
        if mapped:
            return mapped
    except Exception:
        pass
    return cleaned


def infer_room_from_labels(labels, *, view_count=1):
    """Deterministic room hypothesis from observed object/feature co-occurrence.

    Uses strictly observed indoor visual/RGB-D labels (never simulator IDs or
    world coordinates). Filters out impossible outdoor COCO labels, prevents an
    isolated/spurious 'vaso sanitário' from overriding furnished lounge rooms,
    and keeps bare ('mesa', 'cadeira') ambiguous so VLM votes stay authoritative.
    """
    from nara_object_detector import is_indoor_assistive_label

    tokens = set()
    for raw in labels or ():
        if not is_indoor_assistive_label(raw):
            continue
        tok = _norm_room_token(raw)
        if tok:
            tokens.add(tok)
    if not tokens:
        return None
    lounge_cues = tokens & {
        'sofa', 'poltrona', 'banco', 'mesa', 'cadeira', 'estante',
        'planta', 'vaso', 'tv', 'pintura', 'livro',
    }
    # 1. Restroom: toilet + explicit bathroom fixture, OR repeated toilet sightings
    #    ONLY when furnished lounge evidence does not contradict it.
    if 'vaso sanitario' in tokens and (
        bool(tokens & {'pia', 'espelho', 'chuveiro', 'box', 'torneira'})
        or (view_count >= 2 and len(lounge_cues) < 2)
    ):
        return 'banheiro'
    # 2. Kitchen: refrigerator + kitchen fixture, or sink + cooking appliance.
    if ('geladeira' in tokens and bool(tokens & {'pia', 'bancada', 'micro-ondas', 'forno', 'fogao', 'mesa'})) or (
        'pia' in tokens and bool(tokens & {'micro-ondas', 'forno', 'fogao', 'bancada', 'torradeira'})
    ):
        return 'cozinha'
    # 3. Ramp room: measured/observed ramp + handrail/guardrail/platform or multi-view ramp,
    #    unless the room itself has strong living/lounge furniture (e.g. ramp glimpsed through doorway).
    strong_lounge = (
        ('mesa' in tokens and 'cadeira' in tokens
         and len(tokens & {'planta', 'vaso', 'estante', 'sofa', 'poltrona', 'banco', 'tv', 'pintura', 'quadro'}) >= 2)
        or (bool(tokens & {'sofa', 'poltrona'})
            and bool(tokens & {'mesa', 'cadeira', 'estante', 'planta', 'vaso', 'tv', 'pintura'}))
    )
    if 'rampa' in tokens and not strong_lounge and (
        bool(tokens & {'corrimao', 'guarda-corpo', 'plataforma'}) or view_count >= 2
    ):
        return 'sala_da_rampa'
    # 4. Classroom: board/projector + desks/chairs.
    if bool(tokens & {'lousa', 'quadro branco', 'quadro negro', 'projetor'}) and bool(
        tokens & {'carteira', 'carteiras', 'mesa', 'cadeira'}
    ):
        return 'sala_de_aula'
    # 5. Laboratory: server/workbench/instruments + monitors/computers, or >=2 computing devices.
    if (
        bool(tokens & {'servidor', 'rack', 'bancada', 'osciloscopio', 'microscopio', 'equipamento'})
        and bool(tokens & {'monitor', 'computador', 'teclado', 'mouse', 'cadeira', 'mesa'})
    ) or len(tokens & {'monitor', 'computador', 'teclado', 'mouse', 'servidor'}) >= 2:
        return 'laboratorio'
    # 6. Social lounge / sala de convivência: sofa/armchair/bench + table/chair/bookcase/plant/tv,
    #    or table + chair + lounge decor (plant/vase/bookcase/tv/painting),
    #    or chair + plant + lounge decor (tv/painting/vase/bench/sofa).
    if (
        bool(tokens & {'sofa', 'poltrona', 'banco'})
        and bool(tokens & {'mesa', 'cadeira', 'estante', 'planta', 'vaso', 'livro', 'tv', 'pintura'})
    ) or (
        'mesa' in tokens and 'cadeira' in tokens
        and bool(tokens & {'planta', 'vaso', 'estante', 'sofa', 'poltrona', 'banco', 'tv', 'pintura'})
    ) or (
        'cadeira' in tokens and 'planta' in tokens
        and bool(tokens & {'tv', 'pintura', 'vaso', 'estante', 'sofa', 'poltrona', 'banco', 'mesa'})
    ):
        return 'sala_de_convivencia'
    return None


_CLASSROOM_CUES = frozenset({'lousa', 'quadro branco', 'quadro negro', 'projetor', 'carteira', 'carteiras'})
_LOUNGE_DECOR_CUES = frozenset({'planta', 'vaso', 'estante', 'sofa', 'poltrona', 'banco', 'tv', 'pintura', 'quadro'})


def _indoor_room_tokens(labels) -> set[str]:
    from nara_object_detector import is_indoor_assistive_label
    tokens = set()
    for raw in labels or ():
        if not is_indoor_assistive_label(raw):
            continue
        tok = _norm_room_token(raw)
        if tok:
            tokens.add(tok)
    return tokens


def _has_classroom_cues(tokens) -> bool:
    return bool(tokens & _CLASSROOM_CUES)


def _has_strong_lounge_cues(tokens) -> bool:
    if bool(tokens & {'sofa', 'poltrona'}) and bool(tokens & {'mesa', 'cadeira', 'estante', 'planta', 'vaso', 'tv', 'pintura'}):
        return True
    return 'mesa' in tokens and 'cadeira' in tokens and len(tokens & _LOUNGE_DECOR_CUES) >= 2


def _frame_heading_rad(frame):
    capture = frame.get('pose', {}) if isinstance(frame.get('pose'), dict) else {}
    vis = capture.get('visibility') if isinstance(capture.get('visibility'), dict) else None
    raw = vis.get('heading_rad') if vis is not None else None
    if not isinstance(raw, (int, float)) or not math.isfinite(raw):
        raw = capture.get('yaw')
    if not isinstance(raw, (int, float)) or not math.isfinite(raw):
        return None
    return math.atan2(math.sin(float(raw)), math.cos(float(raw)))


def _select_diverse_views(views, *, limit=20, num_bins=6):
    """Subsample >limit views stratified by camera heading sector instead of time index."""
    if len(views) <= limit:
        return list(views)
    buckets = [[] for _ in range(num_bins + 1)]
    for idx, frame in enumerate(views):
        heading = _frame_heading_rad(frame)
        if heading is None:
            buckets[num_bins].append(idx)
        else:
            shifted = (heading + math.pi) % math.tau
            sector = int(math.floor(shifted / (math.tau / num_bins))) % num_bins
            buckets[sector].append(idx)
    non_empty = [b for b in buckets if b]
    selected = []
    # Pick evenly distributed representatives round-robin across occupied heading sectors.
    cursors = [0] * len(non_empty)
    reordered = []
    for b in non_empty:
        # Interleave start, end, middle so first pass spans temporal extremes per sector.
        n = len(b)
        order = []
        used = set()
        count = min(n, limit)
        for step in range(count):
            pos = round(step * (n - 1) / max(1, count - 1)) if count > 1 else 0
            if pos not in used:
                used.add(pos)
                order.append(b[pos])
        for pos in range(n):
            if pos not in used:
                order.append(b[pos])
        reordered.append(order)
    while len(selected) < limit:
        progressed = False
        for i, bucket in enumerate(reordered):
            if cursors[i] < len(bucket):
                selected.append(bucket[cursors[i]])
                cursors[i] += 1
                progressed = True
                if len(selected) >= limit:
                    break
        if not progressed:
            break
    selected.sort()
    return [views[i] for i in selected]


def measured_passage(grid,meta,pose):
    """Estimar gargalo entre superfícies ocupadas. Desconhecido não é parede.

    Exigir duas secções concordantes reduz falsos portais junto a uma mesa.
    Não equivale a segmentação arquitetônica: móveis ainda podem criar gargalos.
    """
    import numpy as np
    x,y,yaw=pose;resolution=meta['resolution'];origin=np.asarray(meta['origin'])
    c,s=math.cos(yaw),math.sin(yaw)
    widths=[];centers=[]
    for offset in (-.3,0.,.3):
        hits=[]
        for sign in (-1,1):
            found=None
            for distance in np.arange(.45,3.3,resolution):
                point=np.array([x+c*offset-sign*s*distance,y+s*offset+sign*c*distance])
                ix,iy=np.floor((point-origin)/resolution).astype(int)
                if not (0<=iy<grid.shape[0] and 0<=ix<grid.shape[1]):break
                cell=grid[iy,ix]
                if cell<0:break
                if cell>=50:found=(float(distance),point);break
            if found is None:return None
            hits.append(found)
        width=hits[0][0]+hits[1][0]
        if not 1.05<=width<=2.8:return None
        widths.append(width);centers.append((hits[0][1]+hits[1][1])*.5)
    if max(widths)-min(widths)>.35:return None
    center=centers[1]
    return {'x':float(center[0]),'y':float(center[1]),'yaw':yaw,'width_m':round(widths[1],2)}


class SemanticMemory:
    summary_view_scope = 'independent'
    minimum_summary_views = 3
    def __init__(self,path=None,map_id=None,autoload=False):
        self.lock=threading.RLock();self._persist_lock=threading.Lock()
        self._persist_seq=0;self._last_persisted_seq=0
        self.keyframes=[];self.regions=[];self.portals=[];self.edges=[]
        self.path=Path(path) if path else None;self.sequence=0;self.map_id=map_id
        self.active_region=None;self.previous_pose=None;self.transition_from=None;self.pending_portal=None
        self.load_error=None
        self.partition=None;self.partition_meta=None;self.partition_ids={};self.latest_pose=None
        self.revision=0;self.portal_sequence=0
        if autoload and self.path and self.path.exists():
            try:
                data=json.loads(self.path.read_text(encoding='utf-8'))
                if data.get('map_id')!=map_id:raise ValueError('Identidade do mapa não corresponde à memória salva')
                self.keyframes=data.get('keyframes',[])[-500:];self.regions=data.get('regions',[])
                for region in self.regions:
                    canonical=room_display_name(region.get('room_type','desconhecido'))
                    name=region.get('name',canonical)
                    if region.get('room_type') in ROOM_NAMES and name!='Local em investigação' and not name.casefold().startswith(canonical.casefold()):region['name']=canonical
                    if region.get('exploration_action')=='allow_exit' and len(region.get('summary_evidence_ids',[]))>=2:
                        region.setdefault('summary_room_type',region['room_type']);region.setdefault('summary_evidence_sufficient',True)
                        if region['status']=='insufficient_or_conflicting_views':region['status']='llm_multi_view_hypothesis'
                self.portals=data.get('portals',[]);self.edges=data.get('edges',[])
                if data.get('schema_version',2)<3:
                    backup=self.path.with_suffix('.v2-backup.json')
                    if not backup.exists():backup.write_text(json.dumps(data,ensure_ascii=False),encoding='utf-8')
                    # A LiDAR bottleneck is not a visually observed door.
                    self.portals=[p for p in self.portals if p.get('kind')=='visual_rgbd_door']
                    self.edges=[]
                self.sequence=max((int(f['id'].split('-')[-1]) for f in self.keyframes),default=0)
                # Never resume an old movement or assume the robot stayed in a room.
            except (OSError,ValueError,KeyError,TypeError) as exc:self.load_error=str(exc)

    @property
    def investigating(self):
        with self.lock:
            region=next((r for r in self.regions if r['id']==self.active_region),None)
            return region is None or region.get('independent_views',0)<5 or region.get('status') not in {'multi_view_hypothesis','llm_multi_view_hypothesis'} or (region.get('summary_model') and region.get('exploration_action')=='inspect_more')

    def track_pose(self,pose,grid,meta):
        with self.lock:
            self.latest_pose=tuple(pose)
            if self.previous_pose is not None and math.dist(pose[:2],self.previous_pose[:2])>2:
                self.previous_pose=pose;return  # localization jump is not a doorway crossing
            for portal in self.portals:
                if portal.get('kind')!='visual_rgbd_door':continue
                dx,dy=pose[0]-portal['x'],pose[1]-portal['y']
                along=math.cos(portal['yaw'])*dx+math.sin(portal['yaw'])*dy
                lateral=-math.sin(portal['yaw'])*dx+math.cos(portal['yaw'])*dy
                if abs(along)>3:continue
                if abs(along)<.4:continue
                side=1 if along>0 else -1
                old=portal.get('side_pose')
                crossed=False
                if old and side!=old['side']:
                    old_dx,old_dy=old['x']-portal['x'],old['y']-portal['y']
                    old_along=math.cos(portal['yaw'])*old_dx+math.sin(portal['yaw'])*old_dy
                    alpha=-old_along/(along-old_along)
                    px=old['x']+alpha*(pose[0]-old['x'])-portal['x']
                    py=old['y']+alpha*(pose[1]-old['y'])-portal['y']
                    crossing_lateral=-math.sin(portal['yaw'])*px+math.cos(portal['yaw'])*py
                    crossed=abs(crossing_lateral)<=portal['width_m']/2+.1 and math.dist((old['x'],old['y']),pose[:2])<3
                portal['side_pose']={'x':pose[0],'y':pose[1],'side':side}
                portal['last_side']=side
                if crossed:
                    portal['observed_crossings']=portal.get('observed_crossings',0)+1
                    portal.setdefault('crossing_directions',[]).append(side)
                    portal['crossing_directions']=portal['crossing_directions'][-100:]
                    source=portal.get('side_regions',{}).get(str(old['side']),self.active_region)
                    self.transition_from=source;self.pending_portal=portal['id'];self.active_region=None
                    target=portal.get('side_regions',{}).get(str(side))
                    if target:self.active_region=target
                    if source:
                        previous=next((r for r in self.regions if r['id']==source),None)
                        if previous:previous['exit_portal_ids']=list(dict.fromkeys(previous.get('exit_portal_ids',[])+[portal['id']]))
                    portal['last_crossing']={'from':source,'to':target,'direction':side}
            if self.partition is not None:
                from nara_place_geometry import label_at
                label=label_at(self.partition,self.partition_meta,pose)
                if label in self.partition_ids:self.active_region=self.partition_ids[label]
            self.previous_pose=pose

    def register_doors(self,doors,capture,keyframe_id):
        from nara_place_geometry import canonical_portal_cluster, dominant_reopened_portal, matching_portals, same_outer_jambs
        registered = []
        with self.lock:
            frame = capture['frame_id']
            portals = [p for p in self.portals if p.get('kind') == 'visual_rgbd_door' and p['frame_id'] == frame]
            for door in doors:
                matches = matching_portals(door, portals, frame)
                if len(matches) > 1:
                    match = canonical_portal_cluster(door, matches) or dominant_reopened_portal(door, matches)
                    if match is None:
                        continue
                else:
                    match = matches[0] if matches else None
                if any(p is not match and p not in matches and p.get('tracking_status') == 'confirmed' and same_outer_jambs(door, p)
                       for p in portals):
                    continue
                if match is None:
                    self.portal_sequence=max(self.portal_sequence,max((int(p['id'].split('-')[-1]) for p in self.portals),default=0))+1
                    match={**door,'id':f'portal-{self.portal_sequence}','frame_id':capture['frame_id'],
                           'observed_crossings':0,'side_regions':{},'evidence_ids':[]}
                    self.portals.append(match)
                    portals.append(match)
                    along=math.cos(match['yaw'])*(capture['x']-match['x'])+math.sin(match['yaw'])*(capture['y']-match['y'])
                    if abs(along)>.4:match['side_pose']={'x':capture['x'],'y':capture['y'],'side':1 if along>0 else -1}
                match['evidence_ids']=list(dict.fromkeys(match['evidence_ids']+[keyframe_id]))[-20:]
                match['state']=door.get('state','unknown')
                if capture.get('slam_anchor') and 'slam_anchor' not in match:
                    match['slam_anchor']=copy.deepcopy(capture['slam_anchor']);match['anchor_pose']={key:match[key] for key in ('x','y','yaw')}
                registered.append(match)
            self.revision+=1
        return registered

    def apply_pose_graph(self,poses):
        """Rebase anchored observations when SLAM optimizes historical poses."""
        with self.lock:
            changed=False
            for frame in self.keyframes:
                pose=frame['pose'];anchor=pose.get('slam_anchor')
                if not anchor or anchor['id'] not in poses:continue
                updated=rebase_pose(anchor,poses[anchor['id']],anchor['capture_pose'])
                if math.dist((pose['x'],pose['y']),(updated['x'],updated['y']))>1e-4 or abs(pose['yaw']-updated['yaw'])>1e-4:
                    pose.update(updated);changed=True
            for portal in self.portals:
                anchor=portal.get('slam_anchor')
                if anchor and anchor['id'] in poses:portal.update(rebase_pose(anchor,poses[anchor['id']],portal['anchor_pose']))
            if changed:self.revision+=1

    def update_partition(self,grid,meta):
        """Associate each capture by its measured pose, not the current robot pose."""
        from nara_place_geometry import partition_rooms,label_at
        import numpy as np
        with self.lock:portals=copy.deepcopy(self.portals)
        labels=partition_rooms(grid,meta,portals)
        with self.lock:
            if not self.keyframes:return
            old_regions={r['id']:r for r in self.regions};groups={}
            for frame in self.keyframes:
                if frame['pose']['frame_id']!=meta['frame_id']:continue
                label=label_at(labels,meta,(frame['pose']['x'],frame['pose']['y']))
                if label:groups.setdefault(label,[]).append(frame)
            if not groups:return
            used=set();mapping={};next_id=max((int(r['id'].split('-')[-1]) for r in self.regions),default=0)
            # Biggest overlap keeps the old ID; two different rooms cannot share it.
            for label,frames in sorted(groups.items(),key=lambda item:-len(item[1])):
                votes={}
                for frame in frames:votes[frame['region_id']]=votes.get(frame['region_id'],0)+1
                identifiers=sorted(votes,key=lambda key:-votes[key])
                identifier=next((key for key in identifiers if key not in used),None)
                if identifier is None:next_id+=1;identifier=f'region-{next_id}'
                used.add(identifier);mapping[label]=identifier
                region=old_regions.get(identifier)
                ids=[f['id'] for f in frames]
                if region is None or region.get('keyframe_ids')!=ids:
                    pose=frames[0]['pose'];region=self._new_region(pose,identifier)
                    for frame in frames:
                        frame['region_id']=identifier;frame['pose']['region_id']=identifier
                        self._accumulate(region,frame)
                    self._update_region_angular_diagnostics(region,frames)
                    region['revision']=self.revision+1
                    if identifier in old_regions:self.regions[self.regions.index(old_regions[identifier])]=region
                    else:self.regions.append(region)
                ys,xs=np.where(labels==label)
                mean=np.array([xs.mean(),ys.mean()]);index=int(np.argmin((xs-mean[0])**2+(ys-mean[1])**2))
                region.update(x=float(meta['origin'][0]+(xs[index]+.5)*meta['resolution']),
                              y=float(meta['origin'][1]+(ys[index]+.5)*meta['resolution']),
                              bounds_source='observed_free_space_partition',area_m2=round(len(xs)*meta['resolution']**2,2))
                region['observed_extent_m']=[round(float(np.ptp(xs)*meta['resolution']),2),round(float(np.ptp(ys)*meta['resolution']),2)]
            # Preserve uncertain frames whose cell is not yet observed. Empty old
            # markers are hidden, and the v2 archive keeps the original associations.
            for index,region in enumerate(self.regions):
                if region['id'] in used:continue
                remaining=[f for f in self.keyframes if f['region_id']==region['id']]
                if not remaining:region['archived']=True;continue
                if region['keyframe_ids']!=[f['id'] for f in remaining]:
                    replacement=self._new_region(remaining[0]['pose'],region['id'])
                    for frame in remaining:self._accumulate(replacement,frame)
                    self._update_region_angular_diagnostics(replacement,remaining)
                    replacement['revision']=self.revision+1;self.regions[index]=replacement
            self.partition=labels;self.partition_meta=dict(meta);self.partition_ids=mapping
            if self.latest_pose:
                label=label_at(labels,meta,self.latest_pose)
                if label in mapping:self.active_region=mapping[label]
            for portal in self.portals:
                for side in (-1,1):
                    point=(portal['x']+side*.8*math.cos(portal['yaw']),portal['y']+side*.8*math.sin(portal['yaw']))
                    label=label_at(labels,meta,point)
                    if label in mapping:portal['side_regions'][str(side)]=mapping[label]
                sides=portal.get('side_regions',{})
                for direction in portal.get('crossing_directions',[]):
                    source=sides.get(str(-direction));target=sides.get(str(direction))
                    for identifier,field in ((source,'exit_portal_ids'),(target,'entry_portal_ids')):
                        region=next((r for r in self.regions if r['id']==identifier),None)
                        if region:region[field]=list(dict.fromkeys(region.get(field,[])+[portal['id']]))
                if '-1' in sides and '1' in sides and sides['-1']!=sides['1']:
                    edge={'source':sides['-1'],'target':sides['1'],'portal_id':portal['id'],
                          'status':'observed_visual_connection','accessibility':'unknown','bidirectional':True}
                    previous=next((e for e in self.edges if e.get('portal_id')==portal['id']),None)
                    if previous:previous.update(edge)
                    else:self.edges.append(edge)
            self.revision+=1

    def investigation_mask(self,pose,grid,meta):
        from nara_place_geometry import label_at
        with self.lock:
            if self.partition is None or self.partition.shape!=grid.shape or any(self.partition_meta.get(key)!=meta.get(key) for key in ('origin','resolution','frame_id')):return None,None
            label=label_at(self.partition,meta,pose);identifier=self.partition_ids.get(label)
            region=next((r for r in self.regions if r['id']==identifier),None)
            if not region or region.get('exploration_action')=='allow_exit' or not self.investigating:return None,identifier
            return self.partition==label,identifier

    def _new_region(self,capture,identifier):
        from nara_view_coverage import angular_heading_diversity
        angular = angular_heading_diversity(())
        return {'id':identifier,'x':capture['x'],'y':capture['y'],'frame_id':capture['frame_id'],
                'keyframe_ids':[],'votes':{},'labels':[],'room_type':'desconhecido',
                'name':ROOM_NAMES['desconhecido'],'status':'single_view_hypothesis','independent_views':0,
                'last_independent_pose':None,'last_capture_pose':None,'description':'Aguardando observações de posições distintas',
                'accessibility':'unknown','exploration_action':'inspect_more','revision':self.revision,
                'angular_coverage_ratio':angular['angular_coverage_ratio'],
                'distinct_heading_bins':angular['distinct_heading_bins'],
                'angular_evidence':angular}

    def _update_region_angular_diagnostics(self, region, views=None):
        from nara_view_coverage import angular_heading_diversity
        source = views if views is not None else [
            f for f in self.keyframes if f['region_id'] == region['id'] and not f.get('legacy')
        ]
        angular = angular_heading_diversity(source)
        region['angular_coverage_ratio'] = angular['angular_coverage_ratio']
        region['distinct_heading_bins'] = angular['distinct_heading_bins']
        region['angular_evidence'] = angular
        return angular

    def _accumulate(self,region,frame):
        role = frame.get('context_role',frame.get('pose',{}).get('context_role'))
        if role=='door_detail':
            # Keep the evidence accessible in history, without counting a
            # handle crop as a room viewpoint or polluting its description.
            frame['independent_view']=False
            region['keyframe_ids'].append(frame['id'])
            return
        capture=frame['pose']
        region['last_capture_pose']=dict(capture)
        region['keyframe_ids'].append(frame['id'])
        if frame.get('analysis_status')=='pending':
            # The archived pose belongs to the visit, even before analysis.
            frame['independent_view']=False
            return
        if role=='door_transition':
            # Keep transition views in history without polluting room votes,
            # independent view counts, descriptions, or last_independent_pose.
            frame['independent_view']=False
            return
        summary_kind=region.get('summary_room_type',region['room_type'])
        keep_summary=region.get('summary_evidence_sufficient',region.get('exploration_action')=='allow_exit') and len(region.get('summary_evidence_ids',[]))>=2
        last=region['last_independent_pose']
        if last is None:
            prior_ids=set(region['keyframe_ids'])
            prior_transition=next(
                (f['pose'] for f in reversed(self.keyframes)
                 if f['id']!=frame['id'] and f['id'] in prior_ids
                 and f.get('context_role',f.get('pose',{}).get('context_role'))=='door_transition'
                 and f.get('analysis_status','done')!='pending'),
                None,
            )
            reference_pose=prior_transition
        else:
            reference_pose=last
        independent=self._independent_pose(capture,reference_pose)
        frame['independent_view']=independent
        if independent:
            region['last_independent_pose']=dict(capture);region['independent_views']+=1
            kind=frame['room_type'];region['votes'][kind]=region['votes'].get(kind,0)+1
        region['labels']=list(dict.fromkeys(region['labels']+frame['labels']))[:60]
        votes={k:v for k,v in region['votes'].items() if k!='desconhecido'}
        if votes:
            best=max(votes,key=votes.get);region['room_type']=best
            region['support_ratio']=round(votes[best]/region['independent_views'],3)
            supported=region['independent_views']>=3 and votes[best]>=2 and votes[best]*3>=region['independent_views']*2
            region['status']='multi_view_hypothesis' if supported else 'insufficient_or_conflicting_views'
            if keep_summary and supported and best!=summary_kind:
                region['summary_evidence_sufficient']=False;region['summary_views']=0
                region['name']=ROOM_NAMES['desconhecido'];region['exploration_action']='inspect_more'
                keep_summary=False
            if not region.get('summary_model'):region['name']=room_display_name(best) if supported else ROOM_NAMES['desconhecido']
            if not supported and not keep_summary and not region.get('summary_model'):
                inferred = infer_room_from_labels(region['labels'], view_count=region['independent_views'])
                tokens = _indoor_room_tokens(region['labels'])
                weak_noisy_classroom = (
                    best == 'sala_de_aula'
                    and votes.get('sala_de_aula', 0) <= 1
                    and not _has_classroom_cues(tokens)
                    and _has_strong_lounge_cues(tokens)
                )
                conflicting_categories = {'banheiro', 'cozinha', 'laboratorio', 'sala_de_aula', 'corredor'}
                compatible = (
                    inferred == best
                    or (inferred == 'sala_de_convivencia' and (best not in conflicting_categories or weak_noisy_classroom))
                    or (inferred == 'sala_da_rampa' and best not in (conflicting_categories | {'sala_de_convivencia'}))
                )
                if inferred and compatible:
                    region['room_type'] = inferred
                    region['name'] = room_display_name(inferred)
                    region['status'] = 'cooccurrence_hypothesis'
                    region['summary_evidence_sufficient'] = True
                    region['classification_source'] = 'object_cooccurrence'
        elif not keep_summary and not region.get('summary_model'):
            inferred = infer_room_from_labels(region['labels'], view_count=region['independent_views'])
            if inferred:
                region['room_type'] = inferred
                region['name'] = room_display_name(inferred)
                region['status'] = 'cooccurrence_hypothesis'
                region['summary_evidence_sufficient'] = True
                region['classification_source'] = 'object_cooccurrence'
        if keep_summary:
            region['room_type']=summary_kind;region['status']='llm_multi_view_hypothesis'
        if region.get('room_type') in ROOM_ALIASES:
            region['aliases'] = list(ROOM_ALIASES[region['room_type']])
        previous_description=region['description'] if last is not None else ''
        region['description']=' '.join(dict.fromkeys([previous_description,frame['description']])).strip()[-1200:]

    def reserve(self,capture,can_associate=lambda a,b:False):
        """Resolve the capture-time region before an asynchronous inference starts."""
        with self.lock:
            point=(capture['x'],capture['y'])
            region=None
            if not getattr(self,'visit_authority',False) and self.partition is not None and capture['frame_id']==self.partition_meta['frame_id']:
                from nara_place_geometry import label_at
                identifier=self.partition_ids.get(label_at(self.partition,self.partition_meta,point))
                region=next((r for r in self.regions if r['id']==identifier),None)
            if region is None and self.pending_portal is None:
                active=next((r for r in self.regions if r['id']==self.active_region and r['frame_id']==capture['frame_id']),None)
                last=(active.get('last_capture_pose') or active.get('last_independent_pose')) if active else None
                if last and math.dist(point,(last['x'],last['y']))<4 and can_associate(point,(last['x'],last['y'])):
                    region=active
                if region is None:region=next((r for r in self.regions if r['frame_id']==capture['frame_id'] and
                            math.dist(point,(r['x'],r['y']))<3.5 and can_associate(point,(r['x'],r['y']))),None)
            if region is None:
                sequence=max((int(r['id'].split('-')[-1]) for r in self.regions),default=0)+1
                region=self._new_region(capture,f'region-{sequence}')
                self.regions.append(region)
            region['last_capture_pose']=dict(capture)
            self.active_region=region['id']
            if self.pending_portal:
                if self.transition_from and self.transition_from!=region['id']:
                    self.edges.append({'source':self.transition_from,'target':region['id'],
                                       'portal_id':self.pending_portal,'status':'observed_transition',
                                       'accessibility':'unknown'})
                region['entry_portal_id']=self.pending_portal
                region['entry_portal_ids']=list(dict.fromkeys(region.get('entry_portal_ids',[])+[self.pending_portal]))
                portal=next((p for p in self.portals if p['id']==self.pending_portal),None)
                if portal and portal.get('last_side'):portal.setdefault('side_regions',{})[str(portal['last_side'])]=region['id']
                self.pending_portal=None;self.transition_from=None
            return region['id']

    def add(self,capture,scene,objects,image,model,stamp,can_associate=lambda a,b:False,region_id=None,*,_persist=True):
        with self.lock:
            region_id=region_id or self.reserve(capture,can_associate)
            if not getattr(self,'visit_authority',False) and self.partition is not None and capture['frame_id']==self.partition_meta['frame_id']:
                from nara_place_geometry import label_at
                region_id=self.partition_ids.get(label_at(self.partition,self.partition_meta,(capture['x'],capture['y'])),region_id)
            region=next((r for r in self.regions if r['id']==region_id),None)
            if region is None:
                region=self._new_region(capture,region_id)
                self.regions.append(region)
            self.sequence+=1
            keyframe={'id':f'view-{self.sequence}','pose':dict(capture),'stamp_s':stamp,
                      'room_type':scene['room_type'],'description':scene['description'],
                      'labels':list(dict.fromkeys(scene.get('visible_labels',[o['label'] for o in objects]))),
                      'object_ids':[o['id'] for o in objects],'model':model,
                      'proposals':scene.get('proposals',[]),'objects':[dict(o) for o in objects],
                      'analysis_status':scene.get('analysis_status','done'),
                      'detector_evidence':scene.get('detector_evidence',[]),
                      'scene_scope':'visible_environment_not_robot_room'}
            if self.path:
                self.path.parent.mkdir(parents=True,exist_ok=True)
                image_path=self.path.parent/(keyframe['id']+'.jpg')
                image_path.write_bytes(base64.b64decode(image));keyframe['image_ref']=str(image_path)
            else:keyframe['image']=image
            keyframe['region_id']=region['id']
            keyframe['pose']['region_id']=region['id']
            self._accumulate(region,keyframe)
            if self.partition is None:
                poses=[f['pose'] for f in self.keyframes if f.get('region_id')==region_id]+[capture]
                # Keep the unsegmented marker near its actual observations.
                center=(sum(p['x'] for p in poses)/len(poses),sum(p['y'] for p in poses)/len(poses))
                representative=min(poses,key=lambda p:math.dist((p['x'],p['y']),center))
                region['x']=representative['x'];region['y']=representative['y']
            self.keyframes.append(keyframe);self.keyframes=self.keyframes[-500:]
            self._update_region_angular_diagnostics(region)
            result = dict(keyframe)
        if _persist:
            self.persist()
        return result

    def complete_frame(self,identifier,scene,objects,model,*,_persist=True):
        """Enrich an archived capture in place, preserving its original visit/pose."""
        with self.lock:
            frame=next((f for f in self.keyframes if f['id']==identifier),None)
            if frame is None:
                return None
            kind=scene['room_type'] if frame.get('context_role','interior')=='interior' else 'desconhecido'
            frame.update(analysis_revision=frame.get('analysis_revision',0)+1,
                         room_type=kind,description=scene['description'],model=model,
                         labels=list(dict.fromkeys(scene.get('visible_labels',[]))),
                         object_ids=[o['id'] for o in objects],objects=copy.deepcopy(objects),
                         proposals=scene.get('proposals',[]),analysis_status=scene.get('analysis_status','done'),
                         detector_evidence=scene.get('detector_evidence',[]))
            index=next((i for i,r in enumerate(self.regions) if r['id']==frame['region_id']),None)
            if index is not None:
                old=self.regions[index];region=self._new_region(old,old['id'])
                for key in ('identity_status','legacy','entry_portal_ids','exit_portal_ids','bounds_source','observed_extent_m','area_m2'):
                    if key in old:region[key]=copy.deepcopy(old[key])
                # The model saw every input view, not just its selected citations.
                # Old summaries without input revisions must be invalidated too.
                inputs=old.get('summary_input_revisions')
                summary_still_valid=isinstance(inputs,dict) and identifier not in inputs
                if old.get('summary_evidence_sufficient') and summary_still_valid:
                    for key in old:
                        if key.startswith('summary_') or key in ('name','exploration_action','exploration_reason'):
                            region[key]=copy.deepcopy(old[key])
                for item in self.keyframes:
                    if item['region_id']==region['id']:self._accumulate(region,item)
                self._update_region_angular_diagnostics(region)
                self.revision+=1;region['revision']=self.revision;self.regions[index]=region
            else:
                self.revision+=1
            result = copy.deepcopy(frame)
        if _persist:
            self.persist()
        return result

    @staticmethod
    def _independent_pose(capture, previous):
        if previous is None:
            return True
        angle = abs(math.remainder(capture['yaw'] - previous['yaw'], math.tau))
        return math.dist((capture['x'], capture['y']), (previous['x'], previous['y'])) >= .6 or angle >= math.radians(30)

    def _summary_views(self, region_id):
        return [f for f in self.keyframes if f['region_id'] == region_id and f['independent_view']
                and f.get('analysis_status', 'done') != 'pending']

    def summary_input(self,region_id, *, minimum_new_views=1):
        from nara_view_coverage import angular_heading_diversity
        with self.lock:
            region=next((r for r in self.regions if r['id']==region_id),None)
            if not region:return None
            views = self._summary_views(region_id)
            count = len(views)
            if count < self.minimum_summary_views:return None
            previous_count = (region.get('summary_views',0) if
                              region.get('summary_view_scope') == self.summary_view_scope else 0)
            if previous_count and count - previous_count < minimum_new_views:return None
            angular = angular_heading_diversity(views)
            votes = {}
            for frame in views:
                kind = frame['room_type']
                votes[kind] = votes.get(kind, 0) + 1
            if len(views)>20:
                views=_select_diverse_views(views,limit=20)
            observations=[]
            for f in views:
                heading=_frame_heading_rad(f)
                observations.append({
                    'id':f['id'],'analysis_revision':f.get('analysis_revision',0),'room_type':f['room_type'],
                    'description':f['description'][:350],'labels':copy.deepcopy(f['labels']),
                    'heading_deg':round(math.degrees(heading),1) if heading is not None else None,
                    'analysis_status':f.get('analysis_status','done'),
                    'detector_evidence':copy.deepcopy(f.get('detector_evidence',[]))
                })
            return {'id':region_id,'revision':region.get('revision',0),'room_type':region['room_type'],'views':count,
                    'spatial_evidence':{key:region.get(key) for key in ('area_m2','observed_extent_m','bounds_source','entry_portal_ids','exit_portal_ids')},
                    'angular_evidence':angular,
                    'angular_coverage_ratio':angular['angular_coverage_ratio'],
                    'distinct_heading_bins':angular['distinct_heading_bins'],
                    'class_votes':votes,
                    'observations':observations}

    def apply_summary(self,request,summary,model):
        from nara_view_coverage import angular_heading_diversity
        with self.lock:
            region=next((r for r in self.regions if r['id']==request['id']),None)
            valid_ids={f['id'] for f in request['observations']}
            ids=summary.get('evidence_ids',[])
            if region:
                # New captures need not invalidate an in-flight synthesis; a
                # changed visit assignment of its evidence must invalidate it.
                current={f['id']:f.get('analysis_revision',0) for f in self.keyframes if f['region_id']==region['id']}
                if any(f['id'] not in current or current[f['id']]!=f.get('analysis_revision',0)
                       for f in request['observations']):return False
            if region and region['status']=='multi_view_hypothesis' and region['room_type']!=request['room_type']:return False
            if not region or len(set(ids))<2 or not set(ids)<=valid_ids:return False
            if region['status']=='multi_view_hypothesis' and summary.get('room_type')!=request['room_type']:return False
            input_revisions={f['id']:f.get('analysis_revision',0) for f in request['observations']}
            request_frames=[f for f in self.keyframes if f['id'] in valid_ids]
            angular=request.get('angular_evidence') or angular_heading_diversity(request_frames)
            region['summary_view_scope'] = self.summary_view_scope
            region['angular_evidence'] = copy.deepcopy(angular)
            region['angular_coverage_ratio'] = angular['angular_coverage_ratio']
            region['distinct_heading_bins'] = angular['distinct_heading_bins']
            if not summary.get('evidence_sufficient',True) or summary.get('room_type')=='desconhecido':
                region.update(name=ROOM_NAMES['desconhecido'],description=str(summary['description'])[:1200],
                              summary_views=request['views'],summary_model=model,summary_evidence_ids=ids,summary_input_revisions=input_revisions,exploration_action='inspect_more',summary_evidence_sufficient=False,summary_angular_gate_applied=False)
                persisted=True
            else:
                effective_type = summary['room_type']
                if effective_type == 'sala_de_aula' and region['status'] != 'multi_view_hypothesis':
                    tokens = _indoor_room_tokens(region.get('labels', ()))
                    classroom_votes = int((region.get('votes') or {}).get('sala_de_aula', 0))
                    if (
                        classroom_votes <= 1
                        and not _has_classroom_cues(tokens)
                        and _has_strong_lounge_cues(tokens)
                        and infer_room_from_labels(region.get('labels', ()), view_count=region.get('independent_views', 1)) == 'sala_de_convivencia'
                    ):
                        effective_type = 'sala_de_convivencia'
                if region['status']!='multi_view_hypothesis':
                    region['room_type']=effective_type;region['status']='llm_multi_view_hypothesis'
                canonical=room_display_name(effective_type)
                name=str(summary['name'])[:80]
                if effective_type in ROOM_NAMES and not name.casefold().startswith(canonical.casefold()):name=canonical
                action = summary.get('exploration_action','allow_exit')
                reason = summary.get('exploration_reason','Evidência multivista sintetizada')
                enforce_angular_gate = (
                    getattr(self,'visit_authority',False)
                    or request.get('views',0) < 3
                    or any(bool(f.get('pose',{}).get('visibility')) for f in request_frames)
                )
                sufficient_angular = (
                    angular.get('distinct_heading_bins',0) >= 2
                    and angular.get('yaw_span_deg',0.0) >= 45.0
                )
                angular_gate_applied = False
                if action == 'allow_exit' and enforce_angular_gate and not sufficient_angular:
                    action = 'inspect_more'
                    reason = (f"Cobertura angular insuficiente ({angular.get('distinct_heading_bins',0)}/"
                              f"{angular.get('total_heading_bins',6)} setores, arco {angular.get('yaw_span_deg',0.0):.1f}°); "
                              f"observe mais direções antes de concluir.")
                    angular_gate_applied = True
                region.update(name=name,description=str(summary['description'])[:1200],
                              summary_views=request['views'],summary_model=model,summary_evidence_ids=ids,summary_input_revisions=input_revisions,
                              summary_room_type=effective_type,summary_evidence_sufficient=True,
                              summary_angular_gate_applied=angular_gate_applied,
                              exploration_action=action,
                              exploration_reason=reason)
                if effective_type in ROOM_ALIASES:
                    region['aliases'] = list(ROOM_ALIASES[effective_type])
                persisted=True
        if persisted:
            self.persist()
        return True

    def persist(self):
        if not self.path:
            return
        with self.lock:
            seq = getattr(self, '_persist_seq', 0) + 1
            self._persist_seq = seq
            payload = self.snapshot(images=True)
            path = self.path
        serialized = json.dumps(payload, ensure_ascii=False)
        persist_lock = getattr(self, '_persist_lock', None)
        with persist_lock if persist_lock is not None else nullcontext():
            if seq < getattr(self, '_last_persisted_seq', 0):
                return
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix('.tmp')
            try:
                temporary.write_text(serialized, encoding='utf-8')
                temporary.replace(path)
            except BaseException:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass
                raise
            self._last_persisted_seq = seq

    def snapshot(self,images=False):
        with self.lock:
            frames=[{k:v for k,v in f.items() if images or k!='image'} for f in self.keyframes]
            return copy.deepcopy({'schema_version':3,'map_id':self.map_id,'keyframes':frames,'regions':[r for r in self.regions if not r.get('archived')],
                    'portals':self.portals,'edges':self.edges,'active_region':self.active_region,
                    'keyframe_count':len(frames),'room_hypotheses':sum(not r.get('archived') for r in self.regions),
                    'persistence':'automatic_map_artifact','artifact':str(self.path) if self.path else None,
                    'load_error':self.load_error})

    def image(self,keyframe_id):
        with self.lock:
            frame=next((f for f in self.keyframes if f['id']==keyframe_id),None)
            if frame is None:return None
            if 'image' in frame:return frame['image']
            try:return base64.b64encode(Path(frame['image_ref']).read_bytes()).decode()
            except OSError:return None


def rebase_pose(anchor,new_pose,point):
    old=anchor['pose'];angle=new_pose['yaw']-old['yaw'];c,s=math.cos(angle),math.sin(angle)
    dx,dy=point['x']-old['x'],point['y']-old['y']
    result={'x':new_pose['x']+c*dx-s*dy,'y':new_pose['y']+s*dx+c*dy}
    if 'yaw' in point:result['yaw']=math.atan2(math.sin(point['yaw']+angle),math.cos(point['yaw']+angle))
    return result
