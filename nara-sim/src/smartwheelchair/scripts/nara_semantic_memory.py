"""Memória de lugares com evidência multivista e passagens geométricas.

Tipos de sala são hipóteses, não verdade de referência. Uma porta visível não
muda o lugar corrente. Somente cruzar uma passagem medida cria uma transição.
"""
import base64
import copy
import json
import math
from pathlib import Path
import threading

ROOM_NAMES={'sala_de_aula':'Sala de aula','laboratorio':'Laboratório','galeria':'Galeria',
            'descanso':'Área de descanso','corredor':'Corredor','deposito':'Depósito','desconhecido':'Local em investigação'}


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
    def __init__(self,path=None,map_id=None,autoload=False):
        self.lock=threading.RLock();self.keyframes=[];self.regions=[];self.portals=[];self.edges=[]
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
                    canonical=ROOM_NAMES.get(region.get('room_type'),'Local em investigação')
                    name=region.get('name',canonical)
                    if name!='Local em investigação' and not name.casefold().startswith(canonical.casefold()):region['name']=canonical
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
        with self.lock:
            for door in doors:
                match=next((p for p in self.portals if p.get('kind')=='visual_rgbd_door' and
                           p['frame_id']==capture['frame_id'] and math.dist((p['x'],p['y']),(door['x'],door['y']))<.7 and
                           abs(math.sin(p['yaw']-door['yaw']))<.35),None)
                if match is None:
                    self.portal_sequence=max(self.portal_sequence,max((int(p['id'].split('-')[-1]) for p in self.portals),default=0))+1
                    match={**door,'id':f'portal-{self.portal_sequence}','frame_id':capture['frame_id'],
                           'observed_crossings':0,'side_regions':{},'evidence_ids':[]}
                    self.portals.append(match)
                    along=math.cos(match['yaw'])*(capture['x']-match['x'])+math.sin(match['yaw'])*(capture['y']-match['y'])
                    if abs(along)>.4:match['side_pose']={'x':capture['x'],'y':capture['y'],'side':1 if along>0 else -1}
                match['evidence_ids']=list(dict.fromkeys(match['evidence_ids']+[keyframe_id]))[-20:]
                match['state']=door.get('state','unknown')
                if capture.get('slam_anchor') and 'slam_anchor' not in match:
                    match['slam_anchor']=copy.deepcopy(capture['slam_anchor']);match['anchor_pose']={key:match[key] for key in ('x','y','yaw')}
            self.revision+=1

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
        return {'id':identifier,'x':capture['x'],'y':capture['y'],'frame_id':capture['frame_id'],
                'keyframe_ids':[],'votes':{},'labels':[],'room_type':'desconhecido',
                'name':ROOM_NAMES['desconhecido'],'status':'single_view_hypothesis','independent_views':0,
                'last_independent_pose':None,'last_capture_pose':None,'description':'Aguardando observações de posições distintas',
                'accessibility':'unknown','exploration_action':'inspect_more','revision':self.revision}

    def _accumulate(self,region,frame):
        summary_kind=region.get('summary_room_type',region['room_type'])
        keep_summary=region.get('summary_evidence_sufficient',region.get('exploration_action')=='allow_exit') and len(region.get('summary_evidence_ids',[]))>=2
        capture=frame['pose'];last=region['last_independent_pose']
        angle=abs(math.atan2(math.sin(capture['yaw']-(last or capture)['yaw']),math.cos(capture['yaw']-(last or capture)['yaw'])))
        independent=last is None or math.dist((capture['x'],capture['y']),(last['x'],last['y']))>=.6 or angle>=math.radians(30)
        frame['independent_view']=independent;region['last_capture_pose']=dict(capture)
        if independent:
            region['last_independent_pose']=dict(capture);region['independent_views']+=1
            kind=frame['room_type'];region['votes'][kind]=region['votes'].get(kind,0)+1
        region['keyframe_ids'].append(frame['id']);region['labels']=list(dict.fromkeys(region['labels']+frame['labels']))[:60]
        votes={k:v for k,v in region['votes'].items() if k!='desconhecido'}
        if votes:
            best=max(votes,key=votes.get);region['room_type']=best
            region['support_ratio']=round(votes[best]/region['independent_views'],3)
            supported=region['independent_views']>=3 and votes[best]>=2 and votes[best]*3>=region['independent_views']*2
            region['status']='multi_view_hypothesis' if supported else 'insufficient_or_conflicting_views'
            if keep_summary and (not supported or best==summary_kind):
                region['room_type']=summary_kind;region['status']='llm_multi_view_hypothesis'
            elif keep_summary:
                region['summary_evidence_sufficient']=False;region['summary_views']=0
                region['name']=ROOM_NAMES['desconhecido'];region['exploration_action']='inspect_more'
            if not region.get('summary_model'):region['name']=ROOM_NAMES[best] if supported else ROOM_NAMES['desconhecido']
        region['description']=' '.join(dict.fromkeys([region['description'] if region['keyframe_ids'][:-1] else '',frame['description']])).strip()[-1200:]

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

    def add(self,capture,scene,objects,image,model,stamp,can_associate=lambda a,b:False,region_id=None):
        with self.lock:
            region_id=region_id or self.reserve(capture,can_associate)
            if not getattr(self,'visit_authority',False) and self.partition is not None and capture['frame_id']==self.partition_meta['frame_id']:
                from nara_place_geometry import label_at
                region_id=self.partition_ids.get(label_at(self.partition,self.partition_meta,(capture['x'],capture['y'])),region_id)
            region=next(r for r in self.regions if r['id']==region_id)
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
            self.persist()
            return dict(keyframe)

    def complete_frame(self,identifier,scene,objects,model):
        """Enrich an archived capture in place, preserving its original visit/pose."""
        with self.lock:
            frame=next(f for f in self.keyframes if f['id']==identifier)
            kind=scene['room_type'] if frame.get('context_role','interior')=='interior' else 'desconhecido'
            frame.update(room_type=kind,description=scene['description'],model=model,
                         labels=list(dict.fromkeys(scene.get('visible_labels',[]))),
                         object_ids=[o['id'] for o in objects],objects=copy.deepcopy(objects),
                         proposals=scene.get('proposals',[]),analysis_status=scene.get('analysis_status','done'),
                         detector_evidence=scene.get('detector_evidence',[]))
            index=next(i for i,r in enumerate(self.regions) if r['id']==frame['region_id'])
            old=self.regions[index];region=self._new_region(old,old['id'])
            for key in ('identity_status','legacy','entry_portal_ids','exit_portal_ids','bounds_source','observed_extent_m','area_m2'):
                if key in old:region[key]=copy.deepcopy(old[key])
            if old.get('summary_evidence_sufficient'):
                for key in old:
                    if key.startswith('summary_') or key in ('name','exploration_action','exploration_reason'):
                        region[key]=copy.deepcopy(old[key])
            for item in self.keyframes:
                if item['region_id']==region['id']:self._accumulate(region,item)
            self.revision+=1;region['revision']=self.revision;self.regions[index]=region
            self.persist();return copy.deepcopy(frame)

    def summary_input(self,region_id):
        with self.lock:
            region=next((r for r in self.regions if r['id']==region_id),None)
            if not region or region['independent_views']<3:return None
            if region.get('summary_views',0)>=region['independent_views']:return None
            views=[f for f in self.keyframes if f['region_id']==region_id and f['independent_view'] and f.get('analysis_status','done')!='pending']
            if len(views)<3:return None
            if len(views)>20:
                indices=sorted({round(i*(len(views)-1)/19) for i in range(20)})
                views=[views[i] for i in indices]
            return {'id':region_id,'revision':region.get('revision',0),'room_type':region['room_type'],'views':region['independent_views'],
                    'spatial_evidence':{key:region.get(key) for key in ('area_m2','observed_extent_m','bounds_source','entry_portal_ids','exit_portal_ids')},
                    'class_votes':dict(region.get('votes',{})),
                    'observations':[{'id':f['id'],'room_type':f['room_type'],'description':f['description'][:350],'labels':f['labels'],
                                     'analysis_status':f.get('analysis_status','done'),
                                     'detector_evidence':f.get('detector_evidence',[])} for f in views]}

    def apply_summary(self,request,summary,model):
        with self.lock:
            region=next((r for r in self.regions if r['id']==request['id']),None)
            valid_ids={f['id'] for f in request['observations']}
            ids=summary.get('evidence_ids',[])
            if region:
                # New captures need not invalidate an in-flight synthesis; a
                # changed visit assignment of its evidence must invalidate it.
                current_ids={f['id'] for f in self.keyframes if f['region_id']==region['id']}
                if not valid_ids<=current_ids:return False
            if region and region['status']=='multi_view_hypothesis' and region['room_type']!=request['room_type']:return False
            if not region or len(set(ids))<2 or not set(ids)<=valid_ids:return False
            if region['status']=='multi_view_hypothesis' and summary.get('room_type')!=request['room_type']:return False
            if not summary.get('evidence_sufficient',True) or summary.get('room_type')=='desconhecido':
                region.update(name=ROOM_NAMES['desconhecido'],description=str(summary['description'])[:1200],
                              summary_views=request['views'],summary_model=model,summary_evidence_ids=ids,exploration_action='inspect_more',summary_evidence_sufficient=False)
                self.persist();return True
            if region['status']!='multi_view_hypothesis':
                region['room_type']=summary['room_type'];region['status']='llm_multi_view_hypothesis'
            canonical=ROOM_NAMES[summary['room_type']]
            name=str(summary['name'])[:80]
            if not name.casefold().startswith(canonical.casefold()):name=canonical
            region.update(name=name,description=str(summary['description'])[:1200],
                          summary_views=request['views'],summary_model=model,summary_evidence_ids=ids,
                          summary_room_type=summary['room_type'],summary_evidence_sufficient=True,
                          exploration_action=summary.get('exploration_action','allow_exit'),
                          exploration_reason=summary.get('exploration_reason','Evidência multivista sintetizada'))
            self.persist();return True

    def persist(self):
        if self.path:
            with self.lock:
                self.path.parent.mkdir(parents=True,exist_ok=True)
                temporary=self.path.with_suffix('.tmp')
                temporary.write_text(json.dumps(self.snapshot(images=True),ensure_ascii=False),encoding='utf-8')
                temporary.replace(self.path)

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
