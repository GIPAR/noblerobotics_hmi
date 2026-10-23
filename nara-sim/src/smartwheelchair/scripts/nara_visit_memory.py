"""Place identity is determined by observed doorway crossings, never room labels."""
import copy
import json
import math
import time
from nara_semantic_memory import SemanticMemory
from nara_place_geometry import partition_rooms,label_at

class VisitMemory(SemanticMemory):
    visit_authority=True
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.visits=[];self.crossing_events=[];self.pose_history=[];self.current_stamp=0.
        self.origin_region=None;self.restored_pose=None;self.clock_offset=0.;self.resume_pending=False
        if self.path and self.path.exists() and not self.load_error:
            data=json.loads(self.path.read_text())
            if data.get('schema_version',0)<4:
                archive=self.path.with_suffix('.v3-backup.json')
                if not archive.exists():archive.write_text(json.dumps(data,ensure_ascii=False))
                for r in self.regions:r['legacy']=True
                for f in self.keyframes:f['legacy']=True
                # Previous visual proposals are not validated CV door tracks.
                self.portals=[];self.edges=[]
            else:
                self.visits=data.get('visits',[]);self.crossing_events=data.get('crossing_events',[])
                self.origin_region=data.get('origin_region');self.restored_pose=data.get('last_visit_pose')
                self.current_stamp=data.get('last_visit_stamp',0.)
                self.clock_offset=self.current_stamp+1.;self.resume_pending=True
                for p in self.portals:p.pop('side_pose',None)
        if self.visits:self.active_region=self.visits[-1]['region_id']

    def _create(self,capture):
        number=max((int(r['id'].split('-')[-1]) for r in self.regions),default=0)+1
        region=self._new_region(capture,f'region-{number}')
        region.update(identity_status='doorway_visit',legacy=False,entry_portal_ids=[],exit_portal_ids=[])
        self.regions.append(region);return region['id']

    def _ensure_origin(self,capture):
        if self.origin_region:return
        self.origin_region=self._create(capture);self.active_region=self.origin_region
        self.visits=[{'id':'visit-1','region_id':self.origin_region,'start_s':capture.get('visit_time',capture.get('stamp_s',0.)),
                      'entry_portal_id':None,'reason':'initial_observed_location'}]

    def place_at(self,stamp):
        return next((v for v in reversed(self.visits) if v['start_s']<=stamp+1e-6),self.visits[0] if self.visits else None)

    def reserve(self,capture,can_associate=lambda a,b:False):
        with self.lock:
            capture.setdefault('visit_time',capture.get('stamp_s',0.)+self.clock_offset)
            self._ensure_origin(capture)
            capture.setdefault('visit_time',capture.get('stamp_s',0.)+self.clock_offset)
            visit=self.place_at(capture['visit_time'])
            capture['visit_id']=visit['id'];capture['region_id']=visit['region_id']
            capture['context_role']='interior'
            if visit.get('entry_portal_id'):
                portal=next((p for p in self.portals if p['id']==visit['entry_portal_id']),None)
                if portal:
                    distance=abs(math.cos(portal['yaw'])*(capture['x']-portal['x'])+math.sin(portal['yaw'])*(capture['y']-portal['y']))
                    if distance<1.:capture['context_role']='door_transition'
            return visit['region_id']

    def add(self,capture,scene,objects,image,model,stamp,can_associate=lambda a,b:False,region_id=None):
        with self.lock:
            capture=dict(capture);capture['stamp_s']=stamp
            region_id=self.reserve(capture)
            original=scene['room_type'];scene=dict(scene)
            if capture['context_role']!='interior':scene['room_type']='desconhecido'
            frame=super().add(capture,scene,objects,image,model,stamp,can_associate,region_id)
            stored=self.keyframes[-1];stored.update(visit_time=capture['visit_time'],visit_id=capture['visit_id'],context_role=capture['context_role'],
                                                   visual_room_proposal=original,legacy=False)
            self.persist();return copy.deepcopy(stored)

    def track_pose(self,pose,grid,meta,stamp=None):
        with self.lock:
            stamp=float(stamp if stamp is not None else time.monotonic())+self.clock_offset
            self.current_stamp=stamp;self.latest_pose=tuple(pose)
            self._ensure_origin({'x':pose[0],'y':pose[1],'yaw':pose[2],'frame_id':meta['frame_id'],'stamp_s':stamp,'visit_time':stamp})
            if self.resume_pending:
                candidates=[f for f in self.keyframes if not f.get('legacy') and math.dist(pose[:2],(f['pose']['x'],f['pose']['y']))<.8]
                target=min(candidates,key=lambda f:math.dist(pose[:2],(f['pose']['x'],f['pose']['y'])))['region_id'] if candidates else self._create({'x':pose[0],'y':pose[1],'frame_id':meta['frame_id']})
                self.crossing_events.append({'kind':'localization_resume','portal_id':None,'stamp_s':stamp,'target_region_id':target})
                self.resume_pending=False;self._rebuild_visits()
            previous=self.pose_history[-1] if self.pose_history else None
            sample={'x':pose[0],'y':pose[1],'yaw':pose[2],'stamp_s':stamp}
            if previous and stamp<=previous['stamp_s']:return
            if previous and math.dist(pose[:2],(previous['x'],previous['y']))>1.5:
                for portal in self.portals:portal.pop('side_pose',None)
                self.pose_history=[]
            self.pose_history.append(sample);self.pose_history=self.pose_history[-300:]
            for portal in self.portals:self._check_crossing(portal,sample)
            self.active_region=self.visits[-1]['region_id'];self.previous_pose=pose

    def _check_crossing(self,portal,sample):
        if portal.get('tracking_status')!='confirmed':return
        if sample['stamp_s']<=portal.get('processed_stamp',-1):return
        portal['processed_stamp']=sample['stamp_s']
        dx,dy=sample['x']-portal['x'],sample['y']-portal['y']
        c,s=math.cos(portal['yaw']),math.sin(portal['yaw']);along=c*dx+s*dy
        if abs(along)>3 or abs(along)<.35:return
        side=1 if along>0 else -1;old=portal.get('side_pose')
        portal['side_pose']={**sample,'side':side}
        if not old or old['side']==side:return
        old_along=c*(old['x']-portal['x'])+s*(old['y']-portal['y'])
        alpha=-old_along/(along-old_along)
        x=old['x']+alpha*(sample['x']-old['x']);y=old['y']+alpha*(sample['y']-old['y'])
        if abs(-s*(x-portal['x'])+c*(y-portal['y']))>portal['width_m']/2+.1:return
        if math.dist((old['x'],old['y']),(sample['x'],sample['y']))>2.5:return
        stamp=old['stamp_s']+alpha*(sample['stamp_s']-old['stamp_s'])
        if any(e['portal_id']==portal['id'] and abs(e['stamp_s']-stamp)<1 for e in self.crossing_events):return
        self.crossing_events.append({'portal_id':portal['id'],'direction':side,'stamp_s':stamp,
                                     'x':sample['x'],'y':sample['y']})
        self._rebuild_visits()

    def _rebuild_visits(self):
        initial=self.visits[0];visits=[initial];current=self.origin_region
        # Reconstruct side bindings in temporal order; classification never enters here.
        bindings={};edges=[]
        for event in sorted(self.crossing_events,key=lambda e:e['stamp_s']):
            if event.get('kind')=='localization_resume':
                current=event['target_region_id'];visits.append({'id':f'visit-{len(visits)+1}','region_id':current,'start_s':event['stamp_s'],'entry_portal_id':None,'reason':'startup_localization'})
                continue
            portal=next(p for p in self.portals if p['id']==event['portal_id']);side=event['direction']
            bind=bindings.setdefault(portal['id'],{});bind[-side]=current
            target=bind.get(side)
            if target is None:
                target=event.get('target_region_id')
                if target is None:
                    # A second door may lead back to a previously visited place.
                    if self.partition is not None:
                        label=label_at(self.partition,self.partition_meta,(event['x'],event['y']))
                        candidates={f['region_id'] for f in self.keyframes if not f.get('legacy') and f['region_id']!=current and
                            label and label_at(self.partition,self.partition_meta,(f['pose']['x'],f['pose']['y']))==label and
                            math.dist((f['pose']['x'],f['pose']['y']),(event['x'],event['y']))<3}
                        if len(candidates)==1:target=candidates.pop()
                    if target is None:target=self._create({'x':event['x'],'y':event['y'],'frame_id':portal['frame_id']})
                    event['target_region_id']=target
                bind[side]=target
            if target==current:continue
            visits.append({'id':f'visit-{len(visits)+1}','region_id':target,'start_s':event['stamp_s'],
                           'entry_portal_id':portal['id'],'from_region_id':current,'reason':'confirmed_door_crossing'})
            edges.append({'source':current,'target':target,'portal_id':portal['id'],'status':'observed_transition','accessibility':'unknown','bidirectional':True})
            current=target
        self.visits=visits;self.active_region=current;self.edges=edges
        for portal in self.portals:
            portal['side_regions']={str(k):v for k,v in bindings.get(portal['id'],{}).items()}
            portal['observed_crossings']=sum(e['portal_id']==portal['id'] for e in self.crossing_events)
        for region in self.regions:
            if region.get('legacy'):continue
            region['entry_portal_ids']=list(dict.fromkeys(v['entry_portal_id'] for v in visits if v['region_id']==region['id'] and v.get('entry_portal_id')))
            region['exit_portal_ids']=list(dict.fromkeys(v['entry_portal_id'] for v in visits if v.get('from_region_id')==region['id']))
        changed=set()
        for frame in self.keyframes:
            if frame.get('legacy'):continue
            visit=self.place_at(frame.get('visit_time',frame['stamp_s']))
            if frame['region_id']!=visit['region_id']:
                changed.update((frame['region_id'],visit['region_id']))
                frame['region_id']=visit['region_id'];frame['pose']['region_id']=visit['region_id'];frame['visit_id']=visit['id']
        for identifier in changed:
            index=next(i for i,r in enumerate(self.regions) if r['id']==identifier);old=self.regions[index]
            region=self._new_region(old,identifier);region.update(identity_status='doorway_visit',legacy=False,
                entry_portal_ids=old.get('entry_portal_ids',[]),exit_portal_ids=old.get('exit_portal_ids',[]),revision=self.revision+1)
            for frame in self.keyframes:
                if frame['region_id']==identifier:self._accumulate(region,frame)
            self.regions[index]=region
        self.revision+=1

    def register_doors(self,doors,capture,keyframe_id):
        with self.lock:
            self._ensure_origin(capture)
            for door in doors:
                # VLM boxes alone may describe a panel. Require structural CV support.
                if door.get('source')!='opencv_rgbd_frame':continue
                super().register_doors([door],capture,keyframe_id)
                match=min(self.portals,key=lambda p:math.dist((p['x'],p['y']),(door['x'],door['y'])))
                stamps=match.setdefault('observation_stamps',[])
                stamp=capture.get('visit_time',capture.get('stamp_s',0.)+self.clock_offset)
                if all(abs(stamp-t)>.2 for t in stamps):stamps.append(stamp)
                match['tracking_status']='confirmed' if len(stamps)>=2 else 'candidate'
                if match['tracking_status']=='confirmed' and 'processed_stamp' not in match:
                    match.pop('side_pose',None)
                    for sample in self.pose_history:
                        if sample['stamp_s']>=stamp-15:self._check_crossing(match,sample)
            self.persist()

    def update_partition(self,grid,meta):
        import numpy as np
        with self.lock:portals=copy.deepcopy([p for p in self.portals if p.get('tracking_status')=='confirmed'])
        labels=partition_rooms(grid,meta,portals)
        with self.lock:
            self.partition=labels;self.partition_meta=dict(meta);self.partition_ids={}
            for region in self.regions:
                if region.get('legacy'):continue
                frames=[f for f in self.keyframes if f['region_id']==region['id'] and not f.get('legacy')]
                if not frames:continue
                points=np.asarray([[f['pose']['x'],f['pose']['y']] for f in frames]);center=points.mean(axis=0)
                nearest=points[np.argmin(np.sum((points-center)**2,axis=1))]
                region.update(x=float(nearest[0]),y=float(nearest[1]),bounds_source='visit_capture_positions')
                region['observed_extent_m']=np.ptp(points,axis=0).round(2).tolist()
                for point in points:
                    label=label_at(labels,meta,point)
                    if label:self.partition_ids[label]=region['id']
            # No reassignment of captures or place creation is performed here.

    def investigation_mask(self,pose,grid,meta):
        with self.lock:
            if self.partition is None or self.partition.shape!=grid.shape or any(self.partition_meta.get(k)!=meta.get(k) for k in ('origin','resolution','frame_id')):return None,self.active_region
            label=label_at(self.partition,meta,pose)
            return (self.partition==label if label and self.investigating else None),self.active_region

    def summary_input(self,region_id):
        with self.lock:
            region=next((r for r in self.regions if r['id']==region_id),None)
            if not region or region.get('legacy'):return None
            request=super().summary_input(region_id)
            if request:
                eligible={f['id'] for f in self.keyframes if f['region_id']==region_id and f.get('context_role','interior')=='interior'}
                request['observations']=[o for o in request['observations'] if o['id'] in eligible]
                request['visit_policy']='Only confirmed door crossings change place. Room names cannot change identity.'
                if len(request['observations'])<3:return None
            return request

    def snapshot(self,images=False):
        result=super().snapshot(images)
        result.update(schema_version=4,identity_policy='confirmed_door_crossings',visits=copy.deepcopy(getattr(self,'visits',[])),
                      crossing_events=copy.deepcopy(getattr(self,'crossing_events',[])),origin_region=getattr(self,'origin_region',None),
                      last_visit_pose=getattr(self,'latest_pose',None),last_visit_stamp=getattr(self,'current_stamp',0.))
        return result
