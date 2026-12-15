"""Place identity is determined by observed doorway crossings, never room labels."""
import copy
import json
import math
import time
from collections import deque
from nara_semantic_memory import SemanticMemory
from nara_place_geometry import partition_rooms,label_at

EVENT_ROOM_TRANSITION='EVENT_ROOM_TRANSITION'
PORTAL_FRESHNESS_S=12.
EXIT_CONFIRMATION_S = 4.
PORTAL_STAMP_HISTORY_LIMIT = 64
BREADCRUMB_MIN_DISPLACEMENT_M = 0.50
BREADCRUMB_MIN_YAW_DEG = 20.0
BREADCRUMB_MAX_ENTRIES = 256

class VisitMemory(SemanticMemory):
    visit_authority=True
    summary_view_scope = 'interior_visual'
    minimum_summary_views = 2
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.visits=[];self.crossing_events=[];self.pose_history=[];self.breadcrumbs=[];self.current_stamp=0.
        self.origin_region=None;self.restored_pose=None;self.clock_offset=0.;self.resume_pending=False
        self.pending_room_events=deque()
        self.pending_exits = {}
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
                self.breadcrumbs=list(data.get('breadcrumbs',[]))[-BREADCRUMB_MAX_ENTRIES:]
                self.origin_region=data.get('origin_region');self.restored_pose=data.get('last_visit_pose')
                self.current_stamp=data.get('last_visit_stamp',0.)
                self.resume_pending=True
                self.resume_clock_pending=True
                for p in self.portals:
                    p.pop('side_pose',None)
                    # Keep portal identity/history, but reobserve geometry after
                    # SLAM relocalization before it can split a new visit.
                    p['observation_stamps']=[];p['tracking_status']='candidate'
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

    @staticmethod
    def _camera_faces_portal(capture, portal):
        if portal.get('tracking_status') != 'confirmed' or portal['frame_id'] != capture['frame_id']:
            return False
        view = capture.get('visibility',{})
        try:
            x,y = view['origin']
            heading = view['heading_rad']
            if not all(math.isfinite(value) for value in (x,y,heading)):
                return False
        except (KeyError,TypeError,ValueError):
            return False
        c,s = math.cos(portal['yaw']),math.sin(portal['yaw'])
        dx,dy = x-portal['x'],y-portal['y']
        direction = math.cos(heading-portal['yaw'])
        if abs(direction) < .5:
            return False
        distance = -(c*dx+s*dy)/direction
        tangent = -s*dx+c*dy + distance*math.sin(heading-portal['yaw'])
        half_width = portal['width_m'] / 2
        if not (0 < distance <= 4.5 and abs(tangent) <= half_width):
            return False
        if distance <= 3.:
            return True
        # Beyond 3.0 m (up to 4.5 m), require measured RGB-D visibility rays
        # extending through the open portal aperture onto the opposite side.
        ends = view.get('ends')
        if not isinstance(ends, (list, tuple)) or not ends:
            return False
        origin_along = c * dx + s * dy
        if abs(origin_along) < 1e-6:
            return False
        through = 0
        valid_rays = 0
        for end in ends:
            try:
                ex, ey = float(end[0]), float(end[1])
                if not (math.isfinite(ex) and math.isfinite(ey)):
                    continue
            except (TypeError, ValueError, IndexError):
                continue
            valid_rays += 1
            end_along = c * (ex - portal['x']) + s * (ey - portal['y'])
            if origin_along * end_along < 0:
                alpha = -origin_along / (end_along - origin_along)
                hx = x + alpha * (ex - x) - portal['x']
                hy = y + alpha * (ey - y) - portal['y']
                hit_tangent = -s * hx + c * hy
                if abs(hit_tangent) <= half_width:
                    through += 1
        return valid_rays > 0 and through >= max(3, math.ceil(valid_rays * .10))

    def _camera_faces_recent_portal(self, capture):
        stamp = capture.get('visit_time',capture.get('stamp_s'))
        return isinstance(stamp,(int,float)) and any(
            any(abs(stamp - observation) <= PORTAL_FRESHNESS_S for observation in portal.get('observation_stamps',[]))
            and self._camera_faces_portal(capture,portal) for portal in self.portals)

    def reserve(self,capture,can_associate=lambda a,b:False):
        with self.lock:
            capture.setdefault('visit_time',capture.get('stamp_s',0.)+self.clock_offset)
            self._ensure_origin(capture)
            capture.setdefault('visit_time',capture.get('stamp_s',0.)+self.clock_offset)
            visit=self.place_at(capture['visit_time'])
            capture['visit_id']=visit['id'];capture['region_id']=visit['region_id']
            capture['context_role']='door_transition' if self._camera_faces_recent_portal(capture) else 'interior'
            if visit.get('entry_portal_id') and capture['context_role']=='interior':
                portal=next((p for p in self.portals if p['id']==visit['entry_portal_id']),None)
                if portal:
                    c,s=math.cos(portal['yaw']),math.sin(portal['yaw'])
                    robot_along=c*(capture['x']-portal['x'])+s*(capture['y']-portal['y'])
                    distance=abs(robot_along)
                    if distance<1.:
                        # When measured camera ray direction is available,
                        # preserve room_entry captures taken on the new room
                        # side facing INTO the interior away from the portal.
                        view=capture.get('visibility')
                        cleared_into_interior=False
                        if isinstance(view,dict):
                            try:
                                vx,vy=view['origin'];heading=view['heading_rad']
                                if all(math.isfinite(val) for val in (vx,vy,heading)):
                                    cam_along=c*(vx-portal['x'])+s*(vy-portal['y'])
                                    facing=c*math.cos(heading)+s*math.sin(heading)
                                    outward_dot=(1. if cam_along>0 else -1.)*facing
                                    cleared_into_interior=(robot_along*cam_along>0 and abs(cam_along)>=.05 and outward_dot>.35)
                            except (KeyError,TypeError,ValueError):
                                cleared_into_interior=False
                        if not cleared_into_interior:
                            capture['context_role']='door_transition'
            if capture.get('inspection_kind')=='requested_door_handle' or capture.get('jamb_target_region'):
                capture['context_role']='door_detail'
            return visit['region_id']

    def add(self,capture,scene,objects,image,model,stamp,can_associate=lambda a,b:False,region_id=None):
        with self.lock:
            capture=dict(capture);capture['stamp_s']=stamp
            region_id=self.reserve(capture)
            original=scene['room_type'];scene=dict(scene)
            if capture['context_role']!='interior':scene['room_type']='desconhecido'
            super().add(capture,scene,objects,image,model,stamp,can_associate,region_id,_persist=False)
            stored=self.keyframes[-1];stored.update(visit_time=capture['visit_time'],visit_id=capture['visit_id'],context_role=capture['context_role'],
                                                   visual_room_proposal=original,legacy=False)
            result = copy.deepcopy(stored)
        self.persist()
        return result

    def complete_frame(self,identifier,scene,objects,model):
        with self.lock:
            frame = next((frame for frame in self.keyframes if frame['id'] == identifier), None)
            if frame is None:
                return None
            capture = frame['pose']
            # The jamb detector may finish after the image is archived. Use
            # the original camera rays and timestamp without changing its visit.
            if frame.get('context_role') == 'interior' and self._camera_faces_recent_portal(capture):
                frame['context_role'] = capture['context_role'] = 'door_transition'
            frame['visual_room_proposal'] = scene['room_type']
            result = super().complete_frame(identifier,scene,objects,model,_persist=False)
        if result is not None:
            self.persist()
        return result

    def reuse_room_entry_capture(self, capture):
        """Link a completed RGB-D capture to the entry without analyzing it twice."""
        source = capture.get('camera_source')
        visit = capture.get('visit_id')
        event = capture.get('entry_event_id')
        if not source or not visit:
            return None
        need_persist = False
        matched_id = None
        with self.lock:
            for frame in reversed(self.keyframes):
                pose = frame['pose']
                if (frame['stamp_s'] != capture['stamp_s'] or frame.get('visit_id') != visit
                        or frame.get('visit_time') != capture.get('visit_time')
                        or pose.get('camera_source') != source or pose.get('frame_id') != capture['frame_id']
                        or frame.get('analysis_status') not in {'done', 'partial', 'detector_only'}):
                    continue
                if pose.get('entry_event_id') and (not event or pose['entry_event_id'] == event):
                    matched_id = frame['id']
                    break
                if event and pose.get('inspection_kind') == 'room_inspection':
                    pose.update(inspection_kind='room_entry', entry_event_id=event)
                    self.revision += 1
                    need_persist = True
                    matched_id = frame['id']
                    break
        if need_persist:
            self.persist()
        return matched_id

    def _visible_doors_from_portals(self, x, y, yaw, stamp, frame_id):
        """Return portal IDs inside the robot's forward camera FOV with recent observations."""
        visible = []
        for portal in self.portals:
            if frame_id and portal.get('frame_id') not in {None, frame_id}:
                continue
            px, py = portal.get('x'), portal.get('y')
            if not (isinstance(px, (int, float)) and isinstance(py, (int, float)) and math.isfinite(px) and math.isfinite(py)):
                continue
            dist = math.hypot(float(px) - x, float(py) - y)
            if not (0.45 <= dist <= 10.0):
                continue
            bearing = abs(math.degrees(math.atan2(
                math.sin(math.atan2(float(py) - y, float(px) - x) - yaw),
                math.cos(math.atan2(float(py) - y, float(px) - x) - yaw),
            )))
            if bearing > 46.0:
                continue
            stamps = portal.get('observation_stamps', [])
            if stamps:
                max_age = PORTAL_FRESHNESS_S if portal.get('tracking_status') != 'confirmed' else 30.0
                if abs(stamp - max(stamps)) > max_age:
                    continue
            visible.append(str(portal['id']))
        return list(dict.fromkeys(visible))

    def _visible_objects_at_pose(self, x, y, yaw, region_id, frame_id):
        """Return localized semantic-memory object labels inside forward FOV."""
        labels = []
        for obj in getattr(self, 'objects', ()) or ():
            if not isinstance(obj, dict):
                continue
            if frame_id and obj.get('frame_id') not in {None, frame_id}:
                continue
            if region_id and obj.get('region_id') not in {None, region_id}:
                continue
            ox, oy = obj.get('x'), obj.get('y')
            if not (isinstance(ox, (int, float)) and isinstance(oy, (int, float)) and math.isfinite(ox) and math.isfinite(oy)):
                continue
            dist = math.hypot(float(ox) - x, float(oy) - y)
            if not (0.35 <= dist <= 7.0):
                continue
            bearing = abs(math.degrees(math.atan2(
                math.sin(math.atan2(float(oy) - y, float(ox) - x) - yaw),
                math.cos(math.atan2(float(oy) - y, float(ox) - x) - yaw),
            )))
            if bearing > 50.0:
                continue
            lbl = str(obj.get('label') or obj.get('category') or '').strip().lower()
            if lbl and lbl not in labels:
                labels.append(lbl)
                if len(labels) >= 8:
                    break
        return labels

    def _region_display_label(self, region_id):
        for r in self.regions:
            if r.get('id') == region_id:
                return str(r.get('name') or r.get('room_type') or region_id)
        return str(region_id or '')

    def _maybe_append_breadcrumb(
        self,
        x,
        y,
        yaw,
        frame_id,
        stamp,
        *,
        visible_door_ids=None,
        visible_objects=None,
        force=False,
    ):
        """Displacement-indexed episodic breadcrumb buffer (Δd >= 0.50 m or Δyaw >= 20°, never 1 Hz timer)."""
        region_id = getattr(self, 'active_region', None)
        place_label = self._region_display_label(region_id)
        doors = (
            list(dict.fromkeys(str(d) for d in visible_door_ids if d))
            if visible_door_ids is not None
            else self._visible_doors_from_portals(x, y, yaw, stamp, frame_id)
        )
        objs = (
            list(dict.fromkeys(str(o).strip().lower() for o in visible_objects if str(o).strip()))[:8]
            if visible_objects is not None
            else self._visible_objects_at_pose(x, y, yaw, region_id, frame_id)
        )
        breadcrumbs = getattr(self, 'breadcrumbs', None)
        if breadcrumbs is None:
            breadcrumbs = []
            self.breadcrumbs = breadcrumbs
        last = breadcrumbs[-1] if breadcrumbs else None
        if last is not None and last.get('frame_id') == frame_id:
            delta_d = math.hypot(x - float(last['x']), y - float(last['y']))
            delta_yaw_deg = abs(math.degrees(math.atan2(
                math.sin(yaw - float(last['yaw'])),
                math.cos(yaw - float(last['yaw'])),
            )))
            moved_enough = (
                delta_d >= BREADCRUMB_MIN_DISPLACEMENT_M
                or delta_yaw_deg >= BREADCRUMB_MIN_YAW_DEG
                or (force and (delta_d >= 0.15 or delta_yaw_deg >= 8.0))
                or (region_id != last.get('region_id'))
            )
            if not moved_enough:
                # Never spam stationary timer entries; only enrich the current pose's
                # door/object observation snapshot if richer evidence just arrived.
                if len(doors) > int(last.get('visible_door_count', 0)):
                    last['visible_door_ids'] = doors
                    last['visible_door_count'] = len(doors)
                if objs:
                    merged_objs = list(dict.fromkeys([*(last.get('visible_objects') or ()), *objs]))[:8]
                    last['visible_objects'] = merged_objs
                if place_label:
                    last['place_label'] = place_label
                return False
        breadcrumbs.append({
            'x': round(float(x), 3),
            'y': round(float(y), 3),
            'yaw': round(float(yaw), 4),
            'frame_id': frame_id,
            'region_id': region_id,
            'place_label': place_label,
            'visible_door_ids': doors,
            'visible_door_count': len(doors),
            'visible_objects': objs,
            'stamp_s': float(stamp),
        })
        if len(breadcrumbs) > BREADCRUMB_MAX_ENTRIES:
            del breadcrumbs[:-BREADCRUMB_MAX_ENTRIES]
        return True

    def record_viewpoint(
        self,
        pose,
        *,
        frame_id,
        stamp_s=None,
        visible_door_ids=None,
        visible_objects=None,
        force=False,
    ):
        """Record or enrich a displacement-indexed episodic viewpoint with live doors/objects."""
        if not pose or len(pose) < 3 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in pose[:3]):
            return False
        with self.lock:
            stamp = float(stamp_s if stamp_s is not None else (self.current_stamp or time.monotonic()))
            return self._maybe_append_breadcrumb(
                float(pose[0]),
                float(pose[1]),
                float(pose[2]),
                frame_id,
                stamp,
                visible_door_ids=visible_door_ids,
                visible_objects=visible_objects,
                force=force,
            )

    def set_region_user_name(self, region_id, label, room_type=None):
        """Persist an operator-confirmed room name and alias on the active/specified region."""
        clean = ' '.join(str(label or '').split()).strip()[:80]
        if not clean:
            return None
        with self.lock:
            target_id = region_id or getattr(self, 'active_region', None)
            if not target_id and self.regions:
                target_id = self.regions[-1].get('id')
            region = next((r for r in self.regions if r.get('id') == target_id and not r.get('legacy')), None)
            if region is None:
                return None
            resolved_type = str(room_type or '').strip()
            if not resolved_type:
                import unicodedata
                folded = ''.join(
                    ch for ch in unicodedata.normalize('NFD', clean.casefold())
                    if unicodedata.category(ch) != 'Mn'
                )
                resolved_type = '_'.join(folded.split())[:48] or 'local_nomeado'
            aliases = list(dict.fromkeys([*(region.get('aliases') or ()), clean, clean.casefold()]))[:12]
            region.update(
                name=clean,
                room_type=resolved_type,
                summary_room_type=resolved_type,
                summary_evidence_sufficient=True,
                user_named=True,
                aliases=aliases,
                status='user_named',
            )
            for bc in getattr(self, 'breadcrumbs', ()) or ():
                if bc.get('region_id') == target_id:
                    bc['place_label'] = clean
            self.revision = int(getattr(self, 'revision', 0)) + 1
            result = copy.deepcopy(region)
        self.persist()
        return result

    def track_pose(self,pose,grid,meta,stamp=None,*,visible_door_ids=None,visible_objects=None):
        need_persist = False
        with self.lock:
            raw_stamp=float(stamp if stamp is not None else time.monotonic())
            if not math.isfinite(raw_stamp) or not all(math.isfinite(v) for v in pose):return
            if getattr(self,'resume_clock_pending',False):
                # Keep an unchanged simulator clock unchanged. A restarted clock
                # gets only the offset needed to continue the visit timeline.
                self.clock_offset=max(0.,self.current_stamp+1.-raw_stamp)
                self.resume_clock_pending=False
            stamp=raw_stamp+self.clock_offset
            previous=self.pose_history[-1] if self.pose_history else None
            if previous and stamp<=previous['stamp_s']:return
            self._ensure_origin({'x':pose[0],'y':pose[1],'yaw':pose[2],'frame_id':meta['frame_id'],'stamp_s':stamp,'visit_time':stamp})
            if self.resume_pending:
                target=None;source='nearby_saved_capture'
                # MappingService calls only after the saved map is localized.
                # An operator can stop far from the last photo without leaving
                # the room. A restart is not evidence of crossing a doorway.
                if self.restored_pose and len(self.restored_pose)>=2 and math.dist(pose[:2],self.restored_pose[:2])<.35 and self.visits:
                    target=self.visits[-1]['region_id'];source='saved_visit_pose'
                if target is None:
                    candidates={f['region_id'] for f in self.keyframes if not f.get('legacy')
                        and f['pose'].get('frame_id')==meta['frame_id']
                        and math.dist(pose[:2],(f['pose']['x'],f['pose']['y']))<.8}
                    if len(candidates)==1:target=candidates.pop()
                if target is None:
                    self.resume_status='awaiting_unique_place_match'
                    return  # Do not create a room or assign new frames arbitrarily.
                self.crossing_events.append({'kind':'localization_resume','portal_id':None,'stamp_s':stamp,'target_region_id':target})
                self.crossing_events[-1]['evidence']=source
                self.resume_pending=False;self._rebuild_visits()
                self.resume_status='matched'
            self.current_stamp=stamp;self.latest_pose=tuple(pose)
            self.latest_pose_received_monotonic_s=time.monotonic()
            sample={'x':pose[0],'y':pose[1],'yaw':pose[2],'stamp_s':stamp}
            if previous and math.dist(pose[:2],(previous['x'],previous['y']))>1.5:
                for portal in self.portals:portal.pop('side_pose',None)
                self.pose_history=[]
                self.pending_exits.clear()
                previous = None
            self.pose_history.append(sample);self.pose_history=self.pose_history[-300:]
            for portal in self.portals:
                if self._check_crossing(portal,sample,previous):
                    need_persist = True
            self.active_region=self.visits[-1]['region_id'];self.previous_pose=pose
            self._maybe_append_breadcrumb(
                float(pose[0]),
                float(pose[1]),
                float(pose[2]),
                meta['frame_id'],
                stamp,
                visible_door_ids=visible_door_ids,
                visible_objects=visible_objects,
            )
        if need_persist:
            self.persist()

    def _check_crossing(self,portal,sample,previous=None):
        identifier = portal['id']
        if portal.get('tracking_status')!='confirmed':
            self.pending_exits.pop(identifier,None)
            return
        if sample['stamp_s']<=portal.get('processed_stamp',-1):return
        stamps=portal.get('observation_stamps',[])
        age = sample['stamp_s'] - max(stamps,default=-math.inf)
        dx,dy=sample['x']-portal['x'],sample['y']-portal['y']
        c,s=math.cos(portal['yaw']),math.sin(portal['yaw'])
        along=c*dx+s*dy
        side=1 if along>0 else -1
        old=portal.get('side_pose')
        pending = self.pending_exits.get(identifier)
        continuous = (previous is not None
                      and 0 < sample['stamp_s'] - previous['stamp_s'] <= 1.
                      and math.hypot(sample['x']-previous['x'], sample['y']-previous['y']) <= .35)
        within_jambs = abs(-s*dx+c*dy) <= portal['width_m']/2
        centre = (portal['x'],portal['y'])
        if pending and (not continuous or not within_jambs or side != pending['side']
                        or math.dist(centre,pending['centre']) > .10
                        or abs(math.remainder(portal['yaw'] - pending['yaw'],math.tau)) > .12
                        or sample['stamp_s'] - pending['stamp_s'] > EXIT_CONFIRMATION_S):
            self.pending_exits.pop(identifier,None)
            pending = None
        # Observe the plane while its geometry is fresh, then allow a short
        # exit confirmation from continuous localization after normal occlusion.
        if pending is None and old and side != old['side'] and 0 <= age <= PORTAL_FRESHNESS_S:
            if continuous and within_jambs and 0 < abs(along) < .35:
                px,py=previous['x']-portal['x'],previous['y']-portal['y']
                previous_along = c*px+s*py
                if previous_along * side <= 0 and abs(-s*px+c*py) <= portal['width_m']/2:
                    fraction = -previous_along / (along - previous_along)
                    stamp = previous['stamp_s'] + fraction * (sample['stamp_s'] - previous['stamp_s'])
                    pending = {'side':side,'stamp_s':stamp,'centre':centre,'yaw':portal['yaw']}
                    self.pending_exits[identifier] = pending
        if age>PORTAL_FRESHNESS_S and pending is None:
            portal.pop('side_pose',None)
            return
        portal['processed_stamp']=sample['stamp_s']
        if abs(along)>3 or abs(along)<.35:return
        self.pending_exits.pop(identifier,None)
        if age > PORTAL_FRESHNESS_S:
            # One completion from the recorded plane crossing. A stale
            # observation cannot also seed a new crossing in reverse.
            portal.pop('side_pose',None)
            return self._record_crossing(portal,sample,side,pending['stamp_s'])
        portal['side_pose']={**sample,'side':side}
        if not old or old['side']==side:return False
        old_along=c*(old['x']-portal['x'])+s*(old['y']-portal['y'])
        alpha=-old_along/(along-old_along)
        x=old['x']+alpha*(sample['x']-old['x']);y=old['y']+alpha*(sample['y']-old['y'])
        if abs(-s*(x-portal['x'])+c*(y-portal['y']))>portal['width_m']/2+.1:return False
        if math.dist((old['x'],old['y']),(sample['x'],sample['y']))>2.5:return False
        stamp=pending['stamp_s'] if pending else old['stamp_s']+alpha*(sample['stamp_s']-old['stamp_s'])
        return self._record_crossing(portal,sample,side,stamp)

    def _record_crossing(self,portal,sample,side,stamp):
        if any(e['portal_id']==portal['id'] and abs(e['stamp_s']-stamp)<1 for e in self.crossing_events):return False
        self.crossing_events.append({'portal_id':portal['id'],'direction':side,'stamp_s':stamp,
                                     'x':sample['x'],'y':sample['y'],
                                     'event_id':f"{self.map_id}:{portal['id']}:{stamp:.6f}"})
        self._rebuild_visits()
        event=self.crossing_events[-1]
        if event.get('from_region_id')!=event.get('target_region_id'):
            self.pending_room_events.append(copy.deepcopy(event))
        return True

    def _rebuild_visits(self):
        initial=self.visits[0];visits=[initial];current=self.origin_region
        # Reconstruct side bindings in temporal order; classification never enters here.
        bindings={};edges=[]
        for event in sorted(self.crossing_events,key=lambda e:e['stamp_s']):
            if event.get('kind')=='localization_resume':
                current=event['target_region_id'];visits.append({'id':f'visit-{len(visits)+1}','region_id':current,'start_s':event['stamp_s'],'entry_portal_id':None,'reason':'startup_localization'})
                continue
            portal=next((p for p in self.portals if p['id']==event['portal_id']),None)
            if portal is None:continue
            side=event['direction']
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
            event.update(event=EVENT_ROOM_TRANSITION,from_region_id=current,target_region_id=target,
                         frame_id=portal['frame_id'],source='vision_rgbd',width_m=portal['width_m'])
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
        next_visits={left['id']:right for left,right in zip(visits,visits[1:])}
        portals_by_id={portal['id']:portal for portal in self.portals}
        for frame in self.keyframes:
            if frame.get('legacy'):continue
            stamp=frame.get('visit_time',frame['stamp_s'])
            visit=self.place_at(stamp)
            if frame['region_id']!=visit['region_id']:
                changed.update((frame['region_id'],visit['region_id']))
            frame['region_id']=frame['pose']['region_id']=visit['region_id']
            frame['visit_id']=frame['pose']['visit_id']=visit['id']
            following=next_visits.get(visit['id'])
            if frame.get('context_role')!='interior' or not following:
                continue
            portal=portals_by_id.get(following.get('entry_portal_id'))
            if (portal and 0 <= following['start_s']-stamp <= PORTAL_FRESHNESS_S
                    and self._camera_faces_portal(frame['pose'],portal)):
                # The confirmed traversal ties this recent view to the doorway.
                # Keep its description, and invalidate summaries that used it.
                frame['context_role']=frame['pose']['context_role']='door_transition'
                frame['room_type']='desconhecido'
                frame['analysis_revision']=frame.get('analysis_revision',0)+1
                changed.add(frame['region_id'])
        for identifier in changed:
            index=next((i for i,r in enumerate(self.regions) if r['id']==identifier),None)
            if index is None:continue
            old=self.regions[index]
            region=self._new_region(old,identifier);region.update(identity_status='doorway_visit',legacy=False,
                entry_portal_ids=old.get('entry_portal_ids',[]),exit_portal_ids=old.get('exit_portal_ids',[]),revision=self.revision+1)
            for key in ('bounds_source','observed_extent_m','area_m2'):
                if key in old:region[key]=copy.deepcopy(old[key])
            # Preserve valid room summaries whose input frames and analysis
            # revisions all remain intact inside this region.
            current_revs={f['id']:f.get('analysis_revision',0) for f in self.keyframes
                          if f['region_id']==identifier and not f.get('legacy')}
            inputs=old.get('summary_input_revisions')
            summary_still_valid=(isinstance(inputs,dict) and bool(inputs)
                                 and all(current_revs.get(fid)==rev for fid,rev in inputs.items()))
            if old.get('summary_evidence_sufficient') and summary_still_valid:
                for key in old:
                    if key.startswith('summary_') or key in ('name','exploration_action','exploration_reason'):
                        region[key]=copy.deepcopy(old[key])
            for frame in self.keyframes:
                if frame['region_id']==identifier:self._accumulate(region,frame)
            self._update_region_angular_diagnostics(region)
            self.regions[index]=region
        self.revision+=1

    def register_doors(self,doors,capture,keyframe_id):
        with self.lock:
            self._ensure_origin(capture)
            for door in doors:
                # VLM boxes alone may describe a panel. Require structural CV support.
                if door.get('source') not in {'opencv_rgbd_frame','opencv_rgbd_edges','yolo_rgbd_frame'}:continue
                registered = super().register_doors([door], capture, keyframe_id)
                if not registered:
                    continue
                match = registered[0]
                stamps=match.setdefault('observation_stamps',[])
                stamp=capture.get('visit_time',capture.get('stamp_s',0.)+self.clock_offset)
                recovered_after_gap=(bool(match.get('observed_crossings')) and bool(stamps)
                                     and stamp-max(stamps)>PORTAL_FRESHNESS_S)
                if all(abs(stamp-t)>.2 for t in stamps):stamps.append(stamp)
                match['observation_stamps']=stamps[-PORTAL_STAMP_HISTORY_LIMIT:]
                match['first_observed_s']=min(match.get('first_observed_s',stamp),stamp)
                match['last_observed_s']=max(match.get('last_observed_s',stamp),stamp)
                match['tracking_status']='confirmed' if len(stamps)>=2 else 'candidate'
                first_track='processed_stamp' not in match
                if match['tracking_status']=='confirmed' and (first_track or recovered_after_gap):
                    # On a reverse passage the camera can reobserve the same
                    # portal only after crossing it. Replay recent continuous
                    # localized poses after that independent geometric match.
                    match.pop('side_pose',None)
                    self.pending_exits.pop(match['id'],None)
                    window=15. if first_track else PORTAL_FRESHNESS_S
                    for sample in self.pose_history:
                        if sample['stamp_s']>=stamp-window:self._check_crossing(match,sample)
        self.persist()

    def corroborate_jambs(self,observations,capture):
        """Refresh an existing portal after both jambs agree with new depth."""
        from nara_place_geometry import matching_portals
        with self.lock:
            stamp = capture.get('visit_time',capture['stamp_s'] + self.clock_offset)
            changed = False
            for door in observations:
                if (door.get('visual_tracking') != 'rgbd_reprojected'
                        or door.get('frame_id') != capture['frame_id']):
                    continue
                nearby = matching_portals(door,self.portals,capture['frame_id'])
                if len(nearby) != 1:
                    continue
                portal = nearby[0]
                stamps = portal.get('observation_stamps',[])
                if (portal['id'] == door.get('id') and portal.get('tracking_status') == 'confirmed'
                        and stamps and stamp - max(stamps) > .2):
                    portal['observation_stamps'] = [*stamps[-(PORTAL_STAMP_HISTORY_LIMIT - 1):],stamp]
                    portal['first_observed_s'] = min(portal.get('first_observed_s',stamp),stamp)
                    portal['last_observed_s'] = max(portal.get('last_observed_s',stamp),stamp)
                    changed = True
        if changed:
            self.persist()

    def drain_room_events(self):
        """One delivery per live crossing; restoring history never re-emits it.

        Consumers deduplicate event_id if forwarding to a persistent broker.
        No inference or ROS calls are made while holding the memory lock.
        """
        with self.lock:
            events=list(self.pending_room_events);self.pending_room_events.clear()
            return events

    def update_partition(self,grid,meta):
        import numpy as np
        with self.lock:portals=copy.deepcopy([p for p in self.portals if p.get('tracking_status')=='confirmed'])
        labels=partition_rooms(grid,meta,portals)
        with self.lock:
            self.partition=labels;self.partition_meta=dict(meta)
            owners={}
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
                    if label:owners.setdefault(label,set()).add(region['id'])
            # A metric partition can still connect both sides of a verified
            # portal, for example while walls are incomplete on the map.
            # Leave objects in a shared partition unassigned until it splits.
            self.partition_ids={label:next(iter(regions)) for label,regions in owners.items()
                                if len(regions)==1}
            # No reassignment of captures or place creation is performed here.

    def investigation_mask(self,pose,grid,meta):
        with self.lock:
            if self.partition is None or self.partition.shape!=grid.shape or any(self.partition_meta.get(k)!=meta.get(k) for k in ('origin','resolution','frame_id')):return None,self.active_region
            label=label_at(self.partition,meta,pose)
            return (self.partition==label if label and self.investigating else None),self.active_region

    def _summary_views(self, region_id):
        interior = [frame for frame in self.keyframes if frame['region_id'] == region_id
                    and frame.get('context_role','interior') == 'interior']

        def distinct(frames):
            views = []
            for frame in frames:
                if all(self._independent_pose(frame['pose'], prior['pose']) for prior in views):
                    views.append(frame)
            return views

        visual = distinct(f for f in interior if f.get('analysis_status','done') == 'done')
        if len(visual) >= self.minimum_summary_views:
            return visual
        fallback = distinct(f for f in interior if f.get('analysis_status','done') == 'done'
                            or f.get('analysis_status') == 'detector_only')
        return fallback if len(fallback) >= 3 else visual

    def summary_input(self,region_id, *, minimum_new_views=1):
        with self.lock:
            region=next((r for r in self.regions if r['id']==region_id),None)
            if not region or region.get('legacy'):return None
            request=super().summary_input(region_id, minimum_new_views=minimum_new_views)
            if request:
                request['visit_policy']='Only confirmed door crossings change place. Room names cannot change identity.'
            return request

    def snapshot(self,images=False):
        with self.lock:
            result=super().snapshot(images)
            result.update(schema_version=4,identity_policy='confirmed_door_crossings',visits=copy.deepcopy(getattr(self,'visits',[])),
                          crossing_events=copy.deepcopy(getattr(self,'crossing_events',[])),
                          breadcrumbs=copy.deepcopy(getattr(self,'breadcrumbs',[])),
                          origin_region=getattr(self,'origin_region',None),
                          last_visit_pose=getattr(self,'latest_pose',None) or getattr(self,'restored_pose',None),
                          last_visit_stamp=getattr(self,'current_stamp',0.),
                          resume_pending=getattr(self,'resume_pending',False),
                          resume_status=getattr(self,'resume_status','awaiting_localized_pose' if getattr(self,'resume_pending',False) else 'current_visit'))
            return result
