import sys,unittest,tempfile,json
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/smartwheelchair/scripts'))
from nara_visit_memory import VisitMemory
from nara_door_vision import frame_proposals,detect_doors

META={'frame_id':'map','origin':[-5,-5],'resolution':.1}
GRID=np.zeros((100,100),np.int8)
def pose(x,stamp,y=0):return {'x':x,'y':y,'yaw':0.,'frame_id':'map','stamp_s':stamp}
def door():return {'x':0.,'y':0.,'yaw':0.,'z':1.,'width_m':1.6,'kind':'visual_rgbd_door','source':'opencv_rgbd_frame'}
def add(memory,x,stamp,room='corredor'):
 return memory.add(pose(x,stamp),{'room_type':room,'description':'Evidence','visible_labels':[]},[],'','test',stamp)

class VisitTests(unittest.TestCase):
 def setUp(self):self.m=VisitMemory()
 def test_nearby_perpendicular_portal_does_not_receive_other_portal_stamps(self):
  import math
  first=door()
  second={**door(),'yaw':math.pi/2}
  self.m.register_doors([first,second],pose(-1,1),'frame-1')
  self.m.register_doors([second],pose(-1,1.5),'frame-2')
  a,b=self.m.portals
  self.assertEqual(a['observation_stamps'],[1])
  self.assertEqual(a['tracking_status'],'candidate')
  self.assertEqual(b['observation_stamps'],[1,1.5])
  self.assertEqual(b['tracking_status'],'confirmed')
 def test_door_details_remain_in_history_without_voting_on_room(self):
  frames=[add(self.m,x,i+1) for i,x in enumerate((0,.7,1.4))]
  original=self.m.snapshot()['regions'][0]
  details=[]
  for i,extra in enumerate(({'inspection_kind':'requested_door_handle'},
                            {'jamb_target_region':{'prior_observation_id':'jamb-1'}})):
   details.append(self.m.add({**pose(2.1+i,4+i),**extra},
       {'room_type':'laboratorio','description':'Somente puxador em detalhe.','visible_labels':['puxador']},
       [],'','test',4+i))
  for detail in details:
   self.assertEqual(detail['context_role'],'door_detail')
   self.assertFalse(detail['independent_view'])
   self.assertEqual(detail['region_id'],original['id'])
   self.m.complete_frame(detail['id'],{'room_type':'laboratorio','description':'Puxador reanalisado.',
       'visible_labels':['puxador']},[],'reanalysis')
  after=self.m.snapshot()['regions'][0]
  for key in ('votes','independent_views','description','labels','room_type','last_independent_pose'):
   self.assertEqual(after[key],original[key],key)
  self.assertEqual(len(after['keyframe_ids']),5)
  request=self.m.summary_input(original['id'])
  self.assertEqual({f['id'] for f in request['observations']},{f['id'] for f in frames})
 def track(self,x,stamp):self.m.track_pose((x,0,0),GRID,META,stamp)
 def confirm(self):
  self.m.register_doors([door()],pose(-1,1),'cv-1');self.m.register_doors([door()],pose(-.8,1.5),'cv-2')
 def test_geometry_and_room_names_never_change_identity(self):
  a=add(self.m,-2,1);self.m.update_partition(GRID,META);b=add(self.m,2,2,'laboratorio')
  self.assertEqual(a['region_id'],b['region_id']);self.assertEqual(len(self.m.visits),1)
 def test_seeing_door_is_not_crossing(self):
  self.track(-1,1);self.confirm();self.track(-.4,2)
  self.assertEqual(len(self.m.visits),1)
 def test_camera_looking_through_a_recent_portal_does_not_name_its_own_room(self):
  self.track(-2.6,1);self.confirm()
  room = {'room_type':'sala_de_jantar','description':'Mesa com cadeiras além da porta.'}
  for x,stamp in ((-2.6,2),(-1.7,3)):
   capture = {**pose(x,stamp),'visibility':{'origin':[x-.15,0.], 'heading_rad':0.}}
   frame = self.m.add(capture,room,[],'','test',stamp)
   self.assertEqual(frame['context_role'],'door_transition')
   self.assertEqual(frame['region_id'],self.m.origin_region)
   self.assertEqual(frame['room_type'],'desconhecido')
  self.assertIsNone(self.m.summary_input(self.m.origin_region))
  self.assertEqual(len(self.m.visits),1)

  # The physical direction of the camera, rather than the chair yaw,
  # determines whether the batente is the focus of this view.
  capture={**pose(-1.7,4),'visibility':{'origin':[-1.85,0.], 'heading_rad':1.2}}
  self.assertEqual(self.m.add(capture,room,[],'','test',4)['context_role'],'interior')
 def test_late_jamb_measurement_reclassifies_pending_view_at_its_capture_pose(self):
  self.track(-2.6,1);self.confirm()
  capture = {**pose(-2.,14.),'visibility':{'origin':[-2.15,0.], 'heading_rad':0.}}
  room = {'room_type':'sala_de_jantar','description':'Mesa além do batente.'}
  saved = self.m.add(capture,{**room,'analysis_status':'pending'},[],'','test',14.)
  self.assertEqual(saved['context_role'],'interior')
  # Both workers received the same image, but the frame archive arrived first.
  self.m.register_doors([door()],pose(-2.,14.),'late-jambs')
  frame = self.m.complete_frame(saved['id'],room,[],'test')
  self.assertEqual(frame['context_role'],'door_transition')
  self.assertEqual(frame['room_type'],'desconhecido')
  self.assertEqual(frame['region_id'],saved['region_id'])
  self.assertEqual(frame['pose']['stamp_s'],saved['pose']['stamp_s'])
  self.assertEqual(frame['description'],room['description'])
  self.assertEqual(self.m.snapshot()['regions'][0]['room_type'],'desconhecido')

 def test_crossing_removes_a_through_door_view_from_an_existing_source_summary(self):
  self.track(-1.,1.);self.confirm()
  origin = self.m.origin_region
  description = {'room_type':'sala_de_jantar','description':'Mesa visível do outro lado.'}
  outside = {**pose(-1.,14.),'visibility':{'origin':[-1.15,0.], 'heading_rad':0.}}
  before = self.m.add(outside,description,[],'','test',14.)
  self.assertEqual(before['context_role'],'interior')
  self.m.register_doors([door()],pose(-1.,16.5),'refreshed-jambs')
  self.track(-.6,16.5)
  self.track(.5,18.)
  self.assertNotEqual(self.m.active_region,origin)
  archived = self.m.keyframes[0]
  self.assertEqual(archived['region_id'],origin)
  self.assertEqual(archived['context_role'],'door_transition')
  self.assertEqual(archived['room_type'],'desconhecido')
  self.assertEqual(archived['visual_room_proposal'],'sala_de_jantar')
  self.assertEqual(self.m.snapshot()['regions'][0]['room_type'],'desconhecido')

 def test_crossing_changes_place_and_return_reuses_place(self):
  self.track(-1,1);origin=self.m.active_region;self.confirm();self.track(.5,3);other=self.m.active_region
  self.assertNotEqual(origin,other);self.track(-.5,4);self.assertEqual(origin,self.m.active_region)
  self.assertEqual(len(self.m.regions),2)
 def test_fresh_plane_crossing_survives_occlusion_before_exit_confirmation(self):
  self.track(-1,1);origin=self.m.active_region;self.confirm()
  # Last observation is at 1.5. The chair passes the plane just before
  # expiry, with the centre still inside the +/- 35 cm confirmation band.
  self.track(-.45,12.8);self.track(-.10,13.2);self.track(.02,13.4)
  self.track(.20,13.7)
  self.assertEqual(self.m.active_region,origin)
  self.track(.40,14.2);self.track(.55,14.7)
  event,=self.m.drain_room_events()
  self.assertNotEqual(self.m.active_region,origin)
  self.assertLess(event['stamp_s'],13.5)
  self.assertEqual(self.m.drain_room_events(),[])

 def test_crossing_after_detector_miss_requires_current_depth_for_the_same_portal(self):
  for mode in ('same', 'untracked', 'other_id', 'other_frame', 'other_position', 'candidate'):
   with self.subTest(mode=mode):
    self.setUp();self.track(-1,1);self.confirm()
    portal = self.m.portals[0]
    observation = {**door(), 'id':portal['id'], 'frame_id':'map',
                   'visual_tracking':'rgbd_reprojected'}
    if mode == 'untracked': observation.pop('visual_tracking')
    if mode == 'other_id': observation['id'] = 'jamb-unknown'
    if mode == 'other_frame': observation['frame_id'] = 'other_map'
    if mode == 'other_position': observation['y'] += 2.
    if mode == 'candidate': portal.update(tracking_status='candidate', observation_stamps=[1.])
    self.m.corroborate_jambs([observation],pose(-.8,4.))
    self.track(-.45,13.2);self.track(-.10,13.5);self.track(.02,13.8);self.track(.40,14.2)
    events = self.m.drain_room_events()
    self.assertEqual(len(events), int(mode == 'same'))
    if events:
     self.assertEqual(events[0]['portal_id'], portal['id'])
    if mode == 'candidate':
     self.assertEqual(portal['tracking_status'],'candidate')

 def test_occlusion_never_certifies_a_crossing_after_stale_geometry_or_pose_gap(self):
  for case in ('late','gap','retreat','outside','rebased','jump','expired'):
   with self.subTest(case=case):
    self.setUp();self.track(-1,1);self.confirm();self.track(-.45,12.8);self.track(-.1,13.2)
    if case=='late':
     self.track(-.05,13.45);self.track(.05,13.7)
    elif case=='outside':
     self.m.track_pose((.02,1.1,0.),GRID,META,13.4)
    else:
     self.track(.02,13.4)
     if case=='retreat':self.track(-.04,13.6);self.track(.02,13.8)
     if case=='rebased':self.m.portals[0]['y']+=.14
     if case=='jump':self.track(.44,13.7)
     if case=='expired':
      for step in range(6):self.track(.10,13.9+step*.75)
      self.track(.42,18.2)
      self.assertEqual(self.m.drain_room_events(),[])
      continue
    self.track(.20,15. if case=='gap' else 14.)
    self.track(.42,15.4 if case=='gap' else 14.4)
    self.assertEqual(len(self.m.visits),1)
    self.assertEqual(self.m.drain_room_events(),[])
 def test_pending_capture_keeps_its_visit_without_becoming_room_evidence(self):
  self.track(-1,1);self.confirm();self.track(.5,3)
  pending=self.m.add(pose(1.05,4),{'room_type':'desconhecido','description':'Captura registrada; análise pendente.',
      'analysis_status':'pending'},[],'','test',4)
  analyzed=add(self.m,1.12,5,'sala')
  region_id=analyzed['region_id']
  self.assertEqual(pending['region_id'],region_id)
  self.assertFalse(pending['independent_view'])
  self.assertTrue(analyzed['independent_view'])
  room=next(r for r in self.m.snapshot()['regions'] if r['id']==region_id)
  self.assertNotIn('análise pendente',room['description'])
  self.assertEqual(room['votes'],{'sala':1})
  complete=self.m.complete_frame(pending['id'],{'room_type':'sala','description':'Mesa e duas cadeiras.'},[],'test')
  self.assertEqual(complete['visit_id'],pending['visit_id'])
  room=next(r for r in self.m.snapshot()['regions'] if r['id']==region_id)
  self.assertIn('Mesa e duas cadeiras.',room['description'])
  self.assertEqual(room['votes'],{'sala':1})

 def test_summary_can_use_two_completed_distinct_interior_views_after_crossing(self):
  self.track(-1,1);self.confirm();self.track(.5,3)
  entry=add(self.m,.8,3.1,'corredor')
  inside=add(self.m,1.05,4,'sala')
  nearby=add(self.m,1.12,5,'sala_de_aula')
  fid=entry['region_id']
  self.assertEqual(entry['context_role'],'door_transition')
  self.assertFalse(inside['independent_view'])
  self.assertIsNone(self.m.summary_input(fid))
  pending=self.m.add(pose(1.9,6),{'room_type':'desconhecido','description':'Aguardando',
      'analysis_status':'pending'},[],'','test',6)
  self.assertIsNone(self.m.summary_input(fid))
  self.m.complete_frame(pending['id'],{'room_type':'sala','description':'Mesa com cadeiras.'},[],'test')
  add(self.m,1.07,7,'laboratorio')
  request=self.m.summary_input(fid)
  self.assertEqual([v['id'] for v in request['observations']],[inside['id'],pending['id']])
  self.assertEqual(request['views'],2)
  self.assertEqual(request['class_votes'],{'sala':2})
  self.assertNotIn(nearby['id'],[v['id'] for v in request['observations']])
  self.assertEqual(len(self.m.crossing_events),1)
 def test_room_synthesis_only_allows_citations_from_its_interior_views(self):
  from types import SimpleNamespace
  from unittest.mock import Mock,patch
  from nara_rgbd_mapping import MappingService

  for i,x in enumerate((0.,.7),1):add(self.m,x,i,'sala')
  request=self.m.summary_input(self.m.origin_region,minimum_new_views=3)
  model_reply={'room_type':'sala','name':'Sala observada','description':'Duas vistas internas.',
      'evidence_ids':[o['id'] for o in request['observations']],'evidence_sufficient':True}
  service=MappingService.__new__(MappingService)
  service.lock=self.m.lock;service.generation=5
  service.node=SimpleNamespace(get_logger=Mock())
  response=Mock();response.json.return_value={'message':{'content':json.dumps(model_reply)}}
  with patch('nara_rgbd_mapping.requests.post',return_value=response) as post:
   service._summarize(request,self.m,5)
  schema=post.call_args.kwargs['json']['format']
  self.assertEqual(schema['properties']['evidence_ids']['items']['enum'],model_reply['evidence_ids'])
  self.assertEqual(self.m.regions[0]['name'],'Sala observada')
  self.assertIsNone(self.m.summary_input(request['id']))
 def test_partition_claimed_by_two_visits_cannot_assign_furniture_to_either_room(self):
  from nara_place_geometry import object_place_label
  self.track(-1,1);self.confirm()
  origin=add(self.m,-1,1.6)['region_id']
  self.m.update_partition(GRID,META)
  label=object_place_label(self.m.partition,META,(-1.,0.))
  self.assertGreater(label,0)
  self.assertEqual(self.m.partition_ids[label],origin)
  self.track(.5,3)
  other=add(self.m,.7,3.1)['region_id']
  self.assertNotEqual(other,origin)
  self.m.update_partition(GRID,META)
  merged_label=object_place_label(self.m.partition,META,(.7,0.))
  self.assertEqual(merged_label,label)
  self.assertNotIn(merged_label,self.m.partition_ids)
  self.track(-.6,4)
  self.assertEqual(self.m.active_region,origin)
 def test_delayed_inference_uses_capture_visit(self):
  self.track(-1,1);origin=self.m.active_region;self.confirm();self.track(.5,3)
  frame=add(self.m,-1,1.2);self.assertEqual(frame['region_id'],origin)
 def test_reobserved_known_portal_recovers_recent_reverse_crossing(self):
  self.track(-1,1);origin=self.m.active_region;self.confirm()
  self.track(.5,3);destination=self.m.active_region
  self.assertNotEqual(origin,destination)
  self.track(1.4,14)
  self.track(.8,20);self.track(.4,21);self.track(.1,22)
  self.track(-.2,23);self.track(-.55,24);self.track(-.8,25)
  self.assertEqual(self.m.active_region,destination)
  self.m.register_doors([door()],pose(-.8,25.2),'front_camera_after_return')
  self.assertEqual(self.m.active_region,origin)
  self.assertEqual(len(self.m.regions),2)
  self.assertEqual(len(self.m.crossing_events),2)
  self.assertGreater(self.m.crossing_events[-1]['stamp_s'],22)
  self.m.register_doors([door()],pose(-.8,26),'next_capture')
  self.assertEqual(len(self.m.crossing_events),2)
 def test_reobserving_portal_does_not_recover_crossing_outside_recent_history(self):
  self.track(-1,1);self.confirm()
  self.track(.5,3);destination=self.m.active_region
  self.track(1.4,14)
  self.track(.8,20);self.track(.4,21);self.track(.1,22)
  self.track(-.2,23);self.track(-.55,24);self.track(-.8,25)
  self.track(-.8,40)
  self.m.register_doors([door()],pose(-.8,40.1),'too_late_to_recover')
  self.assertEqual(self.m.active_region,destination)
  self.assertEqual(len(self.m.crossing_events),1)
 def test_late_detection_reconciles_existing_captures(self):
  self.track(-1,1);a=add(self.m,-1,1.1);self.track(-.4,2);self.track(.6,3);b=add(self.m,.6,3.1)
  self.m.register_doors([door()],pose(.6,3.2),'cv-1');self.m.register_doors([door()],pose(.6,3.5),'cv-2')
  self.assertNotEqual(self.m.keyframes[0]['region_id'],self.m.keyframes[1]['region_id'])
 def test_single_observation_cannot_change_place(self):
  self.track(-1,1);self.m.register_doors([door()],pose(-1,1),'cv-1');self.track(.5,2)
  self.assertEqual(len(self.m.visits),1)
 def test_vlm_only_door_is_not_authority(self):
  d=door();d.pop('source');self.m.register_doors([d],pose(-1,1),'view-1');self.assertEqual(self.m.portals,[])
 def test_crossing_outside_opening_rejected(self):
  self.confirm();self.m.track_pose((-1,3,0),GRID,META,2);self.m.track_pose((.5,3,0),GRID,META,3)
  self.assertEqual(len(self.m.visits),1)
 def test_localization_jump_not_a_crossing(self):
  self.track(-1,1);self.confirm();self.track(2,3);self.assertEqual(len(self.m.visits),1)
 def test_restart_preserves_place_and_does_not_replay_crossing(self):
  with tempfile.TemporaryDirectory() as tmp:
   m=VisitMemory(Path(tmp)/'observations.json','test');m.track_pose((-1,0,0),GRID,META,1)
   m.register_doors([door()],pose(-1,1),'a');m.register_doors([door()],pose(-1,1.5),'b');m.track_pose((.5,0,0),GRID,META,2);m.persist()
   restored=VisitMemory(Path(tmp)/'observations.json','test',autoload=True)
   restored.track_pose((.6,0,0),GRID,META,3);self.assertEqual(len([e for e in restored.crossing_events if e.get('kind')!='localization_resume']),1)
 def test_simulation_clock_restart_keeps_new_captures_in_resumed_place(self):
  with tempfile.TemporaryDirectory() as tmp:
   m=VisitMemory(Path(tmp)/'observations.json','test')
   m.track_pose((-1,0,0),GRID,META,100)
   origin=add(m,-1,100.1)['region_id']
   m.register_doors([door()],pose(-1,100),'a')
   m.register_doors([door()],pose(-1,100.5),'b')
   m.track_pose((.5,0,0),GRID,META,101)
   other=add(m,.5,101.1)['region_id'];m.persist()
   self.assertNotEqual(origin,other)
   restored=VisitMemory(Path(tmp)/'observations.json','test',autoload=True)
   restored.track_pose((-1,0,0),GRID,META,.1)
   new=add(restored,-1,.2)
   self.assertEqual(new['region_id'],origin)
   self.assertGreater(new['visit_time'],101)
   self.assertEqual(restored.keyframes[1]['region_id'],other)

 def test_restart_far_from_any_photo_keeps_last_observed_visit_without_new_room(self):
  with tempfile.TemporaryDirectory() as tmp:
   path=Path(tmp)/'observations.json';m=VisitMemory(path,'test')
   m.track_pose((-3,0,0),GRID,META,100);origin=add(m,-3,100.1)['region_id']
   m.track_pose((-2,0,0),GRID,META,102);m.track_pose((-1,0,0),GRID,META,104);m.persist()
   for stamp in (105.,110.,115.):
    m=VisitMemory(path,'test',autoload=True);m.track_pose((-1,0,1.8),GRID,META,stamp)
    self.assertEqual(m.active_region,origin)
    self.assertEqual(len(m.regions),1)
    self.assertFalse(m.resume_pending)
    self.assertAlmostEqual(m.current_stamp,stamp)
    self.assertEqual(m.drain_room_events(),[])
    m.persist()

 def test_restart_without_unique_pose_evidence_does_not_invent_another_room(self):
  with tempfile.TemporaryDirectory() as tmp:
   path=Path(tmp)/'observations.json';m=VisitMemory(path,'test')
   m.track_pose((-3,0,0),GRID,META,1);add(m,-3,1.1);m.persist()
   restored=VisitMemory(path,'test',autoload=True)
   restored.track_pose((3,0,0),GRID,META,3)
   self.assertEqual(len(restored.regions),1)
   self.assertTrue(restored.resume_pending)
   self.assertEqual(restored.drain_room_events(),[])
   self.assertEqual(restored.crossing_events,[])
   restored.persist()
   self.assertEqual(json.loads(path.read_text())['last_visit_pose'],[-3,0,0])
   restored.track_pose((-3,0,0),GRID,META,4)
   self.assertFalse(restored.resume_pending)
   self.assertEqual(len(restored.regions),1)

 def test_restart_photo_matches_on_both_sides_of_a_door_are_ambiguous(self):
  with tempfile.TemporaryDirectory() as tmp:
   path=Path(tmp)/'observations.json';m=VisitMemory(path,'test');m.track_pose((-1,0,0),GRID,META,1)
   add(m,-.4,1.1);m.register_doors([door()],pose(-1,1),'a');m.register_doors([door()],pose(-1,1.5),'b')
   m.track_pose((.5,0,0),GRID,META,2);add(m,.4,2.1)
   m.track_pose((1.2,0,0),GRID,META,3);m.persist()
   restored=VisitMemory(path,'test',autoload=True);restored.track_pose((0,0,0),GRID,META,4)
   self.assertTrue(restored.resume_pending)
   self.assertEqual(len(restored.regions),2)
   self.assertEqual(restored.drain_room_events(),[])

 def test_room_entry_facing_into_new_room_retains_interior_context_role(self):
  import math
  # Portal at x=3.12, yaw=0. Robot crosses smoothly from x=2.0 -> 2.5 -> 3.52 into region-2,
  # then freezes a room_entry capture at x=3.32 (camera origin x=3.19) facing +x.
  p={'x':3.12,'y':0.,'yaw':0.,'z':1.,'width_m':1.8,'kind':'visual_rgbd_door','source':'opencv_rgbd_frame'}
  self.track(2.0,1.0)
  self.m.register_doors([p],pose(2.0,1.0),'cv-1')
  self.m.register_doors([p],pose(2.2,1.5),'cv-2')
  self.track(2.5,2.0)
  self.track(3.52,3.0)
  region_2 = self.m.active_region
  self.assertNotEqual(region_2, self.m.origin_region)
  # Facing INTO region-2 (+x) past the portal plane keeps context_role='interior'.
  inward = {**pose(3.32, 3.2), 'inspection_kind': 'room_entry',
            'visibility': {'origin': [3.19, 0.0], 'heading_rad': 0.0, 'ends': [[5.0, 0.0]]}}
  entry = self.m.add(inward, {'room_type': 'sala', 'description': 'Mesa no interior.'}, [], '', 'test', 3.2)
  self.assertEqual(entry['region_id'], region_2)
  self.assertEqual(entry['context_role'], 'interior')
  # Facing BACK toward the entry portal at the same spot is still door_transition.
  backward = {**pose(3.32, 3.5),
              'visibility': {'origin': [3.19, 0.0], 'heading_rad': math.pi, 'ends': [[1.0, 0.0]]}}
  back_frame = self.m.add(backward, {'room_type': 'corredor', 'description': 'Porta atrás.'}, [], '', 'test', 3.5)
  self.assertEqual(back_frame['context_role'], 'door_transition')
  # Add a second rotated interior view and confirm entry contributes to _summary_views().
  turned = {**pose(3.35, 4.5), 'yaw': math.radians(65.0),
            'visibility': {'origin': [3.35, 0.0], 'heading_rad': math.radians(65.0), 'ends': [[4.0, 2.0]]}}
  second = self.m.add(turned, {'room_type': 'sala', 'description': 'Cadeiras à esquerda.'}, [], '', 'test', 4.5)
  req = self.m.summary_input(region_2)
  self.assertIsNotNone(req)
  self.assertEqual([obs['id'] for obs in req['observations']], [entry['id'], second['id']])
  # Ensure door_transition view did not pollute region votes with 'desconhecido'.
  region_snap = next(r for r in self.m.snapshot()['regions'] if r['id'] == region_2)
  self.assertNotIn('desconhecido', region_snap['votes'])

 def test_late_portal_confirmation_and_long_detector_history_reclassify_through_door_view(self):
  self.track(-2.0, 1.0)
  capture = {**pose(-1.8, 10.0), 'visibility': {'origin': [-1.95, 0.0], 'heading_rad': 0.0}}
  room = {'room_type': 'sala_de_reuniao', 'description': 'Mesa vista pelo vão.'}
  saved = self.m.add(capture, {**room, 'analysis_status': 'pending'}, [], '', 'test', 10.0)
  self.assertEqual(saved['context_role'], 'interior')
  # Portal confirmed 0.5 s AFTER capture, followed by 20 more detector ticks (>8 old cap).
  for i in range(22):
   t = 10.5 + i * 0.5
   self.m.register_doors([door()], pose(-1.8, t), f'cv-{i}')
  frame = self.m.complete_frame(saved['id'], room, [], 'test')
  self.assertEqual(frame['context_role'], 'door_transition')
  self.assertEqual(frame['room_type'], 'desconhecido')
  region = self.m.snapshot()['regions'][0]
  self.assertEqual(region['votes'], {})
  self.assertEqual(region['independent_views'], 0)
  self.assertIsNone(region['last_independent_pose'])

 def test_distant_view_with_rays_through_portal_is_door_transition_while_blocked_view_stays_interior(self):
  self.track(-3.6, 1.0)
  self.confirm()
  # At x=-3.6 (3.6 m from portal at x=0): rays crossing x=0 inside |y|<=0.8 trigger door_transition.
  open_rays = [[1.2, y] for y in (-0.4, -0.2, 0.0, 0.2, 0.4)]
  looking_through = {**pose(-3.6, 3.0),
                     'visibility': {'origin': [-3.6, 0.0], 'heading_rad': 0.0, 'ends': open_rays}}
  frame_open = self.m.add(looking_through, {'room_type': 'sala', 'description': 'Além da porta.'}, [], '', 'test', 3.0)
  self.assertEqual(frame_open['context_role'], 'door_transition')
  # Same distance, but rays stop at a wall/obstacle at x=-1.0 before the portal -> stays interior.
  blocked_rays = [[-1.0, y] for y in (-0.4, -0.2, 0.0, 0.2, 0.4)]
  blocked = {**pose(-3.6, 4.0),
             'visibility': {'origin': [-3.6, 0.0], 'heading_rad': 0.0, 'ends': blocked_rays}}
  frame_blocked = self.m.add(blocked, {'room_type': 'corredor', 'description': 'Parede próxima.'}, [], '', 'test', 4.0)
  self.assertEqual(frame_blocked['context_role'], 'interior')

 def test_rebuild_visits_preserves_valid_room_summaries_and_spatial_metadata(self):
  import math
  self.track(-2.0, 1.0); self.confirm()
  # Both views look into the room (away from portal at x=0) in distinct heading sectors.
  f1 = self.m.add({**pose(-2.0, 1.2), 'yaw': math.pi, 'visibility': {'origin': [-2.0, 0.0], 'heading_rad': math.pi, 'ends': []}},
                  {'room_type': 'corredor', 'description': 'Vista 1.'}, [], '', 'test', 1.2)
  f2 = self.m.add({**pose(-2.0, 1.8), 'yaw': math.pi / 2, 'visibility': {'origin': [-2.0, 0.0], 'heading_rad': math.pi / 2, 'ends': []}},
                  {'room_type': 'corredor', 'description': 'Vista 2.'}, [], '', 'test', 1.8)
  self.m.update_partition(GRID, META)
  req = self.m.summary_input(self.m.origin_region)
  self.assertIsNotNone(req)
  self.assertTrue(self.m.apply_summary(req, {
      'room_type': 'corredor', 'name': 'Corredor principal', 'description': 'Corredor com porta.',
      'evidence_ids': [f1['id'], f2['id']], 'evidence_sufficient': True, 'exploration_action': 'allow_exit',
  }, 'llm'))
  # Cross to region-2 smoothly, then verify _rebuild_visits preserves valid summary.
  self.track(-0.8, 3.0)
  self.track(0.6, 5.0)
  self.m.keyframes.append({**f2, 'id': 'view-late', 'stamp_s': 6.0, 'visit_time': 6.0, 'region_id': self.m.origin_region})
  self.m._rebuild_visits()
  origin = next(r for r in self.m.regions if r['id'] == self.m.origin_region)
  self.assertEqual(origin['name'], 'Corredor principal')
  self.assertTrue(origin['summary_evidence_sufficient'])
  self.assertEqual(origin['exploration_action'], 'allow_exit')
  self.assertEqual(origin['bounds_source'], 'visit_capture_positions')

class DoorTests(unittest.TestCase):
 def image(self,panel=False):
  image=np.full((240,320,3),150,np.uint8)
  image[30:210,65:73]=[54,87,107];image[30:210,245:253]=[54,87,107];image[30:40,65:253]=[54,87,107]
  if panel:image[30:210,65:253]=[54,87,107]
  return image
 def test_structural_frame(self):self.assertTrue(frame_proposals(self.image()))
 def test_sloping_lintel_keeps_jambs_separate(self):
  import cv2
  image=np.full((480,640,3),150,np.uint8)
  cv2.fillPoly(image,[np.array([[370,5],[405,25],[400,420],[370,420]])],(54,87,107))
  cv2.fillPoly(image,[np.array([[510,90],[535,90],[525,340],[505,340]])],(54,87,107))
  cv2.fillPoly(image,[np.array([[390,5],[535,90],[535,125],[390,75]])],(54,87,107))
  self.assertTrue(frame_proposals(image))
 def test_solid_panel_rejected(self):self.assertFalse(frame_proposals(self.image(True)))
 def test_grey_wall_rejected(self):self.assertFalse(frame_proposals(np.full((240,320,3),150,np.uint8)))
 def test_missing_depth_rejected(self):self.assertFalse(detect_doors(self.image(),np.zeros((240,320)),np.eye(3),np.eye(4)))

if __name__=='__main__':unittest.main()
