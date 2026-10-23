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
 def track(self,x,stamp):self.m.track_pose((x,0,0),GRID,META,stamp)
 def confirm(self):
  self.m.register_doors([door()],pose(-1,1),'cv-1');self.m.register_doors([door()],pose(-.8,1.5),'cv-2')
 def test_geometry_and_room_names_never_change_identity(self):
  a=add(self.m,-2,1);self.m.update_partition(GRID,META);b=add(self.m,2,2,'laboratorio')
  self.assertEqual(a['region_id'],b['region_id']);self.assertEqual(len(self.m.visits),1)
 def test_seeing_door_is_not_crossing(self):
  self.track(-1,1);self.confirm();self.track(-.4,2)
  self.assertEqual(len(self.m.visits),1)
 def test_crossing_changes_place_and_return_reuses_place(self):
  self.track(-1,1);origin=self.m.active_region;self.confirm();self.track(.5,3);other=self.m.active_region
  self.assertNotEqual(origin,other);self.track(-.5,4);self.assertEqual(origin,self.m.active_region)
  self.assertEqual(len(self.m.regions),2)
 def test_delayed_inference_uses_capture_visit(self):
  self.track(-1,1);origin=self.m.active_region;self.confirm();self.track(.5,3)
  frame=add(self.m,-1,1.2);self.assertEqual(frame['region_id'],origin)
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
