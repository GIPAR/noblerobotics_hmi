import asyncio,base64,threading,time,unittest
import cv2
from collections import deque
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from fastapi import HTTPException
from nara_detection_preview import annotate,record_detector_view,overlay_matches_pose,project_measured_doors,portal_jambs_match_depth
from nara_mapping import RGBDMap
from nara_visit_memory import VisitMemory
import nara_web_server as web

class DetectionTests(unittest.TestCase):
 def setUp(self):
  self.memory=VisitMemory();self.map=RGBDMap()
  self.packet=(np.zeros((100,100,3),np.uint8),np.ones((100,100),np.float32)*2,np.array([[80,0,50],[0,80,50],[0,0,1]]),np.eye(4),1.,time.monotonic())
 def capture(self,x=0,yaw=0):return dict(x=x,y=0,yaw=yaw,frame_id='map',stamp_s=1.)
 def test_metric_closed_frame_is_visible_without_promoting_an_open_door(self):
  now=time.monotonic()
  candidate={'x':0.,'y':0.,'bbox':[.2,.2,.8,.8],'component':'door_frame','state':'unknown',
     'source':'opencv_rgbd_edges','frame_geometry_status':'jamb_depth_measured',
     'frame_outline_3d':[[-.4,.5,2.],[-.4,-.5,2.],[.4,-.5,2.],[.4,.5,2.]]}
  unmeasured={'bbox':[.05,.2,.15,.8],'component':'door_frame','source':'opencv_rgbd_edges','state':'unknown'}
  frame={'received_at':now,'capture_pose':[0.,0.,0.],'doors':[],
         'door_candidates':[candidate,unmeasured],'objects':[],'stamp_s':1.}
  packet=list(self.packet);packet[-1]=now
  mapping=SimpleNamespace(lock=threading.RLock(),memory=SimpleNamespace(lock=threading.RLock(),latest_pose=[0.,0.,0.]),
     detection_preview=frame,detection_frames=deque([frame]),packet=packet)
  with patch.dict(web.SHARED_STATE,ros_node=SimpleNamespace(mapping=mapping)):
   data=asyncio.run(web.detections())
  self.assertEqual(data['doors'],[])
  self.assertEqual(len(data['door_candidates']),1)
  self.assertEqual(data['door_candidates'][0]['state'],'unknown')
  self.assertNotIn('width_m',data['door_candidates'][0])

 def test_object_projection_does_not_revive_stale_unprojected_door_pixels(self):
  now=time.monotonic()
  frame={'received_at':now-2.,'capture_pose':[0.,0.,0.],'doors':[{'bbox':[.2,.2,.8,.8],'width_m':1.}],
         'door_candidates':[],'objects':[],'stamp_s':1.}
  mapping=SimpleNamespace(lock=threading.RLock(),memory=SimpleNamespace(lock=threading.RLock(),latest_pose=[0.,0.,0.]),
     detection_preview=frame,detection_frames=deque([frame]),packet=self.packet,
     map=SimpleNamespace(surface_objects=lambda:[]))
  with patch.dict(web.SHARED_STATE,ros_node=SimpleNamespace(mapping=mapping)),patch(
       'nara_detection_preview.project_grounded_objects',return_value=[{'label':'object','bbox':[.3,.3,.4,.4]}]):
   data=asyncio.run(web.detections())
  self.assertTrue(data['overlay_valid'])
  self.assertEqual(data['doors'],[])

 def test_annotation_does_not_mutate_input(self):
  rgb=self.packet[0];jpeg=annotate(rgb,[],[],1.)
  self.assertTrue(jpeg.startswith(b'\xff\xd8'));self.assertFalse(rgb.any())
 def test_distinct_views_persist_without_vlm_and_stationary_frames_do_not_flood(self):
  for i in range(30):record_detector_view(self.memory,self.map,self.packet,self.capture(),[],b'jpeg')
  self.assertEqual(len(self.memory.keyframes),1)
  for x in (1.,2.):record_detector_view(self.memory,self.map,self.packet,self.capture(x),[],b'jpeg')
  self.assertEqual(len(self.memory.keyframes),3)
  request=self.memory.summary_input(self.memory.origin_region)
  self.assertEqual(len(request['observations']),3)
  self.assertTrue(all(f['model']=='yolo11n' for f in self.memory.keyframes))
  self.assertEqual(self.memory.regions[0]['room_type'],'desconhecido')
 def test_same_object_gets_one_map_identity_and_distinct_view_evidence(self):
  detection=[dict(label='chair',confidence=.8,bbox=[.2,.2,.8,.8])]
  # Each camera observes foreground at world X=4, with a separated background.
  # A uniform RGB/depth image no longer corroborates a detector's object box.
  rgb=np.full((100,100,3),120,np.uint8);rgb[25:75,25:75]=[210,60,85]
  for x in (0.,1.,2.):
   depth=np.full((100,100),6.-x,np.float32);depth[25:75,25:75]=4.-x
   transform=np.array([[0.,0,1,x],[-1.,0,0,0],[0,-1.,0,1.],[0,0,0,1.]])
   packet=(rgb,depth,self.packet[2],transform,float(x+1),time.monotonic())
   record_detector_view(self.memory,self.map,packet,self.capture(x),detection,b'jpeg')
  self.assertEqual(len(self.map.objects),1)
  self.assertEqual(len(self.map.objects[0]['detector_evidence_views']),3)
  self.assertEqual(self.map.objects[0]['place_association'],'unknown')
 def test_exact_frame_stays_available_after_newer_frame(self):
  old=dict(stamp_s=1.,received_at=time.monotonic(),jpeg=b'old')
  new=dict(stamp_s=2.,received_at=time.monotonic(),jpeg=b'new')
  mapping=SimpleNamespace(lock=threading.RLock(),detection_frames=deque([old,new]),detection_preview=new)
  with patch.dict(web.SHARED_STATE,ros_node=SimpleNamespace(mapping=mapping)):
   self.assertEqual(asyncio.run(web.detection_image(1.)).body,b'old')
   old['received_at']-=4
   with self.assertRaises(HTTPException):asyncio.run(web.detection_image(1.))

 def test_blue_frame_without_green_inner_rectangle(self):
  door=dict(bbox=[.2,.2,.8,.8],width_m=1.2,frame_outline=[[.1,.9],[.1,.1],[.9,.1],[.9,.9]])
  with patch('nara_detection_preview.cv2.rectangle',wraps=cv2.rectangle) as rectangles:
   annotate(self.packet[0],[door],[],1.)
  self.assertFalse(any(call.args[1:3]==((20,20),(80,80)) for call in rectangles.call_args_list))
 def test_live_overlay_hides_when_capture_no_longer_matches_pose(self):
  self.assertTrue(overlay_matches_pose([0,0,0],[.01,0,.01],.4))
  for current,age in [([.2,0,0],.4),([0,0,.1],.4),([0,0,0],2),([float('nan'),0,0],.1)]:
   self.assertFalse(overlay_matches_pose([0,0,0],current,age))
 def test_measured_contour_is_reprojected_when_camera_moves_not_frozen_in_pixels(self):
  door={'x':0.,'y':0.,'width_m':1.,'frame_outline_3d':[[-.4,.5,2.],[-.4,-.5,2.],[.4,-.5,2.],[.4,.5,2.]]}
  frame={'received_at':9.8,'doors':[door]};packet=list(self.packet);packet[-1]=9.9
  old=project_measured_doors([frame],packet,10.)[0]
  packet[3]=packet[3].copy();packet[3][0,3]=.2
  new=project_measured_doors([frame],packet,10.)[0]
  self.assertAlmostEqual(new['frame_outline'][0][0]-old['frame_outline'][0][0],-.08)
  self.assertEqual(new['visual_tracking'],'rgbd_reprojected')
 def test_selected_portal_needs_two_jambs_in_the_latest_depth(self):
  door={'frame_outline_3d':[[-.4,.5,2.],[-.4,-.5,2.],[.4,-.5,2.],[.4,.5,2.]]}
  packet=list(self.packet);packet[-1]=9.8
  self.assertTrue(portal_jambs_match_depth(door,packet,10.))
  self.assertFalse(portal_jambs_match_depth(door,packet,10.7))
  # The ends can overlap the floor and lintel at a close viewing angle.
  packet[1][:43,:]=3.;packet[1][58:,:]=3.
  self.assertTrue(portal_jambs_match_depth(door,packet,10.))
  packet[1][:,60:]=3.
  self.assertFalse(portal_jambs_match_depth(door,packet,10.))
 def test_short_detector_miss_retains_other_door_but_expiry_and_missing_tf_drop_it(self):
  a={'x':0.,'y':0.,'frame_outline_3d':[[-.4,.5,2.],[-.4,-.5,2.],[.4,-.5,2.],[.4,.5,2.]]}
  b={**a,'x':1.,'frame_outline_3d':[[.4,.5,2.],[.4,-.5,2.],[1.,-.5,2.],[1.,.5,2.]]}
  frames=[{'received_at':9.4,'doors':[a,b]},{'received_at':9.9,'doors':[a]}];packet=list(self.packet);packet[-1]=9.95
  self.assertEqual(len(project_measured_doors(frames,packet,10.)),2)
  frames[0]['received_at']=5.;self.assertEqual(len(project_measured_doors(frames,packet,10.)),1)
  self.assertEqual(project_measured_doors(frames,packet,12.1),[])
  packet[3]=np.zeros((4,4));self.assertEqual(project_measured_doors(frames,packet,10.),[])
