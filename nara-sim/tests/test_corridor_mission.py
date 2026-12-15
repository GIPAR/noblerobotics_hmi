import math,threading,unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/smartwheelchair/scripts'))
from types import SimpleNamespace
from unittest.mock import Mock,patch
import numpy as np
from backend.agent.corridor_mission import DoorSequence,corridor_step,run_corridor
from backend.agent.state import RobotAction


def door(identifier,x,y=-2,stamp=10):
 return dict(id=identifier,x=float(x),y=float(y),yaw=math.pi/2,width_m=1.2,frame_id='map',tracking_status='confirmed',observation_stamps=[stamp])

class CorridorTests(unittest.TestCase):
 def test_order_is_along_route_and_repeated_frame_is_not_another_door(self):
  seq=DoorSequence((0,0,0),'right')
  candidates=[door('third',9),door('first',3),door('second',6),door('left',2,2)]
  seq.observe(candidates,'map',10,0)
  self.assertIsNone(seq.target(3),'Future door beyond current visibility must not already count')
  for _ in range(20):seq.observe(candidates,'map',10,4)
  seq.observe([door('second-alias',6.1)],'map',10,4)
  self.assertEqual(len(seq.tracks),3)
  self.assertEqual(seq.target(3)['id'],'third')
 def test_rotated_corridor_and_stale_unconfirmed_tracks(self):
  seq=DoorSequence((10,10,math.pi/2),'right')
  p=door('right',12);p.update(y=13,yaw=0)
  seq.observe([p],'map',20,0);self.assertIsNone(seq.target(1))
  p['observation_stamps']=[20];seq.observe([p],'map',20,0)
  self.assertEqual(seq.target(1)['id'],'right')
 def test_opposite_doors_at_same_distance_require_side(self):
  seq=DoorSequence((0,0,0),'either');seq.observe([door('r',3),door('l',3,2)],'map',10,0)
  with self.assertRaises(ValueError):seq.target(1)
 def nav(self):
  return SimpleNamespace(lock=threading.RLock(),frame='map',grid=np.zeros((200,400)),meta={'origin':[-10,-10],'resolution':.1},active=False,cancel=Mock())
 def test_step_rejects_unknown_swept_path_even_when_endpoint_free(self):
  nav=self.nav();self.assertIsNotNone(corridor_step(nav,(0,0,0),(0,0,0),20))
  nav.grid[:,110]=-1
  self.assertIsNone(corridor_step(nav,(0,0,0),(0,0,0),20))
 def test_complete_contract_counts_online_then_invokes_crossing_once(self):
  nav=self.nav();pose=[0.,0.,0.];snap={'frame_id':'map','sensor_age_s':.1,'persistence':{},'semantic_memory':{
   'last_visit_pose':pose,'last_visit_stamp':10,'portals':[door('d1',3),door('d2',6),door('d3',9)],'crossing_events':[]}}
  node=SimpleNamespace(mapping=SimpleNamespace(snapshot=Mock(return_value=snap),generation=1),navigation=nav,stop_requested=False,motion_epoch=5)
  def send(x,y,yaw,expected_epoch):pose[:]=[x,y,yaw];return True,'accepted'
  nav.send_nav2_goal=Mock(side_effect=send);nav.snapshot=Mock(return_value={'status':'succeeded'})
  agent=SimpleNamespace(ros_node=node,exploration=SimpleNamespace(active=False),node_cross_door=Mock(return_value={'execution_result':'Porta atravessada e transição de ambiente registrada.'}))
  result=run_corridor(agent,{'action_plan':RobotAction(action_type='follow_corridor',door_ordinal=3,door_side='right',explanation='seguir'), 'motion_epoch':5})
  self.assertIn('transição',result);self.assertEqual(agent.node_cross_door.call_count,1)
  self.assertEqual(agent.node_cross_door.call_args.args[0]['action_plan'].target_id,'d3')
  self.assertGreater(nav.send_nav2_goal.call_count,1)
  self.assertEqual(node.route_mission['status'],'succeeded')
 def test_stopped_mission_never_dispatches(self):
  nav=self.nav();node=SimpleNamespace(navigation=nav,stop_requested=True,motion_epoch=5)
  agent=SimpleNamespace(ros_node=node)
  result=run_corridor(agent,{'action_plan':RobotAction(action_type='follow_corridor',door_ordinal=3,door_side='right',explanation='seguir'),'motion_epoch':5})
  self.assertIn('Parada',result)

 def test_door_seen_only_while_nav2_is_moving_is_not_lost(self):
  nav=self.nav();pose=[0.,0.,0.];clock=[10.];step=[0];samples=[0]
  snap={'frame_id':'map','sensor_age_s':.1,'persistence':{},'semantic_memory':{
   'last_visit_pose':pose,'last_visit_stamp':10,'portals':[],'crossing_events':[]}}
  def snapshot(_):
   samples[0]+=1
   snap['semantic_memory']['last_visit_stamp']=clock[0]
   # The first door is visible only between navigation endpoints.
   snap['semantic_memory']['portals']=([door('d1',2,stamp=clock[0])] if nav.active and step[0]==1
       else [door('d2',4,stamp=clock[0])] if step[0]>=2 else [])
   return snap
  def send(x,y,yaw,expected_epoch):
   step[0]+=1;nav.active=True;nav.goal=(x,y,yaw);return True,'accepted'
  def tick(_):
   clock[0]+=65  # A valid slow mission can exceed the former 120s ceiling.
   pose[:]=nav.goal;nav.active=False
  node=SimpleNamespace(mapping=SimpleNamespace(snapshot=snapshot,generation=1),navigation=nav,stop_requested=False,motion_epoch=5)
  nav.send_nav2_goal=Mock(side_effect=send);nav.snapshot=Mock(return_value={'status':'succeeded'})
  agent=SimpleNamespace(ros_node=node,exploration=SimpleNamespace(active=False),node_cross_door=Mock(return_value={'execution_result':'Porta atravessada e transição de ambiente registrada.'}))
  with patch('backend.agent.corridor_mission.time.monotonic',side_effect=lambda:clock[0]),patch('backend.agent.corridor_mission.time.sleep',side_effect=tick):
   result=run_corridor(agent,{'action_plan':RobotAction(action_type='follow_corridor',door_ordinal=2,door_side='right',explanation='seguir'),'motion_epoch':5})
  self.assertIn('transição',result)
  self.assertEqual(agent.node_cross_door.call_args.args[0]['action_plan'].target_id,'d2')
  self.assertEqual(node.route_mission['observed'],2)
  self.assertGreater(clock[0],130)
