"""Production graph and measured table proposals; no simulator object inventory."""
import sys,threading,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'nara-sim/src/smartwheelchair/scripts'))
from backend.agent.graph import NaraAgentSystem
from backend.agent.state import RobotAction
from nara_mapping import RGBDMap
from nara_table_approach import TABLE_ENTRY_LENGTH_M, table_alignment_pose

class TableMissionTests(unittest.TestCase):
 def fixture(self):
  x,y=np.meshgrid(np.linspace(-1.2,1.2,30),np.linspace(-.6,.6,20));points=np.column_stack((x.ravel(),y.ravel(),np.full(x.size,.8))).tolist()
  obj={'id':'table-7','label':'mesa','affordance':'table_approach','frame_id':'map','semantic_status':'multi_view_supported',
       'x':0.,'y':0.,'z':.8}
  snapshot={'objects':[obj],'persistence':{'map_id':'session-1'},'sensor_age_s':.1,'semantic_memory':{'last_visit_pose':[0,-3,0]}}
  mapping=SimpleNamespace(snapshot=Mock(return_value=snapshot),table_surface_points=Mock(return_value=points),generation=0,request_event=Mock())
  grid=np.zeros((200,200),np.int8);grid[88:113,76:125]=100;grid[112:144,65:136]=100;grid[72:120,59:78]=100;grid[72:120,124:144]=100
  nav=SimpleNamespace(active=False,frame='map',lock=threading.RLock(),grid=grid,meta={'origin':[-5,-5],'resolution':.05},path_cost=Mock(return_value=(2.,'route calculated')),send_table_approach=Mock(return_value=(True,'accepted')),costmap_snapshot=Mock(return_value=None))
  agent=NaraAgentSystem.__new__(NaraAgentSystem);agent.exploration=SimpleNamespace(active=False)
  agent.ros_node=SimpleNamespace(mapping=mapping,navigation=nav,lock=threading.RLock(),stop_requested=False,motion_epoch=7,mission_proposal=None)
  state={'action_plan':RobotAction(action_type='navigate_to_landmark',target_id='table-7',explanation='Aproximar da mesa observada'),'motion_epoch':7,'user_input':'me leve à mesa'}
  return agent,state,snapshot
 def test_recent_measured_table_can_be_requested_in_its_current_visit(self):
  from backend.agent.context import observed_context
  for situation in ('current', 'old', 'other_visit', 'other_room', 'missing_surface', 'conflicting', 'expires_during_plan'):
   with self.subTest(situation=situation):
    agent,state,snapshot=self.fixture()
    table=snapshot['objects'][0]
    table.update(semantic_status='vlm_proposal', region_id='region-2',
                 place_association='nearby_observed_floor', evidence_keyframe_id='view-2',
                 table_surface_evidence=[{'source':'registered_rgbd_horizontal_plane','stamp_s':20.}])
    snapshot.update(frame_id='map', persistence={'localization':'slam_live','map_id':'session-1'})
    frame={'id':'view-2','visit_id':'visit-2','region_id':'region-2',
           'stamp_s':20.,'visit_time':20.,'analysis_status':'done','object_ids':['table-7']}
    snapshot['semantic_memory'].update(active_region='region-2',last_visit_stamp=21.,
        visits=[{'id':'visit-2','region_id':'region-2','start_s':19.}],keyframes=[frame])
    if situation=='old':snapshot['semantic_memory']['last_visit_stamp']=100.
    if situation=='other_visit':frame['visit_id']='visit-1'
    if situation=='other_room':table['region_id']='region-1'
    if situation=='missing_surface':table['table_surface_evidence']=[]
    if situation=='conflicting':table['label_conflict']=True
    if situation=='expires_during_plan':
     def expire_after_route(*args,**kwargs):
      snapshot['semantic_memory']['last_visit_stamp']=100.
      return 2.,'route calculated'
     agent.ros_node.navigation.path_cost.side_effect=expire_after_route
    options=observed_context(agent.ros_node)['landmarks']
    reply=agent.node_semantic_goal(state)['execution_result']
    if situation=='current':
     self.assertEqual([o['id'] for o in options],['table-7'])
     self.assertIn('Escolhi um lado com espaço observado',reply)
     agent.ros_node.navigation.send_table_approach.assert_called_once()
    else:
     self.assertEqual([o['id'] for o in options],['table-7'] if situation=='expires_during_plan' else [])
     agent.ros_node.navigation.send_table_approach.assert_not_called()

 def test_graph_dispatches_only_the_unoccupied_side_not_radial_centre_offset(self):
  a,state,_=self.fixture();reply=a.node_semantic_goal(state);args=a.ros_node.navigation.send_table_approach.call_args.args[1]
  self.assertLess(args[1],-.6);self.assertIn('Aguarde',reply['execution_result']);self.assertIn('joelhos',reply['execution_result'])
  self.assertEqual([call.args for call in a.ros_node.mapping.table_surface_points.call_args_list],
                   [('table-7',),('table-7',)])
 def test_report_distinguishes_measured_knee_space_from_just_parking_at_the_edge(self):
  for observed in ('observed_free', 'occupied', 'unknown'):
   with self.subTest(observed=observed):
    agent,state,_=self.fixture()
    mapping=agent.ros_node.mapping
    mapping.table_knee_clearance=Mock(return_value={'status':observed})
    reply=agent.node_semantic_goal(state)['execution_result']
    self.assertIn('diante do tampo',reply)
    if observed=='observed_free':
     self.assertIn('volume sob a borda foi observado livre',reply)
    elif observed=='occupied':
     self.assertIn('detectei uma superfície no volume',reply)
    else:
     self.assertIn('espaço para joelhos ainda não foi medido',reply)
    mapping.table_knee_clearance.assert_called_once()
 def test_table_label_without_surface_does_not_use_generic_landmark_fallback(self):
  a,state,_=self.fixture();a.ros_node.mapping.table_surface_points.return_value=[]
  reply=a.node_semantic_goal(state);a.ros_node.navigation.send_table_approach.assert_not_called();self.assertIn('outras vistas',reply['execution_result']);a.ros_node.mapping.request_event.assert_called_once()
 def test_observed_under_edge_space_selects_the_reachable_alternative_in_same_bay(self):
  agent,state,_=self.fixture()
  node=agent.ros_node
  def assess(goals, frame, generation):
   self.assertEqual((frame,generation),('map',0))
   self.assertGreater(len(goals),18)
   self.assertLessEqual(len(goals),24)
   self.preferred=goals[18]
   return [{'status':'observed_free' if index==18 else 'unknown'} for index in range(len(goals))]
  node.mapping.table_knee_clearances=Mock(side_effect=assess)
  agent.node_semantic_goal(state)
  confirmed=(self.preferred['x'],self.preferred['y'],self.preferred['yaw'])
  self.assertEqual(node.navigation.path_cost.call_args.args,table_alignment_pose(self.preferred))
  self.assertEqual(node.navigation.send_table_approach.call_args.args,(table_alignment_pose(self.preferred),confirmed))
 def test_free_but_unreachable_side_does_not_dispatch_and_other_options_are_tried(self):
  a,state,_=self.fixture();a.ros_node.navigation.path_cost.return_value=(None,'no valid path')
  reply=a.node_semantic_goal(state);a.ros_node.navigation.send_table_approach.assert_not_called();self.assertIn('rota',reply['execution_result'])
  a,state,_=self.fixture();a.ros_node.navigation.path_cost.side_effect=[(None,'no path'),(2.,'route calculated')]
  a.node_semantic_goal(state);self.assertEqual(a.ros_node.navigation.path_cost.call_count,2);a.ros_node.navigation.send_table_approach.assert_called_once()
 def test_table_prefers_an_unresolved_volume_over_a_measured_support(self):
  agent,state,_=self.fixture()
  node=agent.ros_node
  def assess(goals, frame, generation):
   return [{'status':'unknown' if index==3 else 'occupied'} for index in range(len(goals))]

  node.mapping.table_knee_clearances=Mock(side_effect=assess)
  node.mapping.table_knee_clearance=Mock(return_value={'status':'unknown'})
  result=agent.node_semantic_goal(state)
  selected=node.mapping.table_knee_clearances.call_args.args[0][3]
  node.navigation.send_table_approach.assert_called_once_with(
      table_alignment_pose(selected),(selected['x'],selected['y'],selected['yaw']),expected_epoch=7)
  self.assertIn('diante do tampo',result['execution_result'])
  self.assertIn('espaço para joelhos ainda não foi medido',result['execution_result'])
 def test_table_waits_for_depth_before_sending_the_best_observed_goal(self):
  agent,state,_=self.fixture()
  node=agent.ros_node
  first_attempt=True

  def measure(goals, frame, generation):
   nonlocal first_attempt
   node.navigation.path_cost.assert_not_called()
   node.navigation.send_table_approach.assert_not_called()
   if first_attempt:
    first_attempt=False
    return [{'status':'unknown','reason':'no_current_depth'} for _ in goals]
   return [{'status':'observed_free' if index==3 else 'occupied'} for index in range(len(goals))]

  node.mapping.table_knee_clearances=Mock(side_effect=measure)
  node.mapping.table_knee_clearance=Mock(return_value={'status':'occupied'})
  result=agent.node_semantic_goal(state)
  self.assertEqual(node.mapping.table_knee_clearances.call_count,2)
  selected=node.mapping.table_knee_clearances.call_args.args[0][3]
  node.navigation.send_table_approach.assert_called_once_with(
      table_alignment_pose(selected),(selected['x'],selected['y'],selected['yaw']),expected_epoch=7)
  self.assertIn('volume sob a borda foi observado livre',result['execution_result'])
  node.mapping.table_knee_clearance.assert_not_called()

 def test_table_arrival_reports_new_depth_only_for_the_requesting_conversation(self):
  from types import SimpleNamespace

  agent,state,snapshot=self.fixture()
  node=agent.ros_node;nav=node.navigation
  state['conversation_id']='owner'
  nav.token=12
  nav.status='navigating'
  nav.events=[]
  nav.snapshot=Mock(side_effect=lambda: {'token':nav.token,'status':nav.status,'active':nav.active,'events':nav.events})
  node.get_clock=lambda:SimpleNamespace(now=lambda:SimpleNamespace(nanoseconds=8_000_000_000))
  node.current_linear_speed=node.current_angular_speed=0.
  node.odom_received=99.9
  snapshot['frame_id']='map'
  node.mapping.table_knee_clearances=Mock(side_effect=lambda goals,*args: [{'status':'unknown'} for _ in goals])
  node.mapping.table_knee_clearance=Mock(side_effect=[
      {'status':'unknown','reason':'no_current_depth'}, {'status':'occupied'}])

  with patch('backend.agent.graph.time.monotonic',return_value=100.):
   agent.node_semantic_goal(state)
   self.assertEqual(agent.assistance_events('owner'),[])
   nav.status='succeeded'
   nav.events=[{'event':'EVENT_NAVIGATION_RESULT','token':12,'received_monotonic_s':99.8}]
   snapshot['last_visit_pose_received_monotonic_s']=99.9
   snapshot['semantic_memory']['last_visit_pose']=list(nav.send_table_approach.call_args.args[1])
   self.assertEqual(agent.assistance_events('another-user'),[])
   node.mapping.table_knee_clearance.assert_not_called()
   self.assertEqual(agent.assistance_events('owner'),[])
   notice,=agent.assistance_events('owner')
   self.assertIn(notice['stage'],('table_arrived','table_no_free_edge'))
   self.assertIn('obstáculo',notice['text'])
   self.assertEqual(notice['navigation_token'],12)
   self.assertEqual(node.mapping.table_knee_clearance.call_args.kwargs,{'captured_after_s':8.})
   self.assertEqual(agent.assistance_events('owner'),[notice])
   self.assertEqual(node.mapping.table_knee_clearance.call_count,2)
   self.assertEqual(nav.send_table_approach.call_count,1)
   node.motion_epoch+=1
   self.assertEqual(agent.assistance_events('owner'),[])

 def test_graph_arrival_occupied_triggers_automatic_alternate_edge_dispatch_and_observed_free_arrival(self):
  agent,state,snapshot=self.fixture()
  node=agent.ros_node;nav=node.navigation
  # Leave both south AND north edges open in SLAM; only west/east have chairs.
  nav.grid[:]=0
  nav.grid[88:113,76:125]=100
  nav.grid[72:120,59:78]=100
  nav.grid[72:120,124:144]=100
  state['conversation_id']='owner'
  nav.token=20
  nav.status='navigating'
  nav.events=[]
  nav.snapshot=Mock(side_effect=lambda: {'token':nav.token,'status':nav.status,'active':nav.active,'events':nav.events})
  node.get_clock=lambda:SimpleNamespace(now=lambda:SimpleNamespace(nanoseconds=10_000_000_000))
  node.current_linear_speed=node.current_angular_speed=0.
  node.odom_received=100.
  snapshot['frame_id']='map'
  node.mapping.table_knee_clearances=Mock(side_effect=lambda goals,*args: [{'status':'unknown'} for _ in goals])
  node.mapping.table_knee_clearance=Mock(side_effect=[
      {'status':'occupied','surface_samples':120,'surface_local_bounds_m':[[.05,-.12,.22],[.20,.15,.65]]},
      {'status':'observed_free','free_samples':8928,'surface_samples':0,'unknown_samples':0},
  ])

  tokens=[20]
  def dispatch_approach(*args,**kwargs):
   nav.token=tokens[0];tokens[0]+=1
   return True,'accepted'
  nav.send_table_approach=Mock(side_effect=dispatch_approach)

  with patch('backend.agent.graph.time.monotonic',return_value=100.):
   agent.node_semantic_goal(state)
   first_dispatched=nav.send_table_approach.call_args.args[1]
   self.assertLess(first_dispatched[1],-.6)
   nav.status='succeeded'
   nav.events=[{'event':'EVENT_NAVIGATION_RESULT','token':20,'received_monotonic_s':99.9}]
   snapshot['last_visit_pose_received_monotonic_s']=100.
   snapshot['semantic_memory']['last_visit_pose']=list(first_dispatched)
   # Arrival on south edge reports occupied -> automatically retries alternate north edge!
   retry_notice,=agent.assistance_events('owner')
   self.assertEqual(retry_notice['stage'],'table_edge_retrying')
   self.assertEqual(nav.send_table_approach.call_count,2)
   second_dispatched=nav.send_table_approach.call_args.args[1]
   self.assertGreater(second_dispatched[1],.6)
   # Arrival on north edge confirms observed_free -> emits table_arrived notice!
   nav.events.append({'event':'EVENT_NAVIGATION_RESULT','token':21,'received_monotonic_s':99.95})
   snapshot['semantic_memory']['last_visit_pose']=list(second_dispatched)
   arrived_notice,=agent.assistance_events('owner')
   self.assertEqual(arrived_notice['stage'],'table_arrived')
   self.assertIn('confirmou espaço',arrived_notice['text'])

 def test_table_refuses_to_dispatch_when_depth_stays_stale_or_stop_arrives(self):
  for stop in (False,True):
   with self.subTest(stop=stop):
    agent,state,_=self.fixture()
    node=agent.ros_node
    clock=[10.]

    def measure(goals, frame, generation):
     node.stop_requested=stop
     return [{'status':'unknown','reason':'no_current_depth'} for _ in goals]

    def sleep(seconds):
     clock[0] += seconds

    node.mapping.table_knee_clearances=Mock(side_effect=measure)
    with patch('backend.agent.graph.time.monotonic',side_effect=lambda:clock[0]), \
         patch('backend.agent.graph.time.sleep',side_effect=sleep):
     result=agent.node_semantic_goal(state)
    self.assertIn('interrompida' if stop else 'profundidade',result['execution_result'])
    self.assertLessEqual(clock[0],11.05)
    node.navigation.path_cost.assert_not_called()
    node.navigation.send_table_approach.assert_not_called()
 def test_obstacle_appearing_during_path_query_prevents_dispatch(self):
  import math
  from nara_safety import FOOTPRINT, SAFETY_MARGIN
  from nara_navigation import footprint_is_free
  a,state,_=self.fixture();nav=a.ros_node.navigation
  def plan_and_observe_obstacle(x,y,yaw,**kwargs):
   x += TABLE_ENTRY_LENGTH_M * math.cos(yaw)
   y += TABLE_ENTRY_LENGTH_M * math.sin(yaw)
   lateral=FOOTPRINT[3]+.085
   ox=x-math.sin(yaw)*lateral;oy=y+math.cos(yaw)*lateral
   origin=nav.meta['origin'];resolution=nav.meta['resolution']
   nav.grid[math.floor((oy-origin[1])/resolution),math.floor((ox-origin[0])/resolution)]=100
   self.assertTrue(footprint_is_free(nav.grid,origin,resolution,x,y,yaw))
   self.assertFalse(footprint_is_free(nav.grid,origin,resolution,x,y,yaw,padding=SAFETY_MARGIN))
   return (2.,'route calculated')
  nav.path_cost.side_effect=plan_and_observe_obstacle
  reply=a.node_semantic_goal(state)
  nav.send_table_approach.assert_not_called()
  self.assertIn('espaço',reply['execution_result'].lower())

 def test_table_uses_a_reachable_alternative_when_the_first_bay_becomes_occupied(self):
  from nara_table_approach import approach_is_free
  from nara_safety import FOOTPRINT
  agent, state, _ = self.fixture()
  nav = agent.ros_node.navigation
  blocked = []

  def observe_obstacle(x, y, yaw, **kwargs):
   if not blocked:
    x += TABLE_ENTRY_LENGTH_M * np.cos(yaw)
    y += TABLE_ENTRY_LENGTH_M * np.sin(yaw)
    ox = x - np.sin(yaw) * (FOOTPRINT[3] + .085)
    oy = y + np.cos(yaw) * (FOOTPRINT[3] + .085)
    ix, iy = np.floor((np.array([ox, oy]) - nav.meta['origin']) / nav.meta['resolution']).astype(int)
    nav.grid[iy, ix] = 100
    blocked.append((x, y, yaw))
    self.assertFalse(approach_is_free({'x': x, 'y': y, 'yaw': yaw}, nav.grid, nav.meta))
   return 2., 'route calculated'

  nav.path_cost.side_effect = observe_obstacle
  reply = agent.node_semantic_goal(state)

  nav.send_table_approach.assert_called_once()
  alignment, dispatched = nav.send_table_approach.call_args.args
  self.assertNotEqual(dispatched, blocked[0])
  self.assertEqual(alignment, nav.path_cost.call_args.args)
  self.assertTrue(approach_is_free(dict(zip(('x', 'y', 'yaw'), dispatched)), nav.grid, nav.meta))
  self.assertTrue(reply['safety_approved'])
 def test_relocated_table_is_rechecked_even_if_map_identity_and_old_pose_are_unchanged(self):
  agent,state,_=self.fixture()
  node=agent.ros_node;nav=node.navigation
  points=node.mapping.table_surface_points.return_value

  def plan_then_correct_slam(*args,**kwargs):
   node.mapping.table_surface_points.return_value=[[x+2.5,y,z] for x,y,z in points]
   return 2.,'route calculated before the pose graph update'

  nav.path_cost.side_effect=plan_then_correct_slam
  reply=agent.node_semantic_goal(state)['execution_result']
  nav.send_table_approach.assert_not_called()
  self.assertIn('tampo',reply.lower())

 def test_table_waits_for_a_fresh_capture_after_route_query_before_dispatch(self):
  from copy import deepcopy
  for reset in (False, True):
   with self.subTest(reset=reset):
    agent,state,snapshot=self.fixture()
    mapping=agent.ros_node.mapping
    expired={**snapshot,'sensor_age_s':2.1}
    refreshed=deepcopy(snapshot)
    if reset:
     refreshed['persistence']['map_id']='reset-session'
    def complete_query(*args,**kwargs):
     mapping.snapshot.side_effect=[expired,refreshed]
     return 2.,'route calculated'
    agent.ros_node.navigation.path_cost.side_effect=complete_query
    with patch('backend.agent.graph.time.sleep'):
     reply=agent.node_semantic_goal(state)
    if reset:
     agent.ros_node.navigation.send_table_approach.assert_not_called()
     self.assertIn('mapa mudou',reply['execution_result'])
    else:
     agent.ros_node.navigation.send_table_approach.assert_called_once()

 def test_obstacle_appearing_in_final_segment_prevents_dispatch(self):
  import math
  from nara_safety import FOOTPRINT, SAFETY_MARGIN
  from nara_navigation import footprint_is_free
  a,state,_=self.fixture();nav=a.ros_node.navigation
  def plan_and_observe_obstacle(x,y,yaw,**kwargs):
   x += TABLE_ENTRY_LENGTH_M * math.cos(yaw)
   y += TABLE_ENTRY_LENGTH_M * math.sin(yaw)
   back=.6-FOOTPRINT[0]+.06
   ox=x-math.cos(yaw)*back;oy=y-math.sin(yaw)*back
   origin=nav.meta['origin'];resolution=nav.meta['resolution']
   nav.grid[math.floor((oy-origin[1])/resolution),math.floor((ox-origin[0])/resolution)]=100
   self.assertTrue(footprint_is_free(nav.grid,origin,resolution,x,y,yaw,padding=SAFETY_MARGIN))
   return (2.,'route calculated')
  nav.path_cost.side_effect=plan_and_observe_obstacle
  reply=a.node_semantic_goal(state)
  nav.send_table_approach.assert_not_called()
  self.assertIn('espaço',reply['execution_result'].lower())
 def test_unknown_space_stop_and_changed_map_veto_table_navigation(self):
  for mode in ('unknown','stop','changed'):
   a,state,snapshot=self.fixture()
   if mode=='unknown':a.ros_node.navigation.grid[:]=-1
   elif mode=='stop':a.ros_node.stop_requested=True
   else:
    # Force a reset during candidate calculation, after initial snapshot.
    from nara_table_approach import candidates
    def choose(*args, **kwargs):a.ros_node.mapping.generation+=1;return candidates(*args, **kwargs)
   if mode=='changed':
    with patch('nara_table_approach.candidates',side_effect=choose):a.node_semantic_goal(state)
   else:a.node_semantic_goal(state)
   a.ros_node.navigation.send_table_approach.assert_not_called()
 def test_nav2_costmap_can_veto_a_pose_that_is_free_in_slam(self):
  for obstacle_arrives_during_query in (False,True):
   with self.subTest(obstacle_arrives_during_query=obstacle_arrives_during_query):
    agent,state,_=self.fixture();nav=agent.ros_node.navigation
    blocked=(np.full_like(nav.grid,100),nav.meta)
    if obstacle_arrives_during_query:
      nav.costmap_snapshot.side_effect=[None,blocked,blocked]
    else:
     nav.costmap_snapshot.return_value=blocked
    reply=agent.node_semantic_goal(state)['execution_result']
    self.assertIn('espaço',reply.lower())
    nav.send_table_approach.assert_not_called()
    self.assertEqual(nav.path_cost.call_count,int(obstacle_arrives_during_query))
 def test_real_rgbd_surface_is_stored_and_false_visual_table_is_rejected(self):
  depth=np.full((120,160),1.2);k=np.array([[80.,0,80],[0,80.,60],[0,0,1]])
  tf=np.diag([1.,-1.,-1.,1.]);tf[2,3]=2.;m=RGBDMap()
  proposals=[{'label':'mesa','bbox':[0,0,1,1],'source':'vlm_rgbd_surface'}]
  objects=m.add_proposals(proposals,depth,k,tf,'visual','map',1.,capture={'x':0,'y':0,'yaw':0})
  self.assertEqual(objects[0]['affordance'],'table_approach');self.assertGreater(len(objects[0]['table_surface_evidence'][0]['points']),20)
  self.assertEqual(objects[0]['semantic_status'],'vlm_proposal')
  m=RGBDMap();self.assertEqual(m.add_proposals(proposals,depth,k,np.eye(4),'visual','map',1.),[])

 def test_mission_prefers_observed_free_slot_and_vetoes_all_occupied_table(self):
  from nara_table_approach import (
      candidates,
      rank_table_candidates_with_clearance,
      select_alternate_table_bay,
  )
  x,y=np.meshgrid(np.linspace(-1.2,1.2,30),np.linspace(-.6,.6,20))
  table=np.column_stack((x.ravel(),y.ravel(),np.full(x.size,.8)))
  grid=np.zeros((240,240),np.int8);meta={'origin':[-6.,-6.],'resolution':.05}
  opts=candidates(table,grid,meta,[0.,-3.5,np.pi/2])
  self.assertEqual({g['edge_index'] for g in opts[:4]},{0,1,2,3})
  # Edge 0 (closest/widest primary) is occupied underneath; Edge 1 is unknown; Edge 2 is observed_free.
  clearances=[]
  for g in opts:
   if g['edge_index']==opts[0]['edge_index']:
    clearances.append({'status':'occupied','surface_samples':320,'free_samples':8608,'unknown_samples':0,'sampled_points':8928})
   elif g['edge_index']==opts[2]['edge_index']:
    clearances.append({'status':'observed_free','surface_samples':0,'free_samples':8928,'unknown_samples':0,'sampled_points':8928})
   else:
    clearances.append({'status':'unknown','surface_samples':0,'free_samples':7000,'unknown_samples':1928,'sampled_points':8928})
  ranked=rank_table_candidates_with_clearance(opts,clearances,veto_occupied=True)
  self.assertTrue(ranked)
  self.assertEqual(ranked[0][0]['edge_index'],opts[2]['edge_index'])
  self.assertEqual(ranked[0][1]['status'],'observed_free')
  self.assertTrue(all(c['status']!='occupied' for _,c in ranked))
  # If every reachable bay is observed occupied, planning refuses dispatch cleanly.
  all_occupied=[{'status':'occupied','surface_samples':100} for _ in opts]
  self.assertEqual(rank_table_candidates_with_clearance(opts,all_occupied,veto_occupied=True),[])
  none_left=select_alternate_table_bay(opts,clearances=all_occupied,grid=grid,meta=meta)
  self.assertIsNone(none_left['selected'])
  self.assertEqual(none_left['strategy'],'no_free_edge')
  self.assertEqual(none_left['fallback_edges_remaining'],0)

 def test_mission_under_table_obstacle_veto_triggers_automatic_alternate_edge_fallback_across_rotations(self):
  import math
  from nara_safety import FOOTPRINT
  from nara_table_approach import (
      EVENT_TABLE_KNEE_BLOCKED,
      EVENT_TABLE_KNEE_CLEAR,
      TableClearanceAccumulator,
      candidates,
      select_alternate_table_bay,
      table_alignment_pose,
      verify_alignment_entry_gate,
  )

  def camera_at_alignment(goal):
   # Place synthetic paired primary + low RGB-D sensors looking straight into goal's under-table volume.
   yaw=goal['yaw']
   front=np.array([math.cos(yaw),math.sin(yaw),0.])
   left=np.array([-math.sin(yaw),math.cos(yaw),0.])
   up=np.array([0.,0.,1.])
   edge=np.array([goal['x'],goal['y'],0.])+(FOOTPRINT[1]+goal['standoff_m'])*front
   cam_pos=edge-1.5*front+np.array([0.,0.,.52])
   # Optical Z=front, Optical X=-left (right), Optical Y=-up (down).
   tf=np.eye(4)
   tf[:3,0]=-left;tf[:3,1]=-up;tf[:3,2]=front;tf[:3,3]=cam_pos
   k=np.array([[120.,0.,160.],[0.,120.,120.],[0.,0.,1.]])
   return k,tf

  x,y=np.meshgrid(np.linspace(-1.2,1.2,30),np.linspace(-.6,.6,20))
  base_table=np.column_stack((x.ravel(),y.ravel(),np.full(x.size,.84)))
  grid=np.zeros((320,320),np.int8);meta={'origin':[-8.,-8.],'resolution':.05}
  costmap=(np.zeros_like(grid),meta)

  for deg in (0., 37., -115.):
   with self.subTest(rotation_deg=deg):
    angle=math.radians(deg)
    rot=np.array([[math.cos(angle),-math.sin(angle)],[math.sin(angle),math.cos(angle)]])
    offset=np.array([.8,-.6])
    pts=base_table.copy();pts[:,:2]=pts[:,:2]@rot.T+offset
    robot_xy=np.array([0.,-3.5])@rot.T+offset
    opts=candidates(pts,grid,meta,[robot_xy[0],robot_xy[1],angle+math.pi/2],costmap=costmap)
    self.assertEqual({g['edge_index'] for g in opts[:4]},{0,1,2,3})

    # Edge 0 (first ranked bay) has a hidden under-table crossbar (invisible to 2D LiDAR grid);
    # the remaining free edges are genuinely clear underneath.
    blocked_edge=opts[0]['edge_index']
    primary_goal=opts[0]
    t0=1_760_000_000_000_000_000

    # Stage 1: Settle at primary bay's 0.60 m alignment pose and run pre-entry clearance gate.
    k1,tf1=camera_at_alignment(primary_goal)
    high_partial=np.full((240,320),2.6);high_partial[130:,:]=np.inf
    low_crossbar=np.full((240,320),2.6);low_crossbar[:,135:185]=1.65
    acc1=TableClearanceAccumulator(max_views=4,map_id='m1',generation=2,frame_id='map',table_id='table-7')
    gate1=verify_alignment_entry_gate(
        primary_goal,(high_partial,k1,tf1),
        auxiliary_view=(low_crossbar,k1,tf1),
        accumulator=acc1,
        robot_pose=table_alignment_pose(primary_goal),
        primary_stamp_ns=t0+40_000_000,
        auxiliary_stamp_ns=t0+55_000_000,
        captured_after_ns=t0,
        map_id='m1',generation=2,frame_id='map',table_id='table-7',
        grid=grid,meta=meta,costmap=costmap,
        fallback_edges_remaining=3,
    )
    self.assertFalse(gate1['allow_entry'])
    self.assertEqual(gate1['event'],EVENT_TABLE_KNEE_BLOCKED)
    self.assertGreater(gate1['surface_samples'],0)
    self.assertEqual(gate1['telemetry']['edge_index'],blocked_edge)
    self.assertAlmostEqual(gate1['telemetry']['camera_pair_skew_s'],.015,places=6)

    # Stage 2: Deterministic alternate-edge fallback excludes blocked primary edge and picks an alternate free edge.
    fallback=select_alternate_table_bay(
        opts,
        failed_goal=primary_goal,
        failed_measurement=gate1,
        grid=grid,meta=meta,costmap=costmap,
        attempts_used=1,
        max_edge_attempts=3,
    )
    self.assertEqual(fallback['strategy'],'alternate_edge')
    alt_goal=fallback['selected']
    self.assertIsNotNone(alt_goal)
    self.assertNotEqual(alt_goal['edge_index'],blocked_edge)
    self.assertEqual(fallback['fallback_edges_remaining'],2)

    # Stage 3: Settle at alternate edge's 0.60 m alignment pose; paired primary + low RGB-D confirms observed_free!
    k2,tf2=camera_at_alignment(alt_goal)
    low_clear=np.full((240,320),2.6);low_clear[:90,:]=np.inf
    acc2=TableClearanceAccumulator(max_views=4,map_id='m1',generation=2,frame_id='map',table_id='table-7')
    gate2=verify_alignment_entry_gate(
        alt_goal,(high_partial,k2,tf2),
        auxiliary_view=(low_clear,k2,tf2),
        accumulator=acc2,
        robot_pose=table_alignment_pose(alt_goal),
        primary_stamp_ns=t0+200_000_000,
        auxiliary_stamp_ns=t0+212_000_000,
        captured_after_ns=t0+100_000_000,
        map_id='m1',generation=2,frame_id='map',table_id='table-7',
        grid=grid,meta=meta,costmap=costmap,
        fallback_edges_remaining=fallback['fallback_edges_remaining'],
    )
    self.assertTrue(gate2['allow_entry'])
    self.assertEqual(gate2['event'],EVENT_TABLE_KNEE_CLEAR)
    tel=gate2['telemetry']
    self.assertEqual(tel['status'],'observed_free')
    self.assertEqual(tel['free_samples'],8928)
    self.assertEqual(tel['surface_samples'],0)
    self.assertEqual(tel['unknown_samples'],0)
    self.assertEqual(tel['edge_index'],alt_goal['edge_index'])
    self.assertAlmostEqual(tel['camera_pair_skew_s'],.012,places=6)
    self.assertEqual(tel['fallback_edges_remaining'],2)

 def test_mission_all_edges_blocked_negative_control_and_mid_fallback_estop(self):
  from nara_table_approach import (
      EVENT_TABLE_KNEE_INCONCLUSIVE,
      TableClearanceAccumulator,
      candidates,
      select_alternate_table_bay,
      table_alignment_pose,
      verify_alignment_entry_gate,
  )
  x,y=np.meshgrid(np.linspace(-1.2,1.2,30),np.linspace(-.6,.6,20))
  table=np.column_stack((x.ravel(),y.ravel(),np.full(x.size,.84)))
  grid=np.zeros((240,240),np.int8);meta={'origin':[-6.,-6.],'resolution':.05}
  opts=candidates(table,grid,meta,[0.,-3.5,np.pi/2])
  excluded_edges=[];excluded_bays=[]
  tried=[]
  current=opts[0]
  # Every inspected edge shows a central under-table obstacle -> bounded fallback stops at max_edge_attempts=3.
  for attempt in range(1,4):
   tried.append(current['edge_index'])
   blocked_meas={'status':'occupied','surface_samples':250,'free_samples':8678,'unknown_samples':0,
                 'sampled_points':8928,'surface_local_bounds_m':[[.05,-.12,.22],[.20,.15,.65]]}
   step=select_alternate_table_bay(
       opts,failed_goal=current,failed_measurement=blocked_meas,
       excluded_edges=excluded_edges,excluded_bays=excluded_bays,
       grid=grid,meta=meta,attempts_used=attempt,max_edge_attempts=3,
   )
   excluded_edges=step['excluded_edges'];excluded_bays=step['excluded_bays']
   if attempt<3:
    self.assertIsNotNone(step['selected'])
    self.assertNotIn(step['selected']['edge_index'],tried)
    current=step['selected']
   else:
    self.assertIsNone(step['selected'])
    self.assertEqual(step['strategy'],'exhausted')
    self.assertEqual(step['fallback_edges_remaining'],0)
  self.assertEqual(len(set(tried)),3)

  # Mid-fallback e-stop or map reset immediately aborts entry and invalidates accumulator views.
  acc=TableClearanceAccumulator(max_views=4,map_id='m1',generation=5,frame_id='map',table_id='t1')
  k=np.array([[120.,0.,160.],[0.,120.,120.],[0.,0.,1.]])
  acc.add_view(np.full((240,320),2.6),k,np.eye(4),map_id='m1',generation=5,frame_id='map',table_id='t1')
  estop_gate=verify_alignment_entry_gate(
      current,(np.full((240,320),2.6),k,np.eye(4)),
      accumulator=acc,robot_pose=table_alignment_pose(current),stop_requested=True,
  )
  self.assertFalse(estop_gate['allow_entry'])
  self.assertEqual(estop_gate['decision'],'abort_stop')
  self.assertEqual(estop_gate['event'],EVENT_TABLE_KNEE_INCONCLUSIVE)
  reset_gate=verify_alignment_entry_gate(
      current,(np.full((240,320),2.6),k,np.eye(4)),
      accumulator=acc,robot_pose=table_alignment_pose(current),
      map_id='m1',generation=6,frame_id='map',table_id='t1',
  )
  self.assertFalse(reset_gate['allow_entry'])
  self.assertEqual(reset_gate['decision'],'abort_map_changed')
  self.assertEqual(len(acc),0)
