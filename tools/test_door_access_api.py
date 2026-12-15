"""Real HTTP policy and ROS messages, against a configured TEST door publisher."""
import json,os,tempfile,threading,time,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
from http.cookies import SimpleCookie
from fastapi import FastAPI,Response
from fastapi.testclient import TestClient
from sensor_msgs.msg import JointState
import backend.auth as auth
import backend.doors as doors


class DoorAccessAPITests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
  path=Path(self.tmp.name)/'devices.json';path.write_text(json.dumps({'devices':[{
   'id':'device-a','name':'Door actuator','target_topic':'/test_door/target','feedback_topic':'/test_door/state',
   'joint_name':'opening','open_position':1.75,'password_hash':'unconfigured'}]}))
  self.closed=SimpleNamespace(snapshot=lambda _: [{'id':'closed-observed','age_s':.2,'capture_pose':{'x':0.,'y':0.,'yaw':0.},'kind':'unknown','keyframe_id':'view-1'}])
  self.mapping=SimpleNamespace(lock=threading.RLock(),suspended=False,persistence_status={'localization':'current_session'},
    slam_poses={},store=SimpleNamespace(manifest={'map_id':'map-a'}),generation=1,closed_doors=self.closed,
    memory=SimpleNamespace(lock=threading.RLock(),latest_pose=(0.,0.,0.)))
  self.node=SimpleNamespace(mapping=self.mapping,lock=threading.RLock(),stop_requested=True,motion_epoch=1,
   navigation=SimpleNamespace(active=False),current_linear_speed=0.,current_angular_speed=0.,
   create_publisher=Mock(return_value=Mock()),create_subscription=Mock(),create_timer=Mock())
  self.ros_time_ns=10_000_000_000
  self.node.get_clock=lambda:SimpleNamespace(now=lambda:SimpleNamespace(nanoseconds=self.ros_time_ns))
  self.runtime=doors.DoorRuntime(self.node,path)
  self.patch=patch('backend.doors.runtime',return_value=self.runtime);self.patch.start();self.addCleanup(self.patch.stop)
  self.key=patch('backend.auth.signing_key',return_value=b'unit-test-key');self.key.start();self.addCleanup(self.key.stop)
  app=FastAPI();app.include_router(doors.router);self.client=TestClient(app)
 def login(self,role='admin',name='operator'):
  response=Response();auth.issue_session(response,name,role)
  cookie=SimpleCookie();cookie.load(response.headers['set-cookie']);self.client.cookies.set(auth.COOKIE,cookie[auth.COOKIE].value)
 def feedback(self,position=0.,stamp_ns=None):
  self.ros_time_ns+=10_000_000
  msg=JointState(name=['opening'],position=[position])
  stamp_ns=self.ros_time_ns if stamp_ns is None else stamp_ns
  msg.header.stamp.sec=stamp_ns//1_000_000_000;msg.header.stamp.nanosec=stamp_ns%1_000_000_000
  self.runtime.feedback(self.runtime.access.devices['device-a'],msg)
 def setup_authorized(self):
  self.login();self.assertEqual(self.client.post('/api/door-access/password',json={'device_id':'device-a','password':'test-only-secret'}).status_code,200)
  self.assertEqual(self.client.post('/api/door-access/bind',json={'device_id':'device-a','observation_id':'closed-observed'}).status_code,200)
  self.feedback()
 def test_login_and_admin_are_required(self):
  self.assertEqual(self.client.get('/api/door-access').status_code,401)
  self.login('usuario')
  self.assertEqual(self.client.get('/api/door-access').status_code,200)
  self.assertEqual(self.client.post('/api/door-access/password',json={'device_id':'device-a','password':'secret'}).status_code,403)
 def test_password_form_binding_ros_command_and_position_acknowledgment(self):
  self.setup_authorized()
  result=self.client.post('/api/door-access/open',json={'device_id':'device-a','observation_id':'closed-observed','password':'test-only-secret'})
  self.assertEqual(result.status_code,202,result.text)
  self.assertEqual(self.node.create_publisher.call_args.args[1],'/test_door/target')
  self.assertAlmostEqual(self.node.create_publisher.return_value.publish.call_args.args[0].data,1.75)
  self.feedback(1.74);self.runtime.access.tick()
  state=self.client.get('/api/door-access').json();self.assertEqual(state['operations'][0]['state'],'open')
  self.assertNotIn('test-only-secret',json.dumps(state));self.assertNotIn('scrypt$',json.dumps(state))
  self.assertNotIn('test-only-secret',self.runtime.path.read_text());self.assertEqual(os.stat(self.runtime.path).st_mode&0o777,0o600)
 def test_password_errors_never_echo_input_in_http_response(self):
  self.login()
  for body in [{'device_id':'device-a','observation_id':'closed-observed','password':{'private':'do-not-echo-me'}},
               {'device_id':'device-a','observation_id':'closed-observed','password':'do-not-echo-me','extra':'bad'}]:
   response=self.client.post('/api/door-access/open',json=body)
   self.assertEqual(response.status_code,400);self.assertNotIn('do-not-echo-me',response.text)
  self.node.create_publisher.return_value.publish.assert_not_called()
 def test_motion_changed_map_and_stale_feedback_prevent_command(self):
  self.setup_authorized()
  for mode in ('motion','map','stale'):
   self.node.stop_requested=mode!='motion';self.mapping.store.manifest['map_id']='new-map' if mode=='map' else 'map-a'
   self.feedback()
   if mode=='stale':self.runtime.access.feedback['device-a']['at']-=1.
   response=self.client.post('/api/door-access/open',json={'device_id':'device-a','observation_id':'closed-observed','password':'test-only-secret'})
   self.assertEqual(response.status_code,409,response.text)
  self.node.create_publisher.return_value.publish.assert_not_called()
 def test_idle_control_lease_without_stop_does_not_allow_door_opening(self):
  self.setup_authorized();self.node.stop_requested=False
  response=self.client.post('/api/door-access/open',json={'device_id':'device-a','observation_id':'closed-observed','password':'test-only-secret'})
  self.assertEqual(response.status_code,409);self.node.create_publisher.return_value.publish.assert_not_called()
 def test_authorized_open_continues_when_original_closed_image_expires_but_stop_still_vetoes(self):
  self.setup_authorized();r=self.client.post('/api/door-access/open',json={'device_id':'device-a','observation_id':'closed-observed','password':'test-only-secret'})
  self.assertEqual(r.status_code,202)
  self.closed.snapshot=lambda _:[]
  self.feedback(.5);self.runtime.access.tick()
  self.assertEqual(self.runtime.access.snapshot('operator')['operations'][0]['state'],'opening')
  self.node.stop_requested=False;self.runtime.access.tick()
  self.assertEqual(self.runtime.access.snapshot('operator')['operations'][0]['state'],'interrupted')
 def test_old_or_replayed_source_stamp_never_refreshes_position_or_confirms_open(self):
  self.setup_authorized();old_stamp=self.ros_time_ns
  r=self.client.post('/api/door-access/open',json={'device_id':'device-a','observation_id':'closed-observed','password':'test-only-secret'})
  self.assertEqual(r.status_code,202)
  for stamp in (old_stamp-1_000_000_000,old_stamp,0,self.ros_time_ns+1_000_000_000):
   self.feedback(1.74,stamp);self.runtime.access.tick()
   self.assertEqual(self.runtime.access.snapshot('operator')['operations'][0]['state'],'opening')
   self.assertEqual(self.runtime.access.feedback['device-a']['position'],0.)
  self.feedback(1.74);self.runtime.access.tick()
  self.assertEqual(self.runtime.access.snapshot('operator')['operations'][0]['state'],'open')
 def test_source_stamp_ages_even_when_receive_time_is_recent(self):
  self.setup_authorized();self.ros_time_ns+=600_000_000
  response=self.client.post('/api/door-access/open',json={'device_id':'device-a','observation_id':'closed-observed','password':'test-only-secret'})
  self.assertEqual(response.status_code,409,response.text)
  self.node.create_publisher.return_value.publish.assert_not_called()

 def test_feedback_stays_current_when_the_gateway_executor_has_no_available_worker(self):
  import rclpy
  from rclpy.context import Context
  from rclpy.executors import SingleThreadedExecutor
  from rclpy.node import Node

  context=Context();rclpy.init(context=context)
  node=Node('door_feedback_busy_group',context=context)
  publisher=node.create_publisher(JointState,'/test_door/state',10)
  runtime=doors.DoorRuntime(node,self.runtime.path)
  blocked=threading.Event();release=threading.Event();enable_block=threading.Event()
  def occupy_default_callback():
   if enable_block.is_set():
    timer.cancel();blocked.set();release.wait(3.)
  timer=node.create_timer(.02,occupy_default_callback)
  executor=SingleThreadedExecutor(context=context)
  executor.add_node(node);thread=threading.Thread(target=executor.spin,daemon=True);thread.start()

  def publish():
   stamp=node.get_clock().now().to_msg()
   msg=JointState(name=['opening'],position=[1.75]);msg.header.stamp=stamp
   publisher.publish(msg)

  def current_feedback():
   with runtime.access.lock:return runtime.access.feedback.get('device-a',{}).copy()

  try:
   deadline=time.monotonic()+2.
   while not current_feedback() and time.monotonic()<deadline:
    publish();time.sleep(.03)
   initial=current_feedback()
   self.assertIn('source_stamp_ns',initial)
   enable_block.set();self.assertTrue(blocked.wait(1.))
   deadline=time.monotonic()+.65
   while time.monotonic()<deadline:
    publish();time.sleep(.04)
   updated=current_feedback()
   self.assertGreater(updated['source_stamp_ns'],initial['source_stamp_ns'])
   self.assertTrue(runtime.access._fresh('device-a',updated,time.monotonic()))
   time.sleep(.55)
   self.assertFalse(runtime.access._fresh('device-a',current_feedback(),time.monotonic()),
                    'A stopped source must still invalidate the actuator state')
  finally:
   release.set();executor.shutdown(timeout_sec=3.);thread.join(3.)
   runtime.close()
   node.destroy_node();rclpy.shutdown(context=context)

 def portal_snapshot(self):
  return {'frame_id':'map','sensor_age_s':.1,'persistence':{'map_id':self.mapping.store.manifest['map_id'],'localization':'current_session'},
   'semantic_memory':{'last_visit_pose':(0.,0.,0.),'last_visit_stamp':10.,'portals':[{
    'id':'portal-1','frame_id':'map','x':2.,'y':0.,'yaw':0.,'width_m':1.2,'tracking_status':'confirmed','observation_stamps':[10.]}]}}
 def setup_portal(self):
  self.mapping.snapshot=lambda _:self.portal_snapshot();self.node.navigation.frame='map';self.feedback(1.75)
  self.mapping.detection_preview={'received_at':time.monotonic()}
  current=patch('backend.agent.context.current_door_observations',return_value=[{'id':'portal-1','portal_geometry_verified':True}])
  current.start();self.addCleanup(current.stop)
 def test_no_preview_cannot_bind_an_old_portal_even_with_fresh_robot_pose(self):
  self.setup_portal();del self.mapping.detection_preview;self.login('admin')
  result=self.client.post('/api/door-access/bind-portal',json={'device_id':'device-a','portal_id':'portal-1'})
  self.assertEqual(result.status_code,409,result.text)
  self.assertIsNone(self.runtime.portal_mechanism_evidence('portal-1'))
 def test_binding_does_not_hold_stop_lock_during_slow_snapshot_and_revalidates_epoch(self):
  self.setup_portal();entered=threading.Event();proceed=threading.Event();failures=[]
  def snapshot(_):
   entered.set();proceed.wait(2);return self.portal_snapshot()
  self.mapping.snapshot=snapshot
  def bind():
   try:self.runtime.bind_portal('device-a','portal-1')
   except ValueError as exc:failures.append(str(exc))
  worker=threading.Thread(target=bind);worker.start()
  try:
   self.assertTrue(entered.wait(1))
   acquired=self.node.lock.acquire(timeout=.15)
   self.assertTrue(acquired,'snapshot must not block the stop/control lock')
   try:self.node.motion_epoch+=1
   finally:self.node.lock.release()
  finally:
   proceed.set();worker.join(3)
  self.assertFalse(worker.is_alive());self.assertTrue(failures)
  self.assertNotIn('portal-1',self.runtime.portal_bindings)
 def test_replaced_preview_or_new_map_cannot_bind_stale_geometry(self):
  self.setup_portal()
  for changed in ('preview','map_generation'):
   with self.subTest(changed=changed):
    def replace_during_projection(mapping,snapshot):
     if changed=='preview':mapping.detection_preview={'received_at':time.monotonic()}
     else:mapping.generation+=1
     return [{'id':'portal-1','portal_geometry_verified':True}]
    with patch('backend.agent.context.current_door_observations',side_effect=replace_during_projection):
     with self.assertRaises(ValueError):self.runtime.bind_portal('device-a','portal-1')
    self.assertNotIn('portal-1',self.runtime.portal_bindings)
 def test_busy_map_does_not_hold_control_lock_while_binding(self):
  self.setup_portal();ready=threading.Event();release=threading.Event();locked=threading.Event();failures=[]
  original=self.runtime._current_portal
  def hold_map():
   ready.wait(2)
   with self.mapping.lock:
    locked.set();release.wait(2)
  def resolve(portal_id):
   found=original(portal_id);ready.set();self.assertTrue(locked.wait(1));return found
  def bind():
   try:self.runtime.bind_portal('device-a','portal-1')
   except ValueError as exc:failures.append(str(exc))
  holder=threading.Thread(target=hold_map);holder.start()
  worker=threading.Thread(target=bind)
  with patch.object(self.runtime,'_current_portal',side_effect=resolve):
   worker.start()
   try:
    self.assertTrue(locked.wait(1));time.sleep(.05)
    acquired=self.node.lock.acquire(timeout=.15)
    self.assertTrue(acquired,'busy map must not prevent a stop/control update')
    if acquired:self.node.lock.release()
   finally:
    release.set();worker.join(3);holder.join(3)
  self.assertFalse(worker.is_alive());self.assertTrue(failures)
  self.assertNotIn('portal-1',self.runtime.portal_bindings)
 def test_admin_explicitly_binds_live_portal_without_granting_passage(self):
  self.setup_portal();self.login('usuario')
  body={'device_id':'device-a','portal_id':'portal-1'}
  self.assertEqual(self.client.post('/api/door-access/bind-portal',json=body).status_code,403)
  self.login('admin');self.assertEqual(self.client.post('/api/door-access/bind-portal',json=body).status_code,200)
  evidence=self.runtime.portal_mechanism_evidence('portal-1')
  self.assertEqual(evidence['device_id'],'device-a');self.assertEqual(evidence['state'],'mechanism_open')
  self.assertNotIn('traversable',evidence);self.assertNotIn('open_measured',evidence.values())
  self.node.create_publisher.return_value.publish.assert_not_called()
 def test_portal_evidence_expires_on_wrong_identity_stale_feedback_and_map_session_changes(self):
  self.setup_portal();self.login('admin')
  body={'device_id':'device-a','portal_id':'portal-1'}
  self.assertEqual(self.client.post('/api/door-access/bind-portal',json=body).status_code,200)
  self.assertIsNone(self.runtime.portal_mechanism_evidence('portal-2'))
  self.ros_time_ns+=600_000_000;self.assertIsNone(self.runtime.portal_mechanism_evidence('portal-1'))
  self.feedback(1.75);self.mapping.generation+=1;self.assertIsNone(self.runtime.portal_mechanism_evidence('portal-1'))
  self.mapping.generation-=1;self.mapping.store.manifest['map_id']='another-map'
  self.assertIsNone(self.runtime.portal_mechanism_evidence('portal-1'))

 def test_password_form_can_open_the_same_portal_used_by_navigation(self):
  self.setup_portal();self.login('admin')
  setup={'device_id':'device-a','password':'test-only-secret'}
  self.assertEqual(self.client.post('/api/door-access/password',json=setup).status_code,200)
  candidate=next(d for d in self.client.get('/api/door-access').json()['doors'] if d['id']=='portal-1')
  self.assertEqual(candidate['source'],'portal');self.assertIsNone(candidate['device_id'])
  self.assertEqual(self.client.post('/api/door-access/bind-portal',json={'device_id':'device-a','portal_id':'portal-1'}).status_code,200)
  self.feedback(0.)
  self.login('usuario')
  data={**setup,'observation_id':'portal-1'}
  self.assertEqual(self.client.post('/api/door-access/open',json={**data,'password':'invalid'}).status_code,409)
  self.node.create_publisher.return_value.publish.assert_not_called()
  self.assertEqual(self.client.post('/api/door-access/open',json=data).status_code,202)
  del self.mapping.detection_preview
  self.feedback(1.75);self.runtime.access.tick()
  self.assertEqual(self.client.get('/api/door-access').json()['operations'][0]['state'],'open')

 def test_password_form_rejects_registered_portal_after_geometry_moves(self):
  self.setup_authorized();self.setup_portal();self.runtime.bind_portal('device-a','portal-1')
  snapshot=self.portal_snapshot();snapshot['semantic_memory']['portals'][0]['x']+=.5
  self.mapping.snapshot=lambda _:snapshot
  result=self.client.post('/api/door-access/open',json={'device_id':'device-a','observation_id':'portal-1','password':'test-only-secret'})
  self.assertEqual(result.status_code,409)
  self.node.create_publisher.return_value.publish.assert_not_called()

 def test_mechanism_monitor_requires_fresh_open_feedback_without_camera_visibility(self):
  self.setup_portal()
  with patch('backend.agent.context.current_door_observations',return_value=[{'id':'portal-1'}]):
   with self.assertRaises(ValueError):
    self.runtime.bind_portal('device-a','portal-1')
  self.runtime.bind_portal('device-a','portal-1')
  proof=self.runtime.portal_mechanism_evidence('portal-1')
  del self.mapping.detection_preview
  self.assertTrue(self.runtime.mechanism_remains_open(proof))
  self.ros_time_ns+=600_000_000
  self.assertFalse(self.runtime.mechanism_remains_open(proof))
  self.feedback(0.)
  self.assertFalse(self.runtime.mechanism_remains_open(proof))
  self.ros_time_ns+=1_000_000
  self.feedback(1.75)
  self.assertTrue(self.runtime.mechanism_remains_open(proof))
  self.mapping.generation+=1
  self.assertFalse(self.runtime.mechanism_remains_open(proof))
 def test_binding_requires_stationary_current_visible_portal(self):
  self.setup_portal();self.login('admin')
  self.node.stop_requested=False
  self.assertEqual(self.client.post('/api/door-access/bind-portal',json={'device_id':'device-a','portal_id':'portal-1'}).status_code,409)
  self.node.stop_requested=True
  self.assertEqual(self.client.post('/api/door-access/bind-portal',json={'device_id':'device-a','portal_id':'portal-2'}).status_code,409)
  self.assertIsNone(self.runtime.portal_mechanism_evidence('portal-1'))

 def test_proximity_and_frustum_rejects_remote_portal_and_accepts_aligned_local_door(self):
  import math
  cfg=json.loads(self.runtime.path.read_text())
  cfg['devices'][0]['map_pose']={'x':24.0,'y':2.3}
  cfg['devices'][0]['room_label']='Sala 103 — Laboratório'
  self.runtime.path.write_text(json.dumps(cfg))
  self.runtime.close()
  self.runtime=doors.DoorRuntime(self.node,self.runtime.path)
  self.patch.stop()
  self.patch=patch('backend.doors.runtime',return_value=self.runtime);self.patch.start()
  doors.RUNTIME=self.runtime
  self.login('admin')
  self.assertEqual(self.client.post('/api/door-access/password',json={'device_id':'device-a','password':'test-only-secret'}).status_code,200)
  # Verify save_config preserved map_pose & room_label on disk
  persisted=json.loads(self.runtime.path.read_text())['devices'][0]
  self.assertEqual(persisted['map_pose'],{'x':24.0,'y':2.3})
  self.assertEqual(persisted['room_label'],'Sala 103 — Laboratório')

  # 1) Wheelchair standing at Room 102 (x=12.0, y=0.4) looking at portal-1 (x=12.0, y=2.0) -> REJECTED!
  self.setup_portal()
  self.mapping.memory.latest_pose=(12.0,0.4,math.pi/2)
  snap_far=self.portal_snapshot()
  snap_far['semantic_memory']['last_visit_pose']=(12.0,0.4,math.pi/2)
  snap_far['semantic_memory']['portals'][0].update(x=12.0,y=2.0,yaw=-math.pi/2)
  self.mapping.snapshot=lambda _:snap_far
  state_far=self.client.get('/api/door-access').json()
  dev_far=state_far['devices'][0]
  self.assertFalse(dev_far['in_range'])
  self.assertEqual(dev_far['room_label'],'Sala 103 — Laboratório')
  self.assertGreater(dev_far['distance_m'],10.0)
  bind_far=self.client.post('/api/door-access/bind-portal',json={'device_id':'device-a','portal_id':'portal-1'})
  self.assertEqual(bind_far.status_code,409)
  self.assertIn('não corresponde ao atuador',bind_far.json()['detail'].lower())
  self.assertIn('sala 103',bind_far.json()['detail'].lower())
  open_far=self.client.post('/api/door-access/open',json={'device_id':'device-a','observation_id':'portal-1','password':'test-only-secret'})
  self.assertEqual(open_far.status_code,409)
  self.assertIn('não corresponde ao atuador',open_far.json()['detail'].lower())
  self.node.create_publisher.return_value.publish.assert_not_called()

  # 1b) Even if stop_requested=False at remote Room 102, bind-portal MUST still reject with mismatch reason (never mislead user to stop at wrong door!)
  self.node.stop_requested=False
  bind_far_moving=self.client.post('/api/door-access/bind-portal',json={'device_id':'device-a','portal_id':'portal-1'})
  self.assertEqual(bind_far_moving.status_code,409)
  self.assertIn('não corresponde ao atuador',bind_far_moving.json()['detail'].lower())
  self.node.stop_requested=True

  # 2) Wheelchair near Room 103 (x=24.0, y=0.9) facing AWAY (yaw=-pi/2) toward an opposite portal -> frustum REJECTED!
  self.mapping.memory.latest_pose=(24.0,0.9,-math.pi/2)
  snap_back=self.portal_snapshot()
  snap_back['semantic_memory']['last_visit_pose']=(24.0,0.9,-math.pi/2)
  snap_back['semantic_memory']['portals'][0].update(x=24.0,y=0.0,yaw=math.pi/2)
  self.mapping.snapshot=lambda _:snap_back
  bind_back=self.client.post('/api/door-access/bind-portal',json={'device_id':'device-a','portal_id':'portal-1'})
  self.assertEqual(bind_back.status_code,409)
  self.assertIn('não está voltada',bind_back.json()['detail'].lower())

  # 3) Wheelchair at Room 103 (x=24.0, y=0.3) facing NORTH toward Room 103 door (yaw=+pi/2):
  #    - with stop_requested=False -> clear stop_latched guidance + snapshot stop_latched=False
  #    - with stop_requested=True  -> bind + open ACCEPTED!
  self.mapping.memory.latest_pose=(24.0,0.3,math.pi/2)
  snap_near=self.portal_snapshot()
  snap_near['semantic_memory']['last_visit_pose']=(24.0,0.3,math.pi/2)
  snap_near['semantic_memory']['portals'][0].update(x=24.0,y=2.1,yaw=-math.pi/2)
  self.mapping.snapshot=lambda _:snap_near
  self.node.stop_requested=False
  state_unlatched=self.client.get('/api/door-access').json()
  self.assertFalse(state_unlatched['stop_latched'])
  self.assertTrue(state_unlatched['devices'][0]['in_range'])
  bind_unlatched=self.client.post('/api/door-access/bind-portal',json={'device_id':'device-a','portal_id':'portal-1'})
  self.assertEqual(bind_unlatched.status_code,409)
  self.assertIn('stop_latched=true',bind_unlatched.json()['detail'].lower())

  self.node.stop_requested=True
  state_near=self.client.get('/api/door-access').json()
  self.assertTrue(state_near['stop_latched'])
  self.assertTrue(state_near['devices'][0]['in_range'])
  self.assertLessEqual(state_near['devices'][0]['distance_m'],2.5)
  self.assertEqual(self.client.post('/api/door-access/bind-portal',json={'device_id':'device-a','portal_id':'portal-1'}).status_code,200)
  self.feedback(0.)
  res_open=self.client.post('/api/door-access/open',json={'device_id':'device-a','observation_id':'portal-1','password':'test-only-secret'})
  self.assertEqual(res_open.status_code,202)

 def test_live_measured_jamb_is_discoverable_bindable_and_persists_across_portal_promotion(self):
  import math
  cfg=json.loads(self.runtime.path.read_text())
  cfg['devices'][0]['map_pose']={'x':24.0,'y':2.3}
  cfg['devices'][0]['room_label']='Sala 103 — Laboratório'
  self.runtime.path.write_text(json.dumps(cfg))
  self.runtime.close()
  self.runtime=doors.DoorRuntime(self.node,self.runtime.path)
  self.patch.stop()
  self.patch=patch('backend.doors.runtime',return_value=self.runtime);self.patch.start()
  doors.RUNTIME=self.runtime
  self.login('admin')
  self.assertEqual(self.client.post('/api/door-access/password',json={'device_id':'device-a','password':'test-only-secret'}).status_code,200)

  # Room 103: semantic_memory.portals is empty, ONLY live ZED jamb-c4f3618e2f06 exists in door_camera_view!
  self.node.navigation.frame='map'
  self.node.stop_requested=True
  self.mapping.memory.latest_pose=(23.8,0.3,math.pi/2)
  self.mapping.detection_preview={'received_at':time.monotonic()}
  snap_jamb={
   'frame_id':'map','sensor_age_s':.1,
   'persistence':{'map_id':self.mapping.store.manifest['map_id'],'localization':'current_session'},
   'semantic_memory':{'last_visit_pose':(23.8,0.3,math.pi/2),'last_visit_stamp':10.,'portals':[]},
  }
  self.mapping.snapshot=lambda _:snap_jamb
  cam_jamb={'valid':True,'doors':[{'id':'jamb-c4f3618e2f06','frame_id':'map','x':24.0,'y':2.25,'yaw':-math.pi/2,'width_m':1.60,'source':'rgbd_door_jamb'}],'door_candidates':[]}
  with (
   patch('backend.agent.context.current_door_observations',return_value=[]),
   patch('nara_detection_preview.door_camera_view',return_value=cam_jamb),
  ):
   state=self.client.get('/api/door-access').json()
   jamb_entries=[d for d in state['doors'] if d['id']=='jamb-c4f3618e2f06']
   self.assertEqual(len(jamb_entries),1)
   self.assertTrue(state['devices'][0]['in_range'])
   bind_res=self.client.post('/api/door-access/bind-portal',json={'device_id':'device-a','portal_id':'jamb-c4f3618e2f06'})
   self.assertEqual(bind_res.status_code,200,bind_res.text)
   self.feedback(0.)
   open_res=self.client.post('/api/door-access/open',json={'device_id':'device-a','observation_id':'jamb-c4f3618e2f06','password':'test-only-secret'})
   self.assertEqual(open_res.status_code,202,open_res.text)
   self.feedback(1.75);self.runtime.access.tick()
   self.assertEqual(self.client.get('/api/door-access').json()['operations'][0]['state'],'open')

  # After opening, jamb promotes to portal-12 at the same physical doorway -> mechanism evidence,
  # mechanism_remains_open, and portal_has_binding ALL carry over while unrelated portal-99 stays isolated!
  snap_promoted={
   'frame_id':'map','sensor_age_s':.1,
   'persistence':{'map_id':self.mapping.store.manifest['map_id'],'localization':'current_session'},
   'semantic_memory':{'last_visit_pose':(23.8,0.3,math.pi/2),'last_visit_stamp':11.,'portals':[
    {'id':'portal-12','frame_id':'map','x':24.05,'y':2.30,'yaw':-math.pi/2+0.02,'width_m':1.60,'tracking_status':'confirmed','observation_stamps':[11.]},
    {'id':'portal-99','frame_id':'map','x':12.0,'y':2.25,'yaw':-math.pi/2,'width_m':1.60,'tracking_status':'confirmed','observation_stamps':[11.]},
   ]},
  }
  self.mapping.snapshot=lambda _:snap_promoted
  with (
   patch('backend.agent.context.current_door_observations',return_value=[{'id':'portal-12','portal_geometry_verified':True},{'id':'portal-99','portal_geometry_verified':True}]),
   patch('nara_detection_preview.door_camera_view',return_value={'valid':True,'doors':[],'door_candidates':[]}),
  ):
   ev=self.runtime.portal_mechanism_evidence('portal-12')
   self.assertIsNotNone(ev)
   self.assertEqual(ev['state'],'mechanism_open')
   self.assertEqual(ev['binding_id'],'jamb-c4f3618e2f06')
   self.assertTrue(self.runtime.mechanism_remains_open(ev))
   self.assertTrue(self.runtime.portal_has_binding('portal-12',self.mapping.store.manifest['map_id'],self.mapping.generation,'map'))
   # Unrelated portal-99 must NOT inherit the Room 103 jamb binding!
   self.assertFalse(self.runtime.portal_has_binding('portal-99',self.mapping.store.manifest['map_id'],self.mapping.generation,'map'))
   self.assertIsNone(self.runtime.portal_mechanism_evidence('portal-99'))
   # Closing the actuator invalidates mechanism_remains_open immediately
   self.feedback(0.)
   self.assertFalse(self.runtime.mechanism_remains_open(ev))

 def test_bound_portal_carries_over_to_live_jamb_after_opening_without_bleeding_across_rooms(self):
  """Micro-Wave 6 (R11#05): binding portal-4 then observing live jamb-ac66a26234d3 after opening
  must symmetrically resolve portal_has_binding, portal_mechanism_evidence, and mechanism_remains_open
  (up to 0.65 m closed-leaf->open-jamb shift) without bleeding onto other rooms' jambs."""
  import math
  self.node.navigation.frame='map'
  self.node.stop_requested=True
  cfg=json.loads(self.runtime.path.read_text())
  cfg['devices'][0]['map_pose']={'x':23.54,'y':2.31}
  self.runtime.path.write_text(json.dumps(cfg))
  self.runtime.device_metadata['device-a']={'map_pose':{'x':23.54,'y':2.31}}
  self.login('admin')
  self.mapping.memory=SimpleNamespace(last_visit_pose=(23.89,0.04,math.pi/2),latest_pose=(23.89,0.04,math.pi/2),portals=[
   {'id':'portal-4','frame_id':'map','x':23.54,'y':2.31,'yaw':-math.pi/2,'width_m':1.59,'tracking_status':'confirmed','observation_stamps':[10.]},
  ])
  self.mapping.closed_doors=[]
  self.mapping.detection_preview=object()
  snap_p4={
   'frame_id':'map','sensor_age_s':.1,
   'persistence':{'map_id':self.mapping.store.manifest['map_id'],'localization':'current_session'},
   'semantic_memory':{'last_visit_pose':(23.89,0.04,math.pi/2),'last_visit_stamp':10.,'portals':list(self.mapping.memory.portals)},
  }
  self.mapping.snapshot=lambda _:snap_p4
  with (
   patch('backend.agent.context.current_door_observations',return_value=[{'id':'portal-4','portal_geometry_verified':True}]),
   patch('nara_detection_preview.door_camera_view',return_value={'valid':True,'doors':[],'door_candidates':[]}),
  ):
   self.assertEqual(self.client.post('/api/door-access/bind-portal',json={'device_id':'device-a','portal_id':'portal-4'}).status_code,200)
  self.feedback(1.75)
  cam_jambs={
   'valid':True,
   'doors':[
    {'id':'jamb-ac66a26234d3','frame_id':'map','x':23.59,'y':1.90,'yaw':-math.pi/2+0.05,'width_m':1.59,'state':'open_confirmed','source':'opencv_rgbd_edges'},
    {'id':'jamb-room106-other','frame_id':'map','x':23.58,'y':-1.93,'yaw':math.pi/2,'width_m':0.71,'state':'closed_hypothesis','source':'opencv_rgbd_edges'},
   ],
   'door_candidates':[],
  }
  # Case A: portal-4 NOT in verified (only jamb-ac66a26234d3 live in _current_portals)
  with (
   patch('backend.agent.context.current_door_observations',return_value=[{'id':'jamb-ac66a26234d3','portal_geometry_verified':False}]),
   patch('nara_detection_preview.door_camera_view',return_value=cam_jambs),
  ):
   self.assertTrue(self.runtime.portal_has_binding('jamb-ac66a26234d3',self.mapping.store.manifest['map_id'],self.mapping.generation,'map'))
   ev=self.runtime.portal_mechanism_evidence('jamb-ac66a26234d3')
   self.assertIsNotNone(ev)
   self.assertEqual(ev['state'],'mechanism_open')
   self.assertEqual(ev['binding_id'],'portal-4')
   self.assertTrue(self.runtime.mechanism_remains_open(ev))
   self.assertFalse(self.runtime.portal_has_binding('jamb-room106-other',self.mapping.store.manifest['map_id'],self.mapping.generation,'map'))
   self.assertIsNone(self.runtime.portal_mechanism_evidence('jamb-room106-other'))
  # Case B: portal-4 IS in verified (so _current_portals deduplicates jamb-ac66a26234d3)
  with (
   patch('backend.agent.context.current_door_observations',return_value=[{'id':'portal-4','portal_geometry_verified':True}]),
   patch('nara_detection_preview.door_camera_view',return_value=cam_jambs),
  ):
   ev_dedup=self.runtime.portal_mechanism_evidence('jamb-ac66a26234d3')
   self.assertIsNotNone(ev_dedup)
   self.assertEqual(ev_dedup['state'],'mechanism_open')
   self.assertEqual(ev_dedup['binding_id'],'portal-4')
   self.assertTrue(self.runtime.mechanism_remains_open(ev_dedup))
  self.feedback(0.)
  self.assertFalse(self.runtime.mechanism_remains_open(ev))

 def test_current_door_observations_with_bound_open_portal_has_zero_recursion(self):
  """Round 13 (#402/#403) regression: invoking REAL current_door_observations() ->
  confirm_real_sensor_opening() -> DoorRuntime.portal_mechanism_evidence() on a bound open
  portal-4 must NEVER recurse into current_door_observations() (zero RecursionError) and
  must promote to open_measured once 3-sensor physical clearance passes."""
  import math
  from backend.agent.context import current_door_observations
  self.node.navigation.frame='map'
  self.node.stop_requested=True
  self.node.motion_epoch=7
  self.node.last_decision={}
  self.node.last_chat_activity_at=None
  self.node.chat_in_flight=False
  self.node.door_access_runtime=self.runtime
  cfg=json.loads(self.runtime.path.read_text())
  cfg['devices'][0]['map_pose']={'x':23.86,'y':2.20}
  self.runtime.path.write_text(json.dumps(cfg))
  self.runtime.device_metadata['device-a']={'map_pose':{'x':23.86,'y':2.20}}
  self.login('admin')
  portal4={
   'id':'portal-4','frame_id':'map','x':23.86,'y':2.20,'yaw':-math.pi/2,
   'width_m':1.61,'tracking_status':'confirmed','observation_stamps':[10.],
  }
  self.mapping.node=self.node
  self.mapping.memory=SimpleNamespace(last_visit_pose=(23.86,0.29,math.pi/2),latest_pose=(23.86,0.29,math.pi/2),portals=[portal4])
  self.mapping.closed_doors=SimpleNamespace(snapshot=lambda _p=None:[])
  self.mapping.detection_preview={'received_at':time.monotonic()}
  self.mapping.slam_poses={}
  self.mapping.packet=None
  snap={
   'frame_id':'map','sensor_age_s':.1,
   'persistence':{'map_id':self.mapping.store.manifest['map_id'],'localization':'current_session'},
   'semantic_memory':{'last_visit_pose':(23.86,0.29,math.pi/2),'last_visit_stamp':10.,'portals':[portal4]},
   'door_opening_evidence':{'portal-4':{'status':'open_confirmed','blocking_surface_measured':False}},
  }
  self.mapping.snapshot=lambda _:snap
  cam_p4={
   'valid':True,
   'doors':[{
    'id':'portal-4','frame_id':'map','x':23.86,'y':2.20,'yaw':-math.pi/2,'width_m':1.61,
    'state':'open_confirmed','opening_status':'open_confirmed','source':'opencv_rgbd_edges',
    'blocking_surface_measured':False,'bbox':[0.3,0.3,0.6,0.8],
   }],
   'door_candidates':[],
  }
  with (
   patch('backend.agent.context.current_door_observations',return_value=[{'id':'portal-4','portal_geometry_verified':True}]),
   patch('nara_detection_preview.door_camera_view',return_value=cam_p4),
  ):
   self.assertEqual(self.client.post('/api/door-access/bind-portal',json={'device_id':'device-a','portal_id':'portal-4'}).status_code,200)
  self.feedback(1.75)
  # Now call REAL unpatched current_door_observations() + GET /api/door-access (which calls _current_portals -> current_door_observations)!
  with (
   patch('nara_detection_preview.door_camera_view',return_value=cam_p4),
   patch('nara_detection_preview.portal_jambs_match_depth',return_value=True),
   patch('backend.agent.context._has_overlapping_closed_or_glass_cue',return_value=(False,None)),
   patch('backend.agent.context._fresh_frontal_vlm_verdict',return_value={'status':'open_passage','ts':time.monotonic()}),
   patch('backend.agent.context._fresh_registered_packet',return_value=object()),
   patch('backend.agent.context.measure_rgbd_aperture',return_value={'clear':True,'intervals_m':[(-0.65,0.65)],'source':'rgbd_aperture'}),
  ):
   obs=current_door_observations(self.mapping,snap)
   self.assertEqual(len(obs),1)
   self.assertEqual(obs[0]['id'],'portal-4')
   self.assertEqual(obs[0]['state'],'open_measured')
   self.assertTrue(obs[0]['opening_confirmed'])
   # Also verify GET /api/door-access does not recurse when portal-4 is bound & open!
   api_res=self.client.get('/api/door-access')
   self.assertEqual(api_res.status_code,200)


if __name__=='__main__':unittest.main()
