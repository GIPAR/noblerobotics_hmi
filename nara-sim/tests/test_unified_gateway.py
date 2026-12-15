import sys,unittest,time,threading,json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'core'))
from safety_bridge import SafetyNavigationBridge
from geometry_msgs.msg import Twist
from std_msgs.msg import String
from nara_orchestration import TracedStateGraph,REGISTRY
from langgraph.graph import END
from nara_exploration import ExplorationService

class SafetyBridgeTests(unittest.TestCase):
 def test_releasing_control_does_not_bypass_deployed_arm_at_final_writer(self):
  from core.manual_pull import ArmEnvelopeInterlock
  node=self.make();node.arm_interlock=ArmEnvelopeInterlock(required=True)
  node.arm_interlock.observe(node.arm_interlock.names,[-1.57,-1.57,0.,0.])
  SafetyNavigationBridge.tick(node)
  self.assertEqual(node.final.publish.call_args.args[0].linear.x,0.)
  self.assertEqual(node.status.publish.call_args.args[0].data,'arm_deployed')
  SafetyNavigationBridge.on_lease(node,String(data=json.dumps({'epoch':4,'enabled':True})))
  command=Twist();command.linear.x=.1;SafetyNavigationBridge.on_raw(node,command);SafetyNavigationBridge.on_safe(node,command)
  SafetyNavigationBridge.tick(node)
  self.assertEqual(node.final.publish.call_args.args[0].linear.x,0.)
  node.arm_interlock.observe(node.arm_interlock.names,[0.,0.,-1.57,0.])
  SafetyNavigationBridge.tick(node)
  self.assertEqual(node.final.publish.call_args.args[0].linear.x,.1)
 def make(self):
  now=time.monotonic();command=Twist();command.linear.x=.1
  return SimpleNamespace(estop=False,lease=now,safe_time=now,raw_time=now,epoch=2,revoked_epoch=1,command=command,
                         scans={'front':now,'rear':now},points={'front':[],'rear':[]},final=Mock(),status=Mock())
 def test_stale_lease_stops_until_fresh_commands_and_stable_health(self):
  node=self.make();node.lease=0;SafetyNavigationBridge.tick(node)
  self.assertEqual(node.final.publish.call_args.args[0].linear.x,0);self.assertTrue(node.watchdog_paused)
  SafetyNavigationBridge.tick(node)
  self.assertEqual(node.status.publish.call_args.args[0].data,'gateway_watchdog')
  start=time.monotonic()
  for elapsed in (0,.1,.6):
   with patch('safety_bridge.time.monotonic',return_value=start+elapsed):
    SafetyNavigationBridge.on_lease(node,String(data=json.dumps({'epoch':2,'enabled':True})))
    command=Twist();command.linear.x=.1;SafetyNavigationBridge.on_safe(node,command)
    SafetyNavigationBridge.on_raw(node,command)
    node.scans={'front':start+elapsed,'rear':start+elapsed}
    SafetyNavigationBridge.tick(node)
    self.assertEqual(node.final.publish.call_args.args[0].linear.x,0 if elapsed<.5 else .1)
 def test_sensor_and_safe_command_expiry_stop(self):
  for field in ['safe_time','scans']:
   node=self.make()
   if field=='scans':node.scans['front']=0
   else:node.safe_time=0
   SafetyNavigationBridge.tick(node);self.assertEqual(node.final.publish.call_args.args[0].linear.x,0)
 def test_stop_immediate_and_old_lease_rejected(self):
  node=self.make();SafetyNavigationBridge.on_lease(node,String(data=json.dumps({'epoch':3,'enabled':False})))
  self.assertEqual(node.final.publish.call_args.args[0].linear.x,0)
  SafetyNavigationBridge.on_lease(node,String(data=json.dumps({'epoch':2,'enabled':True})));self.assertTrue(node.estop)
  SafetyNavigationBridge.on_lease(node,String(data=json.dumps({'epoch':3,'enabled':True})));self.assertTrue(node.estop)
  SafetyNavigationBridge.tick(node);self.assertEqual(node.final.publish.call_args.args[0].linear.x,0)
 def test_final_writer_rechecks_slow_reverse_and_rear_sensor(self):
  node=self.make();node.command.linear.x=-.23;node.points['front']=[[1.02,0.]]
  SafetyNavigationBridge.tick(node)
  self.assertEqual(node.final.publish.call_args.args[0].linear.x,-.08)
  node.points['rear']=[[-.25,0.]];SafetyNavigationBridge.tick(node)
  self.assertEqual(node.final.publish.call_args.args[0].linear.x,0.)
  node.points['rear']=[];node.scans['rear']=0.;SafetyNavigationBridge.tick(node)
  self.assertEqual(node.final.publish.call_args.args[0].linear.x,0.)
 def test_obstacle_veto(self):
  node=self.make();node.points['front']=[[1.,0.]];SafetyNavigationBridge.tick(node)
  self.assertEqual(node.final.publish.call_args.args[0].linear.x,0)
 def test_smoother_republishing_cannot_hide_a_stale_controller_command(self):
  node=self.make();node.raw_time=0.
  command=Twist();command.linear.x=.1
  SafetyNavigationBridge.on_safe(node,command);SafetyNavigationBridge.tick(node)
  self.assertEqual(node.final.publish.call_args.args[0].linear.x,0.)
  self.assertEqual(node.status.publish.call_args.args[0].data,'raw_command_watchdog')
  # Fresh raw authority alone must not revive a queued smoothed command.
  SafetyNavigationBridge.on_raw(node,command);SafetyNavigationBridge.tick(node)
  self.assertEqual(node.final.publish.call_args.args[0].linear.x,0.)
  SafetyNavigationBridge.on_safe(node,command);SafetyNavigationBridge.tick(node)
  self.assertEqual(node.final.publish.call_args.args[0].linear.x,.1)
 def test_nonfinite_or_stopped_raw_cannot_refresh_motion_authority(self):
  node=self.make();node.raw_time=0.
  command=Twist();command.angular.z=float('nan')
  SafetyNavigationBridge.on_raw(node,command);self.assertEqual(node.raw_time,0.)
  command.angular.z=.2;node.estop=True
  SafetyNavigationBridge.on_raw(node,command);self.assertEqual(node.raw_time,0.)
 def test_zero_source_command_cannot_be_replaced_by_smoother_deceleration_tail(self):
  node=self.make();SafetyNavigationBridge.on_raw(node,Twist())
  tail=Twist();tail.linear.x=.05
  SafetyNavigationBridge.on_safe(node,tail);SafetyNavigationBridge.tick(node)
  self.assertEqual(node.final.publish.call_args.args[0].linear.x,0.)
  SafetyNavigationBridge.on_raw(node,tail)
  SafetyNavigationBridge.on_safe(node,tail);SafetyNavigationBridge.tick(node)
  self.assertEqual(node.final.publish.call_args.args[0].linear.x,.05)
 def test_horizon_limited_speed_is_rechecked_and_the_final_writer_uses_the_reduced_command(self):
  from nara_safety import swept_collision
  node=self.make();node.command.linear.x=.3;node.points['front']=[[1.4,0.]]
  assert swept_collision(node.points['front'],.3,0.)
  SafetyNavigationBridge.tick(node)
  result=node.final.publish.call_args.args[0]
  self.assertGreater(result.linear.x,0.);self.assertLess(result.linear.x,.3)
  self.assertFalse(swept_collision(node.points['front'],result.linear.x,result.angular.z))

class GraphTests(unittest.TestCase):
 def test_real_perception_graph_compiles(self):
  from nara_rgbd_mapping import MappingService
  service=MappingService.__new__(MappingService)
  compiled=service._build_perception_graph()
  self.assertIsNotNone(compiled)
  graph=next(g for g in REGISTRY.snapshot()['graphs'] if g['name']=='perception')
  self.assertTrue(any(e['target']=='SynthesizePlace' and e['conditional'] for e in graph['topology']['edges']))

 def test_only_executed_nodes_emit_events(self):
  graph=TracedStateGraph(dict,'test_real_execution');graph.add_node('entry',lambda s:{**s,'checked':True})
  graph.add_node('unused',lambda s:s);graph.set_entry_point('entry');graph.add_edge('entry',END);graph.add_edge('unused',END)
  compiled=graph.compile();compiled.invoke({'sensor':'fresh'});events=[e for e in REGISTRY.snapshot()['events'] if e['graph']=='test_real_execution']
  self.assertEqual({e['node'] for e in events},{'entry'});self.assertEqual(events[-1]['detail']['checked'],True)
 def test_stop_between_guard_and_dispatch_cannot_send(self):
  service=ExplorationService.__new__(ExplorationService)
  service.node=SimpleNamespace(lock=threading.RLock(),motion_epoch=4,stop_requested=True,navigation=Mock())
  result=service._dispatch_nav2({'epoch':3,'event':threading.Event(),'goal':{'x':1,'y':0,'yaw':0},'accepted':False})
  self.assertFalse(result['accepted']);service.node.navigation.send.assert_not_called()
 def test_exploration_queries_route_and_does_not_dispatch_unreachable_view(self):
  service=ExplorationService.__new__(ExplorationService)
  service.node=SimpleNamespace(lock=threading.RLock(),motion_epoch=3,stop_requested=False,navigation=Mock())
  service.node.navigation.path_cost.return_value=(None,'No feasible path')
  state={'epoch':3,'event':threading.Event(),'goal':{'x':1.,'y':0.,'yaw':0.},'accepted':False}
  result=service._dispatch_nav2(state)
  self.assertFalse(result['accepted']);service.node.navigation.send.assert_not_called()
  service.node.navigation.path_cost.assert_called_once_with(1.,0.,0.,expected_epoch=3,timeout=2.5)
 def test_stop_while_querying_an_exploration_route_invalidates_its_dispatch(self):
  service=ExplorationService.__new__(ExplorationService)
  node=SimpleNamespace(lock=threading.RLock(),motion_epoch=3,stop_requested=False,navigation=Mock());service.node=node
  def stop(*args,**kwargs):node.stop_requested=True;node.motion_epoch+=1;return 2.,'Route exists'
  node.navigation.path_cost.side_effect=stop
  result=service._dispatch_nav2({'epoch':3,'event':threading.Event(),'goal':{'x':1.,'y':0.,'yaw':0.},'accepted':False})
  self.assertFalse(result['accepted']);node.navigation.send.assert_not_called()

 def test_orchestration_redacts_chat_and_secret_fields(self):
  REGISTRY.record(
      'commands', 'parse_intent', 'completed', 'exec-redact-1',
      {
          'user_input': 'minha senha secreta 1234',
          'final_reply': 'resposta confidencial',
          'password': 'secret-password',
          'consent_token': 'tok-123456',
          'image_b64': 'AAAA',
          'safety_approved': True,
      },
      0.012,
  )
  event = REGISTRY.snapshot()['events'][-1]
  detail = event['detail']
  self.assertEqual(detail.get('safety_approved'), True)
  for forbidden in ('user_input', 'final_reply', 'password', 'consent_token', 'image_b64'):
   self.assertNotIn(forbidden, detail)


class AuthAndGatewayHardeningTests(unittest.TestCase):
 def test_concurrent_signing_key_generation_is_atomic_and_never_empty(self):
  import tempfile, os
  import backend.auth as auth
  with tempfile.TemporaryDirectory() as tmp:
   tmp_path = Path(tmp)
   # Also seed a corrupt 0-byte leftover to prove atomic self-healing.
   (tmp_path / '.session-key').write_bytes(b'')
   results = []
   barrier = threading.Barrier(12)
   def worker():
    barrier.wait()
    results.append(auth.signing_key())
   with patch.object(auth, 'DATA_ROOT', tmp_path), patch.dict(os.environ, {}, clear=False):
    os.environ.pop('NARA_HMI_SESSION_KEY', None)
    threads = [threading.Thread(target=worker) for _ in range(12)]
    for t in threads: t.start()
    for t in threads: t.join(timeout=5)
   self.assertEqual(len(results), 12)
   self.assertEqual(len(set(results)), 1)
   self.assertGreaterEqual(len(results[0]), 64)
   self.assertEqual(os.stat(tmp_path / '.session-key').st_mode & 0o777, 0o600)

 def test_logout_revokes_cookie_and_login_rate_limits_bruteforce(self):
  import os
  from fastapi.testclient import TestClient
  import backend.auth as auth
  import backend.people as people
  import nara_web_server as web
  auth.clear_revocations()
  people.reset_login_rate_limits()
  with patch.dict(os.environ, {'NARA_HMI_PASSWORD': 'strong-deploy-pass', 'NARA_HMI_ADMIN_PASSWORD': 'strong-admin-pass'}), \
       patch('backend.auth.signing_key', return_value=b'a' * 64), \
       TestClient(web.app) as client, \
       TestClient(web.app, client=('127.0.0.1', 50000)) as loopback_client:
   # Unauthenticated operational/control endpoints blocked when NARA_HMI_PASSWORD is set.
   self.assertEqual(client.get('/api/state').status_code, 401)
   self.assertEqual(client.get('/api/cognitive/explain').status_code, 401)
   self.assertEqual(client.get('/api/orchestration').status_code, 401)
   self.assertEqual(client.post('/api/control/resume').status_code, 401)
   self.assertEqual(client.post('/api/motion', json={'motion_epoch': 0, 'linear': 0.1, 'angular': 0.0}).status_code, 401)
   # Non-loopback unauthenticated /api/explore/stop blocked (401); cross-origin loopback blocked (403);
   # explicit loopback non-browser CLI stop (no Origin) remains accessible (200) for run_unified.sh.
   self.assertEqual(client.post('/api/explore/stop').status_code, 401)
   self.assertEqual(loopback_client.post('/api/explore/stop', headers={'Origin': 'https://evil.example'}).status_code, 403)
   self.assertEqual(loopback_client.post('/api/explore/stop').status_code, 200)

   # Distinct admin vs user passwords + logout revocation.
   self.assertFalse(client.post('/api/login-form', data={'username': 'gipar', 'password': 'strong-deploy-pass'}).json()['sucesso'])
   login_res = client.post('/api/login-form', data={'username': 'user', 'password': 'strong-deploy-pass'})
   self.assertTrue(login_res.json()['sucesso'])
   saved_cookie = client.cookies.get(auth.COOKIE)
   self.assertEqual(client.get('/api/state').status_code, 200)
   self.assertEqual(client.get('/api/cognitive/explain').status_code, 200)
   # Non-admin user blocked from admin-only simulation reset.
   self.assertEqual(client.post('/api/simulation/reset').status_code, 403)
   # Cross-origin mutation rejected.
   self.assertEqual(
       client.post('/api/control/resume', headers={'Origin': 'https://evil.example'}).status_code,
       403,
   )
   # Logout immediately revokes the saved cookie even if replayed.
   self.assertEqual(client.post('/api/logout').status_code, 200)
   client.cookies.set(auth.COOKIE, saved_cookie)
   self.assertEqual(client.get('/api/state').status_code, 401)

   # Brute-force rate limit triggers HTTP 429 after 5 failed attempts.
   for _ in range(5):
    r = client.post('/api/login-form', data={'username': 'user', 'password': 'wrong'})
    self.assertEqual(r.status_code, 200)
    self.assertFalse(r.json()['sucesso'])
   blocked = client.post('/api/login-form', data={'username': 'user', 'password': 'strong-deploy-pass'})
   self.assertEqual(blocked.status_code, 429)
  people.reset_login_rate_limits()
  auth.clear_revocations()

 def test_door_stationary_check_fails_closed_on_nan_and_node_rejects_nan_odom(self):
  from backend.doors import _base_stationary_for_door
  from nara_agent_node import NaraRosNode
  self.assertFalse(_base_stationary_for_door(SimpleNamespace(current_linear_speed=float('nan'), current_angular_speed=0.0)))
  self.assertFalse(_base_stationary_for_door(SimpleNamespace(current_linear_speed=0.0, current_angular_speed=float('nan'))))
  self.assertTrue(_base_stationary_for_door(SimpleNamespace(current_linear_speed=0.0, current_angular_speed=0.0)))

  # NaraRosNode.odom_callback must ignore NaN pose and zero quaternion.
  node = SimpleNamespace(
      lock=threading.RLock(), odom_received=0.0, current_x=1.0, current_y=2.0, current_yaw=0.5,
      current_linear_speed=0.0, current_angular_speed=0.0, last_recorded_pos=(1.0, 2.0),
      trajectory_points=[], _last_odom_stamp_ns=None,
  )
  bad_odom = SimpleNamespace(
      header=SimpleNamespace(stamp=SimpleNamespace(sec=10, nanosec=0)),
      pose=SimpleNamespace(pose=SimpleNamespace(
          position=SimpleNamespace(x=float('nan'), y=0.0, z=0.0),
          orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
      )),
      twist=SimpleNamespace(twist=SimpleNamespace(
          linear=SimpleNamespace(x=0.0), angular=SimpleNamespace(z=0.0),
      )),
  )
  NaraRosNode.odom_callback(node, bad_odom)
  self.assertEqual(node.odom_received, 0.0)
  self.assertEqual(node.current_x, 1.0)
  zero_q = SimpleNamespace(
      header=SimpleNamespace(stamp=SimpleNamespace(sec=11, nanosec=0)),
      pose=SimpleNamespace(pose=SimpleNamespace(
          position=SimpleNamespace(x=3.0, y=4.0, z=0.0),
          orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=0.0),
      )),
      twist=SimpleNamespace(twist=SimpleNamespace(
          linear=SimpleNamespace(x=0.0), angular=SimpleNamespace(z=0.0),
      )),
  )
  NaraRosNode.odom_callback(node, zero_q)
  self.assertEqual(node.odom_received, 0.0)
  self.assertEqual(node.current_x, 1.0)


class GatewaySurfaceAndExplainTests(unittest.TestCase):
 def _make_mapping_service(self, *, map_id='map-c02-test-01', with_patch=True):
  import numpy as np
  from types import MethodType
  from nara_mapping import RGBDMap
  from nara_rgbd_mapping import MappingService
  from nara_semantic_memory import SemanticMemory
  from nara_surface_mesh import SurfaceMesh

  service = MappingService.__new__(MappingService)
  service.lock = threading.RLock()
  service.generation = 1
  service.surface = SurfaceMesh(stride=4)
  service.slam_poses = {1: {'x': 0.0, 'y': 0.0, 'yaw': 0.0}}
  service.persistence_status = {'map_id': map_id, 'localization': 'current_session'}
  service.map = RGBDMap()
  service.memory = SemanticMemory()
  service.status = {}
  service.closed_doors = SimpleNamespace(snapshot=lambda _poses: [])
  service.surface_snapshot = MethodType(MappingService.surface_snapshot, service)

  if with_patch:
   rgb = np.full((48, 64, 3), 120, dtype=np.uint8)
   rgb[:, :, 0] = 48
   rgb[:, :, 1] = 176
   rgb[:, :, 2] = 144
   depth = np.ones((48, 64), dtype=np.float32) * 1.5
   k = np.array([[100.0, 0.0, 32.0], [0.0, 100.0, 24.0], [0.0, 0.0, 1.0]])
   tf = np.eye(4)
   anchor = {'id': 1, 'pose': {'x': 0.0, 'y': 0.0, 'yaw': 0.0}}
   self.assertTrue(service.surface.add(rgb, depth, k, tf, 'map', 10.0, anchor))
   service.memory.regions = [
       {'id': 'region-1', 'name': 'Corredor', 'x': 0.5, 'y': 0.0, 'frame_id': 'map', 'keyframe_ids': ['kf-1']}
   ]
   service.map.objects = [
       {
           'id': 'object-1', 'label': 'Mesa', 'x': 1.2, 'y': 0.3, 'z': 0.4,
           'frame_id': 'map', 'semantic_status': 'multi_view_supported',
           'independent_evidence_ids': ['kf-1', 'kf-2'],
           'instance_evidence': [{'bounds_3d': [[0.8, 0.0, 0.0], [1.6, 0.6, 0.78]], 'points': [[1.2, 0.3, 0.78]]}],
       }
   ]
  return service

 def test_surface_json_gzip_compression_and_minimum_size_threshold(self):
  from fastapi.testclient import TestClient
  import nara_web_server as web

  service = self._make_mapping_service()
  node = SimpleNamespace(mapping=service)
  with web._SURFACE_JSON_CACHE_LOCK:
   web._SURFACE_JSON_CACHE.clear()

  with patch.dict(web.SHARED_STATE, {'ros_node': node, 'agent_system': None}), \
       TestClient(web.app) as client:
   # Large surface.json payload (> 1024 B) compresses cleanly with gzip.
   raw_resp = client.get('/api/mapping/surface.json', headers={'Accept-Encoding': 'identity'})
   self.assertEqual(raw_resp.status_code, 200)
   self.assertNotIn('content-encoding', raw_resp.headers)
   self.assertGreater(len(raw_resp.content), 1024)

   gz_resp = client.get('/api/mapping/surface.json', headers={'Accept-Encoding': 'gzip'})
   self.assertEqual(gz_resp.status_code, 200)
   self.assertEqual(gz_resp.headers.get('content-encoding'), 'gzip')
   vary_tokens = [tok.strip().lower() for tok in gz_resp.headers.get('vary', '').split(',') if tok.strip()]
   self.assertEqual(vary_tokens.count('accept-encoding'), 1)
   wire_len = int(gz_resp.headers['content-length'])
   self.assertLess(wire_len, len(raw_resp.content))
   self.assertEqual(gz_resp.json(), raw_resp.json())

  # Small payload (< 1024 B) stays uncompressed under GZipMiddleware(minimum_size=1024).
  with patch.dict(web.SHARED_STATE, {'ros_node': None, 'agent_system': None}), \
       TestClient(web.app) as client:
   small_resp = client.get('/api/state', headers={'Accept-Encoding': 'gzip'})
   self.assertEqual(small_resp.status_code, 200)
   self.assertLess(len(small_resp.content), 1024)
   self.assertNotIn('content-encoding', small_resp.headers)

 def test_surface_json_etag_304_invalidation_and_avoids_redundant_serialization(self):
  import numpy as np
  from fastapi.testclient import TestClient
  import nara_web_server as web

  service = self._make_mapping_service(map_id='map-etag-suite')
  node = SimpleNamespace(mapping=service)
  with web._SURFACE_JSON_CACHE_LOCK:
   web._SURFACE_JSON_CACHE.clear()

  with patch.dict(web.SHARED_STATE, {'ros_node': node, 'agent_system': None}), \
       TestClient(web.app) as client:
   r1 = client.get('/api/mapping/surface.json?annotations=true')
   self.assertEqual(r1.status_code, 200)
   etag1 = r1.headers.get('etag')
   self.assertIsNotNone(etag1)
   self.assertTrue(etag1.startswith('"') and etag1.endswith('"'))
   self.assertIn('no-cache', r1.headers.get('cache-control', ''))
   self.assertEqual(len(r1.json()['annotations']), 2)

   # Spy on json.dumps: unchanged 304 poll must NEVER serialize vertex/triangle arrays.
   real_dumps = web.json.dumps
   serialized_mesh_calls = []

   def spy_dumps(obj, *args, **kwargs):
    if isinstance(obj, dict) and 'vertices' in obj and 'triangles' in obj:
     serialized_mesh_calls.append(True)
    return real_dumps(obj, *args, **kwargs)

   with patch.object(web.json, 'dumps', side_effect=spy_dumps):
    r_304 = client.get('/api/mapping/surface.json?annotations=true', headers={'If-None-Match': etag1})
    self.assertEqual(r_304.status_code, 304)
    self.assertEqual(r_304.content, b'')
    self.assertEqual(r_304.headers.get('etag'), etag1)
    self.assertEqual(serialized_mesh_calls, [])

    # Weak ETag and multi-ETag header also return 304 Not Modified without serializing mesh.
    r_weak = client.get('/api/mapping/surface.json?annotations=true', headers={'If-None-Match': f'W/{etag1}'})
    self.assertEqual(r_weak.status_code, 304)
    r_multi = client.get('/api/mapping/surface.json?annotations=true', headers={'If-None-Match': f'"other-1", {etag1}'})
    self.assertEqual(r_multi.status_code, 304)
    r_since = client.get(f'/api/mapping/surface.json?annotations=true&since={etag1.strip(chr(34))}')
    self.assertEqual(r_since.status_code, 304)
    # Second full GET without If-None-Match serves cached serialized bytes without re-running json.dumps.
    r_cached = client.get('/api/mapping/surface.json?annotations=true')
    self.assertEqual(r_cached.status_code, 200)
    self.assertEqual(r_cached.headers.get('etag'), etag1)
    self.assertEqual(serialized_mesh_calls, [])

   # annotations=False produces a distinct ETag from annotations=True.
   r_no_ann = client.get('/api/mapping/surface.json?annotations=false', headers={'If-None-Match': etag1})
   self.assertEqual(r_no_ann.status_code, 200)
   self.assertNotEqual(r_no_ann.headers.get('etag'), etag1)

   # (1) Annotation mutation alone invalidates the annotations=true ETag.
   service.map.objects[0]['label'] = 'Mesa revisada'
   service.map.objects[0]['semantic_status'] = 'human_confirmed'
   r_ann_changed = client.get('/api/mapping/surface.json?annotations=true', headers={'If-None-Match': etag1})
   self.assertEqual(r_ann_changed.status_code, 200)
   etag2 = r_ann_changed.headers.get('etag')
   self.assertNotEqual(etag2, etag1)
   self.assertTrue(any(a.get('label') == 'Mesa revisada' for a in r_ann_changed.json()['annotations']))

   # (2) SLAM loop-closure pose change invalidates ETag without a new camera patch.
   service.slam_poses[1] = {'x': 0.5, 'y': -0.25, 'yaw': 0.1}
   r_slam = client.get('/api/mapping/surface.json?annotations=true', headers={'If-None-Match': etag2})
   self.assertEqual(r_slam.status_code, 200)
   etag3 = r_slam.headers.get('etag')
   self.assertNotEqual(etag3, etag2)

   # (3) Adding a new RGB-D patch invalidates ETag.
   rgb2 = np.full((48, 64, 3), 200, dtype=np.uint8)
   depth2 = np.ones((48, 64), dtype=np.float32) * 1.8
   k = np.array([[100.0, 0.0, 32.0], [0.0, 100.0, 24.0], [0.0, 0.0, 1.0]])
   tf2 = np.eye(4); tf2[0, 3] = 1.5
   self.assertTrue(service.surface.add(rgb2, depth2, k, tf2, 'map', 12.0, None))
   r_patch = client.get('/api/mapping/surface.json?annotations=true', headers={'If-None-Match': etag3})
   self.assertEqual(r_patch.status_code, 200)
   self.assertNotEqual(r_patch.headers.get('etag'), etag3)
   self.assertEqual(r_patch.json()['patches'], 2)

   # (4) Map reset mid-read returns 409 Conflict.
   with patch.object(service, 'surface_snapshot', return_value=None):
    r_conflict = client.get('/api/mapping/surface.json?annotations=true')
    self.assertEqual(r_conflict.status_code, 409)

 def test_surface_ply_endpoint_triangulated_export_modes_and_fallbacks(self):
  import os
  from fastapi.testclient import TestClient
  import backend.auth as auth
  import nara_web_server as web

  service = self._make_mapping_service(map_id='session-ply-99')
  service.slam_poses[1] = {'x': 1.0, 'y': 0.0, 'yaw': 0.0}
  node = SimpleNamespace(mapping=service)

  with patch.dict(web.SHARED_STATE, {'ros_node': node, 'agent_system': None}), \
       TestClient(web.app) as client:
   # Standard triangulated ASCII PLY download with gzip compression over wire.
   resp = client.get('/api/mapping/surface.ply', headers={'Accept-Encoding': 'gzip'})
   self.assertEqual(resp.status_code, 200)
   self.assertTrue(resp.headers.get('content-type', '').startswith('text/plain'))
   self.assertIn('attachment;', resp.headers.get('content-disposition', ''))
   self.assertIn('session-ply-', resp.headers.get('content-disposition', ''))
   self.assertTrue(resp.headers.get('content-disposition', '').endswith('.ply"'))
   self.assertEqual(resp.headers.get('content-encoding'), 'gzip')

   lines = resp.text.strip().splitlines()
   self.assertEqual(lines[0], 'ply')
   self.assertEqual(lines[1], 'format ascii 1.0')
   self.assertIn('comment color_mode rgb', lines)
   self.assertIn('property list uchar int vertex_indices', lines)
   v_line = next(line for line in lines if line.startswith('element vertex '))
   f_line = next(line for line in lines if line.startswith('element face '))
   n_verts = int(v_line.split()[-1])
   n_faces = int(f_line.split()[-1])
   self.assertGreater(n_verts, 0)
   self.assertGreater(n_faces, 0)
   header_end = lines.index('end_header')
   vert_rows = lines[header_end + 1:header_end + 1 + n_verts]
   face_rows = lines[header_end + 1 + n_verts:]
   self.assertEqual(len(vert_rows), n_verts)
   self.assertEqual(len(face_rows), n_faces)
   # Verify SLAM rebase (+1.0 on X) propagated to exported PLY vertices and face indices are in-bounds.
   xs = [float(r.split()[0]) for r in vert_rows]
   self.assertGreater(min(xs), 0.2)
   for row in face_rows[:20]:
    parts = row.split()
    self.assertEqual(parts[0], '3')
    for idx in parts[1:]:
     self.assertTrue(0 <= int(idx) < n_verts)

   # Color modes, triangle cap, full=true, and validation error.
   r_elev = client.get('/api/mapping/surface.ply?color_mode=elevation&max_triangles=12')
   self.assertEqual(r_elev.status_code, 200)
   self.assertIn('comment color_mode elevation', r_elev.text)
   self.assertIn('element face 12', r_elev.text)

   r_conf = client.get('/api/mapping/surface.ply?color_mode=confidence&full=true')
   self.assertEqual(r_conf.status_code, 200)
   self.assertIn('comment color_mode confidence', r_conf.text)
   self.assertIn(f'element face {n_faces}', r_conf.text)

   self.assertEqual(client.get('/api/mapping/surface.ply?color_mode=invalid').status_code, 422)
   self.assertEqual(client.get('/api/mapping/surface.ply?max_triangles=0').status_code, 422)

   # If SurfaceMesh exposes export_ascii_ply(), the endpoint prefers it directly.
   custom_ply = 'ply\nformat ascii 1.0\nelement vertex 0\nelement face 0\nend_header\n'
   custom_surface = SimpleNamespace(export_ascii_ply=Mock(return_value=custom_ply))
   service.surface = custom_surface
   r_custom = client.get('/api/mapping/surface.ply')
   self.assertEqual(r_custom.status_code, 200)
   self.assertEqual(r_custom.text, custom_ply)
   custom_surface.export_ascii_ply.assert_called_once()

   # Map reset mid-export returns 409 Conflict instead of mixing sessions.
   def reset_mid_export(**_kwargs):
    with service.lock:
     service.generation += 1
    return custom_ply
   service.surface = SimpleNamespace(export_ascii_ply=reset_mid_export)
   self.assertEqual(client.get('/api/mapping/surface.ply').status_code, 409)

   # Fallback via surface_snapshot when surface attribute is None.
   service.surface = None
   snap_only = {
       'frame_id': 'map', 'method': 'observed_rgbd_surface_patches',
       'vertices': [[0.0, 0.0, 0.5], [1.0, 0.0, 0.5], [0.0, 1.0, 0.5]],
       'colors': [[0.2, 0.6, 0.5], [0.2, 0.6, 0.5], [0.2, 0.6, 0.5]],
       'triangles': [[0, 1, 2]],
   }
   with patch.object(service, 'surface_snapshot', return_value=snap_only):
    r_fb = client.get('/api/mapping/surface.ply')
    self.assertEqual(r_fb.status_code, 200)
    self.assertIn('element vertex 3', r_fb.text)
    self.assertIn('element face 1', r_fb.text)
    self.assertIn('3 0 1 2', r_fb.text)

  # Clean 503 fallback when mesh or mapping is unavailable.
  bare_mapping = SimpleNamespace(lock=threading.RLock(), surface=None, slam_poses={}, persistence_status={})
  with patch.dict(web.SHARED_STATE, {'ros_node': SimpleNamespace(mapping=bare_mapping), 'agent_system': None}), \
       TestClient(web.app) as client:
   self.assertEqual(client.get('/api/mapping/surface.ply').status_code, 503)

  with patch.dict(web.SHARED_STATE, {'ros_node': None, 'agent_system': None}), \
       TestClient(web.app) as client:
   self.assertEqual(client.get('/api/mapping/surface.ply').status_code, 503)

  # Auth check when NARA_HMI_PASSWORD is configured.
  auth.clear_revocations()
  with patch.dict(os.environ, {'NARA_HMI_PASSWORD': 'ply-secret-password'}), \
       patch('backend.auth.signing_key', return_value=b'b' * 64), \
       patch.dict(web.SHARED_STATE, {'ros_node': node, 'agent_system': None}), \
       TestClient(web.app) as client:
   self.assertEqual(client.get('/api/mapping/surface.ply').status_code, 401)
  auth.clear_revocations()

 def test_cognitive_explain_state_and_detections_match_hmi_widget_fields(self):
  from collections import deque
  from fastapi.testclient import TestClient
  import nara_web_server as web

  now = time.monotonic()
  closed_doors = [{
      'id': 'door-glass-7',
      'state': 'closed_hypothesis',
      'handle_conflict_stamp_s': None,
      'handle': {
          'multi_view_count': 2,
          'visual_age_s': 19.5,
          'oldest_view_age_s': 19.5,
          'newest_view_age_s': 7.2,
          'remaining_freshness_s': 100.5,
          'freshness_basis': 'base_ttl',
          'view_diversity': {'max_baseline_m': 0.68, 'max_parallax_deg': 26.4},
      },
  }]
  mapping = SimpleNamespace(
      lock=threading.RLock(),
      slam_poses={},
      persistence_status={'map_id': 'map-explain-1', 'localization': 'current_session'},
      status={
          'handle_observation': {
              'door_id': 'door-glass-7',
              'state': 'analyzing',
              'stage': 'analyzing',
              'active_views': 2,
              'required_views': 3,
              'oldest_view_age_s': 19.5,
              'remaining_freshness_s': 100.5,
              'freshness_basis': 'base_ttl',
              'handle_conflict': False,
              'detail': 'Coletando terceira vista independente do puxador',
          },
      },
      closed_doors=SimpleNamespace(snapshot=lambda _poses: closed_doors),
      detection_preview=None,
      detection_frames=deque(),
  )
  node = SimpleNamespace(
      lock=threading.RLock(),
      mapping=mapping,
      navigation=SimpleNamespace(snapshot=lambda: {'active': False, 'status': 'idle', 'events': []}),
      robot_codename='alfa',
      stop_requested=False,
      motion_epoch=9,
      current_x=1.25,
      current_y=-0.5,
      current_yaw=0.2,
      odom_received=now,
      frontal_distance=0.45,
      left_distance=1.4,
      right_distance=1.6,
      scan_times={'front': now, 'rear': now - 0.8},
      safety_bridge_status='collision',
      safety_bridge_time=now,
      safety_bridge_last_veto={'code': 'collision', 'reason': 'Obstáculo frontal LiDAR'},
      safety_bridge_sensor_ages={'front_scan': 0.03, 'rear_scan': 0.8},
      bridge_ack_epoch=9,
      bridge_ack_enabled=True,
      safety_reason='Obstáculo frontal a 0,45 m',
      last_decision={'action_type': 'move', 'intent_source': 'ollama', 'intent_latency_ms': 142.0},
      motion_progress={'status': 'idle', 'requested_m': None, 'traveled_m': 0.0},
      mission_proposal=None,
      last_vision={},
      trajectory_points=[],
      semantic_landmarks=[],
  )

  with patch.dict(web.SHARED_STATE, {
      'ros_node': node,
      'agent_system': None,
      'active_state_node': 'safety_guard',
      'state_history': [],
      'last_chat_messages': [],
  }), TestClient(web.app) as client:
   # 1. /api/state exposes all fields expected by useRobotControl, CognitiveExplainBanner & HandleFreshnessMeter.
   state_resp = client.get('/api/state')
   self.assertEqual(state_resp.status_code, 200)
   st = state_resp.json()
   self.assertEqual(st['status'], 'online')
   self.assertEqual(st['active_state_node'], 'safety_guard')
   self.assertEqual(st['safety_bridge']['status'], 'collision')
   self.assertIn('front', st['safety_scan_ages_s'])
   self.assertIn('rear', st['safety_scan_ages_s'])
   ht = st['handle_telemetry']
   self.assertIsNotNone(ht)
   self.assertEqual(ht['door_id'], 'door-glass-7')
   self.assertEqual(ht['stage'], 'analyzing')
   self.assertEqual(ht['observation_state'], 'analyzing')
   self.assertEqual(ht['multi_view_count'], 2)
   self.assertEqual(ht['required_views'], 3)
   self.assertAlmostEqual(ht['visual_age_s'], 19.5)
   self.assertEqual(ht['ttl_s'], 120.0)
   self.assertAlmostEqual(ht['max_baseline_m'], 0.68)
   self.assertAlmostEqual(ht['max_parallax_deg'], 26.4)
   self.assertFalse(ht['has_conflict'])
   self.assertIn('terceira vista', ht['detail'])

   # 2. /api/cognitive/explain returns both structured records and UI-ready string aliases.
   exp_resp = client.get('/api/cognitive/explain')
   self.assertEqual(exp_resp.status_code, 200)
   ex = exp_resp.json()
   self.assertEqual(ex['status'], 'online')
   self.assertTrue(isinstance(ex['summary'], str) and len(ex['summary']) > 0)
   self.assertEqual(ex['summary'], ex['summary_pt'])
   self.assertEqual(ex['why'], ex['summary_pt'])
   self.assertEqual(ex['safety_reason'], 'Obstáculo frontal a 0,45 m')
   self.assertEqual(ex['safety_bridge_status'], 'collision')
   self.assertEqual(ex['safety_bridge']['status'], 'collision')
   self.assertEqual(ex['active_node'], 'safety_guard')
   self.assertEqual(ex['langgraph_node'], 'safety_guard')
   self.assertTrue(isinstance(ex['recommended_action'], str) and len(ex['recommended_action']) > 0)
   self.assertEqual(ex['recovery'], ex['recommended_action'])
   # Structured canonical fields preserved for safety/E2E tests.
   self.assertTrue(isinstance(ex['active_vetoes'], list) and len(ex['active_vetoes']) >= 2)
   self.assertIn('frontal_obstacle', {v['code'] for v in ex['active_vetoes']})
   self.assertIn('lidar_rear_stale', {v['code'] for v in ex['active_vetoes']})
   self.assertTrue(ex['authority_boundary']['independent_safety_invariant'])
   self.assertFalse(ex['authority_boundary']['llm_can_command_velocity'])
   self.assertFalse(ex['authority_boundary']['llm_can_bypass_estop'])
   # String-ready aliases populated for HMI widgets.
   self.assertEqual(ex['vetoes'], ex['veto_reasons_pt'])
   self.assertTrue(all(isinstance(item, str) and len(item) > 0 for item in ex['vetoes']))
   self.assertEqual(ex['authority'], ex['authority_statement_pt'])
   self.assertTrue(isinstance(ex['authority'], str) and len(ex['authority']) > 0)
   self.assertEqual(ex['handle_telemetry']['door_id'], 'door-glass-7')
   self.assertEqual(ex['handle_telemetry']['multi_view_count'], 2)

   # 3. /api/perception/detections also exposes handle_telemetry for DetectionCamera.tsx.
   det_resp = client.get('/api/perception/detections')
   self.assertEqual(det_resp.status_code, 200)
   det = det_resp.json()
   self.assertEqual(det['handle_telemetry']['door_id'], 'door-glass-7')
   self.assertEqual(det['handle_telemetry']['multi_view_count'], 2)

  # 4. Offline /api/cognitive/explain still preserves authority boundary and string aliases cleanly.
  with patch.dict(web.SHARED_STATE, {'ros_node': None, 'agent_system': None}), \
       TestClient(web.app) as client:
   off = client.get('/api/cognitive/explain').json()
   self.assertEqual(off['status'], 'offline')
   self.assertEqual(off['active_vetoes'], [])
   self.assertEqual(off['vetoes'], [])
   self.assertTrue(off['authority_boundary']['independent_safety_invariant'])
   self.assertTrue(isinstance(off['authority'], str) and len(off['authority']) > 0)
   self.assertIsNone(off['handle_telemetry'])


class NonBlockingGatewayAndMapPerfTests(unittest.TestCase):
 def test_navigation_etag_304_caching_and_invalidation(self):
  from fastapi.testclient import TestClient
  import nara_web_server as web

  nav_state = {
      'status': 'idle',
      'detail': 'Mapa recebido; escolha um destino em área livre',
      'active': False,
      'token': 1,
      'stop_latched': False,
      'requires_stop': False,
      'server_ready': True,
      'goal': None,
      'feedback': {},
      'grid': {
          'frame_id': 'map', 'width': 120, 'height': 90,
          'resolution': 0.05, 'origin': [-3.0, -2.2], 'version': 7, 'known_cells': 4200,
      },
      'plan': [],
      'map_to_odom': {'x': 0.0, 'y': 0.0, 'yaw': 0.0},
      'action_name': 'navigate_to_pose',
      'waypoints': [],
      'events': [],
  }
  nav_service = SimpleNamespace(
      lock=threading.RLock(),
      version=7,
      png=b'\x89PNG\r\n\x1a\nfake-slam-v7',
      snapshot=lambda: {
          **nav_state,
          'grid': dict(nav_state['grid']),
          'plan': list(nav_state['plan']),
          'events': list(nav_state['events']),
      },
  )
  node = SimpleNamespace(navigation=nav_service)
  with web._NAVIGATION_JSON_CACHE_LOCK:
   web._NAVIGATION_JSON_CACHE.clear()
  with web._NAVIGATION_PNG_ETAG_LOCK:
   web._NAVIGATION_PNG_ETAG.clear()

  with patch.dict(web.SHARED_STATE, {'ros_node': node, 'agent_system': None}), \
       TestClient(web.app) as client:
   r1 = client.get('/api/navigation')
   self.assertEqual(r1.status_code, 200)
   etag1 = r1.headers.get('etag')
   self.assertIsNotNone(etag1)
   self.assertTrue(etag1.startswith('"') and etag1.endswith('"'))
   self.assertIn('no-cache', r1.headers.get('cache-control', ''))
   self.assertEqual(r1.json()['grid']['version'], 7)

   # Spy on json.dumps: unchanged /api/navigation poll must hit cache and avoid re-serialization.
   real_dumps = web.json.dumps
   nav_serialize_calls = []

   def spy_dumps(obj, *args, **kwargs):
    if isinstance(obj, dict) and 'server_ready' in obj and 'grid' in obj:
     nav_serialize_calls.append(True)
    return real_dumps(obj, *args, **kwargs)

   with patch.object(web.json, 'dumps', side_effect=spy_dumps):
    r_304 = client.get('/api/navigation', headers={'If-None-Match': etag1})
    self.assertEqual(r_304.status_code, 304)
    self.assertEqual(r_304.content, b'')
    self.assertEqual(r_304.headers.get('etag'), etag1)
    self.assertIn('Accept-Encoding', r_304.headers.get('vary', ''))
    self.assertEqual(nav_serialize_calls, [])

    r_weak = client.get('/api/navigation', headers={'If-None-Match': f'W/{etag1}'})
    self.assertEqual(r_weak.status_code, 304)
    r_multi = client.get('/api/navigation', headers={'If-None-Match': f'"other-etag", {etag1}'})
    self.assertEqual(r_multi.status_code, 304)

    # Full GET without If-None-Match reuses cached UTF-8 bytes without calling json.dumps.
    r_cached = client.get('/api/navigation')
    self.assertEqual(r_cached.status_code, 200)
    self.assertEqual(r_cached.headers.get('etag'), etag1)
    self.assertEqual(r_cached.json()['token'], 1)
    self.assertEqual(nav_serialize_calls, [])

   # 1. Grid version bump invalidates ETag.
   nav_state['grid']['version'] = 8
   r_grid = client.get('/api/navigation', headers={'If-None-Match': etag1})
   self.assertEqual(r_grid.status_code, 200)
   etag2 = r_grid.headers.get('etag')
   self.assertNotEqual(etag2, etag1)
   self.assertEqual(r_grid.json()['grid']['version'], 8)

   # 2. Status / token change invalidates ETag.
   nav_state['status'] = 'navigating'
   nav_state['active'] = True
   nav_state['token'] = 2
   r_status = client.get('/api/navigation', headers={'If-None-Match': etag2})
   self.assertEqual(r_status.status_code, 200)
   etag3 = r_status.headers.get('etag')
   self.assertNotEqual(etag3, etag2)

   # 3. Plan length change invalidates ETag.
   nav_state['plan'] = [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]
   r_plan = client.get('/api/navigation', headers={'If-None-Match': etag3})
   self.assertEqual(r_plan.status_code, 200)
   etag4 = r_plan.headers.get('etag')
   self.assertNotEqual(etag4, etag3)
   self.assertEqual(len(r_plan.json()['plan']), 3)

   # 4. /api/navigation/map.png supports strong ETag + 304 + invalidation.
   p1 = client.get('/api/navigation/map.png')
   self.assertEqual(p1.status_code, 200)
   self.assertEqual(p1.content, nav_service.png)
   png_etag1 = p1.headers.get('etag')
   self.assertIsNotNone(png_etag1)
   p_304 = client.get('/api/navigation/map.png', headers={'If-None-Match': png_etag1})
   self.assertEqual(p_304.status_code, 304)
   self.assertEqual(p_304.content, b'')
   nav_service.version = 8
   nav_service.png = b'\x89PNG\r\n\x1a\nfake-slam-v8-updated'
   p2 = client.get('/api/navigation/map.png', headers={'If-None-Match': png_etag1})
   self.assertEqual(p2.status_code, 200)
   self.assertNotEqual(p2.headers.get('etag'), png_etag1)
   self.assertEqual(p2.content, nav_service.png)

 def test_nonblocking_event_loop_under_mapping_and_nav_lock_contention(self):
  import asyncio
  from collections import deque
  import httpx
  import nara_web_server as web

  now = time.monotonic()
  mapping_lock = threading.RLock()
  nav_lock = threading.RLock()

  def _locked_mapping_snapshot(limit=12000):
   with mapping_lock:
    return {
        'version': 1, 'frame_id': 'map', 'voxel_count': 0, 'points': [],
        'objects': [], 'status': {}, 'semantic_memory': {'keyframes': [], 'regions': [], 'portals': []},
        'persistence': {'map_id': 'map-conc-1', 'localization': 'current_session'},
    }

  def _locked_nav_snapshot():
   with nav_lock:
    return {
        'status': 'idle', 'detail': 'Pronto', 'active': False, 'token': 1,
        'stop_latched': False, 'requires_stop': False, 'server_ready': True,
        'goal': None, 'feedback': {}, 'grid': {'version': 3}, 'plan': [],
        'map_to_odom': None, 'action_name': 'navigate_to_pose', 'waypoints': [], 'events': [],
    }

  mapping = SimpleNamespace(
      lock=mapping_lock,
      slam_poses={},
      persistence_status={'map_id': 'map-conc-1', 'localization': 'current_session'},
      status={},
      closed_doors=SimpleNamespace(snapshot=lambda _poses: []),
      detection_preview=None,
      detection_frames=deque(),
      snapshot=_locked_mapping_snapshot,
  )
  nav = SimpleNamespace(lock=nav_lock, snapshot=_locked_nav_snapshot, cancel=Mock())
  stop_called = threading.Event()

  def _stop_robot():
   node.stop_requested = True
   stop_called.set()

  node = SimpleNamespace(
      lock=threading.RLock(),
      mapping=mapping,
      navigation=nav,
      robot_codename='alfa',
      stop_requested=False,
      stop_robot=_stop_robot,
      motion_epoch=2,
      current_x=0.0, current_y=0.0, current_yaw=0.0,
      odom_received=now,
      frontal_distance=2.0, left_distance=1.5, right_distance=1.5,
      scan_times={'front': now, 'rear': now},
      safety_bridge_status='ready',
      safety_bridge_time=now,
      bridge_ack_epoch=2,
      bridge_ack_enabled=True,
      safety_reason='ok',
      last_decision={}, motion_progress={}, mission_proposal=None,
      last_vision={}, trajectory_points=[], semantic_landmarks=[],
  )
  agent = SimpleNamespace(stop_continuous_exploration=Mock())

  async def _exercise():
   transport = httpx.ASGITransport(app=web.app)
   async with httpx.AsyncClient(transport=transport, base_url='http://testserver') as client:
    # Phase A: Hold mapping.lock for 0.45 s in a background thread while slow mapping/state/detections/explain
    # endpoints block on it; /api/navigation and /api/explore/stop MUST still complete in <200 ms!
    mapping_held = threading.Event()
    release_mapping = threading.Event()

    def _hold_mapping():
     with mapping_lock:
      mapping_held.set()
      release_mapping.wait(timeout=2.0)

    holder_m = threading.Thread(target=_hold_mapping, daemon=True)
    holder_m.start()
    self.assertTrue(mapping_held.wait(timeout=2.0))
    try:
     blocked_tasks = [
         asyncio.create_task(client.get('/api/mapping/graph.json')),
         asyncio.create_task(client.get('/api/perception/detections')),
         asyncio.create_task(client.get('/api/state')),
         asyncio.create_task(client.get('/api/cognitive/explain')),
     ]
     await asyncio.sleep(0.03)
     # While all four mapping-dependent requests are blocked on mapping.lock,
     # /api/navigation and /api/explore/stop must respond immediately on the same event loop.
     t0 = time.monotonic()
     nav_resp = await client.get('/api/navigation')
     nav_elapsed = time.monotonic() - t0
     self.assertEqual(nav_resp.status_code, 200)
     self.assertLess(nav_elapsed, 0.25)

     t1 = time.monotonic()
     stop_resp = await client.post('/api/explore/stop')
     stop_elapsed = time.monotonic() - t1
     self.assertEqual(stop_resp.status_code, 200)
     self.assertLess(stop_elapsed, 0.25)
     self.assertTrue(node.stop_requested)
     self.assertTrue(stop_called.is_set())
    finally:
     release_mapping.set()
     holder_m.join(timeout=2.0)

    results_m = await asyncio.gather(*blocked_tasks)
    self.assertTrue(all(r.status_code == 200 for r in results_m))

    # Phase B: Hold nav.lock while /api/navigation blocks on it; /api/state and /api/perception/detections
    # MUST remain unblocked and respond in <200 ms!
    nav_held = threading.Event()
    release_nav = threading.Event()

    def _hold_nav():
     with nav_lock:
      nav_held.set()
      release_nav.wait(timeout=2.0)

    holder_n = threading.Thread(target=_hold_nav, daemon=True)
    holder_n.start()
    self.assertTrue(nav_held.wait(timeout=2.0))
    try:
     blocked_nav = asyncio.create_task(client.get('/api/navigation'))
     await asyncio.sleep(0.03)
     t2 = time.monotonic()
     st_resp, det_resp = await asyncio.gather(
         client.get('/api/state'),
         client.get('/api/perception/detections'),
     )
     fast_elapsed = time.monotonic() - t2
     self.assertEqual(st_resp.status_code, 200)
     self.assertEqual(det_resp.status_code, 200)
     self.assertLess(fast_elapsed, 0.25)
    finally:
     release_nav.set()
     holder_n.join(timeout=2.0)

    self.assertEqual((await blocked_nav).status_code, 200)

  with patch.dict(web.SHARED_STATE, {'ros_node': node, 'agent_system': agent, 'state_history': [], 'last_chat_messages': []}):
   asyncio.run(_exercise())

 def test_mapping_graph_json_include_images_and_heavy_pose_projection(self):
  from fastapi.testclient import TestClient
  import nara_web_server as web

  captured_limits = []
  internal_obs = {
      'keyframe_id': 'kf-42',
      'model': 'qwen3.5:2b',
      'stamp_s': 12.5,
      'image': 'BASE64_JPEG_PAYLOAD_' + ('A' * 2048),
      'capture_pose': {
          'x': 1.0, 'y': 2.0, 'yaw': 0.5,
          'visibility': {'origin': [1.0, 2.0], 'ends': [[3.0, 2.0]] * 60},
          'odometry_camera': {'transform': [[1, 0, 0, 0]] * 4},
      },
  }
  internal_memory = {
      'keyframes': [{
          'id': 'kf-42', 'region_id': 'region-1',
          'pose': {
              'x': 1.0, 'y': 2.0, 'yaw': 0.5,
              'visibility': {'origin': [1.0, 2.0], 'ends': [[3.0, 2.0]] * 60},
              'odometry_camera': {'transform': [[1, 0, 0, 0]] * 4},
          },
      }],
      'regions': [{
          'id': 'region-1', 'name': 'Corredor',
          'last_capture_pose': {
              'x': 1.0, 'y': 2.0, 'yaw': 0.5,
              'visibility': {'origin': [1.0, 2.0], 'ends': [[3.0, 2.0]] * 60},
          },
      }],
      'portals': [],
      'crossing_events': [],
  }

  def _snapshot(limit=12000):
   captured_limits.append(limit)
   return {
       'version': 5, 'frame_id': 'map', 'voxel_count': 25000,
       'points': [] if limit <= 0 else [[0.0, 0.0, 0.5, 0.5, 0.5, 0.5]],
       'objects': [],
       'status': {'vlm': {'state': 'ready'}},
       'perception_events': {'pending': []},
       'visual_observation': internal_obs,
       'semantic_memory': internal_memory,
       'persistence': {'map_id': 'map-graph-1', 'localization': 'current_session'},
   }

  service = SimpleNamespace(lock=threading.RLock(), snapshot=_snapshot)
  node = SimpleNamespace(mapping=service)

  with patch.dict(web.SHARED_STATE, {'ros_node': node, 'agent_system': None}), \
       TestClient(web.app) as client:
   # 1. Default graph.json uses snapshot(0), keeps visual_observation.image (backwards compat),
   #    strips heavy pose visibility/odometry_camera blobs, and supports ETag/304.
   r_default = client.get('/api/mapping/graph.json')
   self.assertEqual(r_default.status_code, 200)
   self.assertEqual(captured_limits[-1], 0)
   d_default = r_default.json()
   self.assertNotIn('points', d_default)
   self.assertEqual(d_default['voxel_count'], 25000)
   self.assertEqual(d_default['visual_observation']['image'], internal_obs['image'])
   self.assertNotIn('visibility', d_default['visual_observation']['capture_pose'])
   self.assertNotIn('odometry_camera', d_default['visual_observation']['capture_pose'])
   self.assertNotIn('visibility', d_default['semantic_memory']['keyframes'][0]['pose'])
   self.assertNotIn('visibility', d_default['semantic_memory']['regions'][0]['last_capture_pose'])
   etag = r_default.headers.get('etag')
   self.assertIsNotNone(etag)
   r_304 = client.get('/api/mapping/graph.json', headers={'If-None-Match': etag})
   self.assertEqual(r_304.status_code, 304)
   self.assertEqual(r_304.content, b'')

   # 2. ?include_images=0 strips redundant base64 image payload and provides keyframe image_url.
   r_noimg = client.get('/api/mapping/graph.json?include_images=0')
   self.assertEqual(r_noimg.status_code, 200)
   d_noimg = r_noimg.json()
   self.assertNotIn('image', d_noimg['visual_observation'])
   self.assertEqual(d_noimg['visual_observation']['image_url'], '/api/mapping/keyframes/kf-42/image')
   self.assertLess(len(r_noimg.content), len(r_default.content) - 1800)

   # 3. ?full=1 preserves visibility and odometry_camera for offline research exports.
   r_full = client.get('/api/mapping/graph.json?full=1')
   self.assertEqual(r_full.status_code, 200)
   d_full = r_full.json()
   self.assertIn('visibility', d_full['semantic_memory']['keyframes'][0]['pose'])
   self.assertIn('odometry_camera', d_full['semantic_memory']['keyframes'][0]['pose'])
   self.assertIn('visibility', d_full['semantic_memory']['regions'][0]['last_capture_pose'])

   # 4. Internal in-memory objects were NEVER mutated by HTTP projections.
   self.assertIn('image', internal_obs)
   self.assertIn('visibility', internal_memory['keyframes'][0]['pose'])
   self.assertIn('odometry_camera', internal_memory['keyframes'][0]['pose'])

 def test_detections_releases_mapping_lock_and_passes_real_sensor_door_opening_states(self):
  from collections import deque
  from fastapi.testclient import TestClient
  import nara_web_server as web

  now = time.monotonic()
  mapping_lock = threading.RLock()
  lock_free_in_door_view = []
  lock_free_in_object_proj = []

  def _check_unlocked(bucket):
   # Acquire from a separate thread to verify the calling thread does NOT hold mapping_lock.
   acquired = []

   def _probe():
    ok = mapping_lock.acquire(blocking=False)
    acquired.append(ok)
    if ok:
     mapping_lock.release()

   t = threading.Thread(target=_probe)
   t.start()
   t.join(timeout=2.0)
   bucket.append(bool(acquired and acquired[0]))

  frame = {
      'received_at': now,
      'capture_pose': [0.0, 0.0, 0.0],
      'doors': [],
      'door_candidates': [],
      'objects': [],
      'stamp_s': 10.0,
      'image_size': [640, 480],
  }
  mapping = SimpleNamespace(
      lock=mapping_lock,
      generation=3,
      slam_poses={},
      persistence_status={'map_id': 'map-doors-1', 'localization': 'current_session'},
      status={
          'door_inspection': {
              'active': True,
              'target_id': 'jamb-verifying-2',
              'stage': 'measuring_aperture',
              'detail': 'Medindo vão livre com RGB-D e LiDAR',
              'distance_m': 1.65,
          },
      },
      door_opening_states={
          'portal-mapped-open': {
              'opening_state': 'open_confirmed',
              'generation': 3,
              'map_id': 'map-doors-1',
              'received_at': now,
          },
      },
      door_inspection_verdicts={
          # VLM visual_state='open' alone without aperture confirmation MUST stay fail-closed!
          'jamb-vlm-only': {
              'visual_state': 'open',
              'generation': 3,
              'map_id': 'map-doors-1',
              'received_at': now,
          },
          # Stale generation verdict MUST NOT promote a door to open_confirmed.
          'jamb-stale-gen': {
              'opening_state': 'open_confirmed',
              'generation': 2,
              'map_id': 'map-doors-1',
              'received_at': now,
          },
      },
      closed_doors=SimpleNamespace(snapshot=lambda _poses: []),
      memory=SimpleNamespace(lock=threading.RLock(), latest_pose=[0.0, 0.0, 0.0]),
      map=SimpleNamespace(surface_objects=lambda: []),
      detection_preview=frame,
      detection_frames=deque([frame]),
      packet=None,
  )
  node = SimpleNamespace(
      lock=threading.RLock(),
      mapping=mapping,
      navigation=SimpleNamespace(snapshot=lambda: {'active': False, 'status': 'idle', 'events': []}),
      robot_codename='alfa',
      stop_requested=False,
      motion_epoch=1,
      current_x=0.0, current_y=0.0, current_yaw=0.0,
      odom_received=now,
      frontal_distance=2.5, left_distance=1.5, right_distance=1.5,
      scan_times={'front': now, 'rear': now},
      safety_bridge_status='ready',
      safety_bridge_time=now,
      bridge_ack_epoch=1,
      bridge_ack_enabled=True,
      safety_reason='ok',
      last_decision={}, motion_progress={}, mission_proposal=None,
      last_vision={}, trajectory_points=[], semantic_landmarks=[],
  )

  fake_view = {
      'valid': True,
      'age_s': 0.1,
      'doors': [
          {'id': 'portal-open-1', 'bbox': [0.1, 0.1, 0.3, 0.9], 'width_m': 1.12, 'state': 'open_measured'},
          {'id': 'portal-mapped-open', 'bbox': [0.35, 0.1, 0.5, 0.9], 'width_m': 1.05, 'state': 'opening_uncertain'},
          # Contradiction: open_measured + blocking_surface_measured MUST fail closed!
          {'id': 'portal-contradiction', 'bbox': [0.55, 0.1, 0.7, 0.9], 'width_m': 1.05,
           'state': 'open_measured', 'blocking_surface_measured': True},
      ],
      'door_candidates': [
          {'id': 'jamb-verifying-2', 'bbox': [0.6, 0.2, 0.7, 0.8], 'component': 'door_frame',
           'state': 'opening_uncertain', 'frame_span_m': 1.4},
          {'id': 'door-glass-3', 'bbox': [0.72, 0.2, 0.85, 0.8], 'component': 'door_leaf',
           'state': 'closed_hypothesis', 'glass_detected': True},
          {'id': 'jamb-oblique-4', 'bbox': [0.86, 0.2, 0.96, 0.8], 'component': 'door_frame',
           'width_m': 1.15, 'frame_span_m': 1.94, 'state': 'opening_uncertain'},
          {'id': 'jamb-vlm-only', 'bbox': [0.02, 0.2, 0.09, 0.8], 'component': 'door_frame',
           'state': 'unknown'},
          {'id': 'jamb-stale-gen', 'bbox': [0.42, 0.2, 0.49, 0.8], 'component': 'door_frame',
           'state': 'unknown'},
      ],
  }

  def _fake_door_view(_m, _now):
   _check_unlocked(lock_free_in_door_view)
   return fake_view

  def _fake_obj_proj(*_args, **_kwargs):
   _check_unlocked(lock_free_in_object_proj)
   return []

  with patch.dict(web.SHARED_STATE, {'ros_node': node, 'agent_system': None, 'state_history': [], 'last_chat_messages': []}), \
       patch('nara_detection_preview.door_camera_view', side_effect=_fake_door_view), \
       patch('nara_detection_preview.project_grounded_objects', side_effect=_fake_obj_proj), \
       TestClient(web.app) as client:
   det = client.get('/api/perception/detections').json()
   self.assertEqual(lock_free_in_door_view, [True])
   self.assertEqual(lock_free_in_object_proj, [True])

   by_id = {d['id']: d for d in [*det['doors'], *det['door_candidates']]}
   # 1. open_confirmed passes through cleanly.
   self.assertEqual(by_id['portal-open-1']['opening_state'], 'open_confirmed')
   self.assertEqual(by_id['portal-open-1']['aperture_state'], 'open_confirmed')
   self.assertEqual(by_id['portal-open-1']['door_status'], 'open')
   self.assertEqual(by_id['portal-mapped-open']['opening_state'], 'open_confirmed')
   self.assertEqual(by_id['portal-mapped-open']['door_status'], 'open')
   # 2. verifying passes through from active door_inspection.
   self.assertEqual(by_id['jamb-verifying-2']['opening_state'], 'verifying')
   self.assertEqual(by_id['jamb-verifying-2']['door_status'], 'verifying')
   self.assertEqual(by_id['jamb-verifying-2']['inspection_stage'], 'measuring_aperture')
   # 3. closed_or_glass passes through AND wins fail-closed over open_measured on contradiction.
   self.assertEqual(by_id['door-glass-3']['opening_state'], 'closed_or_glass')
   self.assertEqual(by_id['door-glass-3']['door_status'], 'closed')
   self.assertEqual(by_id['portal-contradiction']['opening_state'], 'closed_or_glass')
   self.assertEqual(by_id['portal-contradiction']['door_status'], 'closed')
   # 4. needs_approach stays fail-closed for oblique jamb (even with width_m/frame_span_m),
   #    VLM-only verdict, and stale-generation verdict.
   for unconfirmed_id in ('jamb-oblique-4', 'jamb-vlm-only', 'jamb-stale-gen'):
    self.assertEqual(by_id[unconfirmed_id]['opening_state'], 'needs_approach')
    self.assertEqual(by_id[unconfirmed_id]['door_status'], 'uncertain')

   # 5. Active door_inspection telemetry is exposed consistently on detections, /api/state, and /api/cognitive/explain.
   for endpoint in ('/api/perception/detections', '/api/state', '/api/cognitive/explain'):
    payload = client.get(endpoint).json()
    ins = payload['door_inspection']
    self.assertIsNotNone(ins)
    self.assertTrue(ins['active'])
    self.assertEqual(ins['target_id'], 'jamb-verifying-2')
    self.assertEqual(ins['stage'], 'measuring_aperture')
    self.assertAlmostEqual(ins['distance_m'], 1.65)

 def test_rgbd_map_snapshot_limit_zero_avoids_voxel_copy_and_releases_lock(self):
  from collections import OrderedDict
  import numpy as np
  from nara_mapping import RGBDMap

  class _SpyVoxels(OrderedDict):
   def __init__(self):
    super().__init__()
    self.values_calls = 0

   def values(self):
    self.values_calls += 1
    return super().values()

  mapper = RGBDMap(voxel_m=0.1, max_voxels=100, stride=1)
  spy_voxels = _SpyVoxels()
  for i in range(50):
   spy_voxels[(i, 0, 0)] = np.array([float(i) * 0.1, 0.0, 1.0, 0.5, 0.5, 0.5], dtype=float)
  mapper.voxels = spy_voxels
  mapper.objects = [{
      'id': 'object-1', 'label': 'mesa', 'x': 1.0, 'y': 0.0, 'z': 0.8,
      'instance_evidence': [{'points': [[1.0, 0.0, 0.8]], 'bounds_3d': [[0, 0, 0], [1, 1, 1]]}],
  }]

  # limit=0 returns exact voxel_count and objects with points=[] and ZERO voxels.values() calls!
  snap0 = mapper.snapshot(limit=0, include_surface_points=False)
  self.assertEqual(snap0['voxel_count'], 50)
  self.assertEqual(snap0['points'], [])
  self.assertEqual(spy_voxels.values_calls, 0)
  self.assertNotIn('points', snap0['objects'][0]['instance_evidence'][0])
  # Internal object evidence points are NOT mutated.
  self.assertIn('points', mapper.objects[0]['instance_evidence'][0])

  # limit=10 samples cleanly and releases map.lock before np.round runs.
  lock_free_during_round = []
  real_round = np.round

  def _spy_round(*args, **kwargs):
   acquired = []

   def _probe():
    ok = mapper.lock.acquire(blocking=False)
    acquired.append(ok)
    if ok:
     mapper.lock.release()

   t = threading.Thread(target=_probe)
   t.start()
   t.join(timeout=2.0)
   lock_free_during_round.append(bool(acquired and acquired[0]))
   return real_round(*args, **kwargs)

  with patch('nara_mapping.np.round', side_effect=_spy_round):
   snap10 = mapper.snapshot(limit=10)
  self.assertEqual(snap10['voxel_count'], 50)
  self.assertEqual(len(snap10['points']), 10)
  self.assertEqual(lock_free_during_round, [True])


if __name__=='__main__':unittest.main()
