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
 def make(self):
  now=time.monotonic();command=Twist();command.linear.x=.1
  return SimpleNamespace(estop=False,lease=now,safe_time=now,epoch=2,revoked_epoch=1,command=command,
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
 def test_obstacle_veto(self):
  node=self.make();node.points['front']=[[1.,0.]];SafetyNavigationBridge.tick(node)
  self.assertEqual(node.final.publish.call_args.args[0].linear.x,0)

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

if __name__=='__main__':unittest.main()
