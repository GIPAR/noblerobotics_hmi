"""Exercise the real distance executor against deterministic odometry and faults."""
import threading
import unittest
import sys
from pathlib import Path
from types import SimpleNamespace, MethodType
from unittest.mock import Mock, patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/smartwheelchair/scripts'))
from nara_agent_node import NaraRosNode


class DistanceExecutionTest(unittest.TestCase):
    def test_collision_work_cannot_hold_stop_lock_or_publish_after_stop(self):
        import time
        node=SimpleNamespace(lock=threading.RLock(),motion_epoch=1,stop_requested=False,
            navigation=SimpleNamespace(active=False),reset_in_progress=False,map_backup_in_progress=False,
            scan_times={'front':time.monotonic(),'rear':time.monotonic()},
            obstacle_points={'front':[],'rear':[]},cmd_pub=Mock())
        node.guarded_command=MethodType(NaraRosNode.guarded_command,node)
        acquired=threading.Event()
        def collision(*args):
            def interrupt():
                with node.lock:node.stop_requested=True;node.motion_epoch+=1;acquired.set()
            worker=threading.Thread(target=interrupt);worker.start()
            self.assertTrue(acquired.wait(.5),'Collision computation held the emergency lock')
            worker.join();return False
        with patch('nara_agent_node.swept_collision',side_effect=collision):
            self.assertFalse(NaraRosNode.publish_twist(node,.25,0.,expected_epoch=1))
        node.cmd_pub.publish.assert_not_called()

    def run_motion(self, fault=None):
        clock=[100.];command=[0.];published=[]
        node=SimpleNamespace(lock=threading.RLock(),motion_epoch=1,stop_requested=False,
            current_x=0.,current_y=0.,current_yaw=0.,frontal_distance=30.,
            scan_times={'front':100.,'rear':100.},odom_received=100.,
            safety_bridge_time=100.,safety_bridge_status='ready',last_decision={},
            get_logger=lambda:Mock(),safety_reason='obstacle')
        def publish(v,w):
            command[0]=v;published.append((clock[0],v))
            return True
        def stop():node.stop_requested=True;node.motion_epoch+=1;command[0]=0.
        node.publish_twist=publish;node.stop_robot=stop
        def advance(seconds):
            clock[0]+=seconds;node.current_x+=command[0]*seconds
            node.odom_received=clock[0];node.safety_bridge_time=clock[0]
            if not (fault=='sensor_gap' and 101<clock[0]<102.5):
                node.scan_times={'front':clock[0],'rear':clock[0]}
            if fault=='stop' and clock[0]>102:stop()
            if fault=='obstacle' and node.current_x>=1:node.frontal_distance=.5
        with patch('nara_agent_node.time.monotonic',side_effect=lambda:clock[0]),patch('nara_agent_node.time.sleep',side_effect=advance):
            result=NaraRosNode.execute_motion(node,.25,0.,1.5,distance_m=10.,expected_epoch=1)
        return node,result,published

    def test_ten_metres_uses_odometry_not_model_duration(self):
        node,(ok,_),_=self.run_motion()
        self.assertTrue(ok);self.assertAlmostEqual(node.current_x,10.,delta=.03)
        self.assertEqual(node.motion_progress['status'],'completed')

    def test_transient_sensor_gap_stops_then_resumes_same_distance(self):
        node,(ok,_),published=self.run_motion('sensor_gap')
        self.assertTrue(ok);self.assertAlmostEqual(node.current_x,10.,delta=.03)
        self.assertTrue(any(v==0 and 101.5<t<102.5 for t,v in published))

    def test_emergency_and_obstacle_never_claim_ten_metres(self):
        for fault in ('stop','obstacle'):
            with self.subTest(fault=fault):
                node,(ok,message),_=self.run_motion(fault)
                self.assertFalse(ok);self.assertLess(node.current_x,2.)
                self.assertEqual(node.motion_progress['status'],'interrupted')
                self.assertIn('10.00',message)
