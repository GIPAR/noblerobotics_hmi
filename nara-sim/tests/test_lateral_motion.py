"""Exercise parsed side instructions with the real executor and synthetic odometry."""
import math
import threading
import unittest
from types import SimpleNamespace, MethodType
from unittest.mock import Mock, patch

from backend.agent.graph import NaraAgentSystem
from backend.agent.state import RobotAction
from nara_agent_node import NaraRosNode


class LateralMotionTests(unittest.TestCase):
    def simulate(self, side='esquerda', fault=None):
        clock=[100.]; velocity=[0.,0.]; commands=[]
        node=SimpleNamespace(lock=threading.RLock(),motion_epoch=4,stop_requested=False,
            current_x=0.,current_y=0.,current_yaw=3.,frontal_distance=30.,
            scan_times={'front':100.,'rear':100.},odom_received=100.,
            safety_bridge_time=100.,safety_bridge_status='ready',last_decision={},
            get_logger=lambda:Mock(),safety_reason='Espaço insuficiente para girar')
        def publish(v,w,expected_epoch=None):
            if expected_epoch is not None and expected_epoch!=node.motion_epoch:return False
            commands.append((v,w));velocity[:]=[v,w]
            if fault=='blocked' and w:return False
            return True
        def stop():node.stop_requested=True;node.motion_epoch+=1;velocity[:]=[0.,0.]
        node.publish_twist=publish;node.stop_robot=stop
        node.execute_motion=MethodType(NaraRosNode.execute_motion,node)
        def advance(dt):
            clock[0]+=dt
            node.current_x+=velocity[0]*math.cos(node.current_yaw)*dt
            node.current_y+=velocity[0]*math.sin(node.current_yaw)*dt
            if fault!='stalled':
                node.current_yaw=math.atan2(math.sin(node.current_yaw+velocity[1]*dt),math.cos(node.current_yaw+velocity[1]*dt))
            node.odom_received=clock[0];node.safety_bridge_time=clock[0]
            if fault!='sensors':node.scan_times={'front':clock[0],'rear':clock[0]}
            if fault=='stop' and clock[0]>101:stop()
            if fault=='wall' and math.hypot(node.current_x,node.current_y)>.5:node.frontal_distance=.4
        agent=NaraAgentSystem.__new__(NaraAgentSystem);agent.ros_node=node
        agent._obstacle_event=Mock()
        state={'action_plan':RobotAction(action_type='move_left' if side=='esquerda' else 'move_right',distance_m=2.,explanation='Girar e avançar'),
               'motion_epoch':4,'safety_approved':True}
        with patch('backend.agent.motion.time.monotonic',side_effect=lambda:clock[0]),patch('backend.agent.motion.time.sleep',side_effect=advance):
            result=agent.node_motion_executor(state)
        return node,result,commands

    def test_left_and_right_turn_then_measure_two_metres(self):
        for side,sign in [('esquerda',1),('direita',-1)]:
            with self.subTest(side=side):
                node,result,commands=self.simulate(side)
                self.assertTrue(result['safety_approved'],result)
                self.assertAlmostEqual(math.hypot(node.current_x,node.current_y),2.,delta=.03)
                target=3.+sign*math.pi/2
                self.assertLess(abs(math.atan2(math.sin(node.current_yaw-target),math.cos(node.current_yaw-target))),math.radians(2.1))
                self.assertTrue(any(sign*w>0 and v==0 for v,w in commands))
                self.assertFalse(any(v and w for v,w in commands))

    def test_blocked_stopped_stalled_or_blind_turn_never_advances(self):
        for fault in ['blocked','stop','stalled','sensors']:
            with self.subTest(fault=fault):
                _,result,commands=self.simulate(fault=fault)
                self.assertFalse(result['safety_approved'])
                self.assertFalse(any(v for v,w in commands))

    def test_wall_after_turn_interrupts_distance_without_claiming_success(self):
        node,result,_=self.simulate(fault='wall')
        self.assertFalse(result['safety_approved'])
        self.assertLess(math.hypot(node.current_x,node.current_y),1.)
        self.assertIn('Frenagem automática',result['execution_result'])
        self.assertFalse(node.stop_requested,'Obstacle braking must not latch emergency stop')
        self.assertEqual(node.motion_epoch,4)

    def test_reverse_after_front_obstacle_is_checked_as_a_new_action(self):
        node,_,commands=self.simulate(fault='wall')
        node.scan_times={'front':100.,'rear':100.};node.odom_received=100.;node.safety_bridge_time=100.
        def advance(dt):
            node.current_x-=.15*math.cos(node.current_yaw)*dt
            node.current_y-=.15*math.sin(node.current_yaw)*dt
        with patch('nara_agent_node.time.monotonic',return_value=100.),patch('nara_agent_node.time.sleep',side_effect=advance):
            ok,message=node.execute_motion(-.15,0.,0.,distance_m=.1,expected_epoch=4)
        self.assertTrue(ok,message)
        self.assertTrue(any(v<0 for v,w in commands))

    def test_explicit_stop_remains_latched(self):
        node,_,commands=self.simulate(fault='stop')
        before=len(commands)
        ok,_=node.execute_motion(-.15,0.,0.,distance_m=.1,expected_epoch=4)
        self.assertFalse(ok)
        self.assertTrue(node.stop_requested)
        self.assertFalse(any(v for v,w in commands[before:]))
