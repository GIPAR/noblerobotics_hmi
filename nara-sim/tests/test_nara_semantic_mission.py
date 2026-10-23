"""Fixtures sintéticas; não simulam uma aprovação humana real."""
import unittest,sys,threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/smartwheelchair/scripts'))
try:
    from nara_agent_node import NaraAgentSystem,NaraRosNode
except ImportError:
    NaraAgentSystem=None

@unittest.skipIf(NaraAgentSystem is None,'Requer ROS 2/LangGraph')
class SemanticMissionTest(unittest.TestCase):
    def test_ros_skill_command_is_serializable_with_integer_zero(self):
        from rclpy.serialization import serialize_message
        node=SimpleNamespace(lock=threading.RLock(),navigation=SimpleNamespace(active=False),motion_epoch=1,stop_requested=False,
            cmd_pub=Mock(),guarded_command=lambda command:command)
        self.assertTrue(NaraRosNode.publish_twist(node,-.1,0))
        command=node.cmd_pub.publish.call_args.args[0]
        self.assertIs(type(command.linear.x),float);self.assertIs(type(command.angular.z),float)
        self.assertGreater(len(serialize_message(command)),0)
    def make_agent(self):
        agent=NaraAgentSystem.__new__(NaraAgentSystem)
        agent.exploration=SimpleNamespace(active=False)
        agent.llm=Mock();agent.llm.with_structured_output.return_value.invoke.return_value=SimpleNamespace(object_id='fixture-1')
        nav=SimpleNamespace(lock=threading.RLock(),active=False,frame='map',grid=np.zeros((100,100)),
            meta={'origin':[-5,-5],'resolution':.1},snapshot=lambda:{'map_to_odom':{'x':0,'y':0,'yaw':0}})
        obj={'id':'fixture-1','label':'mesa','x':4,'y':0,'z':.8,'frame_id':'odom','semantic_status':'human_confirmed'}
        agent.ros_node=SimpleNamespace(mapping=SimpleNamespace(snapshot=lambda limit:{'objects':[obj]}),
            lock=threading.RLock(),navigation=nav,motion_epoch=3,stop_requested=False,current_x=0,current_y=0,mission_proposal=None)
        return agent
    def test_id_resolves_to_approach_pose_without_dispatch(self):
        agent=self.make_agent();reply=agent.node_semantic_goal({'user_input':'me leve à mesa','motion_epoch':3})
        proposal=agent.ros_node.mission_proposal
        self.assertIsNotNone(proposal);self.assertEqual(proposal['object_id'],'fixture-1')
        self.assertAlmostEqual(proposal['x'],2.2);self.assertAlmostEqual(proposal['y'],0)
        self.assertIn('Confirme',reply['execution_result'])
    def test_unknown_id_and_accessibility_are_not_invented(self):
        agent=self.make_agent();agent.llm.with_structured_output.return_value.invoke.return_value=SimpleNamespace(object_id='invented')
        agent.node_semantic_goal({'user_input':'me leve à mesa','motion_epoch':3});self.assertIsNone(agent.ros_node.mission_proposal)
        agent=self.make_agent();agent.node_semantic_goal({'user_input':'me leve à mesa acessível','motion_epoch':3});self.assertIsNone(agent.ros_node.mission_proposal)
    def test_stop_invalidates_a_late_proposal(self):
        agent=self.make_agent();agent.node_semantic_goal({'user_input':'me leve à mesa','motion_epoch':2});self.assertIsNone(agent.ros_node.mission_proposal)
