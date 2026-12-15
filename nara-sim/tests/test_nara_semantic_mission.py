"""POIs sintéticos: ID observado -> pose livre -> despacho não bloqueante."""
import unittest,sys,threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
import json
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
            meta={'origin':[-5,-5],'resolution':.1},snapshot=lambda:{'map_to_odom':{'x':0,'y':0,'yaw':0}},
            send_nav2_goal=Mock(return_value=(True,'Enviado')))
        obj={'id':'fixture-1','label':'painel','x':4,'y':0,'z':.8,'frame_id':'odom','semantic_status':'human_confirmed'}
        agent.ros_node=SimpleNamespace(mapping=SimpleNamespace(snapshot=lambda limit:{'objects':[obj]}),
            lock=threading.RLock(),navigation=nav,motion_epoch=3,stop_requested=False,current_x=0,current_y=0,mission_proposal=None)
        return agent
    def test_observed_id_resolves_to_approach_pose_and_dispatch(self):
        agent=self.make_agent();reply=agent.node_semantic_goal({'user_input':'me leve ao painel','motion_epoch':3})
        call=agent.ros_node.navigation.send_nav2_goal.call_args
        self.assertAlmostEqual(call.args[0],2.2);self.assertAlmostEqual(call.args[1],0)
        self.assertEqual(call.kwargs,{'expected_epoch':3})
        self.assertIn('a chegada ainda não foi confirmada',reply['execution_result'])
        self.assertIsNone(agent.ros_node.mission_proposal)
    def test_unknown_id_and_accessibility_are_not_invented(self):
        agent=self.make_agent();agent.llm.with_structured_output.return_value.invoke.return_value=SimpleNamespace(object_id='invented')
        agent.node_semantic_goal({'user_input':'me leve ao painel','motion_epoch':3});agent.ros_node.navigation.send_nav2_goal.assert_not_called()
        agent=self.make_agent();agent.node_semantic_goal({'user_input':'me leve ao painel acessível','motion_epoch':3});agent.ros_node.navigation.send_nav2_goal.assert_not_called()
    def test_stop_invalidates_a_late_proposal(self):
        agent=self.make_agent();agent.node_semantic_goal({'user_input':'me leve ao painel','motion_epoch':2});agent.ros_node.navigation.send_nav2_goal.assert_not_called()

    def test_missing_tf_and_unknown_frame_do_not_dispatch(self):
        agent=self.make_agent();agent.ros_node.navigation.snapshot=lambda:{'map_to_odom':None}
        agent.node_semantic_goal({'user_input':'me leve ao painel','motion_epoch':3})
        agent.ros_node.navigation.send_nav2_goal.assert_not_called()
        agent=self.make_agent();agent.ros_node.mapping.snapshot(1)['objects'][0]['frame_id']='outro_mapa'
        agent.node_semantic_goal({'user_input':'me leve ao painel','motion_epoch':3})
        agent.ros_node.navigation.send_nav2_goal.assert_not_called()

    def test_nav2_refusal_is_not_reported_as_success(self):
        agent=self.make_agent();agent.ros_node.navigation.send_nav2_goal.return_value=(False,'LiDAR sem dados recentes')
        reply=agent.node_semantic_goal({'user_input':'me leve ao painel','motion_epoch':3})
        self.assertFalse(reply['safety_approved']);self.assertIn('LiDAR sem dados recentes',reply['execution_result'])

    def test_map_odom_rotation_is_resolved_by_code(self):
        agent=self.make_agent()
        agent.ros_node.navigation.snapshot=lambda:{'map_to_odom':{'x':1.,'y':-2.,'yaw':np.pi/2}}
        agent.node_semantic_goal({'user_input':'me leve ao painel','motion_epoch':3})
        args=agent.ros_node.navigation.send_nav2_goal.call_args.args
        self.assertAlmostEqual(args[0],2.);self.assertAlmostEqual(args[1],-1.2)
        self.assertAlmostEqual(args[2],-np.pi/2)

    def test_real_langgraph_routes_typed_intent_to_nav2_without_waiting_for_arrival(self):
        agent=self.make_agent();agent.text_model_name='qwen2.5:3b';agent.ollama_base_url='http://localhost:11434'
        reply=Mock();reply.json.return_value={'message':{'tool_calls':[{'function':{'name':'navigate_to_landmark','arguments':{'label':'painel'}}}]}}
        with patch('backend.agent.intent.requests.post',return_value=reply):
            result=agent._build_graph().invoke({'user_input':'me leve ao painel','motion_epoch':3})
        self.assertEqual(result['action_plan'].action_type,'navigate_to_landmark')
        agent.ros_node.navigation.send_nav2_goal.assert_called_once()
        agent.llm.invoke.assert_not_called()
        self.assertIn('a chegada ainda não foi confirmada',result['final_reply'])
