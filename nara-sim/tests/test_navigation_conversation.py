import copy
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock,patch
import numpy as np
from backend.agent.graph import NaraAgentSystem
from backend.agent.state import RobotAction
from backend.agent.navigation_goals import place_pose,offer_detour


class NavigationConversationTests(unittest.TestCase):
    def fixture(self):
        snapshot={'frame_id':'map','persistence':{'map_id':'test'},'semantic_memory':{
            'last_visit_pose':[0.,0.,0.],
            'regions':[{'id':'region-1','name':'Corredor','room_type':'corredor','summary_evidence_sufficient':True}],
            'keyframes':[{'region_id':'region-1','pose':{'x':2.,'y':0.,'yaw':0.,'frame_id':'map'}}]}}
        nav=SimpleNamespace(lock=threading.RLock(),grid=np.zeros((200,200)),meta={'origin':[-10.,-10.],'resolution':.1},
            frame='map',active=False,send_nav2_goal=Mock(return_value=(True,'ok')),snapshot=Mock(return_value={'status':'succeeded'}),cancel=Mock())
        node=SimpleNamespace(mapping=SimpleNamespace(snapshot=Mock(return_value=snapshot),generation=1),
                             navigation=nav,stop_requested=False,motion_epoch=3)
        agent=NaraAgentSystem.__new__(NaraAgentSystem);agent.ros_node=node;agent.pending_navigation={}
        return agent,node,snapshot

    def test_place_uses_free_observed_robot_pose_not_label_centroid(self):
        agent,node,snapshot=self.fixture()
        self.assertEqual(place_pose(node,'region-1'),(2.,0.,0.))
        snapshot['persistence']['localization']='awaiting_slam_relocalization'
        self.assertIsNone(place_pose(node,'region-1'))

    def test_detour_requires_second_turn_and_keeps_original_endpoint(self):
        agent,node,_=self.fixture()
        state={'conversation_id':'a','motion_epoch':3,'original_goal':[5.,0.,0.]}
        reply=offer_detour(agent,state,'Obstáculo a 0.7 m.')
        self.assertIn('Deseja',reply);node.navigation.send_nav2_goal.assert_not_called()
        saved=agent.pending_navigation['a']
        state['action_plan']=RobotAction(action_type='resume_navigation',target_id=saved['id'],explanation='Aceito o desvio')
        self.assertIn('alcançado',agent.node_resume_navigation(state)['execution_result'])
        node.navigation.send_nav2_goal.assert_called_once_with(5.,0.,0.,expected_epoch=3)
        self.assertNotIn('a',agent.pending_navigation)

    def test_detour_invalidated_by_stop_epoch_or_moved_pose(self):
        for change in ('epoch','pose'):
            agent,node,snapshot=self.fixture();state={'conversation_id':'a','motion_epoch':3,'original_goal':[5.,0.,0.]}
            offer_detour(agent,state,'Bloqueado.')
            state['action_plan']=RobotAction(action_type='resume_navigation',target_id=agent.pending_navigation['a']['id'],explanation='Aceito')
            if change=='epoch':node.motion_epoch=4
            else:snapshot['semantic_memory']['last_visit_pose'][0]=2.
            self.assertIn('mudou',agent.node_resume_navigation(state)['execution_result'])
            node.navigation.send_nav2_goal.assert_not_called()

    def test_unknown_destination_does_not_offer_a_detour(self):
        agent,node,_=self.fixture();node.navigation.grid[:]=-1
        reply=offer_detour(agent,{'conversation_id':'a','motion_epoch':3,'original_goal':[5.,0.,0.]},'Bloqueado.')
        self.assertNotIn('Deseja',reply);self.assertEqual(agent.pending_navigation,{})
