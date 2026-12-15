"""The real graph retains a question and resolves the next user turn by session."""
import copy
import os
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'nara-sim/src/smartwheelchair/scripts'))
from backend.agent.graph import NaraAgentSystem
from backend.agent.door_dialogue import DoorDialogues
from backend.agent.conversation import ConversationMemory


def reply(args):
    r=Mock();r.json.return_value={'message':{'tool_calls':[{'function':{'name':'cross_door','arguments':args}}]}}
    return r


class DialogueGraphTests(unittest.TestCase):
    def test_crossing_recovers_a_current_door_after_a_short_observation_gap(self):
        for change in ('recovered', 'ambiguous', 'map_changed', 'stopped', 'timed_out'):
            with self.subTest(change=change):
                agent = NaraAgentSystem.__new__(NaraAgentSystem)
                agent.text_model_name = 'qwen2.5:3b'
                agent.ollama_base_url = 'http://localhost:11434'
                agent.door_dialogues = DoorDialogues()
                agent.node_cross_door = Mock(return_value={'execution_result': 'Travessia solicitada.'})
                snapshot = {'frame_id': 'map', 'persistence': {'map_id': 'room-map'},
                            'semantic_memory': {'last_visit_pose': [0., 0., 0.]}}
                mapping = SimpleNamespace(snapshot=Mock(return_value=snapshot), generation=1)
                agent.ros_node = SimpleNamespace(
                    motion_epoch=1, last_decision={}, stop_requested=False, mapping=mapping,
                    navigation=SimpleNamespace(active=False))
                agent.graph = agent._build_graph()
                initial = {'visible_portals': [], 'scene_identity': {
                    'epoch': 1, 'pose': [0., 0., 0.], 'generation': 1,
                    'map_id': 'room-map', 'frame_id': 'map'}}
                current_doors = [{'id': 'front', 'bearing_deg': 0., 'distance_m': 2.5}]
                if change == 'ambiguous':
                    current_doors.append({'id': 'other', 'bearing_deg': 5., 'distance_m': 3.})
                now = 10.

                def elapsed(seconds):
                    nonlocal now
                    now += seconds
                    if change == 'map_changed':
                        snapshot['persistence']['map_id'] = 'another-map'
                    if change == 'stopped':
                        agent.ros_node.stop_requested = True
                        agent.ros_node.motion_epoch += 1

                def observe(_mapping, _snapshot):
                    return current_doors if now > 10. and change != 'timed_out' else []

                with (patch.dict(os.environ, {'NARA_AI_ENABLED':'1', 'NARA_BINARY_ROUTER':'0'}),
                      patch('backend.agent.context.observed_context', return_value=initial),
                      patch('backend.agent.context.current_door_observations', side_effect=observe),
                      patch('backend.agent.intent.requests.post', return_value=reply({'side':'front'})) as infer,
                      patch('backend.agent.graph.time.monotonic', side_effect=lambda: now),
                      patch('backend.agent.graph.time.sleep', side_effect=elapsed)):
                    result = agent.process_command('Pode atravessar a porta à minha frente?',
                                                   conversation_id='missing-camera-frame')
                infer.assert_called_once()
                if change == 'recovered':
                    self.assertIn('Travessia solicitada', result)
                    self.assertEqual(agent.node_cross_door.call_args.args[0]['action_plan'].target_id, 'front')
                else:
                    agent.node_cross_door.assert_not_called()
                    if change == 'ambiguous':
                        self.assertIn('Vejo 2', result)
                self.assertGreater(now, 10.)
                self.assertLess(now, 14.)

    def test_turning_keeps_door_identity_as_memory_but_requires_new_confirmation(self):
        a=NaraAgentSystem.__new__(NaraAgentSystem)
        a.text_model_name='qwen2.5:3b';a.ollama_base_url='http://localhost:11434'
        a.door_dialogues=DoorDialogues();a.conversations=ConversationMemory()
        a.ros_node=SimpleNamespace(motion_epoch=1,last_decision={},execute_motion=Mock())
        a.node_cross_door=Mock(return_value={'execution_result':'Nav2 recebeu a porta confirmada.'})
        a.graph=a._build_graph()
        context={'scene_identity':{'epoch':1,'pose':[0.,0.,0.],'generation':1,'map_id':'map','frame_id':'map'},
            'visible_portals':[{'id':'left','bearing_deg':35.,'distance_m':3.},
                               {'id':'right','bearing_deg':-35.,'distance_m':3.}]}
        with patch.dict(os.environ,{'NARA_AI_ENABLED':'1','NARA_BINARY_ROUTER':'0'}),patch(
                'backend.agent.context.observed_context',side_effect=lambda _:copy.deepcopy(context)),patch(
                'backend.agent.intent.requests.post',side_effect=[reply({}),reply({'side':'right'}),reply({'side':'left'})]):
            self.assertIn('Vejo 2',a.process_command('atravesse a porta',conversation_id='turned-user'))
            context['scene_identity']['pose']=[0.,0.,1.]
            context['visible_portals']=[{'id':'right','bearing_deg':40.,'distance_m':2.8}]
            updated=a.process_command('a da direita',conversation_id='turned-user')
            self.assertIn('antes estava à direita',updated)
            self.assertIn('agora à esquerda',updated)
            self.assertIn('não vejo agora',updated)
            a.node_cross_door.assert_not_called()
            a.process_command('a da esquerda',conversation_id='turned-user')
        self.assertEqual(a.node_cross_door.call_args.args[0]['action_plan'].target_id,'right')
        a.ros_node.execute_motion.assert_not_called()

    def test_refused_crossing_keeps_door_task_for_then_the_other_side(self):
        """A geometric refusal must not turn the next side into a 90-degree drive."""
        for stopped in (False, True):
            with self.subTest(stopped=stopped):
                a=NaraAgentSystem.__new__(NaraAgentSystem)
                a.text_model_name='qwen2.5:3b';a.ollama_base_url='http://localhost:11434'
                a.door_dialogues=DoorDialogues();a.conversations=ConversationMemory()
                a.exploration=SimpleNamespace(active=False)
                scene={'epoch':1,'pose':[0.,0.,0.],'generation':1,'map_id':'test','frame_id':'map'}
                doors=[{'id':'left','bearing_deg':35.,'distance_m':2.5,'state':'opening_uncertain'},
                       {'id':'right','bearing_deg':-35.,'distance_m':3.,'state':'open_measured'}]
                snapshot={'frame_id':'map','persistence':{'map_id':'test'},
                          'semantic_memory':{'last_visit_pose':[0.,0.,0.]}}
                mapping=SimpleNamespace(snapshot=Mock(return_value=snapshot),generation=1,
                    detection_preview={},request_event=Mock(return_value=True))
                a.ros_node=SimpleNamespace(motion_epoch=1,last_decision={},execute_motion=Mock(),
                    stop_requested=stopped,mapping=mapping,navigation=SimpleNamespace(active=False))
                crossing=a.node_cross_door
                a.node_cross_door=Mock(side_effect=lambda state: crossing(state) if
                    state['action_plan'].target_id=='left' else {'execution_result':'Meta direita recebida pelo Nav2.'})
                a.graph=a._build_graph()
                context={'scene_identity':scene,'visible_portals':doors}
                with patch.dict(os.environ,{'NARA_AI_ENABLED':'1','NARA_BINARY_ROUTER':'0'}),patch(
                        'backend.agent.context.observed_context',side_effect=lambda _:copy.deepcopy(context)),patch(
                        'backend.agent.context.current_door_observations',return_value=doors),patch(
                        'backend.agent.intent.requests.post',side_effect=[reply({}),reply({'side':'left'}),reply({'side':'right'})]) as infer:
                    self.assertIn('Vejo 2',a.process_command('atravesse a porta',conversation_id='continuation'))
                    refusal=a.process_command('a esquerda',conversation_id='continuation')
                    self.assertIn('parada está ativa' if stopped else 'abertura livre',refusal)
                    a.ros_node.stop_requested=False
                    a.process_command('Então passe pela direita',conversation_id='continuation')
                sent=infer.call_args.kwargs['json']
                names={tool['function']['name'] for tool in sent['tools']}
                self.assertNotIn('move_relative',names,'Door task was lost after the no-motion refusal')
                self.assertIn('pending_door',sent['messages'][0]['content'])
                self.assertEqual(a.node_cross_door.call_args.args[0]['action_plan'].target_id,'right')
                a.ros_node.execute_motion.assert_not_called()

    def test_count_between_question_and_side_keeps_pending_door_and_uses_no_vlm(self):
        a=NaraAgentSystem.__new__(NaraAgentSystem)
        a.text_model_name='qwen2.5:3b';a.ollama_base_url='http://localhost:11434'
        a.door_dialogues=DoorDialogues();a.conversations=ConversationMemory()
        a.ros_node=SimpleNamespace(motion_epoch=1,last_decision={},execute_motion=Mock())
        a.node_cross_door=Mock(return_value={'execution_result':'Nav2 recebeu a porta à direita.'})
        a.graph=a._build_graph()
        context={'scene_identity':{'epoch':1,'pose':[0.,0.,0.],'generation':1,'map_id':'test','frame_id':'map'},
            'visible_portals':[{'id':'left','bearing_deg':35.,'distance_m':3.,'state':'opening_uncertain'},
                               {'id':'right','bearing_deg':-35.,'distance_m':3.2,'state':'open_measured'}]}
        count=Mock();count.json.return_value={'message':{'tool_calls':[{'function':{'name':'query_visible_doors','arguments':{}}}]}}
        with patch.dict(os.environ,{'NARA_AI_ENABLED':'1','NARA_BINARY_ROUTER':'0'}),patch(
                'backend.agent.context.observed_context',side_effect=lambda _:copy.deepcopy(context)),patch(
                'backend.agent.intent.requests.post',side_effect=[reply({}),count,reply({'side':'right'})]) as infer:
            first=a.process_command('ATRAVEsse a porta',conversation_id='regression')
            self.assertIn('Vejo 2',first);self.assertIn('abertura ainda incerta',first)
            second=a.process_command('quantas você ver?',conversation_id='regression')
            self.assertIn('Vejo 2',second);self.assertIn('à esquerda',second);self.assertIn('à direita',second)
            a.node_cross_door.assert_not_called()
            a.process_command('a da direita',conversation_id='regression')
        self.assertEqual(infer.call_count,3,'Counting uses structured observations, no VLM request')
        self.assertEqual(a.node_cross_door.call_args.args[0]['action_plan'].target_id,'right')
        a.ros_node.execute_motion.assert_not_called()

    def test_object_clarification_keeps_label_and_never_turns_side_reply_into_drive(self):
        for changed in (False,True):
            a=NaraAgentSystem.__new__(NaraAgentSystem)
            a.text_model_name='qwen2.5:3b';a.ollama_base_url='http://localhost:11434'
            a.door_dialogues=DoorDialogues();a.landmark_dialogues=DoorDialogues(goal='navigate_to_landmark')
            a.conversations=ConversationMemory()
            a.ros_node=SimpleNamespace(motion_epoch=1,last_decision={},execute_motion=Mock())
            a.node_semantic_goal=Mock(return_value={'execution_result':'Meta de mesa recebida pelo Nav2.'})
            a.graph=a._build_graph()
            context={'scene_identity':{'epoch':1,'pose':[0.,0.,0.],'generation':1,'map_id':'map','frame_id':'map'},
                'landmarks':[{'id':'table-left','label':'mesa','bearing_deg':35.,'distance_m':2.},
                             {'id':'table-right','label':'mesa','bearing_deg':-35.,'distance_m':2.}]}
            def landmark_reply(args):
                r=Mock();r.json.return_value={'message':{'tool_calls':[{'function':{'name':'navigate_to_landmark','arguments':args}}]}};return r
            with patch.dict(os.environ,{'NARA_AI_ENABLED':'1','NARA_BINARY_ROUTER':'0'}),patch('backend.agent.context.observed_context',side_effect=lambda _:copy.deepcopy(context)),patch('backend.agent.intent.requests.post',side_effect=[landmark_reply({'label':'mesa'}),landmark_reply({'label':'mesa','side':'right'})]):
                first=a.process_command('me leve até a mesa',conversation_id='user-table')
                self.assertIn('Qual mesa',first);a.node_semantic_goal.assert_not_called()
                if changed:context['scene_identity']['generation']=2
                second=a.process_command('a da direita',conversation_id='user-table')
            a.ros_node.execute_motion.assert_not_called()
            if changed:
                a.node_semantic_goal.assert_not_called();self.assertIn('mudaram',second)
            else:
                a.node_semantic_goal.assert_called_once()
                self.assertEqual(a.node_semantic_goal.call_args.args[0]['action_plan'].target_id,'table-right')

    def test_two_turn_graph_keeps_intent_and_does_not_move_on_question(self):
        a=NaraAgentSystem.__new__(NaraAgentSystem)
        a.text_model_name='qwen2.5:3b';a.ollama_base_url='http://localhost:11434';a.door_dialogues=DoorDialogues()
        a.conversations=ConversationMemory()
        a.ros_node=SimpleNamespace(motion_epoch=1,last_decision={},execute_motion=Mock())
        a.node_cross_door=Mock(return_value={'execution_result':'Nav2 recebeu o ID observado.'})
        a.graph=a._build_graph()
        context={'scene_identity':{'epoch':1,'pose':[0.,0.,0.],'generation':1,'map_id':'map','frame_id':'map'},
                 'visible_portals':[{'id':'left','bearing_deg':35.,'distance_m':3.},
                                    {'id':'right','bearing_deg':-35.,'distance_m':3.}]}
        with patch.dict(os.environ,{'NARA_AI_ENABLED':'1'}),patch('backend.agent.context.observed_context',side_effect=lambda _:copy.deepcopy(context)),patch('backend.agent.intent.requests.post',side_effect=[reply({}),reply({'side':'right','reference_text':'direita'})]) as infer:
            first=a.process_command('atravesse a porta',conversation_id='user-a')
            self.assertIn('Qual porta',first)
            a.node_cross_door.assert_not_called();a.ros_node.execute_motion.assert_not_called()
            second=a.process_command('a da direita',conversation_id='user-a')
        a.node_cross_door.assert_called_once()
        self.assertEqual(a.node_cross_door.call_args.args[0]['action_plan'].target_id,'right')
        self.assertEqual(infer.call_count,2)
        self.assertIn('pending_door',infer.call_args.kwargs['json']['messages'][0]['content'])
        sent=infer.call_args.kwargs['json']['messages']
        self.assertEqual(sent[-3]['content'],'atravesse a porta')
        self.assertEqual(sent[-2]['content'],first)
        self.assertEqual(sent[-1]['content'],'a da direita')
        _,pending=a.door_dialogues.begin('user-a',context['scene_identity']);self.assertIsNone(pending)

    def test_conversation_id_from_http_is_forwarded(self):
        import nara_web_server as web
        from fastapi.testclient import TestClient
        from unittest.mock import AsyncMock
        agent=SimpleNamespace(command_lock=threading.Lock(),process_command=Mock(return_value='Qual porta?'))
        with patch.dict(os.environ,{'NARA_AI_ENABLED':'1'}),patch.dict(web.SHARED_STATE,agent_system=agent,last_chat_messages=[]),patch.object(web,'broadcast_event',new=AsyncMock()):
            with TestClient(web.app) as client:
                result=client.post('/api/chat',json={'message':'entre pela porta','conversation_id':'test-user-123456789'}).json()
        agent.process_command.assert_called_once_with('entre pela porta',conversation_id='test-user-123456789')
        self.assertIn('Qual porta',result['reply'])
