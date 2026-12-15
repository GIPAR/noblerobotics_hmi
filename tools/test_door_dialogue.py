"""Clarification contracts, using sensor fixtures and a fake clock, no robot."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.agent.door_dialogue import DoorDialogues, DoorReference, door_options, resolve_door
from backend.agent.intent import parse_robot_intent
from test_intent_parser import response


PORTALS=[{'id':'left','bearing_deg':40.,'distance_m':3.},
         {'id':'right','bearing_deg':-35.,'distance_m':3.2}]
SCENE={'pose':[0.,0.,0.],'epoch':1,'generation':2,'map_id':'lab','frame_id':'map'}


class DoorDialogueTests(unittest.TestCase):
    def test_rotated_view_explains_the_same_door_without_sending_a_goal(self):
        old=door_options(PORTALS)
        # The former right-hand portal is now on the left of the camera;
        # the other one is out of view, not silently deleted from memory.
        now=[{'id':'right','bearing_deg':40.,'distance_m':2.8}]
        r=resolve_door(DoorReference(side='right',reference_text='direita'),
            {'visible_portals':now,'pending_door':{'options':old,'invalidated':True,'memory_valid':True}},
            'a da direita')
        self.assertIsNone(r.target_id)
        self.assertIn('antes',r.reply.lower())
        self.assertIn('direita',r.reply.lower())
        self.assertIn('agora',r.reply.lower())
        self.assertIn('esquerda',r.reply.lower())
        self.assertIn('não vejo',r.reply.lower())

    def test_expired_or_other_map_options_are_not_described_as_memory(self):
        store=DoorDialogues(clock=lambda:0.)
        ticket,_=store.begin('a',SCENE);store.finish('a',ticket,options=door_options(PORTALS),scene=SCENE)
        ticket,pending=store.begin('a',{**SCENE,'map_id':'different'})
        self.assertFalse(pending['memory_valid'])
        r=resolve_door(DoorReference(side='right'),{'visible_portals':PORTALS[:1],'pending_door':pending},'a da direita')
        self.assertIsNone(r.target_id)
        self.assertNotIn('antes',r.reply.lower())
    def test_vague_request_with_two_or_three_doors_asks_without_motion(self):
        for portals in (PORTALS,PORTALS+[{'id':'middle','bearing_deg':0.,'distance_m':4.}]):
            r=resolve_door(DoorReference(),{'visible_portals':portals},'atravesse a porta ao lado')
            self.assertIsNone(r.target_id)
            self.assertIn('esquerda',r.reply);self.assertIn('direita',r.reply)
            self.assertEqual(len(r.options),len(portals))

    def test_quoted_side_resolves_unique_sensor_id(self):
        r=resolve_door(DoorReference(side='right',reference_text='direita'),{'visible_portals':PORTALS},'entre pela porta da direita')
        self.assertEqual(r.target_id,'right')

    def test_model_cannot_invent_side_evidence_or_target_id(self):
        for evidence in ('direita','porta','ao lado'):
            r=resolve_door(DoorReference(side='right',reference_text=evidence),{'visible_portals':PORTALS},'atravesse a porta ao lado')
            self.assertIsNone(r.target_id)
        with patch('backend.agent.intent.requests.post',return_value=response('cross_door',{'target_id':'right'})):
            result=parse_robot_intent('atravesse a porta',context={'visible_portals':PORTALS})
        self.assertEqual(result.action.action_type,'chat');self.assertTrue(result.error)

    def test_two_on_same_side_require_number_or_discriminative_distance(self):
        portals=PORTALS+[{'id':'right-far','bearing_deg':-20.,'distance_m':5.}]
        context={'visible_portals':portals}
        r=resolve_door(DoorReference(side='right',reference_text='direita'),context,'a da direita')
        self.assertIsNone(r.target_id)
        r=resolve_door(DoorReference(side='right',proximity='farthest',reference_text='direita mais distante'),context,'a da direita mais distante')
        self.assertEqual(r.target_id,'right-far')

    def test_number_refers_to_displayed_list_not_new_detection_order(self):
        options=door_options(PORTALS)
        context={'visible_portals':list(reversed(PORTALS)),'pending_door':{'options':options}}
        r=resolve_door(DoorReference(option=2,reference_text='segunda'),context,'a segunda')
        self.assertEqual(r.target_id,'right')
        r=resolve_door(DoorReference(option=2,reference_text='segunda'),{'visible_portals':PORTALS},'a segunda')
        self.assertIsNone(r.target_id)

    def test_disappeared_candidate_or_invalidated_scene_requires_new_question(self):
        for context in (
            {'visible_portals':PORTALS[:1],'pending_door':{'options':door_options(PORTALS)}},
            {'visible_portals':PORTALS,'pending_door':{'options':door_options(PORTALS),'invalidated':True}},
        ):
            r=resolve_door(DoorReference(side='right',reference_text='direita'),context,'a da direita')
            self.assertIsNone(r.target_id)

    def test_short_reply_cannot_turn_into_relative_movement(self):
        context={'visible_portals':PORTALS,'pending_door':{'options':door_options(PORTALS)}}
        with patch('backend.agent.intent.requests.post',return_value=response('move_relative',{'direction':'direita','distance_m':1.})):
            r=parse_robot_intent('a da direita',context=context)
        self.assertEqual(r.action.action_type,'chat')
        self.assertEqual(len(r.door_options),2)

    def test_single_observed_door_can_be_resolved_without_unnecessary_question(self):
        r=resolve_door(DoorReference(),{'visible_portals':PORTALS[:1]},'atravesse a porta')
        self.assertEqual(r.target_id,'left')

    def test_session_isolation_busy_lock_and_cancel(self):
        store=DoorDialogues()
        ticket,pending=store.begin('user-a',SCENE);self.assertIsNone(pending)
        self.assertIs(store.begin('user-a',SCENE)[0],False)
        store.finish('user-a',ticket,options=door_options(PORTALS),scene=SCENE)
        other,pending=store.begin('user-b',SCENE);self.assertIsNone(pending)
        store.finish('user-b',other)
        ticket,pending=store.begin('user-a',SCENE);self.assertEqual(len(pending['options']),2)
        store.finish('user-a',ticket,clear=True)
        ticket,pending=store.begin('user-a',SCENE);self.assertIsNone(pending)

    def test_stop_reset_motion_expiry_and_relocalization_invalidate(self):
        for change in ({'epoch':2},{'generation':3},{'map_id':'other'},
                       {'pose':[1.,0.,0.]},{'pose':[0.,0.,1.]},{'frame_id':'odom'},{}):
            now=[0.];store=DoorDialogues(clock=lambda:now[0])
            ticket,_=store.begin('a',SCENE)
            store.finish('a',ticket,options=door_options(PORTALS),scene=SCENE)
            if not change:now[0]=91.
            ticket,pending=store.begin('a',{**SCENE,**change})
            self.assertTrue(pending['invalidated'],change)

    def test_capacity_is_bounded_and_cancel_tool_is_nonmoving(self):
        store=DoorDialogues(capacity=1)
        store.begin('a',SCENE)
        self.assertIs(store.begin('b',SCENE)[0],False)
        with patch('backend.agent.intent.requests.post',return_value=response('cancel_clarification')):
            r=parse_robot_intent('deixa para lá')
        self.assertTrue(r.clear_dialogue);self.assertEqual(r.action.action_type,'chat')
