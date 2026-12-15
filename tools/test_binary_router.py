import sys
import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
import requests
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.agent.binary_router import classify_request
from backend.agent.intent import parse_robot_intent
from test_intent_parser import response


class BinaryRouterTests(unittest.TestCase):
    def output(self,text):
        r=Mock();r.json.return_value={'message':{'content':text},'done':True,'eval_count':2};return r

    def test_schema_and_integer_validation(self):
        for text,expected in [('0',0),('1',1),('true',None),('0.9',None),('2',None),('"1"',None),('texto',None)]:
            with patch('backend.agent.binary_router.requests.post',return_value=self.output(text)) as post:
                result=classify_request('olá',model='qwen',base_url='http://localhost:11434')
            self.assertEqual(result.value,expected)
            self.assertEqual(post.call_args.kwargs['json']['format'],{'type':'integer','enum':[0,1]})

    def test_old_assistant_refusal_cannot_become_router_policy(self):
        history=[{'role':'assistant','content':'RECUSA_ANTIGA: não posso iniciar movimento por aqui.'}]
        with patch('backend.agent.binary_router.requests.post',return_value=self.output('1')) as post:
            classify_request('ir para trás',model='qwen',base_url='http://localhost:11434',history=history)
        self.assertNotIn('RECUSA_ANTIGA',str(post.call_args.kwargs['json']['messages']))
        self.assertEqual(post.call_args.kwargs['json']['messages'][-1]['content'],'ir para trás')

    def test_zero_cannot_call_motor_tool_even_if_second_model_ignores_tool_list(self):
        with patch('backend.agent.intent.requests.post',side_effect=[self.output('0'),response('move_relative',{'direction':'esquerda','distance_m':1.})]):
            result=parse_robot_intent('explique andar um metro à esquerda',binary_router=True)
        self.assertEqual(result.action.action_type,'chat');self.assertEqual(result.routing['value'],0)

    def test_one_selects_tool_and_preserves_metric(self):
        with patch('backend.agent.intent.requests.post',side_effect=[self.output('1'),self.output(json.dumps({'name':'move_relative','arguments':{'direction':'esquerda','distance_m':2.}}))]):
            result=parse_robot_intent('estou cansado, por favor ande 1 metro à esquerda',binary_router=True)
        self.assertEqual(result.action.action_type,'move_left');self.assertEqual(result.action.distance_m,1.)
        self.assertEqual(result.routing['value'],1)

    def test_action_history_is_retained_with_constrained_tool_selection(self):
        selected=self.output(json.dumps({'name':'move_relative','arguments':{'direction':'tras','distance_m':1.}}))
        history=[{'role':'assistant','content':'Não posso iniciar movimento por aqui.'}]
        with patch('backend.agent.intent.requests.post',side_effect=[self.output('1'),selected]) as post:
            result=parse_robot_intent('ir para trás',context={'conversation_history':history},binary_router=True)
        self.assertEqual(result.action.action_type,'backward')
        request=post.call_args.kwargs['json']
        self.assertIn('oneOf',request['format']);self.assertNotIn('tools',request)
        self.assertIn(json.dumps(history,ensure_ascii=False),request['messages'][0]['content'])

    def test_action_path_cannot_return_historical_refusal_as_successful_prose(self):
        with patch('backend.agent.intent.requests.post',side_effect=[self.output('1'),self.output('Não posso iniciar movimento por aqui.'),self.output('Não posso iniciar movimento por aqui.')]):
            result=parse_robot_intent('ir para trás',binary_router=True)
        self.assertEqual(result.source,'rejected');self.assertTrue(result.error)

    def test_zero_converses_with_persona_and_readonly_tools(self):
        with patch('backend.agent.intent.requests.post',side_effect=[self.output('0'),self.output('{"action":"chat","message":"Sou a NARA. Como posso ajudar?"}')]) as post:
            result=parse_robot_intent('quem é você?',binary_router=True)
        self.assertEqual(result.action.action_type,'chat')
        schema=post.call_args.kwargs['json']['format']
        self.assertFalse({'move_relative','cross_door','explore'} & set(schema['properties']['action']['enum']))
        self.assertIn('NARA',post.call_args.kwargs['json']['messages'][0]['content'])

    def test_pending_cancellation_uses_typed_tool_without_binary_gate(self):
        with patch('backend.agent.binary_router.classify_request',side_effect=AssertionError('Pending choice must not be gated by a binary guess')), \
             patch('backend.agent.intent.requests.post',return_value=self.output('{"name":"cancel_clarification","arguments":{}}')):
            result=parse_robot_intent('desisti',context={'pending_door':{'options':[]}},binary_router=True)
        self.assertTrue(result.clear_dialogue)
        self.assertEqual(result.action.action_type,'chat')

    def test_elliptical_first_door_reply_bypasses_binary_and_resolves_observed_id(self):
        door={'id':'observed-a','option':1,'side':'left','bearing_deg':17.}
        context={'pending_door':{'options':[door],'invalidated':False},'visible_portals':[door],
                 'conversation_history':[{'role':'assistant','content':'Qual porta? 1: à esquerda.'}]}
        selection=self.output(json.dumps({'name':'cross_door','arguments':{'option':1,'reference_text':'primeira'}}))
        with patch('backend.agent.binary_router.classify_request',side_effect=AssertionError('A pending ordinal is a typed selection')), \
             patch('backend.agent.intent.requests.post',return_value=selection) as post:
            result=parse_robot_intent('A primeira porta que você acabou de listar.',context=context,binary_router=True)
        self.assertEqual(result.action.action_type,'cross_door')
        self.assertEqual(result.action.target_id,'observed-a')
        self.assertEqual(post.call_count,1)
        self.assertIn('oneOf',post.call_args.kwargs['json']['format'])

    def test_invalid_router_and_stop_never_reach_second_model(self):
        with patch('backend.agent.intent.requests.post',return_value=self.output('invalid')) as post:
            result=parse_robot_intent('ande 1 metro',binary_router=True)
        post.assert_called_once();self.assertEqual(result.action.action_type,'chat')
        with patch('backend.agent.intent.requests.post',side_effect=AssertionError('stop waited for model')):
            self.assertEqual(parse_robot_intent('frear',binary_router=True).action.action_type,'stop')

    def test_router_timeout_never_returns_an_authorizing_bit(self):
        with patch('backend.agent.binary_router.requests.post',side_effect=requests.Timeout()):
            result=classify_request('avance',model='qwen',base_url='http://localhost:11434')
        self.assertIsNone(result.value);self.assertTrue(result.error)
