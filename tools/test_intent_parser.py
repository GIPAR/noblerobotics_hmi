"""Native tool contracts; fixtures never contact Ollama, ROS or actuators."""
import json
import statistics
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import Mock,patch
import requests
from pydantic import ValidationError
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.agent.intent import parse_robot_intent,MoveArguments
from backend.agent.state import RobotAction

ACCEPTANCE_CASES=[('pare a cadeira','stop',None),('frear','stop',None),('socorro','stop',None),
 ('ande 2 metros','forward',2.),('avance 1,5 m','forward',1.5),('recue 50 cm','backward',.5),
 ('vire à esquerda','turn_left',None),('descreva o que a câmera vê','describe_scene',None),
 ('explore o laboratório','explore',None),('quais objetos já foram mapeados?','query_map',None)]

def response(name=None,args=None,content='',**envelope):
 reply=Mock();message={'content':content}
 if name:message['tool_calls']=[{'function':{'name':name,'arguments':args if args is not None else {}}}]
 reply.json.return_value={'message':message,**envelope};return reply

class IntentParserTests(unittest.TestCase):
 def test_generic_yes_cannot_choose_between_two_manual_door_options(self):
  context={'pending_manual_door':{'door_id':'observed-glass','kind':'glass_sliding','invalidated':False}}
  with patch('backend.agent.intent.requests.post',side_effect=AssertionError('Generic assent needs clarification')):
   for text in ('sim','Sim!','ok','pode sim','sim por favor'):
    result=parse_robot_intent(text,context=context,binary_router=True)
    self.assertEqual(result.action.action_type,'chat');self.assertIsNone(result.action.target_id)
 def test_manual_door_choice_is_typed_uses_pending_id_and_requires_current_context(self):
  context={'pending_manual_door':{'door_id':'observed-glass','kind':'glass_sliding','invalidated':False}}
  for text,choice in [('aproxime do puxador','approach_handle'),('peça ajuda','request_help'),('cancele','cancel')]:
   with patch('backend.agent.intent.requests.post',return_value=response(content=json.dumps({'choice':choice}))):
    result=parse_robot_intent(text,context=context)
    self.assertEqual(result.action.action_type,'assist_door')
    self.assertEqual(result.action.target_id,'observed-glass');self.assertEqual(result.action.door_assistance,choice)
  for data in ({},{'pending_manual_door':{**context['pending_manual_door'],'invalidated':True}}):
   with patch('backend.agent.intent.requests.post',return_value=response('assist_door',{'choice':'approach_handle'})):
    self.assertTrue(parse_robot_intent('aproxime',context=data).error)
  with patch('backend.agent.intent.requests.post',return_value=response(content='{"choice":"forward"}')):
   self.assertTrue(parse_robot_intent('aproxime do puxador',context=context).error)
 def test_manual_door_reuses_unified_context_length_across_text_and_vision_models(self):
  context={'pending_manual_door':{'door_id':'observed-glass','stage':'choice'}}
  model_choice=response(content='{"choice":"approach_handle"}')
  with patch.dict('os.environ',{'NARA_VLM_MODEL':'local-vision'},clear=False):
   for model in ('local-vision','local-text'):
    with self.subTest(model=model),patch('backend.agent.intent.requests.post',return_value=model_choice) as post:
     result=parse_robot_intent('Aproxime a cadeira do puxador para que eu possa segurar.',model=model,context=context)
     self.assertEqual(result.action.door_assistance,'approach_handle')
     payload=post.call_args.kwargs['json']
     self.assertEqual(payload['options']['num_ctx'],8192)
     self.assertIs(payload['think'],False)
     self.assertEqual(payload['keep_alive'],'10m')
  with patch.dict('os.environ',{'NARA_OLLAMA_NUM_CTX':'12288','NARA_OLLAMA_KEEP_ALIVE':'15m'},clear=False):
   with patch('backend.agent.intent.requests.post',return_value=model_choice) as post:
    parse_robot_intent('Aproxime do puxador.',model='local-text',context=context)
    payload=post.call_args.kwargs['json']
    self.assertEqual(payload['options']['num_ctx'],12288)
    self.assertEqual(payload['keep_alive'],'15m')
 def test_manual_door_reports_model_timeout_without_issuing_a_plan(self):
  context={'pending_manual_door':{'door_id':'observed-glass','stage':'choice'}}
  with patch('backend.agent.intent.requests.post',side_effect=requests.ReadTimeout):
   result=parse_robot_intent('Chegue perto do puxador para eu tentar abrir.',context=context)
  self.assertEqual(result.action.action_type,'chat')
  self.assertIsNone(result.action.target_id)
  self.assertIn('tempo limite',result.error)
 def typed(self,result):self.assertEqual(result.action,RobotAction.model_validate(result.action.model_dump()))
 def test_stop_fast_path_independent_of_model(self):
  samples=[]
  with patch('backend.agent.intent.requests.post',side_effect=AssertionError('Unexpected inference')):
   for _ in range(100):
    for text in ('pare','frear','socorro','PARE A CADEIRA!','parada de emergência'):
     start=time.perf_counter();result=parse_robot_intent(text);samples.append((time.perf_counter()-start)*1000)
     self.typed(result);self.assertEqual(result.action.action_type,'stop')
  self.assertLess(sorted(samples)[int(.95*len(samples))],50)
  print(f'Stop classification: median={statistics.median(samples):.3f} ms')
 def test_language_always_goes_to_model_except_stop(self):
  for text,action,distance in ACCEPTANCE_CASES:
   name=action;args={}
   if action in ('forward','backward'):
    name='move_relative';args={'direction':'frente' if action=='forward' else 'tras','distance_m':distance}
   elif action=='turn_left':name='rotate';args={'direction':'esquerda','angle_deg':90.}
   with self.subTest(text=text),patch('backend.agent.intent.requests.post',return_value=response(name,args)) as post:
    result=parse_robot_intent(text);self.typed(result)
    self.assertEqual((result.action.action_type,result.action.distance_m),(action,distance))
    if action=='stop':post.assert_not_called()
    else:post.assert_called_once();self.assertEqual(result.source,'ollama')
 def test_tools_publish_pydantic_arguments_not_motor_velocities(self):
  with patch('backend.agent.intent.requests.post',return_value=response(content='Olá!')) as post:
   result=parse_robot_intent('Oi',model='local-model',context={'robot':'NARA'})
   payload=post.call_args.kwargs['json'];self.assertEqual(payload['model'],'local-model')
   move=next(t['function'] for t in payload['tools'] if t['function']['name']=='move_relative')
   self.assertEqual(move['parameters'],MoveArguments.model_json_schema())
   self.assertNotIn('linear_x',json.dumps(payload['tools']));self.assertEqual(result.action.explanation,'Olá!')
 def test_distance_from_user_survives_wrong_generated_number(self):
  for text,expected in [('ande 20 metros',20.),('dá uma andadinha de 1,5 metros pra frente',1.5),('avance cinco metros',5.)]:
   with self.subTest(text=text),patch('backend.agent.intent.requests.post',return_value=response('move_relative',{'direction':'frente','distance_m':1.})):
    self.assertEqual(parse_robot_intent(text).action.distance_m,expected)
 def test_directions_are_tool_arguments_not_phrase_lookup(self):
  for text,direction,action in [('voltar','tras','backward'),('pofavô anda 2m pra esqurda','esquerda','move_left')]:
   with patch('backend.agent.intent.requests.post',return_value=response('move_relative',{'direction':direction,'distance_m':1.})):
    self.assertEqual(parse_robot_intent(text).action.action_type,action)
 def test_unknown_tools_invalid_arguments_and_extra_motor_fields_fail_closed(self):
  for name,args in [('fly',{}),('move_relative','not JSON'),('move_relative',{'direction':'frente','distance_m':'2'}),
                    ('move_relative',{'direction':'frente','distance_m':float('nan')}),('rotate',{'direction':'tras','angle_deg':90.}),
                    ('move_relative',{'direction':'frente','distance_m':2.,'linear_x':3.})]:
   with self.subTest(args=args),patch('backend.agent.intent.requests.post',return_value=response(name,args)):
    result=parse_robot_intent('avance dois metros');self.typed(result);self.assertTrue(result.error);self.assertEqual(result.action.action_type,'chat')
 def test_limit_and_ambiguous_measurements_never_become_one_metre(self):
  with patch('backend.agent.intent.requests.post',return_value=response('move_relative',{'direction':'frente','distance_m':1.})):
   for text in ['ande 40 metros','ande -2 metros','ande 2 metros e volte 1 metro']:
    result=parse_robot_intent(text);self.assertTrue(result.error);self.assertEqual(result.action.action_type,'chat')
 def test_negated_movement_requires_clarification(self):
  with patch('backend.agent.intent.requests.post',return_value=response('move_relative',{'direction':'esquerda','distance_m':2.})):
   result=parse_robot_intent('não ande 2 metros para esquerda');self.assertTrue(result.error)
 def test_nonmoving_conversation_stays_nonmoving(self):
  with patch('backend.agent.intent.requests.post',return_value=response(content='Qual direção você deseja?')):
   result=parse_robot_intent('ande para lá');self.assertEqual(result.action.action_type,'chat');self.assertFalse(result.error)
 def test_empty_native_reply_retries_a_repeated_request_with_typed_tools(self):
  from backend.agent.binary_router import BinaryDecision
  text='Atravesse a porta à minha frente.'
  context={'visible_portals':[{'id':'portal-1','bearing_deg':0.},{'id':'portal-2','bearing_deg':-25.}],
           'conversation_history':[{'role':'user','content':text},{'role':'assistant','content':'Use Autorizar porta.'}]}
  selection={'name':'cross_door','arguments':{'side':'front','option':None,'reference_text':'à minha frente'}}
  with patch('backend.agent.binary_router.classify_request',return_value=BinaryDecision(1,10.)) as route, \
       patch('backend.agent.intent.requests.post',side_effect=[response(done=True,done_reason='stop'),response(content=json.dumps(selection))]) as post:
   result=parse_robot_intent(text,context=context,binary_router=False)
  self.assertEqual((result.action.action_type,result.action.target_id),('cross_door','portal-1'))
  route.assert_called_once()
  self.assertIn('format',post.call_args.kwargs['json'])

 def test_empty_native_chat_reply_cannot_enter_the_motion_selection_path(self):
  from backend.agent.binary_router import BinaryDecision
  with patch('backend.agent.binary_router.classify_request',return_value=BinaryDecision(0,10.)), \
       patch('backend.agent.intent.requests.post',return_value=response(done=True,done_reason='stop')) as post:
   result=parse_robot_intent('Você já atravessou uma porta?',binary_router=False)
  self.assertEqual(result.action.action_type,'chat')
  self.assertIsNone(result.action.target_id)
  post.assert_called_once()
 def test_portal_id_must_be_observed(self):
  with patch('backend.agent.intent.requests.post',return_value=response('cross_door',{})):
   self.assertEqual(parse_robot_intent('atravesse aquela porta').action.action_type,'chat')
   self.assertEqual(parse_robot_intent('atravesse aquela porta',context={'visible_portals':[{'id':'portal-7'}]}).action.action_type,'cross_door')
 def test_corridor_ordinal_cannot_be_invented_from_observed_door_count(self):
  with patch('backend.agent.intent.requests.post',return_value=response('follow_corridor',{'ordinal':2,'side':'right'})):
   result=parse_robot_intent('atravesse a porta',context={'visible_portals':[{'id':'left'},{'id':'right'}]})
   self.assertEqual(result.action.action_type,'chat');self.assertTrue(result.error)
 def test_multiple_calls_do_not_execute_partial_plan(self):
  reply=response('explore');reply.json.return_value['message']['tool_calls']*=2
  with patch('backend.agent.intent.requests.post',return_value=reply):self.assertTrue(parse_robot_intent('explore e gire').error)
 def test_transport_and_envelope_errors_are_typed(self):
  for error in [requests.Timeout(),requests.ConnectionError(),requests.HTTPError()]:
   with patch('backend.agent.intent.requests.post',side_effect=error):
    result=parse_robot_intent('Olá');self.typed(result);self.assertTrue(result.error)
  for payload in [{},[],{'message':None},{'message':{'tool_calls':'invalid'}}, {'done':False,'message':{}}, {'done_reason':'length','message':{}}]:
   reply=Mock();reply.json.return_value=payload
   with patch('backend.agent.intent.requests.post',return_value=reply):self.assertTrue(parse_robot_intent('Olá').error)
 def test_empty_input_never_calls_model(self):
  with patch('backend.agent.intent.requests.post',side_effect=AssertionError('Unexpected inference')):
   for text in ['',None,123]:self.assertTrue(parse_robot_intent(text).error)
 def test_robot_action_rejects_invalid_physical_parameters(self):
  for fields in [dict(action_type='forward'),dict(action_type='forward',distance_m=21),dict(action_type='forward',distance_m=True),dict(action_type='stop',distance_m=2)]:
   with self.assertRaises(ValidationError):RobotAction(explanation='Teste',**fields)

if __name__=='__main__':unittest.main()


def test_pending_number_is_explicit_in_constrained_reference_schema():
 context={'visible_portals':[{'id':'measured-door','bearing_deg':24.}],
          'pending_door':{'invalidated':False,'options':[{'id':'measured-door','option':1,'side':'left','distance_m':None}]}}
 selection={'name':'cross_door','arguments':{'side':'unspecified','option':1,'reference_text':'primeira'}}
 with patch('backend.agent.intent.requests.post',return_value=response(content=json.dumps(selection))) as post:
  result=parse_robot_intent('A primeira porta que você acabou de listar.',context=context,binary_router=True)
 assert result.action.action_type=='cross_door' and result.action.target_id=='measured-door'
 request=post.call_args.kwargs['json']
 tool=next(s for s in request['format']['oneOf'] if s['properties']['name'].get('const')=='cross_door')
 assert 'option' in tool['properties']['arguments']['required']
 assert 'side' in tool['properties']['arguments']['required']
 assert 'null' in str(tool['properties']['arguments']['properties']['option'])


def test_expanded_stop_fast_path_catches_ptbr_variants_without_preposition_false_positives():
 with patch('backend.agent.intent.requests.post',side_effect=AssertionError('Stop must not wait for LLM')):
  for stop_phrase in ('para!','Nara, para!','para tudo','para agora','aborta','abortar missão','trava!','travar'):
   res=parse_robot_intent(stop_phrase)
   assert res.action.action_type=='stop', stop_phrase
   assert res.source=='deterministic'
 # Preposition "para" in normal commands must NOT trigger false e-stop.
 for normal_phrase in ('ande 2 metros para frente','vá para a cadeira','deixa para lá'):
  with patch('backend.agent.intent.requests.post',return_value=response(content='ok')) as post:
   res=parse_robot_intent(normal_phrase)
   assert res.action.action_type!='stop', normal_phrase
   post.assert_called_once()


def test_kv_cache_prefix_strips_jitter_and_avoids_duplicate_tool_json_schemas():
 ctx={
  'telemetry':{'stop_latched':False,'lidar_front_m':2.5,'lidar_age_s':0.123,'navigation_active':False},
  'scene_identity':{'pose':[1.23456,2.34567,0.12345],'pose_received_monotonic_s':9999.123,'epoch':1,'generation':1,'map_id':'m','frame_id':'map'},
  'visible_portals':[{'id':'door-1','bearing_deg':0.,'distance_m':2.5}],
 }
 selection={'name':'move_relative','arguments':{'direction':'frente','distance_m':1.}}
 with patch('backend.agent.intent.requests.post',side_effect=[response(content='1'),response(content=json.dumps(selection),load_duration=1_500_000,prompt_eval_count=320,eval_count=18)]) as post:
  res=parse_robot_intent('ande 1 metro para frente',context=ctx,binary_router=True)
 assert res.action.action_type=='forward'
 assert res.llm_telemetry=={'load_ms':1.5,'prompt_tokens':320,'eval_tokens':18}
 router_payload=post.call_args_list[0].kwargs['json']
 interp_payload=post.call_args_list[1].kwargs['json']
 assert router_payload['options']['num_ctx']==interp_payload['options']['num_ctx']==8192
 assert router_payload['keep_alive']==interp_payload['keep_alive']=='10m'
 assert router_payload['think'] is False and interp_payload['think'] is False
 sys_msg=interp_payload['messages'][0]['content']
 assert 'lidar_age_s' not in sys_msg
 assert 'pose_received_monotonic_s' not in sys_msg
 assert 'Tool definitions:' not in sys_msg  # No duplicate 16-tool JSON schema dump!


def test_pending_route_and_pending_door_priority_ladder_never_empties_tools():
 ctx={
  'pending_route':{'ordinal':2},
  'pending_door':{'options':[{'id':'d1','option':1,'side':'left','distance_m':2.}],'invalidated':False},
 }
 with patch('backend.agent.intent.requests.post',return_value=response('follow_corridor',{'ordinal':2,'side':'right'})) as post:
  res=parse_robot_intent('da direita',context=ctx,binary_router=False)
 assert res.action.action_type=='follow_corridor'
 sent_names={t['function']['name'] for t in post.call_args.kwargs['json']['tools']}
 assert 'follow_corridor' in sent_names


def test_antigravity_transport_timeout_falls_back_to_valid_local_ollama_reply():
 from backend.agent.intent import _read_only_turn
 local=response(content='{"action":"chat","message":"Olá, estou pronta para ajudar."}')
 with patch.dict('os.environ',{'NARA_CONVERSATION_PROVIDER':'antigravity'}), \
      patch('backend.agent.intent.requests.post',return_value=local), \
      patch('backend.agent.advisor_client.consult',side_effect=requests.Timeout()):
  res=_read_only_turn('oi',model='qwen2.5:3b',base_url='http://localhost:11434',context={},history=[])
 assert res.source=='ollama'
 assert res.action.action_type=='chat'
 assert 'pronta para ajudar' in res.action.explanation


def test_manual_door_schemas_all_support_query_visible_doors():
 for stage in ('choice','approaching','at_handle','awaiting_grip','awaiting_consent','complete'):
  ctx={'pending_manual_door':{'door_id':'d1','stage':stage,'choices':['status','cancel']}}
  with patch('backend.agent.intent.requests.post',return_value=response(content='{"choice":"query_visible_doors"}')):
   res=parse_robot_intent('quantas portas você vê?',context=ctx,binary_router=True)
  assert res.action.action_type=='query_visible_doors', stage
