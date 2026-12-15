import os
import unittest
from unittest.mock import patch,Mock
from backend.agent.intent import _read_only_turn


class AdvisorTests(unittest.TestCase):
    def local_chat(self):
        reply=Mock();reply.json.return_value={'message':{'content':'{"action":"chat","message":"Olá."}'}}
        return reply

    def test_current_door_count_stays_local_even_with_advisor_enabled(self):
        reply=Mock();reply.json.return_value={'message':{'content':'{"action":"query_visible_doors","message":"Consultar batentes atuais."}'}}
        with patch.dict(os.environ,{'NARA_CONVERSATION_PROVIDER':'antigravity'}),patch(
                'backend.agent.intent.requests.post',return_value=reply),patch(
                'backend.agent.advisor_client.consult',side_effect=AssertionError('No remote prose for a sensor query')):
            result=_read_only_turn('quantas portas você vê?',model='qwen',base_url='http://localhost',context={},history=[])
        self.assertEqual(result.source,'ollama');self.assertEqual(result.action.action_type,'query_visible_doors')

    def test_installed_consultant_is_readonly_and_preserves_history(self):
        with patch.dict(os.environ,{'NARA_CONVERSATION_PROVIDER':'antigravity'}),patch('backend.agent.intent.requests.post',return_value=self.local_chat()),patch('backend.agent.advisor_client.consult',return_value={'answer':{'action':'chat','message':'Olá, sou NARA.'}}) as consult:
            result=_read_only_turn('oi',model='qwen',base_url='http://localhost',context={},history=[{'role':'user','content':'meu nome é Aulo'}])
        self.assertEqual(result.source,'antigravity');self.assertEqual(result.action.action_type,'chat')
        self.assertEqual(len(consult.call_args.args[1]),2)

    def test_consultant_cannot_output_motor_action(self):
        with patch.dict(os.environ,{'NARA_CONVERSATION_PROVIDER':'antigravity'}),patch('backend.agent.intent.requests.post',return_value=self.local_chat()),patch('backend.agent.advisor_client.consult',return_value={'answer':{'action':'forward','distance_m':10.,'message':'andar'}}):
            result=_read_only_turn('oi',model='qwen',base_url='http://localhost',context={},history=[])
        self.assertEqual(result.action.action_type,'chat');self.assertEqual(result.source,'rejected')

    def test_target_region_client_validates_new_visual_task_without_robot_actions(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import Mock
        from backend.agent.advisor_client import inspect_image
        answer={'candidate':'door','bbox':[.1,.1,.9,.9],'state':'unknown','kind':'unknown','description':'Esquadria.'}
        response=Mock();response.json.return_value={'answer':answer}
        with tempfile.TemporaryDirectory() as folder:
            token=Path(folder)/'token';token.write_text('test-token')
            with patch.dict(os.environ,{'NARA_ADVISOR_TOKEN_FILE':str(token)}),patch('backend.agent.advisor_client.requests.post',return_value=response) as request:
                result=inspect_image('pixels',task='door_region',context_image_base64='same-capture')
                self.assertEqual(result['answer'],answer)
                self.assertEqual(request.call_args.kwargs['json'],{'image_base64':'pixels','task':'door_region','context_image_base64':'same-capture'})
                response.json.return_value={'answer':{**answer,'distance_m':2.}}
                with self.assertRaises(ValueError):inspect_image('pixels',task='door_region')
