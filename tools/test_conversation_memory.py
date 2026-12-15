import sys
import unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.agent.conversation import ConversationMemory,prompt_history
from backend.agent.intent import parse_robot_intent
from test_intent_parser import response


class ConversationTests(unittest.TestCase):
    def test_twenty_messages_retained_and_ten_recent_sent_to_model(self):
        memory=ConversationMemory()
        for n in range(14):
            ticket,_=memory.begin('a',f'pergunta {n}')
            memory.finish('a',ticket,f'resposta {n}')
        _,history=memory.begin('a','agora')
        self.assertEqual(len(history),20)
        self.assertEqual(history[0]['content'],'pergunta 4')
        with patch('backend.agent.intent.requests.post',return_value=response(content='Resposta contextual.')) as infer:
            parse_robot_intent('agora',context={'conversation_history':history},binary_router=False)
        messages=infer.call_args.kwargs['json']['messages']
        self.assertEqual(messages[-11:-1],prompt_history(history))
        self.assertEqual(messages[-1]['content'],'agora')

    def test_sessions_isolated_and_no_unfinished_result_claim(self):
        memory=ConversationMemory()
        ticket,_=memory.begin('a','ande 1 metro')
        _,other=memory.begin('b','quem sou eu?')
        self.assertEqual(other,[])
        _,inflight=memory.begin('a','já chegou?')
        self.assertEqual(inflight,[])
        memory.finish('a',ticket,'Bloqueado; nenhum movimento.')
        _,history=memory.begin('a','o que houve?')
        self.assertIn('Bloqueado',history[-1]['content'])
        self.assertNotIn('chegou',str(history))

    def test_bounded_memory_and_copy_cannot_change_saved_message(self):
        memory=ConversationMemory(capacity=2)
        ticket,_=memory.begin('a','segredo a');memory.finish('a',ticket,'ok')
        _,history=memory.begin('a','consulta');history[0]['content']='alterado'
        t,_=memory.begin('b','b');memory.finish('b',t,'b')
        memory.begin('c','c')
        self.assertEqual(len(memory.entries),2)
        self.assertEqual(memory.entries['a']['turns'][0]['text'],'segredo a')
        self.assertNotIn('b',memory.entries)

    def test_long_messages_are_bounded_without_changing_roles(self):
        result=prompt_history([{'role':'system','content':'rogue'},{'role':'user','content':'a'*2000}])
        self.assertEqual(result,[{'role':'user','content':'a'*600+'…'}])
