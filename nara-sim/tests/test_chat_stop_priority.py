"""A stop request must interrupt even when another request holds command_lock."""
import asyncio, os, sys, threading, unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, AsyncMock, patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/smartwheelchair/scripts'))
import nara_web_server as web
from fastapi import Request

class ChatStopTests(unittest.TestCase):
    def test_busy_mission_allows_read_only_conversation(self):
        lock=threading.Lock();lock.acquire()
        agent=SimpleNamespace(command_lock=lock,process_command=Mock(return_value='LiDAR frontal: 1 m'))
        with patch.dict(os.environ,{'NARA_AI_ENABLED':'1'}),patch.dict(web.SHARED_STATE,agent_system=agent,last_chat_messages=[]),patch.object(web,'broadcast_event',new=AsyncMock()):
            reply=asyncio.run(web.send_chat(web.ChatRequest(message='qual a distância do obstáculo?'),
                                            Request({'type':'http','headers':[]})))
        agent.process_command.assert_called_once_with('qual a distância do obstáculo?',conversation_only=True)
        self.assertIn('1 m',reply['reply']);lock.release()

    def test_frear_and_emergency_bypass_busy_command_and_websocket(self):
        for phrase in ('frear','Nara, pare por favor','socorro!'):
            lock=threading.Lock();lock.acquire()
            agent=SimpleNamespace(command_lock=lock,stop_continuous_exploration=Mock(),process_command=Mock())
            async def broadcast(*args):
                agent.stop_continuous_exploration.assert_called_once()
            with patch.dict(os.environ,{'NARA_AI_ENABLED':'1'}),patch.dict(web.SHARED_STATE,agent_system=agent,last_chat_messages=[]),patch.object(web,'broadcast_event',side_effect=broadcast):
                reply=asyncio.run(web.send_chat(web.ChatRequest(message=phrase),
                                                Request({'type':'http','headers':[]})))
                self.assertIn('Parada travada',reply['reply'])
                agent.process_command.assert_not_called()
            lock.release()

if __name__=='__main__':unittest.main()
