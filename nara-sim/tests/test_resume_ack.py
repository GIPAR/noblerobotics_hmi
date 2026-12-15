import asyncio, sys, time, unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/smartwheelchair/scripts'))
import nara_web_server as web
from fastapi import HTTPException

class ResumeAckTests(unittest.TestCase):
    def test_resume_waits_for_bridge_ack_of_same_epoch(self):
        node=SimpleNamespace(resume_robot=lambda:True,motion_epoch=12,stop_requested=False,
                             bridge_ack_epoch=11,bridge_ack_enabled=False,bridge_ack_time=0.)
        async def run():
            def ack():
                node.bridge_ack_epoch=12;node.bridge_ack_enabled=True;node.bridge_ack_time=time.monotonic()
            asyncio.get_running_loop().call_later(.04,ack)
            with patch.dict(web.SHARED_STATE,ros_node=node):
                start=time.monotonic();result=await web.resume_control()
                self.assertGreaterEqual(time.monotonic()-start,.035)
                self.assertEqual(result['status'],'ready')
        asyncio.run(run())

    def test_stop_during_resume_is_not_overridden(self):
        node=SimpleNamespace(resume_robot=lambda:True,motion_epoch=12,stop_requested=False,
                             bridge_ack_epoch=11,bridge_ack_enabled=False,bridge_ack_time=0.)
        async def run():
            def stop():node.motion_epoch=13;node.stop_requested=True
            asyncio.get_running_loop().call_later(.01,stop)
            with patch.dict(web.SHARED_STATE,ros_node=node):
                with self.assertRaises(HTTPException):await web.resume_control()
        asyncio.run(run())

if __name__=='__main__':unittest.main()
