"""Actual Qwen/LangGraph/Nav2 arrival using only a previously observed map.

Requires the isolated trial domain; never moves the operator's simulation.
"""
import hashlib,json,os,sys,threading,time
from pathlib import Path
from unittest.mock import patch
import rclpy
from rclpy.executors import MultiThreadedExecutor

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'nara-sim/src/smartwheelchair/scripts'))
from nara_agent_node import NaraRosNode
from backend.agent.graph import NaraAgentSystem
from backend.agent.state import RobotAction
from backend.agent.intent import ParsedIntent


def run(folder,map_root):
    if os.getenv('ROS_DOMAIN_ID')!='216' or os.getenv('GZ_PARTITION')!='nara_table_navigation_validation':raise SystemExit('Isolated trial required')
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);map_root=Path(map_root).resolve();map_root.relative_to(folder.parent.resolve())
    assert (map_root/'active.json').exists()
    os.environ.update(NARA_AI_ENABLED='0',NARA_MAP_STORE=str(map_root))
    rclpy.init();node=NaraRosNode('alfa');agent=NaraAgentSystem(node)
    executor=MultiThreadedExecutor(4);executor.add_node(node);thread=threading.Thread(target=executor.spin,daemon=True);thread.start()
    try:
        deadline=time.monotonic()+45.
        while time.monotonic()<deadline:
            nav=node.navigation.snapshot();localized=node.mapping.persistence_status.get('localization')
            if nav['server_ready'] and nav['grid'] and localized!='awaiting_slam_relocalization':break
            time.sleep(.2)
        snapshot=node.mapping.snapshot(1);(folder/'memory-input.json').write_text(json.dumps(snapshot,indent=2,ensure_ascii=False))
        assert snapshot['persistence']['localization']=='slam_session_continued',snapshot['persistence']
        tables={o['id'] for o in snapshot['objects'] if o.get('affordance')=='table_approach' and o['semantic_status']=='multi_view_supported'}
        assert tables,'No supported measured table; do not fabricate a target'
        assert node.resume_robot()
        deadline=time.monotonic()+3.
        while time.monotonic()<deadline and not (node.bridge_ack_epoch==node.motion_epoch and node.bridge_ack_enabled):time.sleep(.05)
        assert node.bridge_ack_epoch==node.motion_epoch and node.bridge_ack_enabled
        def remote_parse(text,**kwargs):
            context=kwargs.get('context',{});nonce=os.urandom(16).hex()
            digest=hashlib.sha256(json.dumps(context,sort_keys=True).encode()).hexdigest()
            (folder/'intent-request.json').write_text(json.dumps({'nonce':nonce,'text':text,'context':context,'context_sha256':digest},ensure_ascii=False))
            deadline=time.monotonic()+40.
            while time.monotonic()<deadline:
                try:response=json.loads((folder/'intent-response.json').read_text())
                except (OSError,ValueError):time.sleep(.1);continue
                if response.get('nonce')!=nonce:time.sleep(.1);continue
                assert response['context_sha256']==digest
                return ParsedIntent(RobotAction.model_validate(response['action']),response['source'],error=response.get('error',''),routing=response.get('routing'))
            raise TimeoutError('Host Qwen did not return the bound intent')
        initial={'user_input':'me leve até a mesa mais próxima','motion_epoch':node.motion_epoch,
            'conversation_id':'remembered-table-trial','conversation_history':[],
            'action_plan':None,'safety_approved':True,'safety_reason':'','execution_result':'','final_reply':''}
        with patch('backend.agent.graph.parse_robot_intent',side_effect=remote_parse):final=agent.graph.invoke(initial)
        (folder/'command.json').write_text(json.dumps({'action':final['action_plan'].model_dump(),'reply':final['final_reply']},indent=2,ensure_ascii=False))
        assert final['action_plan'].action_type=='navigate_to_landmark' and final['action_plan'].target_id in tables
        deadline=time.monotonic()+120.
        while node.navigation.active and time.monotonic()<deadline:time.sleep(.1)
        result=node.navigation.snapshot()
        (folder/'arrival.json').write_text(json.dumps({'scope':__doc__,'navigation':result,
            'map_id':snapshot['persistence']['map_id'],'pose':[node.current_x,node.current_y,node.current_yaw]},indent=2,ensure_ascii=False))
        assert result['status']=='succeeded',result
        print('REMEMBERED_TABLE_QWEN_NAV2_OK',flush=True)
    finally:
        node.stop_robot()
        with node.mapping.lock:node.mapping.suspended=True;node.mapping.generation+=1
        node.mapping.close()
        for name in ('summary_worker','door_worker','worker','geometry_worker'):getattr(node.mapping,name).shutdown(wait=True,cancel_futures=True)
        executor.shutdown(timeout_sec=10);thread.join(timeout=3);node.destroy_node();rclpy.shutdown()


if __name__=='__main__':run(*sys.argv[1:3])
