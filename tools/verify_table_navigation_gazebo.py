"""Sensor/table/Nav2 trial in the isolated evaluation container only.

Observation mode uses a broad test ROI to inspect sensor geometry. Execution
replays archived Antigravity responses bound to the RGB-D capture. Older
responses were generated from a 480x360 resize of that same capture.
Occupancy, TF, localization and movement use the actual ROS pipeline.
"""
import json
import os
from pathlib import Path
import sys
import threading
import time
import base64
import hashlib
from unittest.mock import patch as patch_transport

import cv2
import numpy as np
import rclpy
from rclpy.executors import MultiThreadedExecutor

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'nara-sim/src/smartwheelchair/scripts'))
from nara_agent_node import NaraRosNode
from nara_object_surfaces import horizontal_patch


def archived_image_hash(rgb):
    image = cv2.resize(rgb, (480, 360))
    ok, jpeg = cv2.imencode('.jpg', cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    if not ok:
        raise ValueError('Could not encode the archived RGB capture')
    return hashlib.sha256(jpeg.tobytes()).hexdigest()


def run(folder,*,capture_views=False,execute=False,text_command=False):
    if os.getenv('ROS_DOMAIN_ID')!='216' or os.getenv('GZ_PARTITION')!='nara_table_navigation_validation':
        raise SystemExit('Requires the isolated table evaluation domain/partition')
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    # Fresh semantic session for each replay; never relabel saved coordinates
    # as localized when a SLAM publisher has not revalidated their identity.
    if capture_views or execute:
        os.environ['NARA_MAP_STORE']=str(folder/('capture-map' if capture_views else 'execution-map')/str(time.time_ns()))
    rclpy.init();node=NaraRosNode('alfa')
    executor=MultiThreadedExecutor(4);executor.add_node(node)
    thread=threading.Thread(target=executor.spin,daemon=True);thread.start()
    def resume():
        assert node.resume_robot(),'Could not request isolated control release'
        epoch=node.motion_epoch;deadline=time.monotonic()+2.
        # Same acknowledgement contract as the real /api/control/resume.
        # resume_robot requests a lease; it is not itself a bridge receipt.
        while time.monotonic()<deadline:
            if node.motion_epoch!=epoch or node.stop_requested:break
            if node.bridge_ack_epoch==epoch and node.bridge_ack_enabled and time.monotonic()-node.bridge_ack_time<.5:return
            time.sleep(.02)
        node.stop_robot();raise RuntimeError('Isolated bridge did not confirm this release epoch')
    report={'scope':'actual Gazebo sensors and SLAM; test table label, no semantic recognition claim'}
    try:
        deadline=time.monotonic()+60.
        while time.monotonic()<deadline:
            if node.mapping.packet is not None and node.navigation.grid is not None:break
            time.sleep(.2)
        if node.mapping.packet is None:raise RuntimeError('No synchronized RGB-D/TF: '+json.dumps(node.mapping.status))
        if node.navigation.grid is None:raise RuntimeError('No SLAM occupancy grid')
        with node.mapping.lock:packet=node.mapping.packet
        rgb,depth,k,transform,stamp,received=packet
        assert time.monotonic()-received<2.,'Stale RGB-D'
        np.savez_compressed(folder/'camera.npz',rgb=rgb,depth=depth,k=k,transform=transform,stamp=stamp)
        cv2.imwrite(str(folder/'camera.jpg'),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
        patch=horizontal_patch(depth,k,transform,[0.,0.,1.,1.])
        report.update(surface=patch,pose=[node.current_x,node.current_y,node.current_yaw],
            map=node.navigation.meta,navigator_active=node.navigation.navigator_active,
            safety_bridge=node.safety_bridge_status,sensor=node.mapping.status)
        (folder/'observed.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
        assert patch is not None,'No measured horizontal surface'
        print(json.dumps({k:report[k] for k in ('pose','navigator_active','safety_bridge')}),flush=True)
        print('MEASURED_TABLE_POINTS',len(patch['points']),flush=True)
        if capture_views:
            resume()
            records=[]
            for i in range(3):
                if i:
                    ok,detail=node.execute_motion(.12,0.,15.,distance_m=.65,expected_epoch=node.motion_epoch)
                    assert ok,detail
                stopped=time.monotonic();time.sleep(.5)
                prepared=node.mapping._prepare_capture()
                assert prepared is not None,'No capture-time pose'
                packet,capture=prepared;assert packet[-1]>stopped,'Capture predates stopping'
                rgb,depth,k,transform,stamp,_=packet
                np.savez_compressed(folder/f'view-{i}.npz',rgb=rgb,depth=depth,k=k,transform=transform,stamp=stamp)
                ok,encoded=cv2.imencode('.jpg',cv2.cvtColor(cv2.resize(rgb,(480,360)),cv2.COLOR_RGB2BGR));assert ok
                (folder/f'view-{i}.jpg').write_bytes(encoded.tobytes())
                records.append({'index':i,'capture':capture,'image_sha256':hashlib.sha256(encoded.tobytes()).hexdigest()})
                (folder/'captures.json').write_text(json.dumps(records,indent=2))
                print('CAPTURED_VIEW',i,json.dumps(capture),flush=True)
            ok,detail=node.execute_motion(-.10,0.,15.,distance_m=.8,expected_epoch=node.motion_epoch)
            assert ok,detail
        if execute:
            from backend.agent.graph import NaraAgentSystem
            from backend.agent.state import RobotAction
            from backend.agent.visual_observation import VisualObservation
            os.environ['NARA_VLM_PROVIDER']='antigravity'
            agent=NaraAgentSystem(node)
            if text_command:
                resume()
                ok,detail=node.execute_motion(-.10,0.,15.,distance_m=.8,expected_epoch=node.motion_epoch)
                assert ok,detail
            for record in json.loads((folder/'captures.json').read_text()):
                i=record['index'];archive=np.load(folder/f'view-{i}.npz')
                answer=json.loads((folder/f'answer-{i}.json').read_text())
                packet=tuple(archive[n] for n in ('rgb','depth','k','transform'))+(float(archive['stamp']),time.monotonic())
                rgb = packet[0]
                assert answer['evaluation_capture']['image_sha256'] == record['image_sha256'], 'Response/capture mismatch'
                assert archived_image_hash(rgb) == record['image_sha256'], 'Archived RGB/JPEG mismatch'
                VisualObservation.model_validate(answer['answer'])
                replay_calls = []
                def replay(image):
                    decoded = cv2.imdecode(np.frombuffer(base64.b64decode(image, validate=True), np.uint8), cv2.IMREAD_COLOR)
                    if decoded is None:
                        raise ValueError('Missing inference image')
                    # Re-encode the very same capture at the selected provider
                    # resolution. The old hash above authenticates its input.
                    h, w = decoded.shape[:2]
                    current = rgb if rgb.shape[:2] == (h, w) else cv2.resize(rgb, (w, h))
                    ok, encoded = cv2.imencode('.jpg', cv2.cvtColor(current, cv2.COLOR_RGB2BGR))
                    assert ok and encoded.tobytes() == base64.b64decode(image), 'Current inference image did not come from this capture'
                    replay_calls.append(True)
                    return answer
                capture=record['capture'].copy()
                for key in ('region_id','visit_id','visit_time'):capture.pop(key,None)
                with patch_transport('backend.agent.advisor_client.inspect_image',side_effect=replay):
                    node.mapping._infer(packet,'antigravity',capture,node.mapping.generation,node.mapping.map,node.mapping.memory)
                assert replay_calls == [True] and node.mapping.status['job']=='done' and node.mapping.status['vlm']['state']=='ready',node.mapping.status
            snap=node.mapping.snapshot(1)
            tables=[o for o in snap['objects'] if o.get('affordance')=='table_approach' and o['semantic_status']=='multi_view_supported']
            (folder/'perception-replay.json').write_text(json.dumps(snap,indent=2,ensure_ascii=False))
            assert len(tables)==1,[(o['id'],o['label'],o['semantic_status']) for o in snap['objects']]
            # Preserve the inputs to approach selection even if it refuses
            # every candidate, so unknown and occupied cells can be replayed.
            surface = node.mapping.table_surface_points(tables[0]['id'])
            with node.navigation.lock:
                np.savez_compressed(folder/'approach-inputs.npz', grid=node.navigation.grid,
                                    meta=json.dumps(node.navigation.meta), surface=surface,
                                    pose=snap['semantic_memory']['last_visit_pose'])
            resume()
            if text_command:
                from backend.agent.intent import ParsedIntent
                def remote_parse(text,**kwargs):
                    nonce=os.urandom(16).hex();context=kwargs.get('context',{})
                    digest=hashlib.sha256(json.dumps(context,sort_keys=True).encode()).hexdigest()
                    (folder/'intent-request.json').write_text(json.dumps({'nonce':nonce,'text':text,'context':context,'context_sha256':digest},ensure_ascii=False))
                    deadline=time.monotonic()+35.
                    while time.monotonic()<deadline:
                        try:response=json.loads((folder/'intent-response.json').read_text())
                        except (OSError,ValueError):time.sleep(.1);continue
                        if response.get('nonce')!=nonce:time.sleep(.1);continue
                        assert response['context_sha256']==digest,'Intent context changed'
                        action=RobotAction.model_validate(response['action'])
                        return ParsedIntent(action,response['source'],error=response.get('error',''),routing=response.get('routing'))
                    raise TimeoutError('Host Qwen intent response absent')
                initial={'user_input':'me leve até a mesa','motion_epoch':node.motion_epoch,
                    'conversation_id':'isolated-table-trial','conversation_history':[],
                    'action_plan':None,'safety_approved':True,'safety_reason':'','execution_result':'','final_reply':''}
                with patch_transport('backend.agent.graph.parse_robot_intent',side_effect=remote_parse):
                    final=agent.graph.invoke(initial)
                action=final['action_plan']
                (folder/'text-command-result.json').write_text(json.dumps({'text':initial['user_input'],
                    'action':action.model_dump(),'reply':final['final_reply'],'intent_source':final.get('intent_source')},indent=2,ensure_ascii=False))
                assert action.action_type=='navigate_to_landmark' and action.target_id==tables[0]['id'],action
                reply={'execution_result':final['execution_result'],'final_reply':final['final_reply']}
            else:
                state={'action_plan':RobotAction(action_type='navigate_to_landmark',target_id=tables[0]['id'],explanation='Aproximar da mesa observada em três vistas'),
                       'user_input':'me leve até a mesa','motion_epoch':node.motion_epoch}
                reply=agent.node_semantic_goal(state)
            print('TABLE_DISPATCH',json.dumps(reply,ensure_ascii=False),flush=True)
            assert node.navigation.active,reply
            deadline=time.monotonic()+100.
            while node.navigation.active and time.monotonic()<deadline:time.sleep(.1)
            result=node.navigation.snapshot()
            (folder/'arrival.json').write_text(json.dumps({'dispatch':reply,'navigation':result,
                'pose':[node.current_x,node.current_y,node.current_yaw],
                'text_command_tested':text_command,
                'scope':'Archived Antigravity responses tied to original capture hashes, current LiDAR SLAM and real Nav2/Gazebo; optional live Qwen parser over host file transport; no HMI browser command'},indent=2,ensure_ascii=False))
            assert result['status']=='succeeded',result
            print('TABLE_NAV2_GAZEBO_OK',flush=True)
    finally:
        node.stop_robot();executor.shutdown(timeout_sec=3);thread.join(timeout=3)
        node.destroy_node();rclpy.shutdown()


if __name__=='__main__':run(sys.argv[1],capture_views='--capture-views' in sys.argv,execute='--execute' in sys.argv,text_command='--text-command' in sys.argv)
