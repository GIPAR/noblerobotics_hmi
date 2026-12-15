"""Live RGB-D -> installed visual advisor -> local Qwen -> Nav2 handle arrival.

Runs only in the isolated navigation fixture. No world/model coordinates or
fixture labels enter perception, dialogue or goal selection. The host relays
actual vision/model calls because this container has no network access.
"""
import base64,hashlib,json,math,os,sys,threading,time
from collections import deque
from pathlib import Path
from unittest.mock import patch
import cv2,numpy as np,rclpy
from rclpy.executors import MultiThreadedExecutor
from geometry_msgs.msg import Twist
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'nara-sim/src/smartwheelchair/scripts'))
from nara_agent_node import NaraRosNode
from backend.agent.graph import NaraAgentSystem
from backend.agent.intent import ParsedIntent
from backend.agent.state import RobotAction
from backend.agent.motion import turn_by_angle


def run(folder,continued_map=None,stationary=False,inspection_advance=0.,staged=False,parallax_scan=False,initial_scan=False,follow_handle=False):
    if os.getenv('ROS_DOMAIN_ID')!='216' or os.getenv('GZ_PARTITION')!='nara_table_navigation_validation':raise SystemExit('Isolated trial required')
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    map_root=Path(continued_map) if continued_map else folder/'semantic-map'
    if continued_map:
        map_root.resolve().relative_to(folder.parent.resolve())
        assert (map_root/'active.json').exists(), 'A previous observed session is required'
    os.environ.update(NARA_AI_ENABLED='0',NARA_VLM_PROVIDER='antigravity',NARA_MAP_STORE=str(map_root),
        NARA_HANDLE_NAV_BT=str(ROOT/'nara-sim/src/smartwheelchair/config/handle_approach.xml'),
        NARA_HANDLE_REACH_PROFILE=str(ROOT/'nara-sim/src/smartwheelchair/config/handle_reach_study.json'))
    if staged:
        profile=json.loads(Path(os.environ['NARA_HANDLE_REACH_PROFILE']).read_text())
        profile['staging_distance_m']=.6
        configured=folder/'staged-reach-profile.json';configured.write_text(json.dumps(profile,indent=2))
        os.environ['NARA_HANDLE_REACH_PROFILE']=str(configured)
        os.environ['NARA_HANDLE_NAV_ROUTE_BT']=str(ROOT/'nara-sim/src/smartwheelchair/config/handle_staged_approach.xml')
    rclpy.init();node=NaraRosNode('alfa');agent=NaraAgentSystem(node)
    executor=MultiThreadedExecutor(4);executor.add_node(node);thread=threading.Thread(target=executor.spin,daemon=True);thread.start()
    sequence=0;passed=False;advisor_patch=None
    commands={};navigation_trace=deque(maxlen=600)
    for channel in ('raw','bounded','safe','final'):
        topic='/noblenara/alfa/cmd_vel'+('' if channel=='final' else '/'+channel)
        node.create_subscription(Twist,topic,lambda m,c=channel:commands.update({c:{'at':time.monotonic(),
            'linear':m.linear.x,'angular':m.angular.z}}),1)
    def wait(predicate,timeout):
        end=time.monotonic()+timeout
        while time.monotonic()<end:
            if predicate():return
            time.sleep(.05)
        raise TimeoutError('Handle trial condition not reached')
    def current_capture():
        # Exact-stamp TF can arrive after the camera callback, especially just
        # after SLAM optimization. Wait for a NEW synchronized packet rather
        # than failing the study on one transient None or reusing old pixels.
        selected=[None]
        def ready():
            selected[0]=node.mapping._prepare_capture()
            return selected[0] is not None
        try:wait(ready,4.)
        except TimeoutError:
            with node.mapping.lock:
                packet=node.mapping.packet
                diagnostics={'packet_age_s':time.monotonic()-packet[-1] if packet else None,
                    'resume_pending':getattr(node.mapping.memory,'resume_pending',None),
                    'suspended':node.mapping.suspended,'status':dict(node.mapping.status),
                    'persistence':dict(node.mapping.persistence_status)}
            (folder/'capture-unavailable.json').write_text(json.dumps(diagnostics,ensure_ascii=False,indent=2))
            raise
        return selected[0]
    def remote(kind,data):
        nonlocal sequence
        sequence+=1;nonce=os.urandom(16).hex()
        digest=hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()
        request=folder/f'request-{sequence:04d}.json';response=folder/f'response-{sequence:04d}.json'
        temporary=request.with_suffix('.tmp')
        temporary.write_text(json.dumps({'kind':kind,'nonce':nonce,'payload':data,'sha256':digest},ensure_ascii=False))
        temporary.replace(request)
        wait(lambda:response.exists(),65.)
        result=json.loads(response.read_text());assert result['nonce']==nonce and result['sha256']==digest
        if result.get('error'):raise RuntimeError(result['error'])
        return result['result']
    def inspect(image,*,task='scene',context_image_base64=None):
        data={'image_base64':image,'task':task}
        if context_image_base64 is not None:data['context_image_base64']=context_image_base64
        return remote('vision',data)
    def interpret(text,**kwargs):
        result=remote('intent',{'text':text,'context':kwargs.get('context',{})})
        return ParsedIntent(RobotAction.model_validate(result['action']),result['source'],error=result.get('error',''),
            routing=result.get('routing'),door_options=result.get('door_options'),
            landmark_options=result.get('landmark_options'),clear_dialogue=result.get('clear_dialogue',False))
    try:
        wait(lambda:node.mapping._prepare_capture() is not None and node.navigation.grid is not None and node.navigation.snapshot()['server_ready'],60.)
        wait(lambda:time.monotonic()-node.last_scan_time<.5 and time.monotonic()-node.safety_bridge_time<.5,10.)
        assert node.resume_robot()
        wait(lambda:node.bridge_ack_enabled and node.bridge_ack_epoch==node.motion_epoch,3.)
        if not continued_map and not stationary:
            ok,detail=node.execute_motion(.10,0.,15.,distance_m=.95,expected_epoch=node.motion_epoch)
            assert ok,detail
        elif continued_map:
            observed_snapshot=node.mapping.snapshot(1)
            observed=observed_snapshot.get('closed_doors',[])
            assert len(observed)==1,'Continuation must not pick an unobserved fixture'
            pose_map=observed_snapshot['semantic_memory']['last_visit_pose']
            assert pose_map,'Need a current observed robot pose in the SAME map as the door'
            dx,dy=observed[0]['position'][0]-pose_map[0],observed[0]['position'][1]-pose_map[1]
            angle=math.atan2(math.sin(math.atan2(dy,dx)-pose_map[2]),math.cos(math.atan2(dy,dx)-pose_map[2]))
            assert abs(angle)<.6,'Test recentering must stay in the observed sector'
            if not parallax_scan and abs(angle)>.02:
                ok,detail=turn_by_angle(node,angle,node.motion_epoch)
                assert ok,detail
        if inspection_advance:
            assert 0<inspection_advance<=.4,'Bounded test-operator observation advance only'
            ok,detail=node.execute_motion(.08,0.,10.,distance_m=inspection_advance,expected_epoch=node.motion_epoch)
            assert ok,detail
        centre_heading=node.current_yaw if initial_scan else None
        # A negative/ambiguous view is not a reason to force a detection. The
        # test operator requests additional independent angles, bounded at
        # six captures, retaining actual turn/collision checks at every step.
        scan_missions=[]
        for index,offset in enumerate((0.,.30,-.30,.52,-.52,0.)):
            if index and parallax_scan and not (initial_scan and index<=2):
                from nara_handle_approach import inspection_candidates
                prepared=current_capture()
                view_packet,at=prepared
                observed_doors=node.mapping.snapshot(1)['closed_doors']
                door=next((d for d in observed_doors if d.get('handle')),None)
                if door is None and len(observed_doors)==1:door=observed_doors[0]
                assert door,'No unambiguous observed door for next-view selection'
                inspection_target=door.get('handle') or door
                c,s=math.cos(at['yaw']),math.sin(at['yaw'])
                body=np.array([[c,-s,0,at['x']],[s,c,0,at['y']],[0,0,1,0],[0,0,0,1.]])
                calibration=np.linalg.inv(body)@view_packet[3]
                with node.navigation.lock:
                    views=inspection_candidates(inspection_target,door['normal'],node.navigation.grid,node.navigation.meta,
                        [at['x'],at['y'],at['yaw']],calibration,view_packet[2],
                        (view_packet[0].shape[1],view_packet[0].shape[0]),
                        visited=[v['camera_origin'] for v in door.get('handle_views',[]) if 'camera_origin' in v],
                        context_points=door.get('surface_outline_3d'))
                selected=None
                for goal in views[:6]:
                    cost,_=node.navigation.path_cost(goal['x'],goal['y'],goal['yaw'],expected_epoch=node.motion_epoch,timeout=1.)
                    if cost is not None:selected=goal;break
                assert selected,'No observed reachable parallax viewpoint'
                record={'candidate':selected,'source_capture':at,'no_grip_authorized':True};scan_missions.append(record)
                (folder/'inspection-navigation.json').write_text(json.dumps(scan_missions,indent=2))
                ok,reason=node.navigation.send_nav2_goal(selected['x'],selected['y'],selected['yaw'],expected_epoch=node.motion_epoch)
                assert ok,reason
                inspection_trace=[];inspection_deadline=time.monotonic()+70.
                while node.navigation.active and time.monotonic()<inspection_deadline:
                    with node.mapping.memory.lock:
                        pose=list(node.mapping.memory.latest_pose) if node.mapping.memory.latest_pose is not None else None
                    snap=node.navigation.snapshot()
                    inspection_trace.append({'at':time.monotonic(),'pose_map':pose,
                        'pose_odom':[node.current_x,node.current_y,node.current_yaw],
                        'velocity_odom':[node.current_linear_speed,node.current_angular_speed],
                        'bridge':node.safety_bridge_status,'commands':{k:dict(v) for k,v in commands.items()},
                        'map_to_odom':snap.get('map_to_odom'),'feedback':snap.get('feedback'),
                        'status':snap['status'],'plan':snap.get('plan',[])[::5]})
                    time.sleep(.2)
                trace_file=folder/f'inspection-trace-{index}.json'
                trace_file.write_text(json.dumps(inspection_trace,indent=2))
                record['trace_file']=str(trace_file)
                assert not node.navigation.active,'Inspection exceeded the test deadline'
                record['navigation']=node.navigation.snapshot()
                (folder/'inspection-navigation.json').write_text(json.dumps(scan_missions,indent=2))
                assert record['navigation']['status']=='succeeded',record['navigation']
                wait(lambda:abs(node.current_linear_speed)<.003 and abs(node.current_angular_speed)<.005,4.)
            elif index and centre_heading is not None:
                # This is a test operator scan request, not an inferred door pose.
                angle=math.atan2(math.sin(centre_heading+offset-node.current_yaw),math.cos(centre_heading+offset-node.current_yaw))
                ok,detail=turn_by_angle(node,angle,node.motion_epoch)
                assert ok,detail
            stopped=time.monotonic();wait(lambda:node.mapping.packet is not None and node.mapping.packet[-1]>stopped+.35,4.)
            prepared=current_capture()
            packet,capture=prepared
            capture={**capture,'inspection_kind':'requested_door_handle'}
            known=node.mapping.snapshot(1)['closed_doors']
            if len(known)==1:capture['handle_target_id']=known[0]['id']
            with node.mapping.lock:graph_before=dict(node.mapping.slam_poses)
            (folder/f'slam-graph-before-{index}.json').write_text(json.dumps(graph_before,indent=2))
            np.savez_compressed(folder/f'view-{index}.npz',**dict(zip(('rgb','depth','k','transform'),packet[:4])),stamp=packet[4],received_monotonic_s=packet[5])
            cv2.imwrite(str(folder/f'view-{index}.jpg'),cv2.cvtColor(packet[0],cv2.COLOR_RGB2BGR))
            (folder/f'capture-{index}.json').write_text(json.dumps(capture,indent=2))
            # Read-only calibration evidence: independent of the map pose and
            # never a source of world coordinates for the mission.
            from rclpy.time import Time
            from nara_mapping import transform_matrix
            source=capture['odometry_camera']['source_frame_id']
            body_camera=transform_matrix(node.mapping.tf.lookup_transform(
                'noblenara/alfa/robot_footprint',source,Time(nanoseconds=int(packet[4]*1e9))))
            if 'optical' not in source:
                optical=np.eye(4);optical[:3,:3]=[[0,0,1],[-1,0,0],[0,-1,0]]
                body_camera=body_camera@optical
            (folder/f'calibration-{index}.json').write_text(json.dumps({'stamp_s':packet[4],
                'body_to_optical':body_camera.tolist(),'source':'TF sensor calibration only'},indent=2))
            with node.mapping.lock:
                crops=node.mapping.closed_doors.reprojection_candidates(packet,capture,dict(node.mapping.slam_poses))
            (folder/f'crop-proposals-{index}.json').write_text(json.dumps(crops,indent=2))
            with patch('backend.agent.advisor_client.inspect_image',side_effect=inspect):
                node.mapping._infer(packet,'antigravity',capture,node.mapping.generation,node.mapping.map,node.mapping.memory)
            with node.mapping.lock:graph_after=dict(node.mapping.slam_poses)
            (folder/f'slam-graph-after-{index}.json').write_text(json.dumps(graph_after,indent=2))
            snapshot=node.mapping.snapshot(1)
            if centre_heading is None and len(snapshot['closed_doors'])==1:
                door=snapshot['closed_doors'][0]
                centre_heading=math.atan2(door['position'][1]-node.current_y,door['position'][0]-node.current_x)
            (folder/f'observed-{index}.json').write_text(json.dumps(snapshot,indent=2,ensure_ascii=False))
            print('HANDLE_VIEW',index,json.dumps({'status':node.mapping.status,'closed_doors':snapshot['closed_doors']},ensure_ascii=False),flush=True)
            assert node.mapping.status['job']=='done',node.mapping.status
            if any(d.get('handle') and d['handle'].get('multi_view_count',0)>=3 and
                    (not parallax_scan or d['handle'].get('view_diversity',{}).get('max_parallax_rad',0)>=.2)
                    for d in snapshot['closed_doors']):break
        snapshot=node.mapping.snapshot(1)
        supported=[d for d in snapshot['closed_doors'] if d.get('handle',{} ) and d['handle']['multi_view_count']>=3]
        assert len(supported)==1, 'Expected one handle supported by three actual observations'
        if follow_handle:
            # Same production event timer/queue/inference graph during motion.
            # The test relay only transports actual model calls across the
            # isolated network. Preserve its own packets and completed snapshots.
            node.mapping._inspect_region=lambda matrix:None
            original_infer=node.mapping._infer
            def recorded_infer(packet,model,capture,generation,target_map,memory):
                identifier=str(capture.get('handle_mission',{}).get('id','ordinary'))+'-'+str(packet[4])
                destination=folder/'background'/identifier;destination.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(destination/'packet.npz',**dict(zip(('rgb','depth','k','transform'),packet[:4])),
                    stamp=packet[4],received_monotonic_s=packet[5])
                (destination/'capture.json').write_text(json.dumps(capture,indent=2))
                original_infer(packet,model,capture,generation,target_map,memory)
                (destination/'observed.json').write_text(json.dumps(node.mapping.snapshot(1),ensure_ascii=False,indent=2))
            node.mapping._infer=recorded_infer
            advisor_patch=patch('backend.agent.advisor_client.inspect_image',side_effect=inspect)
            advisor_patch.start();os.environ['NARA_AI_ENABLED']='1'
        history=[];results=[]
        texts=['Atravesse a porta à frente.','Prefiro que se aproxime do puxador.']
        conversation_id='handle-arrival-trial'
        for index,text in enumerate(texts):
            initial={'user_input':text,'motion_epoch':node.motion_epoch,'conversation_id':conversation_id,
                'conversation_history':history[-10:],'action_plan':None,'safety_approved':True,'safety_reason':'',
                'execution_result':'','final_reply':''}
            with patch('backend.agent.graph.parse_robot_intent',side_effect=interpret):result=agent.graph.invoke(initial)
            results.append({'text':text,'action':result['action_plan'].model_dump(),'reply':result['final_reply']})
            history.extend([{'role':'user','content':text},{'role':'assistant','content':result['final_reply']}])
            (folder/'dialogue.json').write_text(json.dumps(results,ensure_ascii=False,indent=2))
            if index==0 and result['action_plan'].action_type=='chat':
                with agent.door_dialogues.lock:
                    pending=agent.door_dialogues.entries[conversation_id]['pending']
                    options=list(pending['options']) if pending else []
                selected=next((option for option in options if option['id']==supported[0]['id']),None)
                assert selected, 'The handle-bearing door must appear among the current dialogue options'
                texts.insert(1,f"A porta número {selected['option']} da sua lista.")
        assert results[-1]['action']['action_type']=='assist_door' and node.navigation.active,results
        (folder/'navigation-start.json').write_text(json.dumps(node.navigation.snapshot(),ensure_ascii=False,indent=2))
        deadline=time.monotonic()+120.
        while node.navigation.active and time.monotonic()<deadline:
            with node.mapping.memory.lock:
                map_pose=list(node.mapping.memory.latest_pose) if node.mapping.memory.latest_pose is not None else None
            navigation_trace.append({'at':time.monotonic(),'pose_odom':[node.current_x,node.current_y,node.current_yaw],
                'pose_map':map_pose,
                'bridge':node.safety_bridge_status,'gateway':getattr(node,'safety_reason',None),
                'commands':{k:dict(v) for k,v in commands.items()},'nav_feedback':dict(node.navigation.feedback),
                'handle_observation':dict(node.mapping.status.get('handle_observation',{}))})
            time.sleep(.2)
        (folder/'navigation-trace.json').write_text(json.dumps(list(navigation_trace),indent=2))
        (folder/'navigation-terminal.json').write_text(json.dumps(node.navigation.snapshot(),ensure_ascii=False,indent=2))
        assert not node.navigation.active,'Navigation exceeded the test deadline'
        # Action result and deceleration/TF delivery need not arrive together.
        # Observe a stable half-second before claiming the final pose.
        stable_at=None;settling_deadline=time.monotonic()+4.
        while time.monotonic()<settling_deadline:
            stopped=abs(node.current_linear_speed)<=.003 and abs(node.current_angular_speed)<=.005
            stable_at=(stable_at if stable_at is not None else time.monotonic()) if stopped else None
            if stable_at is not None and time.monotonic()-stable_at>=.5:break
            time.sleep(.025)
        assert stable_at is not None and time.monotonic()-stable_at>=.5,'Base did not settle after Nav2'
        if follow_handle and node.navigation.status=='succeeded':
            flush_deadline=time.monotonic()+24.
            while time.monotonic()<flush_deadline:
                observation = node.mapping.status.get('handle_observation', {})
                if (observation.get('state') == 'ended' or (observation.get('stage') == 'arrival'
                        and observation.get('state') in {'observation_completed', 'observation_rejected'})):
                    break
                time.sleep(.1)
        from backend.agent.context import scene_identity
        arrival_samples=[]
        arrival_deadline=time.monotonic()+5.
        while True:
            nav=node.navigation.snapshot()
            current_scene=scene_identity(node,node.mapping.snapshot(1))
            arrival=agent.manual_door_dialogues.context(conversation_id,current_scene,nav)
            arrival_samples.append({'checked_at':time.monotonic(),'scene':current_scene,'arrival':arrival})
            if (not arrival or arrival['invalidated'] or arrival['stage']!='approaching'
                    or time.monotonic()>=arrival_deadline):
                break
            time.sleep(.1)
        (folder/'arrival-checks.json').write_text(json.dumps(arrival_samples,indent=2))
        from nara_handle_approach import resolve_handle_reference
        with node.mapping.lock:
            final_snapshot=node.mapping.snapshot(1)
            final_handle=resolve_handle_reference(final_snapshot,supported[0]['id'],node.navigation.frame,
                anchor_poses=dict(node.mapping.slam_poses))
            final_poses=dict(node.mapping.slam_poses)
        (folder/'arrival-snapshot.json').write_text(json.dumps(final_snapshot,ensure_ascii=False,indent=2))
        (folder/'arrival-slam-poses.json').write_text(json.dumps(final_poses,indent=2))
        (folder/'arrival-validation.json').write_text(json.dumps({'reference_resolved':final_handle is not None,
            'door_id':supported[0]['id'],'snapshot_monotonic_s':time.monotonic(),
            'navigation_status':nav['status'],'arrival':arrival,
            'handle_observation':dict(node.mapping.status.get('handle_observation', {}))},ensure_ascii=False,indent=2))
        assert final_handle,'Observed handle must resolve in the CURRENT map after navigation'
        report={'scope':__doc__,'navigation':nav,'arrival':arrival,'pose':[node.current_x,node.current_y,node.current_yaw],
            'map_scene':current_scene,'pose_frame':'wheel odometry; map_scene is used for arrival checks',
            'handle':final_handle,'no_grip_or_pull_authorized':not hasattr(node,'manual_pull_session')}
        (folder/'arrival.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
        assert nav['status']=='succeeded' and arrival['stage']=='at_handle' and not arrival['invalidated'],report
        passed=True;print('MEASURED_HANDLE_NAV2_ARRIVAL_OK',flush=True)
    finally:
        node.stop_robot();(folder/'trial.done.json').write_text(json.dumps({'passed':passed}))
        with node.mapping.lock:node.mapping.suspended=True;node.mapping.generation+=1
        node.mapping.close()
        for name in ('summary_worker','door_worker','worker','geometry_worker'):getattr(node.mapping,name).shutdown(wait=True,cancel_futures=True)
        if advisor_patch:advisor_patch.stop()
        executor.shutdown(timeout_sec=10);thread.join(timeout=3);node.destroy_node();rclpy.shutdown()


if __name__=='__main__':
    advance=float(next((a.split('=',1)[1] for a in sys.argv[2:] if a.startswith('--inspection-advance=')),'0'))
    run(sys.argv[1],sys.argv[2] if len(sys.argv)>2 and not sys.argv[2].startswith('--') else None,
        stationary='--stationary' in sys.argv[2:],inspection_advance=advance,staged='--staged' in sys.argv[2:],
        parallax_scan='--parallax-scan' in sys.argv[2:],initial_scan='--initial-scan' in sys.argv[2:],
        follow_handle='--follow-handle' in sys.argv[2:])
