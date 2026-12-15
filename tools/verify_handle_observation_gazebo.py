"""ISOLATED TEST OPERATOR: actual Nav2 movement + mission-owned perception.

Reuses an observed map in this same live fixture, not simulator ground truth.
Selects a short relative move on the observed free map, separately asks the
planner, and follows a previously observed door. This is NOT handle arrival,
human consent, opening or grasp validation. No other velocity writer is used.
"""
import json,math,os,sys,time,threading
from pathlib import Path
from unittest.mock import patch
import numpy as np,rclpy
from rclpy.executors import MultiThreadedExecutor
root=Path(__file__).resolve().parents[1];sys.path[:0]=[str(root),str(root/'nara-sim/src/smartwheelchair/scripts')]
from nara_agent_node import NaraRosNode
from nara_navigation import footprint_is_free


def run(folder,continued_map):
    if os.getenv('ROS_DOMAIN_ID')!='216' or os.getenv('GZ_PARTITION')!='nara_table_navigation_validation':raise SystemExit('Isolated trial required')
    folder=Path(folder);continued_map=Path(continued_map)
    assert not (folder/'trial.done.json').exists(),'Preserve previous evidence'
    folder.mkdir(parents=True,exist_ok=True)
    os.environ.update(NARA_AI_ENABLED='0',NARA_VLM_PROVIDER='antigravity',NARA_MAP_STORE=str(continued_map))
    rclpy.init();node=NaraRosNode('alfa');executor=MultiThreadedExecutor(4);executor.add_node(node)
    thread=threading.Thread(target=executor.spin,daemon=True);thread.start();sequence=0;ok=False;trace=[];bridge_patch=None
    def wait(test,seconds):
        end=time.monotonic()+seconds
        while time.monotonic()<end:
            if test():return
            time.sleep(.05)
        raise TimeoutError('Observed follow trial condition not met')
    def inspect(image,*,task='scene',context_image_base64=None):
        nonlocal sequence
        import hashlib
        sequence+=1;nonce=os.urandom(16).hex();payload={'image_base64':image,'task':task}
        if context_image_base64 is not None:payload['context_image_base64']=context_image_base64
        digest=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
        request=folder/f'request-{sequence:04d}.json';response=folder/f'response-{sequence:04d}.json'
        tmp=request.with_suffix('.tmp');tmp.write_text(json.dumps({'kind':'vision','nonce':nonce,'sha256':digest,'payload':payload}));tmp.replace(request)
        wait(lambda:response.exists(),60.);reply=json.loads(response.read_text())
        assert reply['nonce']==nonce and reply['sha256']==digest and not reply.get('error'),reply.get('error')
        return reply['result']
    original=node.mapping._infer
    def recorded(packet,model,capture,generation,target,memory):
        dest=folder/'background'/str(packet[4]);dest.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(dest/'packet.npz',**dict(zip(('rgb','depth','k','transform'),packet[:4])),stamp=packet[4],received_monotonic_s=packet[5])
        (dest/'capture.json').write_text(json.dumps(capture,indent=2))
        original(packet,model,capture,generation,target,memory)
        (dest/'observed.json').write_text(json.dumps(node.mapping.snapshot(1),ensure_ascii=False,indent=2))
    try:
        wait(lambda:node.mapping._prepare_capture() is not None and node.navigation.grid is not None and node.navigation.snapshot()['server_ready'],40.)
        snap=node.mapping.snapshot(1);doors=snap['closed_doors'];assert len(doors)==1,'Only one previously observed target allowed in this test'
        door=doors[0]
        pose=snap['semantic_memory']['last_visit_pose'];assert pose
        assert node.resume_robot();wait(lambda:node.bridge_ack_enabled and node.bridge_ack_epoch==node.motion_epoch,3.)
        options=[]
        for distance in (-.8,-1.2,.8):
            c,s=math.cos(pose[2]),math.sin(pose[2]);x,y=pose[0]+distance*c,pose[1]+distance*s
            with node.navigation.lock:
                free=footprint_is_free(node.navigation.grid,node.navigation.meta['origin'],node.navigation.meta['resolution'],x,y,pose[2],padding=.12)
            if not free:continue
            cost,reason=node.navigation.path_cost(x,y,pose[2],expected_epoch=node.motion_epoch,timeout=1.)
            options.append({'relative_distance_m':distance,'goal':[x,y,pose[2]],'cost':cost,'reason':reason})
            if cost is not None:break
        (folder/'test-operator-options.json').write_text(json.dumps(options,indent=2))
        selected=next((o for o in options if o['cost'] is not None),None);assert selected,'No observed short free route'
        node.mapping._inspect_region=lambda matrix:None
        node.mapping._infer=recorded;bridge_patch=patch('backend.agent.advisor_client.inspect_image',side_effect=inspect);bridge_patch.start()
        os.environ['NARA_AI_ENABLED']='1'
        accepted,reason=node.navigation.send_nav2_goal(*selected['goal'],expected_epoch=node.motion_epoch);assert accepted,reason
        assert node.mapping.start_handle_observation(door['id'],navigation_token=node.navigation.token,motion_epoch=node.motion_epoch)
        deadline=time.monotonic()+90.
        while node.navigation.active and time.monotonic()<deadline:
            trace.append({'at':time.monotonic(),'pose_odom':[node.current_x,node.current_y,node.current_yaw],
                'nav':node.navigation.snapshot(),'perception':dict(node.mapping.status)})
            time.sleep(.2)
        terminal=node.navigation.snapshot();(folder/'navigation.json').write_text(json.dumps(terminal,indent=2))
        flush=time.monotonic()+24.
        while time.monotonic()<flush:
            if list((folder/'background').glob('*/observed.json')) and (not node.mapping.future or node.mapping.future.done()):break
            time.sleep(.1)
        observed=list((folder/'background').glob('*/observed.json'))
        snapshots=[json.loads(f.read_text()) for f in observed]
        assert terminal['status']=='succeeded' and snapshots,'Need actual navigation success and actual background perception'
        assert any(s['status']['job']=='done' for s in snapshots),'No real inference result completed'
        (folder/'result.json').write_text(json.dumps({'scope':__doc__,'ok':True,'observations':len(snapshots),'navigation':terminal,
            'last_status':node.mapping.status,'no_grasp_or_opening_authorized':True},ensure_ascii=False,indent=2))
        ok=True
    finally:
        node.stop_robot();(folder/'trace.json').write_text(json.dumps(trace,indent=2))
        with node.mapping.lock:node.mapping.suspended=True;node.mapping.generation+=1
        for name in ('summary_worker','door_worker','worker','geometry_worker'):getattr(node.mapping,name).shutdown(wait=True,cancel_futures=True)
        if bridge_patch:bridge_patch.stop()
        (folder/'trial.done.json').write_text(json.dumps({'passed':ok,'scope':'Short controlled navigation with real asynchronous perception, not full door mission'}))
        node.mapping.close();executor.shutdown(timeout_sec=10);thread.join(timeout=3);node.destroy_node();rclpy.shutdown()


if __name__=='__main__':run(sys.argv[1],sys.argv[2])
