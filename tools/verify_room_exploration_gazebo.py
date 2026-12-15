"""Bounded real exploration trial in the separate table ROS/Gazebo domain.

Installed visual advisor is transported through per-request files to preserve
the robot container's network isolation. No world coordinates enter decisions.
"""
import base64,hashlib,json,math,os,sys,threading,time
from pathlib import Path
from unittest.mock import patch
import rclpy
import numpy as np
from rclpy.executors import MultiThreadedExecutor

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'nara-sim/src/smartwheelchair/scripts'))
from nara_agent_node import NaraRosNode
from backend.agent.graph import NaraAgentSystem
from nara_view_coverage import analyzed_coverage


def run(folder,seconds=120.,map_root=None):
    if os.getenv('ROS_DOMAIN_ID')!='216' or os.getenv('GZ_PARTITION')!='nara_table_navigation_validation':
        raise SystemExit('Only the isolated exploration trial is allowed')
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    if map_root:
        map_root=Path(map_root).resolve();map_root.relative_to(folder.parent.resolve())
        assert (map_root/'active.json').exists(),'Only a preserved map within this isolated trial may be reused'
    os.environ.update(NARA_AI_ENABLED='1',NARA_VLM_PROVIDER='antigravity',
        NARA_MAP_STORE=str(map_root or folder/'maps'/str(time.time_ns())))
    cancelled=threading.Event()
    def vision(image):
        raw=base64.b64decode(image);identifier=hashlib.sha256(raw).hexdigest()[:16]+'-'+str(time.time_ns())
        request=folder/(identifier+'.request.json')
        request.write_text(json.dumps({'id':identifier,'image_base64':image,'image_sha256':hashlib.sha256(raw).hexdigest()}))
        deadline=time.monotonic()+45.
        while time.monotonic()<deadline and not cancelled.is_set():
            try:answer=json.loads((folder/(identifier+'.response.json')).read_text())
            except (OSError,ValueError):time.sleep(.1);continue
            if answer.get('image_sha256')!=hashlib.sha256(raw).hexdigest():raise ValueError('Vision response/image mismatch')
            if answer.get('error'):raise RuntimeError(answer['error'])
            return answer['result']
        raise TimeoutError('Visual relay timeout or trial ended')
    rclpy.init()
    with patch('backend.agent.advisor_client.inspect_image',side_effect=vision):
        node=NaraRosNode('alfa');agent=NaraAgentSystem(node)
        original_feedback=node.navigation._feedback
        def record_feedback(msg,token):
            original_feedback(msg,token)
            pose=msg.feedback.current_pose
            record={'at':time.monotonic(),'token':token,
                'remaining':msg.feedback.distance_remaining,'frame':pose.header.frame_id,
                'position':[pose.pose.position.x,pose.pose.position.y],
                'best_remaining':node.navigation.best_remaining if math.isfinite(node.navigation.best_remaining) else None}
            # Diagnostic evidence only; the production action/actuation is unchanged.
            with (folder/'feedback.jsonl').open('a') as stream:stream.write(json.dumps(record)+'\n')
        node.navigation._feedback=record_feedback
        executor=MultiThreadedExecutor(4);executor.add_node(node)
        thread=threading.Thread(target=executor.spin,daemon=True);thread.start()
        samples=[]
        try:
            deadline=time.monotonic()+60.
            while time.monotonic()<deadline:
                nav=node.navigation.snapshot()
                if nav['server_ready'] and nav['grid'] is not None and nav['map_to_odom'] is not None and node.mapping.packet is not None:break
                time.sleep(.3)
            accepted,detail=agent.exploration.start(expected_epoch=node.motion_epoch)
            assert accepted,detail
            with node.mapping.memory.lock:
                baseline_analyzed=sum(f.get('analysis_status')=='done' for f in node.mapping.memory.keyframes)
            started=time.monotonic()
            while time.monotonic()-started<seconds and agent.exploration.active:
                time.sleep(2.)
                with node.mapping.memory.lock:frames=list(node.mapping.memory.keyframes)
                with node.navigation.lock:grid=node.navigation.grid.copy();meta=dict(node.navigation.meta)
                seen=analyzed_coverage(frames,grid,meta,node.mapping.slam_poses)
                sample={'elapsed_s':round(time.monotonic()-started,1),'exploration':agent.exploration.snapshot(),
                    'navigation':node.navigation.snapshot(),'pose':agent.exploration._pose(),
                    'safety':{'reason':node.safety_reason,'bridge':node.safety_bridge_status,
                        'scan_ages_s':{k:round(time.monotonic()-v,3) for k,v in node.scan_times.items()}},
                    'frames':len(frames),'analyzed':sum(f.get('analysis_status')=='done' for f in frames),
                    'estimated_analyzed_visible_m2':round(float(seen.sum()*meta['resolution']**2),2),
                    'objects':len(node.mapping.map.objects)}
                samples.append(sample)
                temporary=folder/'samples.tmp';temporary.write_text(json.dumps(samples,indent=2));temporary.replace(folder/'samples.json')
                if len(samples)==1 or sample['exploration']['failures']!=samples[-2]['exploration']['failures']:
                    index=len(samples)
                    np.savez_compressed(folder/f'grid-{index}.npz',grid=grid,meta=json.dumps(meta),pose=sample['pose'])
                print(json.dumps({k:sample[k] for k in ('elapsed_s','frames','analyzed','estimated_analyzed_visible_m2','objects')}),flush=True)
            snapshot=node.mapping.snapshot(1200);state=agent.exploration.snapshot()
            (folder/'semantic-map.json').write_text(json.dumps(snapshot,indent=2,ensure_ascii=False))
            (folder/'surface.json').write_text(json.dumps(node.mapping.surface_snapshot(),separators=(',',':')))
            report={'scope':'live Gazebo RGB-D/LiDAR SLAM/Nav2 exploration with installed advisor via file transport; not complete object coverage',
                'baseline_analyzed':baseline_analyzed,'reused_map':str(map_root) if map_root else None,
                'exploration':state,'last_sample':samples[-1] if samples else None}
            (folder/'result.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
            assert state['goals_reached']>=2,report
            assert samples[-1]['analyzed']>=baseline_analyzed+4,report
            assert samples[-1]['estimated_analyzed_visible_m2']>samples[0]['estimated_analyzed_visible_m2']+1.,report
            print('ROOM_EXPLORATION_GAZEBO_OK',flush=True)
        finally:
            agent.exploration.stop();cancelled.set()
            if agent.exploration.thread:agent.exploration.thread.join(timeout=5)
            deadline=time.monotonic()+3.
            while node.navigation.active and time.monotonic()<deadline:time.sleep(.05)
            (folder/'final-stop.json').write_text(json.dumps({'stop_latched':node.stop_requested,
                'navigation':node.navigation.snapshot(),'exploration':agent.exploration.snapshot()},indent=2))
            # Stop scheduling camera work and join its bounded workers while ROS
            # entities still exist. Destroying first left callbacks on dead nodes.
            with node.mapping.lock:node.mapping.suspended=True;node.mapping.generation+=1
            node.mapping.close()
            for name in ('summary_worker','door_worker','worker','geometry_worker'):
                getattr(node.mapping,name).shutdown(wait=True,cancel_futures=True)
            executor.shutdown(timeout_sec=10);thread.join(timeout=3);node.destroy_node();rclpy.shutdown()


if __name__=='__main__':run(sys.argv[1],float(sys.argv[2]) if len(sys.argv)>2 else 120.,sys.argv[3] if len(sys.argv)>3 else None)
