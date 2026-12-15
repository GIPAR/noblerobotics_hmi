"""Stationary gateway restart against the live isolated LiDAR SLAM publisher."""
import json,os,sys,threading,time
from pathlib import Path
import rclpy
from rclpy.executors import MultiThreadedExecutor
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'nara-sim/src/smartwheelchair/scripts'))
from nara_agent_node import NaraRosNode


def run(folder):
    if os.getenv('ROS_DOMAIN_ID')!='216' or os.getenv('GZ_PARTITION')!='nara_table_navigation_validation':raise SystemExit('Isolated evaluation required')
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    assert not (folder/'metric-resume.json').exists(),'Use a new evidence folder'
    os.environ.update(NARA_AI_ENABLED='0',NARA_MAP_STORE=str(folder/'maps'))
    rclpy.init();records=[]
    try:
        for phase in ('save','resume'):
            node=NaraRosNode('alfa');executor=MultiThreadedExecutor(4);executor.add_node(node)
            thread=threading.Thread(target=executor.spin,daemon=True);thread.start()
            try:
                end=time.monotonic()+25.
                while time.monotonic()<end:
                    if node.mapping._prepare_capture() is not None and node.mapping.metric_continuity:break
                    time.sleep(.1)
                assert node.mapping._prepare_capture() is not None, node.mapping.persistence_status
                assert node.stop_requested,'This probe never releases motion'
                node.mapping.save()
                records.append({'phase':phase,'persistence':dict(node.mapping.persistence_status),
                    'metric_continuity':dict(node.mapping.metric_continuity),
                    'pose':[node.current_x,node.current_y,node.current_yaw]})
                (folder/'metric-resume.json').write_text(json.dumps(records,ensure_ascii=False,indent=2))
                if phase=='resume':
                    assert records[0]['persistence']['map_id']==records[1]['persistence']['map_id']
                    assert node.mapping.persistence_status['localization']=='metric_session_continued'
            finally:
                node.stop_robot()
                with node.mapping.lock:node.mapping.suspended=True;node.mapping.generation+=1
                node.mapping.close()
                for name in ('summary_worker','door_worker','worker','geometry_worker'):getattr(node.mapping,name).shutdown(wait=True,cancel_futures=True)
                executor.shutdown(timeout_sec=10);thread.join(timeout=3);node.destroy_node()
        print('STATIONARY_METRIC_MAP_RESUME_OK',flush=True)
    finally:rclpy.shutdown()


if __name__=='__main__':run(sys.argv[1])
