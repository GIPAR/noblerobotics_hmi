"""Isolated real Gazebo joint + ROS bridge + production HTTP access policy.

No wheelchair is spawned. The visual observation is explicitly synthetic: this
tests door-device transport/access, NOT closed-door perception accuracy.
"""
import json,os,signal,subprocess,sys,tempfile,threading,time
import copy,xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.executors import MultiThreadedExecutor
from fastapi import FastAPI
from fastapi.testclient import TestClient
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import backend.doors as doors
from backend.auth import session,admin

ROOT=Path(__file__).resolve().parents[1]


def wait(predicate,timeout):
    end=time.monotonic()+timeout
    while time.monotonic()<end:
        if predicate():return
        time.sleep(.05)
    raise TimeoutError('Isolated Gazebo access test did not reach the expected state')


def run(output,full_world=False):
    if os.getenv('ROS_DOMAIN_ID')!='215' or os.getenv('GZ_PARTITION')!='nara_access_validation':
        raise SystemExit('Use isolated --network none container, ROS_DOMAIN_ID=215 and GZ_PARTITION=nara_access_validation')
    processes=[];rclpy.init();node=Node('door_access_validation',parameter_overrides=[Parameter('use_sim_time',value=True)])
    node.lock=threading.RLock();node.stop_requested=True;node.motion_epoch=1
    node.current_linear_speed=0.;node.current_angular_speed=0.;node.navigation=SimpleNamespace(active=False)
    node.mapping=SimpleNamespace(lock=threading.RLock(),suspended=False,persistence_status={'localization':'current_session'},
        slam_poses={},store=SimpleNamespace(manifest={'map_id':'test-map'}),generation=1,
        memory=SimpleNamespace(lock=threading.RLock(),latest_pose=(0.,0.,0.)),
        closed_doors=SimpleNamespace(snapshot=lambda _: [{'id':'test-observation','age_s':.1,'capture_pose':{'x':0.,'y':0.,'yaw':0.},'kind':'automatic','keyframe_id':'test-view'}]))
    executor=MultiThreadedExecutor(3);executor.add_node(node);thread=threading.Thread(target=executor.spin,daemon=True);thread.start()
    try:
      with tempfile.TemporaryDirectory(prefix='nara-access-') as tmp:
        folder=Path(tmp);log=(folder/'gazebo.log').open('w+')
        try:
          # Exercise the EXACT generated door model without rendering or the
          # other study fixtures while the operator's full world remains live.
          source=ROOT/'nara-sim/src/smartwheelchair/worlds/nara_door_lab.world'
          if full_world:world=source
          else:
              original=ET.parse(source).getroot().find('world')
              sdf=ET.Element('sdf',version='1.9');minimal=ET.SubElement(sdf,'world',name='nara_door_lab')
              for plugin in original.findall('plugin'):
                  if 'Physics' in plugin.get('name','') or 'SceneBroadcaster' in plugin.get('name',''):minimal.append(copy.deepcopy(plugin))
              for physics in original.findall('physics'):minimal.append(copy.deepcopy(physics))
              minimal.append(copy.deepcopy(original.find("model[@name='laboratory_access']")))
              world=folder/'access.world';ET.ElementTree(sdf).write(world)
          processes.append(subprocess.Popen(['gz','sim','-r','-s',str(world)],stdout=log,stderr=log,start_new_session=True))
          target='/nara_door_lab/laboratory_access/target';feedback='/world/nara_door_lab/model/laboratory_access/joint_state'
          processes.append(subprocess.Popen(['ros2','run','ros_gz_bridge','parameter_bridge',
              target+'@std_msgs/msg/Float64]gz.msgs.Double',feedback+'@sensor_msgs/msg/JointState[gz.msgs.Model',
              '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock'],stdout=log,stderr=log,start_new_session=True))
          config=folder/'devices.json';config.write_text(json.dumps({'devices':[{'id':'laboratory_access','name':'Test automatic door',
              'target_topic':target,'feedback_topic':feedback,'joint_name':'opening','open_position':1.75,'password_hash':'unconfigured'}]}))
          runtime=doors.DoorRuntime(node,config);app=FastAPI();app.include_router(doors.router)
          identity=lambda:{'username':'test-operator','role':'admin'}
          app.dependency_overrides[session]=identity;app.dependency_overrides[admin]=identity
          client=TestClient(app)
          wait(lambda:'laboratory_access' in runtime.access.feedback,15.)
          initial=runtime.access.feedback['laboratory_access']['position'];assert abs(initial)<.03,initial
          with patch('backend.doors.runtime',return_value=runtime):
            response=client.post('/api/door-access/password',json={'device_id':'laboratory_access','password':'isolated-test-only'});assert response.status_code==200,response.text
            response=client.post('/api/door-access/bind',json={'device_id':'laboratory_access','observation_id':'test-observation'});assert response.status_code==200,response.text
            refused=client.post('/api/door-access/open',json={'device_id':'laboratory_access','observation_id':'test-observation','password':'wrong-test-value'})
            assert refused.status_code==409,refused.text
            time.sleep(.5);after_wrong=runtime.access.feedback['laboratory_access']['position'];assert abs(after_wrong)<.03,after_wrong
            started=time.monotonic()
            response=client.post('/api/door-access/open',json={'device_id':'laboratory_access','observation_id':'test-observation','password':'isolated-test-only'})
            assert response.status_code==202,response.text;operation_id=response.json()['id']
            try:wait(lambda:runtime.access.operations[operation_id]['state']!='opening',28.)
            except TimeoutError:
                print('ACCESS_TIMEOUT_DIAGNOSTIC',runtime.access.snapshot('test-operator'),runtime.access.feedback,flush=True);raise
            result=client.get('/api/door-access').json();operation=result['operations'][0]
            assert operation['state']=='open',operation
            final=runtime.access.feedback['laboratory_access']['position'];assert abs(final-1.75)<.04,final
            report={'ok':True,'transport':'production HTTP + DoorRuntime + ROS bridge + real Gazebo joint',
                'full_study_world':full_world,
                'visual_observation':'synthetic test observation, not perception acceptance',
                'robot_spawned':False,'initial_position_m':initial,'after_wrong_password_m':after_wrong,
                'final_position_m':final,'elapsed_s':round(time.monotonic()-started,3),'operation':operation,
                'password_in_public_response':'isolated-test-only' in json.dumps(result)}
            assert not report['password_in_public_response'];Path(output).write_text(json.dumps(report,ensure_ascii=False,indent=2));print(json.dumps(report,ensure_ascii=False),flush=True)
        except Exception:
          log.flush();log.seek(0);print(log.read()[-5000:]);raise
        finally:log.close()
    finally:
        for process in processes:
            if process.poll() is None:
                os.killpg(process.pid,signal.SIGTERM)
                try:process.wait(timeout=5)
                except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()
        executor.shutdown(timeout_sec=2);thread.join(timeout=2);node.destroy_node();rclpy.shutdown()


if __name__=='__main__':run(sys.argv[1],full_world='--full-world' in sys.argv[2:])
