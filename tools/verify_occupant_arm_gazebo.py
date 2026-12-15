"""Actual optional avatar arm joints and wrist sensor, isolated from the HMI.

Uses exported URDF/SDF, not a second kinematic model. This is a mechanism test
with a fixed robot base, not validation of occupant biomechanics or a mission.
"""
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
import xml.etree.ElementTree as ET

import rclpy
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64
from geometry_msgs.msg import WrenchStamped

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'nara-sim/tools'))
from generate_door_lab import add


def world_file(path,gripper=False,wheeled=False):
    urdf=subprocess.run(['xacro',str(ROOT/'nara-sim/src/smartwheelchair/urdf/narawheelchair.xacro'),
        'occupant:=true','assistance_arm:=true','camera_height:=1.60',
        'assistance_gripper:='+str(gripper).lower()],check=True,capture_output=True,text=True).stdout
    with tempfile.NamedTemporaryFile(suffix='.urdf') as stream:
        stream.write(urdf.encode());stream.flush()
        text=subprocess.run(['gz','sdf','-p',stream.name],check=True,capture_output=True,text=True).stdout
    model=ET.fromstring(text).find('model');model.set('name','occupied_nara_bench')
    # Keep the actual arm, masses, force sensor and controller plugins. The
    # base is fixed for this mechanical experiment; no wheelchair motion.
    for link in model.findall('link'):
        for sensor in link.findall('sensor'):link.remove(sensor)
    for plugin in list(model.findall('plugin')):
        if plugin.get('name') not in ({'gz::sim::systems::JointPositionController',
                'gz::sim::systems::JointStatePublisher','gz::sim::systems::ForceTorque'}
                | ({'gz::sim::systems::DiffDrive'} if wheeled else set())):
            model.remove(plugin)
    # URDF fixed-joint reduction makes robot_footprint the actual SDF link;
    # base_link survives only as a frame and cannot be the anchoring link.
    if not wheeled:
        anchor=add(model,'joint',name='bench_anchor',type='fixed');add(anchor,'parent','world');add(anchor,'child','robot_footprint')
    sdf=ET.Element('sdf',version='1.9');world=add(sdf,'world',name='occupant_arm_validation')
    add(world,'gravity','0 0 -9.81')
    physics=add(world,'physics',name='physics',type='ignored');add(physics,'max_step_size',.001);add(physics,'real_time_factor',1)
    add(world,'plugin',filename='gz-sim-physics-system',name='gz::sim::systems::Physics')
    world.append(model);ET.indent(sdf);ET.ElementTree(sdf).write(path,encoding='utf-8',xml_declaration=True)


def configured_joint_positions(world_path, names):
    model = ET.parse(world_path).find("world/model[@name='occupied_nara_bench']")
    positions = {plugin.findtext('joint_name'): float(plugin.findtext('initial_position'))
                 for plugin in model.findall('plugin') if plugin.find('initial_position') is not None}
    return {name: positions[name] for name in names}


def run(output,gripper=False):
    if os.getenv('ROS_DOMAIN_ID')!='216' or os.getenv('GZ_PARTITION')!='nara_occupant_arm_validation':
        raise SystemExit('Requires isolated ROS_DOMAIN_ID=216 and GZ_PARTITION=nara_occupant_arm_validation')
    rclpy.init();node=Node('occupant_arm_validation');joints={};forces=[];processes=[]
    def joint_cb(msg):joints.update(zip(msg.name,msg.position))
    def force_cb(msg):
        f=msg.wrench.force;forces.append(math.sqrt(f.x*f.x+f.y*f.y+f.z*f.z))
    node.create_subscription(JointState,'/noblenara/alfa/joint_states',joint_cb,50)
    node.create_subscription(WrenchStamped,'/noblenara/alfa/occupant_arm/wrench',force_cb,100)
    names=['occupant_shoulder_yaw','occupant_shoulder_pitch','occupant_elbow','occupant_wrist_pitch']
    if gripper:names+=['occupant_front_clamp','occupant_back_clamp']
    topics={n:'/noblenara/alfa/occupant_arm/'+n+'/target' for n in names}
    pubs={n:node.create_publisher(Float64,t,10) for n,t in topics.items()}
    executor=MultiThreadedExecutor();executor.add_node(node)
    thread=threading.Thread(target=executor.spin,daemon=True);thread.start()
    def wait(predicate,timeout):
        end=time.monotonic()+timeout
        while time.monotonic()<end:
            if predicate():return
            time.sleep(.05)
        raise TimeoutError('Arm did not reach requested state: '+json.dumps(joints))
    try:
        with tempfile.TemporaryDirectory() as folder:
            folder=Path(folder);world=folder/'arm.world';world_file(world,gripper);log=open(folder/'gazebo.log','w+')
            stow = configured_joint_positions(world, names)
            processes.append(subprocess.Popen(['gz','sim','-r','-s',str(world)],stdout=log,stderr=log,start_new_session=True))
            bridge=['/noblenara/alfa/joint_states@sensor_msgs/msg/JointState[gz.msgs.Model',
                    '/noblenara/alfa/occupant_arm/wrench@geometry_msgs/msg/WrenchStamped[gz.msgs.Wrench']
            bridge += [t+'@std_msgs/msg/Float64]gz.msgs.Double' for t in topics.values()]
            processes.append(subprocess.Popen(['ros2','run','ros_gz_bridge','parameter_bridge',*bridge],stdout=log,stderr=log,start_new_session=True))
            try:
                wait(lambda:all(n in joints for n in names) and len(forces)>10,20.)
                wait(lambda:all(abs(joints[name] - position) < .06 for name, position in stow.items()),20.)
                rest={n:joints[n] for n in names}
                targets=dict(zip(names,[-math.pi/2,-math.pi/2,0.,0.,.018,-.006]))
                start=time.monotonic()
                for n,v in targets.items():pubs[n].publish(Float64(data=v))
                wait(lambda:all(abs(joints[n]-v)<.06 for n,v in targets.items()),20.)
                extended={n:joints[n] for n in names}
                # Joint encoders and a real physics ForceTorque stream are the
                # evidence, not the target values or FK unit test alone.
                assert len(forces)>100 and all(math.isfinite(f) for f in forces)
                result={'ok':True,'scope':'isolated fixed-base avatar arm, gravity enabled; no door contact or wheelchair mission',
                    'rest_joint_rad':rest,'extended_joint_rad':extended,'target_rad':targets,
                    'elapsed_s':time.monotonic()-start,'wrist_samples':len(forces),
                    'peak_force_n':max(forces),'human_force_limit_validated':False,
                    'gripper_actuation_in_free_space':gripper}
                Path(output).write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
            except Exception:
                log.flush();log.seek(0);print(log.read()[-6000:],flush=True);raise
            finally:log.close()
    finally:
        for process in processes:
            if process.poll() is None:
                os.killpg(process.pid,signal.SIGTERM)
                try:process.wait(timeout=4)
                except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()
        executor.shutdown(timeout_sec=2);thread.join(timeout=2);node.destroy_node();rclpy.shutdown()


if __name__=='__main__':run(sys.argv[1],gripper='--gripper' in sys.argv[2:])
