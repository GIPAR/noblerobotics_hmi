"""Actual NARA fingers pull a passive glass leaf in an isolated mechanical rig.

Default mode constrains the exported chair/arm to a prismatic carriage.
--wheeled instead retains DiffDrive and the floor, without a world anchor.
Neither mode is a Nav2 or sensor-derived approach trial. Fixture coordinates
are test setup only; control uses joint/contact/wrench feedback plus consent.
"""
import argparse
import copy
import hashlib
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
from sensor_msgs.msg import JointState, LaserScan
from std_msgs.msg import Float64, String
from geometry_msgs.msg import WrenchStamped
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from ros_gz_interfaces.msg import Contacts
from tf2_msgs.msg import TFMessage

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'tools'));sys.path.insert(0,str(ROOT/'nara-sim/tools'))
from core.manual_pull import ManualPull,PullLimits,ArmEnvelopeInterlock
from backend.agent.manual_pull_session import ManualPullSession
from core.assisted_traction import AssistedTraction
from generate_door_lab import add
from verify_occupant_arm_gazebo import configured_joint_positions, world_file
sys.path.insert(0,str(ROOT/'nara-sim/src/smartwheelchair/scripts'))
from nara_arm_geometry import vertical_approach,grip_position,joint_reference_ramp


def fixture(path,wheeled=False,retain_scans=False):
    world_file(path,gripper=True,wheeled=wheeled);tree=ET.parse(path);world=tree.getroot().find('world')
    world.set('name','occupant_grip_validation');model=world.find('model')
    if not wheeled:
        model.remove(model.find("joint[@name='bench_anchor']"))
        joint=add(model,'joint',name='bench_travel',type='prismatic')
        add(joint,'parent','world');add(joint,'child','robot_footprint')
        axis=add(joint,'axis');add(axis,'xyz','1 0 0');limit=add(axis,'limit')
        for name,value in [('lower',0),('upper',.6),('effort',30),('velocity',.05)]:add(limit,name,value)
        plugin=add(model,'plugin',filename='gz-sim-joint-position-controller-system',name='gz::sim::systems::JointPositionController')
        for k,v in [('joint_name','bench_travel'),('topic','/occupant_grip/travel'),('p_gain',300),('d_gain',30),('i_gain',0),('cmd_max',30),('cmd_min',-30),('initial_position',0)]:add(plugin,k,v)
    # Keep the actual Contact sensors exported from the avatar. The basic arm
    # verifier removes link sensors for speed; restore only the two fingertip
    # sensors from a second generated document before running this experiment.
    urdf=subprocess.run(['xacro',str(ROOT/'nara-sim/src/smartwheelchair/urdf/narawheelchair.xacro'),
        'occupant:=true','assistance_arm:=true','assistance_gripper:=true'],capture_output=True,text=True,check=True).stdout
    with tempfile.NamedTemporaryFile(suffix='.urdf') as stream:
        stream.write(urdf.encode());stream.flush()
        actual=ET.fromstring(subprocess.run(['gz','sdf','-p',stream.name],capture_output=True,text=True,check=True).stdout)
    for name in ('front','back'):
        linkname='occupant_'+name+'_finger'
        model.find(f"link[@name='{linkname}']").append(copy.deepcopy(actual.find(f".//link[@name='{linkname}']/sensor[@type='contact']")))
    if retain_scans:
        for sensor in actual.findall(".//link[@name='robot_footprint']/sensor[@type='gpu_lidar']"):
            model.find("link[@name='robot_footprint']").append(copy.deepcopy(sensor))
        plugin=add(world,'plugin',filename='gz-sim-sensors-system',name='gz::sim::systems::Sensors')
        add(plugin,'render_engine','ogre2')
    for name in ('upper_arm','forearm'):
        link=model.find(f"link[@name='occupant_{name}']")
        sensor=add(link,'sensor',name=name+'_contact',type='contact')
        add(sensor,'always_on','true');add(sensor,'update_rate',100)
        contact=add(sensor,'contact');add(contact,'collision',link.find('collision').get('name'))
        add(contact,'topic',f'/occupant_grip/{name}/contact')
    add(world,'plugin',filename='gz-sim-contact-system',name='gz::sim::systems::Contact')
    original=ET.parse(ROOT/'nara-sim/src/smartwheelchair/worlds/nara_door_lab.world').find('world')
    if wheeled:world.append(copy.deepcopy(original.find("model[@name='floor']")))
    door=copy.deepcopy(original.find("model[@name='gallery_glass']"))
    # Keep elbow flexion so the hand can approach vertically at a fixed radius;
    # the fully extended reach has no remaining vertical approach workspace.
    # Test handle point in base_link: (-.12,-.615,.99).
    # The chair is on the +Y side of the leaf. Use the +Y pull handle on that
    # same side, never ask the hand to pass through glass to the other handle.
    door.find('pose').text='.75395 -.715 .02 0 0 0';world.append(door)
    for entity,topic in ((model,'/occupant_grip/chair_poses'),(door,'/occupant_grip/door_poses')):
        pub=add(entity,'plugin',filename='gz-sim-pose-publisher-system',name='gz::sim::systems::PosePublisher')
        for k,v in [('publish_link_pose','true'),('publish_model_pose','true'),('publish_nested_model_pose','true'),('use_pose_vector_msg','true'),('topic',topic),('update_frequency',20)]:add(pub,k,v)
    ET.indent(tree);tree.write(path,encoding='utf-8',xml_declaration=True)


def run(output,wheeled=False,full_opening=False,consent_dialogue=False,final_writer=False,record_contacts=False,
        contact_relay=None):
    if full_opening and not wheeled:raise ValueError('Full opening requires the wheeled experiment')
    if consent_dialogue and not wheeled:raise ValueError('Conversational rig requires the wheeled experiment')
    if final_writer and not consent_dialogue:raise ValueError('Final writer requires the conversational wheeled experiment')
    expected='nara_occupant_wheel_validation' if wheeled else 'nara_occupant_grip_validation'
    if os.getenv('ROS_DOMAIN_ID')!='216' or os.getenv('GZ_PARTITION')!=expected:
        raise SystemExit('Requires isolated ROS_DOMAIN_ID=216 / GZ_PARTITION=nara_occupant_grip_validation')
    rclpy.init();node=Node('occupant_grip_validation');values={};wrench={};contacts={};peak=[];processes=[];poses={};velocities={};efforts={};joint_times={}
    contact_trace = []
    arm_prefix = '/noblenara/alfa/occupant_arm'
    finger_topics = {finger: f'{arm_prefix}/{finger}_finger/contact' for finger in ('front','back')}
    received_finger_topics = {finger: topic + '/sampled' if contact_relay else topic
                              for finger, topic in finger_topics.items()}
    release_watch={'active':False,'fault':None,'stage':None};release_samples=[]
    def pose_cb(msg):
        for t in msg.transforms:
            if t.child_frame_id in ('occupied_nara_bench','gallery_glass') or any(n in t.child_frame_id for n in ('robot_footprint','occupant_hand','occupant_front_finger','occupant_back_finger','leaf')):
                p=t.transform.translation;q=t.transform.rotation
                poses[t.child_frame_id]={'parent':t.header.frame_id,'xyz':[p.x,p.y,p.z],'q':[q.x,q.y,q.z,q.w]}
    # Vendor Gazebo 8.11 publishes these default model topics; custom topic
    # support in newer online docs is not assumed by this verifier.
    for topic in ('/model/occupied_nara_bench/pose','/model/gallery_glass/pose'):
        node.create_subscription(TFMessage,topic,pose_cb,10)
    def on_joints(label,msg):
        values[label]=dict(zip(msg.name,msg.position));joint_times[label]=time.monotonic()
        velocities[label]=dict(zip(msg.name,msg.velocity));efforts[label]=dict(zip(msg.name,msg.effort))
    node.create_subscription(JointState,'/noblenara/alfa/joint_states',lambda m:on_joints('arm',m),50)
    node.create_subscription(JointState,'/world/occupant_grip_validation/model/gallery_glass/joint_state',lambda m:on_joints('door',m),50)
    odometry={}
    def on_odom(msg):
        p=msg.pose.pose.position;q=msg.pose.pose.orientation
        odometry.update(x=p.x,y=p.y,yaw=math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z)),
            linear=msg.twist.twist.linear.x,angular=msg.twist.twist.angular.z,at=time.monotonic())
    if wheeled:node.create_subscription(Odometry,'/noblenara/alfa/odom',on_odom,50)
    motion_pub=node.create_publisher(Twist,'/noblenara/alfa/cmd_vel',1) if wheeled and not final_writer else None
    def travel_position():return odometry.get('x',0.) if wheeled else values.get('arm',{}).get('bench_travel',0.)
    def drive(speed):
        if final_writer:return  # Only SafetyNavigationBridge may publish velocity.
        if wheeled:
            cmd=Twist();cmd.linear.x=float(speed);motion_pub.publish(cmd)
        else:command('bench_travel',travel_position()+speed*.1)
    def force_cb(msg):
        f=msg.wrench.force;t=msg.wrench.torque
        force=math.sqrt(f.x*f.x+f.y*f.y+f.z*f.z);peak.append((time.monotonic(),force))
        torque=math.sqrt(t.x*t.x+t.y*t.y+t.z*t.z)
        wrench.update(at=time.monotonic(),force=force,torque=torque)
        # Detailed contact/joint copies are diagnostic, not the force guard.
        # Bound that work to 20 Hz while the guard below and peak list retain
        # EVERY wrench callback, including short force/torque excursions.
        if release_watch['active'] and (not release_samples or time.monotonic()-release_samples[-1]['at']>=.05
                or force>8. or torque>2.):
            release_samples.append({'at':time.monotonic(),'force_n':force,'torque_nm':torque,
                'force_xyz':[f.x,f.y,f.z],'stage':copy.deepcopy(release_watch['stage']),
                'arm':dict(values.get('arm',{})),
                'contacts':copy.deepcopy(contacts)})
        # Retain EVERY limit crossing. Reading only the latest sample in the
        # slower motion loop can miss a transient between two iterations.
        if release_watch['active'] and release_watch['fault'] is None and (force>8. or torque>2.):
            release_watch['fault']={'force_n':force,'torque_nm':torque,'stage':release_watch['stage']}
        # Sensor authority must stay current while a schema import, model call
        # or conversation worker is busy. Never let only the dialogue loop feed
        # force/grip supervision or miss a short fault between its iterations.
        observe()
    node.create_subscription(WrenchStamped,'/noblenara/alfa/occupant_arm/wrench',force_cb,100)
    def contact_cb(name,msg):
        hit=any('gallery_glass::leaf::pull_handle_back_collision' in c.collision1.name or
                'gallery_glass::leaf::pull_handle_back_collision' in c.collision2.name for c in msg.contacts)
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        contacts[name]={'hit':hit,'at':time.monotonic(),'sim_stamp_s':stamp,'pairs':[(c.collision1.name,c.collision2.name) for c in msg.contacts[:2]],
            'points':[[p.x,p.y,p.z] for c in msg.contacts[:1] for p in c.positions[:2]],
            'depths':[float(v) for c in msg.contacts[:1] for v in c.depths[:2]]}
        if record_contacts and name in ('front','back'):
            contact_trace.append({'finger': name, 'at': contacts[name]['at'],
                                  'sim_stamp_s': stamp, 'hits_handle': hit})
    for name, topic in received_finger_topics.items():
        node.create_subscription(Contacts,topic,lambda m,n=name:contact_cb(n,m),100)
    for name in ('upper_arm','forearm'):
        node.create_subscription(Contacts,f'/occupant_grip/{name}/contact',lambda m,n=name:contact_cb(n,m),100)
    names=('occupant_shoulder_yaw','occupant_shoulder_pitch','occupant_elbow','occupant_wrist_pitch','occupant_front_clamp','occupant_back_clamp')
    topics={n:f'/noblenara/alfa/occupant_arm/{n}/target' for n in names}
    if not wheeled:topics['bench_travel']='/occupant_grip/travel'
    pubs={n:node.create_publisher(Float64,t,10) for n,t in topics.items()}
    executor=MultiThreadedExecutor(num_threads=2);executor.add_node(node);thread=threading.Thread(target=executor.spin,daemon=True);thread.start()
    limits=PullLimits(force_n=8.,torque_nm=2.,hand_error_m=.08,speed_mps=.04,distance_m=.4,slip_m=.08)
    manual_session=ManualPullSession(limits) if consent_dialogue else None
    supervisor=manual_session.pull if manual_session else ManualPull(limits)
    scene=dict(map_id='isolated-occupant-rig',frame_id='bench',generation=1,epoch=1,pose=[0.,0.,0.])
    writer=None;writer_commands=[];writer_lease_enabled=threading.Event()
    if final_writer:
        from core.safety_bridge import SafetyNavigationBridge
        def measured():
            return dict(at=min(odometry.get('at',0.),joint_times.get('door',0.)),
                scene={**scene,'pose':[odometry.get('x',0.),odometry.get('y',0.),odometry.get('yaw',0.)]},
                travel_m=travel_position(),opening_m=values.get('door',{}).get('opening',float('nan')),
                clearance_ok=True, # Independent final writer rechecks real scans below.
                direction_ok=abs(odometry.get('yaw',10.))<.05 and abs(odometry.get('y',10.))<.025)
        writer=SafetyNavigationBridge(assisted_traction=AssistedTraction(manual_session,'bench-operator',measured))
        executor.add_node(writer)
        lease=node.create_publisher(String,'/noblenara/alfa/safety/lease',1)
        node.create_timer(1/30,lambda:lease.publish(String(data=json.dumps({
            'epoch':1 if writer_lease_enabled.is_set() else 0,'enabled':writer_lease_enabled.is_set()}))))
        node.create_subscription(Twist,'/noblenara/alfa/cmd_vel',
            lambda m:writer_commands.append({'at':time.monotonic(),'linear':m.linear.x,'angular':m.angular.z}),100)
    person_turns=[];zero_before_consent=[];first_pull_fault=None
    observation_lock = threading.Lock()
    def observe():
        nonlocal first_pull_fault
        # Serialize the callback and loop observations so the raw values
        # archived on interruption belong to the sample the supervisor saw.
        with observation_lock:
            sensor = dict(wrench)
            pads = {name: contacts.get(name, {}) for name in ('front','back')}
            now=time.monotonic()
            if not sensor or now-sensor['at']>.15:return
            grip=all(pad.get('hit') and now-pad['at']<.15 for pad in pads.values())
            travel = travel_position()
            opening = values.get('door',{}).get('opening',0.)
            slip=abs(travel-opening)
            (manual_session or supervisor).observe(grip=bool(grip),force_n=sensor['force'],torque_nm=sensor['torque'],hand_error_m=slip)
            if supervisor.state == 'interrupted' and first_pull_fault is None:
                fault = supervisor.snapshot('bench-operator').get('feedback_fault')
                if fault is not None:
                    first_pull_fault = {
                        'feedback_fault': fault, 'travel_m': travel, 'opening_m': opening,
                        'wrist_age_s': now - sensor['at'],
                        'contacts': {
                            name: {**pad, 'age_s': now - pad['at']} if pad else None for name, pad in pads.items()
                        },
                    }
    def conversation_turn(text):
        # Only the test transport crosses the isolated container network. The
        # host runs the actual local Qwen; image/robot tools are not exposed.
        from backend.agent.state import RobotAction
        pending=manual_session.context('bench-operator',scene)
        context={'pending_manual_door':pending}
        digest=hashlib.sha256(json.dumps(context,sort_keys=True).encode()).hexdigest();nonce=os.urandom(16).hex()
        folder=Path(output).with_suffix('.turns');folder.mkdir(exist_ok=True)
        request=folder/f'turn-{len(person_turns)+1}.request.json'
        request.write_text(json.dumps({'nonce':nonce,'text':text,'context':context,'context_sha256':digest},ensure_ascii=False))
        response=request.with_name(request.name.replace('.request.','.response.'));deadline=time.monotonic()+40.
        while time.monotonic()<deadline:
            observe()
            try:record=json.loads(response.read_text())
            except (OSError,ValueError):time.sleep(.025);continue
            assert record['nonce']==nonce and record['context_sha256']==digest
            action=RobotAction.model_validate(record['action'])
            assert action.action_type=='assist_door' and action.target_id==pending['door_id'],record
            result=manual_session.apply('bench-operator',scene,pending['operation_id'],pending['revision'],action.door_assistance)
            person_turns.append({'text':text,'action':action.model_dump(),'before':pending,'after':result})
            return result
        raise TimeoutError('No bound local-Qwen consent response')
    def wait(predicate,timeout):
        end=time.monotonic()+timeout
        while time.monotonic()<end:
            if supervisor.state!='idle':observe()
            if predicate():return
            time.sleep(.025)
        raise TimeoutError(json.dumps({'joints':values,'contacts':contacts,'wrench':wrench,'supervisor':supervisor.state}))
    references={}
    def command(name,value):
        pubs[name].publish(Float64(data=float(value)));references[name]=float(value)
    def move(targets,timeout=25,tolerance=.025,guard=None,minimum_s=0.):
        print('ARM_STAGE',json.dumps(targets),flush=True)
        release_watch['stage']=targets.copy()
        command_at=time.monotonic()
        deadline=command_at+timeout
        while time.monotonic()<deadline:
            if guard is not None:guard()
            if time.monotonic()-command_at>=minimum_s and joint_times.get('arm',0)>command_at and all(abs(values.get('arm',{}).get(n,100)-v)<tolerance for n,v in targets.items()):return
            # Maintain the target until measured feedback acknowledges it;
            # a single transient topic publication has no action receipt.
            for n,v in targets.items():command(n,v)
            time.sleep(.05)
        raise TimeoutError('Arm target not acknowledged: '+json.dumps({'target':targets,'actual':values}))
    def move_smooth(targets,guard):
        # Small setpoint increments avoid the force spikes caused by large
        # position-error steps into the stiff simulated joint controllers.
        for reference in joint_reference_ramp(targets,values['arm'],references):
            move(reference,tolerance=.025,guard=guard,minimum_s=.04)
    try:
        with tempfile.TemporaryDirectory() as folder:
            folder=Path(folder);path=folder/'occupant.world';fixture(path,wheeled,retain_scans=final_writer);log=open(folder/'gazebo.log','w+')
            stow = configured_joint_positions(path, ArmEnvelopeInterlock.names)
            if final_writer:
                from geometry_msgs.msg import TransformStamped
                from tf2_ros.static_transform_broadcaster import StaticTransformBroadcaster
                broadcaster=StaticTransformBroadcaster(node)
                transforms=[]
                for sensor in ET.parse(path).findall(".//model[@name='occupied_nara_bench']/link[@name='robot_footprint']/sensor[@type='gpu_lidar']"):
                    xyzrpy=[float(v) for v in sensor.findtext('pose','0 0 0 0 0 0').split()]
                    x,y,z,roll,pitch,yaw=xyzrpy
                    assert roll==0 and pitch==0, 'Fixture TF must reproduce actual sensor calibration'
                    tf=TransformStamped();tf.header.frame_id='noblenara/alfa/robot_footprint'
                    tf.child_frame_id=sensor.findtext('gz_frame_id')
                    assert tf.child_frame_id, 'Actual scan frame is required'
                    tf.transform.translation.x=x;tf.transform.translation.y=y;tf.transform.translation.z=z
                    tf.transform.rotation.z=math.sin(yaw/2);tf.transform.rotation.w=math.cos(yaw/2)
                    transforms.append(tf)
                assert len(transforms)==2,'Both actual NARA scanners must be retained'
                broadcaster.sendTransform(transforms)
            Path(output).with_suffix('.world').write_bytes(path.read_bytes())
            processes.append(subprocess.Popen(['gz','sim','-r','-s',*(['--headless-rendering'] if final_writer else []),str(path)],stdout=log,stderr=log,start_new_session=True))
            if contact_relay:
                processes.append(subprocess.Popen([str(contact_relay), arm_prefix], stdout=log, stderr=log,
                                                  start_new_session=True))
            if record_contacts:
                for finger, topic in finger_topics.items():
                    trace_path = Path(output).with_suffix(f'.{finger}-gz.jsonl')
                    with trace_path.open('w') as trace:
                        processes.append(subprocess.Popen(['gz','topic','-e','--json-output','-t',topic],
                                                          stdout=trace, stderr=log, start_new_session=True))
            bridges=[t+'@std_msgs/msg/Float64]gz.msgs.Double' for t in topics.values()]
            bridges += ['/noblenara/alfa/joint_states@sensor_msgs/msg/JointState[gz.msgs.Model',
                '/world/occupant_grip_validation/model/gallery_glass/joint_state@sensor_msgs/msg/JointState[gz.msgs.Model',
                '/noblenara/alfa/occupant_arm/wrench@geometry_msgs/msg/WrenchStamped[gz.msgs.Wrench']
            bridges += [f'{topic}@ros_gz_interfaces/msg/Contacts[gz.msgs.Contacts'
                        for topic in received_finger_topics.values()]
            bridges += [f'/occupant_grip/{n}/contact@ros_gz_interfaces/msg/Contacts[gz.msgs.Contacts'
                        for n in ('upper_arm','forearm')]
            bridges += [f'/model/{n}/pose@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V' for n in ('occupied_nara_bench','gallery_glass')]
            if wheeled:bridges += ['/noblenara/alfa/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry',
                '/noblenara/alfa/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist']
            if final_writer:bridges += ['/noblenara/alfa/'+t+'@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan' for t in ('scan','scan_rear')]
            processes.append(subprocess.Popen(['ros2','run','ros_gz_bridge','parameter_bridge',*bridges],stdout=log,stderr=log,start_new_session=True))
            try:
                wait(lambda:'arm' in values and 'door' in values and wrench,20.)
                if wheeled:wait(lambda:bool(odometry),10.)
                if final_writer:
                    wait(lambda:all(time.monotonic()-writer.scans[k]<.5 for k in ('front','rear')),20.)
                    assert node.count_publishers('/noblenara/alfa/cmd_vel')==1, 'Only the final writer may drive'
                drive(0.)
                move(stow,tolerance=.06)
                move({'occupant_shoulder_yaw':-math.pi/2})
                # Keep the arm folded during the lift so the forearm remains
                # inside the handle plane. Then use the MEASURED grip pose as
                # the start of the above-handle Cartesian path.
                move({'occupant_elbow':-1.75})
                move({'occupant_shoulder_pitch':-1.55,'occupant_wrist_pitch':-math.pi/2+1.55+1.75},tolerance=.025)
                # Explicit rig calibration: reserve the same measured pad
                # clearance during descent as during release. Neutral pads can
                # catch the top of the handle before the grasp is requested.
                move({'occupant_front_clamp':-.01,'occupant_back_clamp':.02},timeout=10,tolerance=.002)
                # Raise inside the leaf, extend ABOVE the handle, then lower
                # vertically. Cartesian points use the real arm IK, not a set
                # of scenario-specific joint angles or a teleported hand.
                path=vertical_approach([-.12,-.615,.99],start_grip=grip_position(values['arm']))
                assert path,'Fixture handle must be reachable with approach workspace'
                for joint_targets in path:move(joint_targets,tolerance=.02)
                before=values['door']['opening'];assert abs(before)<.03,before
                # A contact grasp must NOT reach its free-space target through
                # the handle. Verify actual pads/contact/force below instead.
                command('occupant_front_clamp',.018);command('occupant_back_clamp',-.006)
                started=time.monotonic();authorized_segments=0;target_distance=1.60 if full_opening else .25
                start_position=travel_position()
                while target_distance-(travel_position()-start_position)>.005:
                    if manual_session and authorized_segments:
                        wait(lambda:time.monotonic()-odometry.get('at',0.)<.15 and
                             abs(odometry.get('linear',1.))<.005 and
                             abs(odometry.get('angular',1.))<.01,5.)
                        scene={**scene,'pose':[travel_position(),odometry['y'],odometry['yaw']]}
                    distance=min(.25,target_distance-(travel_position()-start_position))
                    if distance <= .005:break
                    if final_writer:
                        # Match the actual gateway handshake: the explicit
                        # control release must be acknowledged before begin().
                        # Starting a grasp under the old epoch is rightly vetoed.
                        writer_lease_enabled.set()
                        wait(lambda:not writer.estop and writer.epoch==scene['epoch'] and time.monotonic()-writer.lease<.3,3.)
                    if manual_session:
                        if authorized_segments:
                            previous = manual_session.context('bench-operator',scene)
                            manual_session.prepare_next_segment('bench-operator',scene,previous['operation_id'],
                                                                distance,base_stopped=True)
                        else:
                            manual_session.begin('bench-operator',scene,'test-observed-handle',distance)
                    else:
                        supervisor.begin('bench-operator',scene,distance)
                    token=None
                    def ready():
                        nonlocal token
                        try:
                            if manual_session:return supervisor.snapshot('bench-operator')['grip_confirmed']
                            token=supervisor.confirm_grip('bench-operator',scene);return True
                        except ValueError:return False
                    wait(ready,12.)
                    arguments=dict(travel_m=travel_position(),opening_m=values['door']['opening'],clearance_ok=True,direction_ok=True)
                    assert supervisor.tick(scene,**arguments)==0.
                    # Explicit test-operator confirmation per bounded segment.
                    # This is not real user input or one blanket HMI consent.
                    if manual_session:
                        zero_before_consent.append(manual_session.tick(scene,**arguments))
                        conversation_turn('Já estou segurando o puxador com firmeza.')
                        zero_before_consent.append(manual_session.tick(scene,**arguments))
                        assert zero_before_consent[-2:]==[0.,0.]
                        conversation_turn('Sim, pode puxar devagar esse trecho.')
                    else:supervisor.authorize('bench-operator',scene,token,confirmed=True)
                    authorized_segments+=1;end=time.monotonic()+30
                    while time.monotonic()<end:
                        observe();travel=travel_position();opening=values['door']['opening']
                        direction_ok=(abs(odometry.get('yaw',10.))<.05 and abs(odometry.get('y',10.))<.025 and time.monotonic()-odometry.get('at',0.)<.2) if wheeled else True
                        current={**scene,'pose':[travel,odometry.get('y',0.),odometry.get('yaw',0.)]}
                        speed=(manual_session or supervisor).tick(current,travel_m=travel,opening_m=opening,clearance_ok=True,direction_ok=direction_ok) if not final_writer else 0.
                        drive(speed)
                        if supervisor.state!='pulling':break
                        time.sleep(.025)
                    assert supervisor.state=='complete',supervisor.snapshot('bench-operator')
                    drive(0.)
                    print('PULL_SEGMENT_COMPLETE', json.dumps({'segment': authorized_segments,
                          'travel_m': travel_position(), 'opening_m': values['door']['opening']}), flush=True)
                if full_opening:assert values['door']['opening']>1.55
                completed_at=time.monotonic();opening_at_completion=values['door']['opening'];travel_at_completion=travel_position()
                pull_peak=max(f for t,f in peak if started<=t<=completed_at)
                contacts_at_completion=all(contacts.get(n,{}).get('hit') and time.monotonic()-contacts[n]['at']<.15 for n in ('front','back'))
                completed_supervisor=supervisor.snapshot('bench-operator')
                gate=ArmEnvelopeInterlock(required=True)
                gate.observe(list(values['arm']),list(values['arm'].values()))
                assert gate.reason()=='arm_deployed'
                # Keep the wheels stopped before breaking the physical grasp.
                drive(0.)
                if wheeled:wait(lambda:abs(odometry.get('linear',1))<.005 and abs(odometry.get('angular',1))<.01,5.)
                release_watch['active']=True
                def release_guard():
                    if release_watch['fault'] is not None:
                        raise RuntimeError('Latched release force/torque limit: '+json.dumps(release_watch['fault']))
                    if not wrench or time.monotonic()-wrench['at']>.15:
                        raise RuntimeError('Stale wrist feedback during release')
                    if wrench['force']>8. or wrench['torque']>2.:
                        raise RuntimeError('Release force/torque limit exceeded')
                    if abs(travel_position()-travel_at_completion)>.02:
                        raise RuntimeError('Chair moved during release')
                # Asymmetric clearance: the glass is behind the outer pad.
                # This is the explicitly calibrated rig stroke, not a reach
                # or glass clearance inferred for unknown environments.
                move({'occupant_front_clamp':-.01,'occupant_back_clamp':.02},timeout=10,tolerance=.002,guard=release_guard)
                # An open pad may still REST on the handle. Requiring zero
                # contact before lifting deadlocks this otherwise released
                # grasp. Lift along the validated reverse approach first;
                # retain the base interlock and measured force veto throughout.
                released=False
                for joint_targets in reversed(path):
                    move_smooth(joint_targets,release_guard)
                    if grip_position(values['arm'])[2]>.99+.08:
                        wait(lambda:not any(contacts.get(n,{}).get('hit') and time.monotonic()-contacts[n]['at']<.15 for n in ('front','back')),2.)
                        released=True
                assert released,'Handle separation was not measured'
                move({'occupant_elbow':-1.75,'occupant_shoulder_pitch':-1.55,
                    'occupant_wrist_pitch':-math.pi/2+1.55+1.75,'occupant_shoulder_yaw':-math.pi/2},tolerance=.03,guard=release_guard)
                # Lowering a folded arm at the side still creates an outward
                # sweep halfway through shoulder pitch. Turn inward while
                # above/inside the handle plane, then lower at the front.
                move_smooth({'occupant_shoulder_yaw':0.},release_guard)
                move_smooth({joint: stow[joint] for joint in ('occupant_shoulder_pitch', 'occupant_wrist_pitch')},
                            release_guard)
                move_smooth({'occupant_elbow':stow['occupant_elbow']},release_guard)
                release_guard()
                gate.observe(list(values['arm']),list(values['arm'].values()))
                assert gate.reason() is None,'Retraction not confirmed: '+str(gate.reason())
                assert abs(travel_position()-travel_at_completion)<.02
                release_peak=max(f for t,f in peak if t>=completed_at)
                assert release_peak<=8.,'Post-completion peak exceeded rig limit: '+str(release_peak)
                assert release_watch['fault'] is None,release_watch['fault']
                if manual_session:
                    pending=manual_session.context('bench-operator',scene)
                    manual_session.confirm_release('bench-operator',scene,pending['operation_id'],
                        separated=released,retracted=gate.reason() is None,
                        base_stopped=abs(odometry.get('linear',1.))<.005 and abs(odometry.get('angular',1.))<.01)
                if final_writer:
                    assert any(c['linear']>0 for c in writer_commands)
                    assert all(0<=c['linear']<=.04 and c['angular']==0 for c in writer_commands)
                result={'ok':True,'scope':('actual exported NARA with wheels and avatar; isolated floor/contact mechanics, no Nav2 or sensor-derived approach' if wheeled else 'actual exported NARA avatar and contact fingers, prismatic laboratory carriage, gravity enabled; not wheeled navigation'),
                    'consent_dialogue':consent_dialogue,'scripted_test_person_turns':person_turns,
                    'independent_final_writer':final_writer,
                    'final_writer_command_count':len(writer_commands),
                    'zero_speed_before_each_consent':zero_before_consent,
                    'opening_before_grip_m':before,'opening_m':opening_at_completion,
                    'opening_after_retraction_m':values['door']['opening'],
                    'chair_travel_m':travel_at_completion,'wheeled':wheeled,
                    'full_opening':full_opening,'authorized_test_segments':authorized_segments,
                    'peak_wrist_force_during_pull_n':pull_peak,
                    'peak_wrist_force_during_retraction_n':release_peak,
                    'release_force_crossing_latched':release_watch['fault'],
                    'supervisor_at_completion':completed_supervisor,'both_pads_touching_handle_at_completion':contacts_at_completion,
                    'grip_released_and_arm_retracted':True,'normal_motion_interlock_after_retraction':gate.reason(),
                    'movement_during_retraction_m':travel_position()-travel_at_completion,
                    'human_biomechanics_validated':False,'door_motor':False,
                    'elapsed_pull_s':completed_at-started,'elapsed_total_s':time.monotonic()-started}
                Path(output).write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
            except Exception:
                if writer is not None:
                    writer.on_lease(String(data=json.dumps({'epoch':2,'enabled':False})))
                print('ARM_FAILURE',json.dumps({'joints':values,'velocities':velocities,'efforts':efforts,'contacts':contacts,'wrench':wrench,'actual_link_poses':poses}),flush=True)
                drive(0.)
                command('occupant_front_clamp',0);command('occupant_back_clamp',0)
                log.flush();log.seek(0);print(log.read()[-5000:],flush=True);raise
            finally:log.close()
    finally:
        if first_pull_fault is not None:
            Path(output).with_suffix('.pull-fault.json').write_text(json.dumps(first_pull_fault, indent=2))
        if record_contacts:
            Path(output).with_suffix('.ros-contacts.json').write_text(json.dumps(contact_trace))
        if writer is not None:
            Path(output).with_suffix('.writer-commands.json').write_text(json.dumps(writer_commands))
            writer.on_lease(String(data=json.dumps({'epoch':2,'enabled':False})))
            executor.remove_node(writer);writer.destroy_node()
        if release_samples:
            Path(output).with_suffix('.release-trace.json').write_text(json.dumps(release_samples))
        for process in processes:
            if process.poll() is None:
                os.killpg(process.pid,signal.SIGTERM)
                try:process.wait(timeout=4)
                except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()
        executor.shutdown(timeout_sec=2);thread.join(timeout=2);node.destroy_node();rclpy.shutdown()


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--wheeled', action='store_true')
    parser.add_argument('--full-opening', action='store_true')
    parser.add_argument('--consent-dialogue', action='store_true')
    parser.add_argument('--final-writer', action='store_true')
    parser.add_argument('--record-contacts', action='store_true')
    parser.add_argument('--contact-relay', type=Path)
    run(**vars(parser.parse_args()))
