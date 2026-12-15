"""Isolated contact experiment: two fingers pull the actual passive glass leaf.

The carriage is an instrumented laboratory rig, NOT a wheelchair mission or a
human biomechanical model. No leaf target is published. Fingers must acquire
contact before the carriage is driven. All fixture coordinates are test data.
"""
import copy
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
from ros_gz_interfaces.msg import Contacts

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from core.manual_pull import ManualPull,PullLimits
sys.path.insert(0,str(ROOT/'nara-sim/tools'))
from generate_door_lab import add,box,inertial


def rig_world(path):
    source=ET.parse(ROOT/'nara-sim/src/smartwheelchair/worlds/nara_door_lab.world').getroot().find('world')
    sdf=ET.Element('sdf',version='1.9');world=add(sdf,'world',name='manual_grip_validation')
    add(world,'gravity','0 0 0') # Instrumented bench; no human/gravity calibration claim.
    physics=add(world,'physics',name='bench',type='ignored');add(physics,'max_step_size',.001);add(physics,'real_time_factor',1.)
    for filename,name in [('physics','Physics'),('user-commands','UserCommands'),('forcetorque','ForceTorque'),('contact','Contact')]:
        add(world,'plugin',filename='gz-sim-'+filename+'-system',name='gz::sim::systems::'+name)
    door=copy.deepcopy(source.find("model[@name='gallery_glass']"))
    door.find('pose').text='0 .30 .04 0 0 0';world.append(door)
    assert door.find("plugin[@name='gz::sim::systems::JointPositionController']") is None
    model=add(world,'model',name='hand_contact_bench')
    for name,pose,size,mass in [('carriage',(0,-.4,.5),(.3,.3,.2),10.),
                               ('forearm',(-.62,.20,1.4),(.06,.25,.06),.5),
                               ('hand',(-.62,.20,1.4),(.07,.07,.06),.1),
                               ('front_finger',(-.62,.145,1.4),(.07,.008,.12),.05),
                               ('back_finger',(-.62,.243,1.4),(.07,.008,.12),.05)]:
        link=add(model,'link',name=name);add(link,'pose',' '.join(map(str,pose))+' 0 0 0');inertial(link,mass,size)
        # Only fingers contact the handle; other links are visual bench parts.
        box(link,name,(0,0,0,0,0,0),size,'.6 .4 .3 1',name.endswith('finger'))
        for collision in link.findall('collision'):
            ode=add(add(add(collision,'surface'),'friction'),'ode');add(ode,'mu',2.);add(ode,'mu2',2.)
        if name.endswith('finger'):
            sensor=add(link,'sensor',name=name+'_contact',type='contact')
            add(sensor,'always_on','true');add(sensor,'update_rate',100)
            contact_config=add(sensor,'contact')
            add(contact_config,'collision',name+'_collision')
            add(contact_config,'topic','/manual_grip/'+name+'/contact')
    for name,parent,child,axis,lower,upper,effort in [
            ('travel','world','carriage','1 0 0',0,.7,10.),
            ('extension','carriage','forearm','0 0 -1',0,.40,15.),
            ('front_clamp','hand','front_finger','0 1 0',0,.04,8.),
            ('back_clamp','hand','back_finger','0 1 0',-.04,0,8.)]:
        joint=add(model,'joint',name=name,type='prismatic');add(joint,'parent',parent);add(joint,'child',child)
        ax=add(joint,'axis');add(ax,'xyz',axis);limit=add(ax,'limit')
        for k,v in [('lower',lower),('upper',upper),('effort',effort),('velocity',.1 if name=='extension' else .05)]:add(limit,k,v)
        dynamics=add(ax,'dynamics');add(dynamics,'damping',1.)
        control=add(model,'plugin',filename='gz-sim-joint-position-controller-system',name='gz::sim::systems::JointPositionController')
        for k,v in [('joint_name',name),('topic','/manual_grip/'+name),('p_gain',200),('d_gain',20),('cmd_max',effort),('cmd_min',-effort),('initial_position',0)]:add(control,k,v)
    wrist=add(model,'joint',name='wrist_force',type='fixed');add(wrist,'parent','forearm');add(wrist,'child','hand')
    sensor=add(wrist,'sensor',name='wrist_load',type='force_torque');add(sensor,'always_on','true');add(sensor,'update_rate',100)
    add(sensor,'topic','/manual_grip/wrench');ft=add(sensor,'force_torque');add(ft,'frame','child');add(ft,'measure_direction','parent_to_child')
    add(model,'plugin',filename='gz-sim-joint-state-publisher-system',name='gz::sim::systems::JointStatePublisher')
    ET.indent(sdf);ET.ElementTree(sdf).write(path,encoding='utf-8',xml_declaration=True)


def run(output,release_during_pull=False):
    if os.getenv('ROS_DOMAIN_ID')!='216' or os.getenv('GZ_PARTITION')!='nara_manual_grip_validation':
        raise SystemExit('Use isolated --network none, ROS_DOMAIN_ID=216, GZ_PARTITION=nara_manual_grip_validation')
    processes=[];rclpy.init();node=Node('manual_grip_bench');values={};forces=[];received={};contacts={};latest_wrench={}
    def joints(label,msg):
        values[label]=dict(zip(msg.name,msg.position));received[label]=time.monotonic()
    node.create_subscription(JointState,'/world/manual_grip_validation/model/gallery_glass/joint_state',lambda m:joints('door',m),10)
    node.create_subscription(JointState,'/world/manual_grip_validation/model/hand_contact_bench/joint_state',lambda m:joints('rig',m),10)
    def wrench(msg):
        f=msg.wrench.force;t=msg.wrench.torque;now=time.monotonic()
        force=math.sqrt(f.x*f.x+f.y*f.y+f.z*f.z)
        forces.append((now,force));latest_wrench.update(at=now,force=force,torque=math.sqrt(t.x*t.x+t.y*t.y+t.z*t.z))
    node.create_subscription(WrenchStamped,'/manual_grip/wrench',wrench,100)
    def contact(name,msg):
        hit=any('gallery_glass::leaf::pull_handle_collision' in c.collision1.name or
                'gallery_glass::leaf::pull_handle_collision' in c.collision2.name for c in msg.contacts)
        contacts[name]={'hit':hit,'at':time.monotonic(),
            'pairs':[(c.collision1.name,c.collision2.name) for c in msg.contacts[:3]]}
    for name in ('front_finger','back_finger'):
        node.create_subscription(Contacts,'/manual_grip/'+name+'/contact',lambda m,n=name:contact(n,m),100)
    # Values are explicit test-bench settings, never proposed human limits.
    supervisor=ManualPull(PullLimits(force_n=5.,torque_nm=1.,hand_error_m=.08,
        speed_mps=.04,distance_m=.5,slip_m=.08))
    scene={'map_id':'isolated-bench','frame_id':'bench','generation':1,'epoch':1}
    def observe_grip():
        now=time.monotonic()
        if not latest_wrench or now-latest_wrench['at']>.15:return
        grip=all(contacts.get(n,{}).get('hit') and now-contacts[n]['at']<.15 for n in ('front_finger','back_finger'))
        error=abs(values.get('rig',{}).get('travel',0.)-values.get('door',{}).get('opening',0.))
        supervisor.observe(grip=bool(grip),force_n=latest_wrench['force'],
            torque_nm=latest_wrench['torque'],hand_error_m=error)
    publishers={name:node.create_publisher(Float64,'/manual_grip/'+name,10) for name in ('travel','extension','front_clamp','back_clamp')}
    executor=MultiThreadedExecutor();executor.add_node(node);thread=threading.Thread(target=executor.spin,daemon=True);thread.start()
    def command(name,target):publishers[name].publish(Float64(data=float(target)))
    def wait(predicate,timeout):
        deadline=time.monotonic()+timeout
        while time.monotonic()<deadline:
            if supervisor.state!='idle':observe_grip()
            if predicate():return
            time.sleep(.025)
        raise TimeoutError('Manual grip bench did not reach condition: '+json.dumps({'joints':values,'contacts':contacts,'force':latest_wrench}))
    try:
        with tempfile.TemporaryDirectory() as folder:
            folder=Path(folder);world=folder/'bench.world';rig_world(world)
            log=open(folder/'gazebo.log','w+')
            processes.append(subprocess.Popen(['gz','sim','-r','-s',str(world)],stdout=log,stderr=log,start_new_session=True))
            bridges=[f'/manual_grip/{name}@std_msgs/msg/Float64]gz.msgs.Double' for name in publishers]
            bridges += [f'/world/manual_grip_validation/model/{name}/joint_state@sensor_msgs/msg/JointState[gz.msgs.Model' for name in ('gallery_glass','hand_contact_bench')]
            bridges += ['/manual_grip/wrench@geometry_msgs/msg/WrenchStamped[gz.msgs.Wrench']
            bridges += [f'/manual_grip/{name}/contact@ros_gz_interfaces/msg/Contacts[gz.msgs.Contacts' for name in ('front_finger','back_finger')]
            processes.append(subprocess.Popen(['ros2','run','ros_gz_bridge','parameter_bridge',*bridges],stdout=log,stderr=log,start_new_session=True))
            try:
                wait(lambda:all(k in values for k in ('rig','door')) and len(forces)>5,20.)
                initial=values['door']['opening'];assert abs(initial)<.02
                command('extension',.39)
                wait(lambda:abs(values['rig'].get('extension',0)-.39)<.008,12.)
                before=values['door']['opening'];assert abs(before)<.025,before
                command('travel',.15)
                wait(lambda:abs(values['rig'].get('travel',0)-.15)<.01,8.)
                no_grip=values['door']['opening'];assert abs(no_grip)<.025,no_grip
                command('travel',0)
                wait(lambda:abs(values['rig'].get('travel',1))<.01,8.)
                # Represents an explicit grip confirmation in this bench. The
                # real conversational consent/occupant adapter remains separate.
                command('front_clamp',.018);command('back_clamp',-.006)
                wait(lambda:values['rig'].get('front_clamp',0)>.01 and values['rig'].get('back_clamp',0)<-.002,8.)
                supervisor.begin('bench-operator',scene,.35)
                token=None
                def confirm_stable_contact():
                    nonlocal token
                    try:token=supervisor.confirm_grip('bench-operator',scene);return True
                    except ValueError:return False
                wait(confirm_stable_contact,8.)
                before_consent=supervisor.tick(scene,travel_m=values['rig']['travel'],
                    opening_m=values['door']['opening'],clearance_ok=True,direction_ok=True)
                assert before_consent==0.
                supervisor.authorize('bench-operator',scene,token,confirmed=True)
                grip_at=time.monotonic();deadline=grip_at+25;released=False
                while time.monotonic()<deadline:
                    observe_grip();travel=values['rig']['travel'];opening=values['door']['opening']
                    if release_during_pull and travel>.10 and not released:
                        command('front_clamp',0);command('back_clamp',0);released=True
                    speed=supervisor.tick(scene,travel_m=travel,opening_m=opening,
                        clearance_ok=True,direction_ok=True)
                    # Bench position servo tracks bounded increments. This is
                    # not a wheelchair cmd_vel adapter or collision validator.
                    command('travel',travel+speed*.1)
                    if supervisor.state=='complete':break
                    if supervisor.state=='interrupted':
                        if released:break
                        raise RuntimeError(supervisor.detail)
                    time.sleep(.025)
                expected='interrupted' if release_during_pull else 'complete'
                assert supervisor.state==expected,supervisor.snapshot('bench-operator')
                final=values['door']['opening'];travel=values['rig']['travel']
                peak=max(f for t,f in forces if t>=grip_at)
                assert abs(final-travel)<.07,(final,travel)
                assert .01<peak<80.,peak
                command('travel',travel);command('front_clamp',0);command('back_clamp',0)
                report={'ok':True,'scope':'isolated physical two-finger bench, not wheelchair or human biomechanical validation',
                    'door_leaf_has_motor':False,'leaf_target_published':False,'initial_opening_m':initial,
                    'after_extension_before_grip_m':before,'after_travel_without_grip_m':no_grip,
                    'opening_m':final,'carriage_travel_m':travel,
                    'peak_wrist_force_n':peak,'elapsed_pull_s':time.monotonic()-grip_at,
                    'human_force_limit_validated':False,'gravity_enabled':False,
                    'both_fingers_contact_handle':all(contacts.get(n,{}).get('hit') and
                        time.monotonic()-contacts[n]['at']<.15 for n in ('front_finger','back_finger')),
                    'supervisor':supervisor.snapshot('bench-operator'),'speed_request_before_consent':before_consent,
                    'released_during_pull':released,'speed_request_at_end':speed}
                assert speed==0.
                Path(output).write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
            except Exception:
                if 'rig' in values:command('travel',values['rig'].get('travel',0.))
                command('front_clamp',0);command('back_clamp',0)
                log.flush();log.seek(0);print(log.read()[-5000:],flush=True);raise
            finally:log.close()
    finally:
        for process in processes:
            if process.poll() is None:
                os.killpg(process.pid,signal.SIGTERM)
                try:process.wait(timeout=4)
                except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()
        executor.shutdown(timeout_sec=2);thread.join(timeout=2);node.destroy_node();rclpy.shutdown()


if __name__=='__main__':run(sys.argv[1],release_during_pull='--release-during-pull' in sys.argv[2:])
