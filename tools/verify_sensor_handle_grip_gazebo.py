"""Observed Nav2 arrival -> actual avatar arm -> measured fingertip contact.

Isolated study mechanism only. Takes the prior RGB-D observation/map frame,
uses current ROS TF and encoders, and never reads Gazebo model poses or drives
the base. Automated test operator requests this grasp; not human consent.
"""
import json,math,os,sys,threading,time,hashlib
from pathlib import Path
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor
from rclpy.time import Time
from rclpy.parameter import Parameter
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.qos import QoSProfile,DurabilityPolicy
from rtabmap_msgs.msg import MapGraph
from tf2_ros import Buffer,TransformListener
from sensor_msgs.msg import JointState,Image,CameraInfo
from cv_bridge import CvBridge
from geometry_msgs.msg import WrenchStamped,Twist
from std_msgs.msg import Float64
from ros_gz_interfaces.msg import Contacts

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'nara-sim/src/smartwheelchair/scripts'))
from nara_arm_geometry import grip_position, joint_reference_ramp
from nara_mapping import transform_matrix
from core.approach_contact import ApproachContactGuard
from nara_gripper_clearance import grip_reference_steps, plan_observed_grip
from nara_handle_approach import handle_position_in_graph, handle_points_in_graph


def measured_base_pose(buffer, frame, base_frame, now):
    transform = buffer.lookup_transform(frame, base_frame, Time())
    age = (now.nanoseconds - Time.from_msg(transform.header.stamp).nanoseconds) * 1e-9
    if now.nanoseconds and -.02 <= age < 0:
        # /clock and TF arrive on separate subscriptions in the isolated run.
        # Request interpolation at the current time instead of using a pose
        # stamped ahead of it. tf2 rejects the lookup if it needs extrapolation.
        transform = buffer.lookup_transform(frame, base_frame, now)
        age = (now.nanoseconds - Time.from_msg(transform.header.stamp).nanoseconds) * 1e-9
    if not 0 <= age <= .5:
        raise RuntimeError('Current map/base TF is stale: ' + json.dumps({'age_s': age}))
    return transform_matrix(transform)


def run(arrival_file,output):
    if os.getenv('ROS_DOMAIN_ID')!='216' or os.getenv('GZ_PARTITION')!='nara_table_navigation_validation':
        raise SystemExit('Isolated sensor/navigation fixture required')
    arrival_file=Path(arrival_file);output=Path(output)
    assert not output.exists(),'Preserve previous evidence'
    contact_guard=ApproachContactGuard()
    arrival=json.loads(arrival_file.read_text())
    assert time.time()-arrival_file.stat().st_mtime<120.,'Observation/arrival must be current'
    assert (arrival['navigation']['status']=='succeeded' and arrival['arrival']['stage']=='at_handle'
            and not arrival['arrival']['invalidated']), 'Current approach arrival must be verified before handling'
    handle=arrival['handle']
    assert handle['source']=='visual_rgbd_foreground' and handle['multi_view_count']>=3
    reference=handle['geometry_reference']
    assert reference['position_scope']=='current_snapshot_map'
    assert reference['door_id']==arrival['arrival']['door_id']
    assert reference['frame_id']==arrival['map_scene']['frame_id']
    assert reference['semantic_age_s']+time.time()-arrival_file.stat().st_mtime<120.,'Handle interpretation expired before grasp'
    rclpy.init();node=Node('observed_handle_grip_validation',
                         parameter_overrides=[Parameter('use_sim_time',value=True)])
    tf=Buffer();listener=TransformListener(tf,node)
    executor=MultiThreadedExecutor(4);executor.add_node(node)
    # Keep sensor processing independent: the 8.11 joint publisher ignores
    # update_rate and can deliver at physics frequency. One default exclusive
    # group serializes joints, force, contacts and base despite a multithreaded
    # executor. Freshness limits remain unchanged.
    joint_callbacks=MutuallyExclusiveCallbackGroup()
    force_callbacks=MutuallyExclusiveCallbackGroup()
    contact_callbacks=MutuallyExclusiveCallbackGroup()
    joints={};wrench={};contacts={};base={};trace=[];fault=[None];references={}
    names=('occupant_shoulder_yaw','occupant_shoulder_pitch','occupant_elbow','occupant_wrist_pitch','occupant_front_clamp','occupant_back_clamp')
    ns='/noblenara/alfa'
    def sample_is_current(msg):
        age=(node.get_clock().now().nanoseconds-Time.from_msg(msg.header.stamp).nanoseconds)*1e-9
        return 0<=age<=.15
    def joint_cb(msg):
        if sample_is_current(msg):joints.update(at=time.monotonic(),positions=dict(zip(msg.name,msg.position)))
    def force_cb(msg):
        f=msg.wrench.force;t=msg.wrench.torque
        force=math.sqrt(f.x*f.x+f.y*f.y+f.z*f.z);torque=math.sqrt(t.x*t.x+t.y*t.y+t.z*t.z)
        # A delayed DDS sample is evidence of force, never fresh authority.
        current=sample_is_current(msg)
        wrench.update(at=time.monotonic() if current else wrench.get('at',0.),force_n=force,torque_nm=torque)
        if not math.isfinite(force+torque) or force>8. or torque>2.:
            fault[0]=fault[0] or dict(reason='force_limit',**wrench)
        if not trace or time.monotonic()-trace[-1]['at']>=.05 or fault[0]:
            trace.append(dict(**wrench,joints=dict(joints.get('positions',{})),contacts=dict(contacts)))
    def contact_cb(name,msg):
        contacts[name]={'at':time.monotonic(),'hit':bool(msg.contacts),
            'pairs':[(c.collision1.name,c.collision2.name) for c in msg.contacts]}
        contact_guard.observe(name,hit=bool(msg.contacts),pairs=contacts[name]['pairs'])
    node.create_subscription(JointState,ns+'/joint_states',joint_cb,1,callback_group=joint_callbacks)
    node.create_subscription(WrenchStamped,ns+'/occupant_arm/wrench',force_cb,100,callback_group=force_callbacks)
    for name in ('front','back'):
        node.create_subscription(Contacts,ns+'/occupant_arm/'+name+'_finger/contact',lambda m,n=name:contact_cb(n,m),1,callback_group=contact_callbacks)
    node.create_subscription(Twist,ns+'/cmd_vel',lambda m:base.update(at=time.monotonic(),linear=m.linear.x,angular=m.angular.z),50)
    pubs={n:node.create_publisher(Float64,ns+'/occupant_arm/'+n+'/target',10) for n in names}
    thread=threading.Thread(target=executor.spin,daemon=True);thread.start()
    initial_pose=None;target=None;passed=False;path=[];retracted=False;start=time.monotonic()
    target_centre=None;grip_candidates=[]
    initialization={'tf_retries':0,'last_tf_error':None}
    reference_counts={'approach':0,'grasp':0,'hold':0};completed_waypoints=0
    camera={};camera_info={};bridge=CvBridge();reach_inspection=None;error=None;observed_packet=None
    target_inspection=None
    depth_sources = ['camera_link']
    if os.getenv('NARA_ASSISTANCE_DEPTH_CAMERA') == 'true':
        depth_sources.append('assistance_depth')
    graph={'poses':{},'received_at':0.}
    def graph_cb(msg):
        if msg.header.frame_id.lstrip('/')!=reference['frame_id']:return
        poses={}
        for identifier,p in zip(msg.poses_id,msg.poses):
            q=p.orientation;yaw=math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))
            if not all(math.isfinite(v) for v in [p.position.x,p.position.y,yaw]):return
            poses[int(identifier)]={'x':p.position.x,'y':p.position.y,'yaw':yaw}
        graph.update(poses=poses,received_at=time.monotonic())
    node.create_subscription(MapGraph,ns+'/mapGraph',graph_cb,
        QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
    def current_handle():
        point=handle_position_in_graph(handle,graph['poses'])
        if point is None:raise RuntimeError('Handle SLAM anchor is unavailable')
        return point
    for source in depth_sources:
        node.create_subscription(Image,f'{ns}/{source}/depth_image',
            lambda msg, source=source: camera.update({source: (msg,time.monotonic())}),1)
        node.create_subscription(CameraInfo,f'{ns}/{source}/camera_info',
            lambda msg, source=source: camera_info.update({source: msg}),1)
    def measured_pose():
        return measured_base_pose(tf, arrival['map_scene']['frame_id'], 'noblenara/alfa/base_link',
                                  node.get_clock().now())
    def measured_depth(source):
        sample = camera.get(source)
        info = camera_info.get(source)
        if sample is None or info is None:return None
        msg, received = sample
        if time.monotonic()-received>.5 or msg.header.frame_id != info.header.frame_id:return None
        age=(node.get_clock().now().nanoseconds-Time.from_msg(msg.header.stamp).nanoseconds)*1e-9
        if not 0<=age<=.5:return None
        try:
            transform=tf.lookup_transform('noblenara/alfa/base_link',msg.header.frame_id,Time.from_msg(msg.header.stamp))
            matrix=transform_matrix(transform)
            if 'optical' not in msg.header.frame_id:
                optical=np.eye(4);optical[:3,:3]=[[0,0,1],[-1,0,0],[0,-1,0]];matrix=matrix@optical
            depth=bridge.imgmsg_to_cv2(msg,'passthrough').astype(np.float32)
            if msg.encoding=='16UC1':depth*=.001
            elif msg.encoding!='32FC1':return None
            if (info.height,info.width)!=depth.shape:return None
            return depth,np.asarray(info.k).reshape(3,3),matrix,age,Time.from_msg(msg.header.stamp).nanoseconds*1e-9
        except Exception:return None
    def guard():
        now=time.monotonic()
        contact_guard.check()
        if fault[0]:raise RuntimeError('Latched sensor limit: '+json.dumps(fault[0]))
        if now-joints.get('at',0.)>.15 or now-wrench.get('at',0.)>.15:
            raise RuntimeError('Arm feedback stale: '+json.dumps({'joint_age_s':now-joints.get('at',0.),
                                                                'wrench_age_s':now-wrench.get('at',0.)}))
        if now-base.get('at',0.)>.15 or abs(base['linear'])>.005 or abs(base['angular'])>.01:
            raise RuntimeError('Base is not held stopped by final writer')
        pose=measured_pose()
        if initial_pose is not None and (np.linalg.norm(pose[:3,3]-initial_pose[:3,3])>.02 or
                np.linalg.norm(pose[:3,:3]-initial_pose[:3,:3])>.03):
            raise RuntimeError('Localized base pose changed during grasp')
        if target_centre is not None:
            updated=(np.linalg.inv(pose)@np.r_[current_handle(),1.])[:3]
            if np.linalg.norm(updated-target_centre)>.02:raise RuntimeError('Handle reference changed during grasp')
    def wait(predicate,timeout,check=True):
        deadline=time.monotonic()+timeout
        while time.monotonic()<deadline:
            if check:guard()
            if predicate():return
            time.sleep(.025)
        raise TimeoutError('Measured arm condition not reached')
    def move(targets,tolerance=.02,timeout=20.,smooth=False):
        points=joint_reference_ramp(targets,joints['positions'],references,step_rad=.002) if smooth else [targets]
        for point in points:
            guard();before=time.monotonic()
            def acknowledged():
                # A transient ROS publication before DDS discovery is not an
                # action receipt. Repeat a bounded reference until encoders
                # confirm it, while every wait iteration retains sensor veto.
                for name,value in point.items():
                    pubs[name].publish(Float64(data=float(value)));references[name]=value
                    reference_counts['approach']+=1
                return joints['at']>before and all(abs(joints['positions'].get(n,100.)-v)<=tolerance for n,v in point.items())
            wait(acknowledged,timeout)
            if smooth:time.sleep(.04)
    try:
        wait(lambda:all(n in joints.get('positions',{}) for n in names) and wrench and base,15.,False)
        first_pose=[None]
        def current_tf_ready():
            # TF discovery and /clock can arrive in either order. No arm
            # reference is sent until the SAME strict freshness check passes.
            try:first_pose[0]=measured_pose();current_handle();return True
            except Exception as exc:
                initialization['tf_retries']+=1;initialization['last_tf_error']=str(exc)
                return False
        wait(current_tf_ready,10.,False)
        initial_pose=first_pose[0]
        from core.manual_pull import ArmEnvelopeInterlock
        initial_gate=ArmEnvelopeInterlock(required=True)
        initial_gate.observe(list(joints['positions']),list(joints['positions'].values()))
        assert initial_gate.reason() is None,'A failed/deployed arm cannot restart this study preparation'
        inverse_pose=np.linalg.inv(initial_pose)
        poses=graph['poses']
        centre=handle_position_in_graph(handle,poses)
        assert centre is not None,'Handle SLAM anchor is unavailable'
        target_centre=(inverse_pose@np.r_[centre,1.])[:3]
        points=handle_points_in_graph(handle,poses,handle.get('points',[]))
        surface_in_base=[] if points is None else (np.c_[points,np.ones(len(points))]@inverse_pose.T)[:,:3]
        print('MEASURED_HANDLE_IN_BASE',json.dumps(target_centre.tolist()),flush=True)
        observed=[]
        def depth_ready():
            views = [measured_depth(source) for source in depth_sources]
            if any(view is None for view in views):return False
            stamps = [view[4] for view in views]
            if max(stamps)-min(stamps)>.20:return False
            observed[:] = views
            return True
        wait(depth_ready,5.)
        depth,k,optical_to_base,age,stamp=observed[0]
        observed_packet={'depth':depth.copy(),'k':k.copy(),'optical_to_base':optical_to_base.copy(),
                         'target':target_centre.copy(),'stamp':stamp}
        views = [view[:3] for view in observed]
        additional_views = [view[:3] for view in observed[1:]]
        if additional_views:
            extra_depth, extra_k, extra_tf, _, extra_stamp = observed[1]
            observed_packet.update(assistance_depth=extra_depth, assistance_k=extra_k,
                                   assistance_optical_to_base=extra_tf, assistance_stamp=extra_stamp)
        rest = {name: joints['positions'][name] for name in names}
        plan, grip_candidates = plan_observed_grip(rest, target_centre, surface_in_base, views, diagnose=True)
        for record in grip_candidates:
            if 'rest_pad_diagnostic' in record:
                record['depth_sources'] = list(depth_sources)
        if plan is not None:
            now_s = node.get_clock().now().nanoseconds * 1e-9
            if any(not 0 <= now_s-view[4] <= .5 for view in observed):
                grip_candidates[-1]['clearance'] = 'depth_expired_before_dispatch'
                plan = None
        print('OBSERVED_GRIP_CANDIDATES',json.dumps(grip_candidates),flush=True)
        if plan is None:
            raise RuntimeError('No fully reachable grip with current surface support and observed pad clearance')
        target = plan['target']
        verified_path = plan['trajectory']
        preparation, path, open_jaws = plan['preparation'], plan['approach'], plan['open_jaws']
        target_inspection, reach_inspection = plan['target_inspection'], plan['inspection']
        observed_packet['target']=target.copy()
        print('OBSERVED_GRIP_TARGET',json.dumps(target_inspection),flush=True)
        reach_inspection['depth_age_s']=age
        reach_inspection['sources'] = [
            {'topic': source, 'age_s': view[3], 'stamp_s': view[4]}
            for source,view in zip(depth_sources, observed)
        ]
        print('OBSERVED_PAD_PATH',json.dumps(reach_inspection),flush=True)
        # Selection may take multiple depth evaluations. Recheck live force,
        # encoders, handle transform and the held base before the first command.
        guard()
        if any(abs(joints['positions'][name] - value) > .002 for name, value in rest.items()):
            raise RuntimeError('Arm moved after observed trajectory verification')
        for waypoint, commands in grip_reference_steps(verified_path):
            jaw_move = commands.keys() <= open_jaws.keys()
            move(commands, tolerance=.002 if jaw_move else .02, smooth=not jaw_move)
            if waypoint > len(preparation) + 1:
                completed_waypoints = waypoint - len(preparation) - 1
                print('APPROACH_POINT', completed_waypoints - 1, len(path), flush=True)
        # The two pads must contact rather than pass through the handle.
        contact_guard.begin_grasp()
        for name,value in [('occupant_front_clamp',.018),('occupant_back_clamp',-.006)]:
            pubs[name].publish(Float64(data=value));references[name]=value
            reference_counts['grasp']+=1
        def gripping():
            now=time.monotonic()
            if not all(contacts.get(n,{}).get('hit') and now-contacts[n]['at']<.15 for n in ('front','back')):return False
            # Both pads must touch the same external physical component.
            # Reject pad/pad or pad/chair contact without naming a fixture.
            external=lambda n:{name for pair in contacts[n]['pairs'] for name in pair
                                if not name.startswith('noblenara/alfa::')}
            return bool(external('front')&external('back'))
        wait(gripping,8.)
        confirmed=time.monotonic()
        while time.monotonic()-confirmed<.5:
            guard()
            assert gripping(),'Contact must remain stable'
            time.sleep(.025)
        grip=grip_position(joints['positions'])
        assert np.linalg.norm(grip-target)<.03,'Measured fingertip centre missed observed handle'
        print('OBSERVED_HANDLE_CONTACT_OK',flush=True)
        # Release and return along the measured approach; do not drive/pull.
        move(open_jaws,tolerance=.002)
        wait(lambda:not any(contacts.get(n,{}).get('hit') for n in ('front','back')),5.)
        if any(abs(joints['positions'][name] - value) > (.002 if name in open_jaws else .02)
               for name, value in verified_path[-1].items()):
            raise RuntimeError('Measured arm pose changed before returning along the inspected trajectory')
        # Reverse the checked segments, including the initial jaw opening.
        # Returning only through the arm joints leaves the fingers deployed.
        for _, commands in grip_reference_steps(verified_path[::-1]):
            jaw_move = commands.keys() <= open_jaws.keys()
            move(commands, tolerance=.002 if jaw_move else .02, smooth=not jaw_move)
        guard()
        if any(abs(joints['positions'][name] - value) > (.002 if name in open_jaws else .02)
               for name, value in rest.items()):
            raise RuntimeError('Measured arm and fingers did not return to their initial positions')
        from core.manual_pull import ArmEnvelopeInterlock
        interlock=ArmEnvelopeInterlock(required=True)
        interlock.observe(list(joints['positions']),list(joints['positions'].values()))
        assert interlock.reason() is None,'Normal-motion arm envelope not restored'
        retracted=True
        passed=True
    except Exception as exc:
        error=type(exc).__name__+': '+str(exc)
        raise
    finally:
        references_sent = reference_counts['approach'] or reference_counts['grasp']
        if not passed and references_sent and time.monotonic()-joints.get('at',0.)<.15:
            # Cancel the outstanding simulated position references as well
            # as this worker. Leaving a distant reference active after a
            # force veto would keep driving the arm into the obstruction.
            for name in names:
                value=joints['positions'].get(name)
                if value is not None and math.isfinite(value):
                    pubs[name].publish(Float64(data=float(value)));reference_counts['hold']+=1
            time.sleep(.1)
        sensor_archive=None
        if observed_packet is not None:
            sensor_file=output.with_suffix('.sensor.npz');np.savez_compressed(sensor_file,**observed_packet)
            sensor_archive={'file':str(sensor_file),'sha256':hashlib.sha256(sensor_file.read_bytes()).hexdigest()}
        result={'ok':passed,'scope':__doc__,'arrival_file':str(arrival_file),
            'handle_reference':reference,'sensor_archive':sensor_archive,
            'target_base_link':target.tolist() if target is not None else None,
            'target_centre_base_link':target_centre.tolist() if target_centre is not None else None,
            'grip_candidates':grip_candidates,
            'initial_base_transform':initial_pose.tolist() if initial_pose is not None else None,
            'path_waypoints':len(path),'elapsed_s':time.monotonic()-start,'fault':fault[0],
            'arm_retracted':retracted,
            'initialization':initialization,
            'contact_fault':contact_guard.fault,
            'target_inspection':target_inspection,'reach_inspection':reach_inspection,'error':error,
            'reference_counts':reference_counts,'completed_approach_waypoints':completed_waypoints,
            'last_wrench':wrench,'last_contacts':contacts,'last_joints':joints,
            'peak_force_n':max((s['force_n'] for s in trace),default=None),
            'trace_file':str(output.with_suffix('.trace.json')),
            'no_base_publisher':node.count_publishers(ns+'/cmd_vel')==1}
        output.write_text(json.dumps(result,indent=2));output.with_suffix('.trace.json').write_text(json.dumps(trace))
        executor.shutdown(timeout_sec=3);thread.join(timeout=3);node.destroy_node();rclpy.shutdown()


if __name__=='__main__':run(sys.argv[1],sys.argv[2])
