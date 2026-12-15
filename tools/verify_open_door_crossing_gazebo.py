"""Physical crossing with live camera portal, SLAM and production graph node.

Typed selection exercises the executor, not natural-language interpretation.
No fixture coordinates, semantic replay or simulator poses enter the command.
"""
import json,math,os,sys,threading,time
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import cv2,rclpy
from rclpy.executors import MultiThreadedExecutor
from geometry_msgs.msg import Twist
from sensor_msgs.msg import LaserScan
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'nara-sim/src/smartwheelchair/scripts')]
from nara_agent_node import NaraRosNode
from backend.agent.graph import NaraAgentSystem
from backend.agent.state import RobotAction
from backend.agent.context import current_door_observations,visible_portals


def run(folder,side=None,*,automatic_mechanism=False,survey_before_crossing=False,
        map_closed_first=False,reobserve=False,password_access=False,opaque_fixture_aperture=False,
        expect_blocked_opening=False):
    assert os.getenv('ROS_DOMAIN_ID')=='216'
    assert os.getenv('GZ_PARTITION')=='nara_table_navigation_validation'
    assert not password_access or automatic_mechanism
    assert not opaque_fixture_aperture or not automatic_mechanism
    assert not expect_blocked_opening or not (automatic_mechanism or opaque_fixture_aperture)
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    os.environ.update(NARA_AI_ENABLED='0',NARA_MAP_STORE=str(folder/'semantic-map'))
    rclpy.init();node=NaraRosNode('alfa')
    executor=MultiThreadedExecutor(4);executor.add_node(node)
    thread=threading.Thread(target=executor.spin,daemon=True);thread.start()
    agent=NaraAgentSystem.__new__(NaraAgentSystem)
    agent.ros_node=node;agent.exploration=SimpleNamespace(active=False)
    report={'scope':__doc__,'passed':False};done=threading.Event();tracer=None
    aperture_checks = deque(maxlen=256)
    if opaque_fixture_aperture:
        # The glass surrogate in this fixture is opaque to the range
        # sensor. This adapter is for the isolated experiment, never an
        # assertion about transparent real glass.
        import backend.agent.context as context
        from nara_aperture import inspect_aperture
        from nara_safety import FOOTPRINT, SAFETY_MARGIN
        original_observations = context.current_door_observations
        minimum = FOOTPRINT[3] - FOOTPRINT[2] + 2 * SAFETY_MARGIN
        report['opening_evidence'] = 'measured_rgbd_slab_opaque_simulation_fixture'

        def measured_observations(mapping, snapshot):
            with mapping.lock:
                packet = mapping.packet
                observed = original_observations(mapping, snapshot)
            if packet is None:
                return observed
            age = time.monotonic() - packet[-1]
            portals = {p['id']: p for p in snapshot['semantic_memory']['portals']}
            for door in observed:
                portal = portals.get(door['id'])
                if not door.get('portal_geometry_verified') or portal is None:
                    continue
                sample = inspect_aperture(portal, *packet[1:4]) if 0 <= age < .9 else None
                aperture_checks.append({'id': door['id'], 'stamp': float(packet[4]), 'packet_age_s': age,
                                        'measurement': sample})
                if sample and sample['width_m'] >= minimum:
                    door.update(state='open_measured', aperture_width_m=sample['width_m'])
            return observed

        context.current_door_observations = measured_observations
    else:
        measured_observations = current_door_observations
    if os.getenv('NARA_TRIAL_MAP_NOT_READY_ONCE')=='1':
        import backend.agent.door_crossing as crossing
        original_approach=crossing.choose_observed_approach
        injected_map={'count':0}
        def initially_unavailable(*args,**kwargs):
            if not injected_map['count']:
                injected_map['count']+=1
                return None
            return original_approach(*args,**kwargs)
        crossing.choose_observed_approach=initially_unavailable
        report['initial_map_fault']=injected_map
    if os.getenv('NARA_TRIAL_STALE_CAMERA_ONCE')=='1':
        # Deliberate test fault; no sensor/SLAM data or production code changed.
        original_snapshot=node.mapping.snapshot
        injected={'count':0}
        def delayed_snapshot(*args,**kwargs):
            data=original_snapshot(*args,**kwargs)
            if (not injected['count'] and threading.current_thread() is threading.main_thread()
                    and node.navigation.status=='succeeded'):
                data=dict(data);data['sensor_age_s']=5.65;injected['count']+=1
            return data
        node.mapping.snapshot=delayed_snapshot
        report['stale_camera_fault']=injected
    commands={}
    scans={}
    feedback_samples=deque(maxlen=2048)
    mechanism_checks=[]
    node.create_subscription(LaserScan,'/noblenara/alfa/scan_filtered',
        lambda msg:scans.update(filtered=(msg,time.monotonic())),qos_profile_sensor_data)
    for channel in ('raw','bounded','safe','final'):
        topic='/noblenara/alfa/cmd_vel'+('' if channel=='final' else '/'+channel)
        node.create_subscription(Twist,topic,lambda m,c=channel:commands.update({c:{'at':time.monotonic(),
            'linear':m.linear.x,'angular':m.angular.z}}),1)
    def wait(predicate,timeout):
        until=time.monotonic()+timeout
        while time.monotonic()<until:
            value = predicate()
            if value:return value
            time.sleep(.1)
        raise TimeoutError('Isolated crossing readiness timed out')
    def save(name,data):
        (folder/name).write_text(json.dumps(data,indent=2,ensure_ascii=False))
    def prepare_automatic_mechanism():
        from backend.doors import configure, runtime
        target = '/nara_door_lab/fixture_access/target'
        feedback = '/world/open_door_navigation_validation/model/fixture_access/joint_state'
        config = folder/'fixture-devices.json'
        config.write_text(json.dumps({'devices': [{
            'id': 'fixture_access', 'name': 'Porta automática da bancada',
            'target_topic': target, 'feedback_topic': feedback, 'joint_name': 'opening',
            'open_position': 1.75, 'password_hash': 'unconfigured'
        }]}))
        os.environ['NARA_DOOR_DEVICES_FILE'] = str(config)
        configure(lambda: node)
        device = runtime()
        receive_feedback = device.feedback

        def record_feedback(door, message):
            receive_feedback(door, message)
            stamp = message.header.stamp
            feedback_samples.append((time.monotonic(), stamp.sec * 10**9 + stamp.nanosec,
                                     node.get_clock().now().nanoseconds, list(message.position)))

        # Instrument this verifier's subscriber only, without changing its QoS,
        # ROS clock or production decisions.
        device.feedback = record_feedback
        check_open = device.mechanism_remains_open

        def record_check(evidence):
            result = check_open(evidence)
            with device.access.lock:
                latest = dict(device.access.feedback.get(evidence['device_id'], {}))
            mapping = node.mapping
            mechanism_checks.append({'at': time.monotonic(), 'result': result,
                'clock_ns': node.get_clock().now().nanoseconds, 'feedback': latest,
                'map': [mapping.store.manifest.get('map_id'), mapping.generation, node.navigation.frame],
                'suspended': mapping.suspended, 'localization': mapping.persistence_status.get('localization'),
                'binding': device.portal_bindings.get(evidence['portal_id']),
                'stage': node.navigation.status})
            return result

        device.mechanism_remains_open = record_check
        wait(lambda: 'fixture_access' in device.access.feedback, 12.)
        initial_position = device.access.feedback['fixture_access']['position']
        report['device_initial_position'] = initial_position
        assert abs(initial_position) < .04 or abs(initial_position - 1.75) < .04
        if map_closed_first:
            assert abs(initial_position) < .04, 'The closed-first trial requires a closed leaf'
            # RTAB-Map can hold a single stationary grid until the first move;
            # requiring multiple publications would confuse that with no map.
            wait(lambda: node.navigation.grid is not None and node.navigation.map_time > 0, 75.)
            with node.navigation.lock:
                save('grid-closed.json', {'meta':node.navigation.meta,'data':node.navigation.grid.tolist()})
            save_scan('scan-closed.json')
        # Fixture setup exercises the real joint. Password and wrong-password
        # behavior are verified separately by verify_door_access_gazebo.py.
        if password_access:
            assert abs(initial_position) < .04, 'The password trial requires a closed leaf'
            authorize_automatic_mechanism(device)
        elif abs(initial_position) < .04:
            device.command('fixture_access', 1.75)
        wait(lambda: abs(device.access.feedback['fixture_access']['position'] - 1.75) < .04, 20.)
        return device

    def authorize_automatic_mechanism(device):
        from http.cookies import SimpleCookie
        from secrets import token_urlsafe
        from unittest.mock import patch
        from fastapi import FastAPI,Response
        from fastapi.testclient import TestClient
        from backend.auth import COOKIE,issue_session
        from backend.doors import router

        app=FastAPI();app.include_router(router)
        password=token_urlsafe(16)
        stats={'transport':'production door-access HTTP endpoints, simulated joint','authorized':False}
        report['access']=stats

        def selected_portal():
            doors=client.get('/api/door-access').json()['doors']
            stats['observed_doors']=doors
            candidates=[door['id'] for door in doors if door.get('source')=='portal']
            stats['portal_id']=candidates[0] if len(candidates)==1 else None
            return stats['portal_id']

        def sign_in(role):
            response=Response()
            issue_session(response,'bench-operator',role)
            cookies=SimpleCookie();cookies.load(response.headers['set-cookie'])
            client.cookies.set(COOKIE,cookies[COOKIE].value)

        with patch('backend.auth.signing_key',return_value=token_urlsafe(32).encode()), TestClient(app) as client:
            sign_in('admin')
            try:
                wait(selected_portal,20.)
            except TimeoutError:
                snap=node.mapping.snapshot(1)
                save('access-closed-observations.json',current_door_observations(node.mapping,snap))
                raise
            portal_id=stats['portal_id']
            target={'device_id':'fixture_access'}
            configured=client.post('/api/door-access/password',json={**target,'password':password})
            assert configured.status_code==200,configured.status_code
            binding=client.post('/api/door-access/bind-portal',json={**target,'portal_id':portal_id})
            assert binding.status_code==200,binding.json()
            sign_in('usuario')
            opening={**target,'observation_id':portal_id}
            refused=client.post('/api/door-access/open',json={**opening,'password':token_urlsafe(16)})
            stats['wrong_password_status']=refused.status_code
            assert refused.status_code==409
            assert abs(device.access.feedback['fixture_access']['position']) < .04
            allowed=client.post('/api/door-access/open',json={**opening,'password':password})
            stats['authorization_status']=allowed.status_code
            assert allowed.status_code==202,allowed.json()
            operation=allowed.json()['id']

            def operation_terminal():
                current=next(op for op in client.get('/api/door-access').json()['operations'] if op['id']==operation)
                stats['operation_state']=current['state']
                return current['state']!='opening'

            wait(operation_terminal,25.)
            assert stats['operation_state']=='open',stats
            stats['authorized']=True
    def release_control():
        assert node.resume_robot()
        epoch=node.motion_epoch
        wait(lambda:node.bridge_ack_epoch==epoch and node.bridge_ack_enabled and
             time.monotonic()-node.bridge_ack_time<.5,3.)
        return epoch
    def save_scan(name):
        sample=scans.get('filtered')
        if not sample:
            save(name,{'available':False,'reason':'No filtered scan received'})
            return
        scan,received=sample
        result={'available':True,'scan_stamp':scan.header.stamp.sec+scan.header.stamp.nanosec/1e9,
            'scan_frame':scan.header.frame_id,'received_age_s':time.monotonic()-received,
            'angle_min':scan.angle_min,'angle_increment':scan.angle_increment,
            'range_min':scan.range_min,'range_max':scan.range_max,
            'ranges':[float(v) if math.isfinite(v) else None for v in scan.ranges]}
        try:
            tf=node.mapping.tf.lookup_transform(node.navigation.frame,scan.header.frame_id,Time.from_msg(scan.header.stamp))
            q=tf.transform.rotation;t=tf.transform.translation
            result['map_from_scan']={'x':t.x,'y':t.y,'z':t.z,
                'yaw':math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))}
        except Exception as exc:
            result['transform_error']=type(exc).__name__
        with node.navigation.lock:
            result['grid_version']=node.navigation.version
            result['grid_received_age_s']=time.monotonic()-node.navigation.map_time if node.navigation.map_time else None
        save(name,result)
    def controller_precision():
        from rcl_interfaces.srv import GetParameters
        client=node.create_client(GetParameters,'/noblenara/alfa/controller_server/get_parameters')
        try:
            assert client.wait_for_service(timeout_sec=2.)
            request=GetParameters.Request();request.names=['goal_checker.xy_goal_tolerance',
                'goal_checker.yaw_goal_tolerance','goal_checker.stateful','.position_checker.stateful']
            future=client.call_async(request);wait(future.done,3.)
            return [v.double_value if v.type==3 else v.bool_value for v in future.result().values]
        finally:node.destroy_client(client)
    def trace():
        with (folder/'trace.jsonl').open('w') as out:
            while not done.wait(.2):
                snap=node.mapping.snapshot(1)
                try:
                    doors=measured_observations(node.mapping,snap)
                    observed=[{'id':d['id'],'state':d.get('state'),
                               'distance_m':d.get('distance_m')} for d in doors]
                except Exception as exc:
                    observed={'error':type(exc).__name__}
                row={'at':time.monotonic(),'odom':[node.current_x,node.current_y,node.current_yaw],
                     'map_pose':snap.get('semantic_memory',{}).get('last_visit_pose'),
                     'visit_stamp_s':snap.get('semantic_memory',{}).get('last_visit_stamp'),
                     'observed_doors':observed,
                     'navigation':node.navigation.snapshot(),'stop':node.stop_requested,
                     'safety':node.safety_reason,'bridge':node.safety_bridge_status,'commands':commands.copy()}
                out.write(json.dumps(row,ensure_ascii=False)+'\n');out.flush()
    try:
        device=prepare_automatic_mechanism() if automatic_mechanism else None
        report['device_setup']=('HTTP password authorization' if password_access else
            'isolated joint control, password test separate') if device else None
        wait(lambda:node.mapping.packet is not None and node.navigation.grid is not None and
             node.navigation.navigator_active,75.)
        if survey_before_crossing:
            epoch=release_control()
            ok,detail=node.execute_motion(.12,0.,14.,distance_m=.9,expected_epoch=epoch)
            report['survey']={'scope':'separate test operator movement to gather SLAM data','ok':ok,'result':detail}
            node.stop_robot()
            assert ok,detail
            time.sleep(3.)
        if reobserve:
            from backend.agent.motion import turn_by_angle
            epoch=release_control()
            report['reobservations']=[]
            # A bounded stationary-base scan at known standoff. Nothing is
            # relabelled and SLAM accepts or rejects the real sensor updates.
            for index, angle in enumerate((.24,-.48,.48,-.48,.24)):
                ok, detail=turn_by_angle(node,angle,epoch)
                time.sleep(1.25)
                report['reobservations'].append({'ok':ok,'result':detail,'grid_version':node.navigation.version})
                with node.navigation.lock:
                    save(f'grid-reobserve-{index}.json',{'meta':node.navigation.meta,'data':node.navigation.grid.tolist()})
                save_scan(f'scan-reobserve-{index}.json')
                assert ok,detail
            node.stop_robot()
            time.sleep(1.)
        def portals_ready():
            snap=node.mapping.snapshot(1)
            if not visible_portals(snap):
                return None
            observations = measured_observations(node.mapping,snap)
            if opaque_fixture_aperture and not any(item['state'] == 'open_measured' for item in observations):
                return None
            if expect_blocked_opening and not any(item.get('portal_geometry_verified') for item in observations):
                return None
            return (snap, observations) if observations else None
        before, observations = wait(portals_ready,25.)
        save('before.json',before)
        with node.navigation.lock:
            save('grid-before.json',{'meta':node.navigation.meta,'data':node.navigation.grid.tolist()})
        save_scan('scan-before.json')
        save('observations.json',observations)
        eligible=[p for p in visible_portals(before) if any(
            d['id']==p['id'] and (d.get('portal_geometry_verified') if device or expect_blocked_opening
                                 else d['state']=='open_measured')
            for d in observations)]
        if side:
            eligible=[p for p in eligible if p.get('bearing_deg',0)*(1 if side=='left' else -1)>0]
        portal=eligible[0] if len(eligible)==1 else None
        assert portal is not None,observations
        if device:
            def bind_current():
                try:
                    device.bind_portal('fixture_access', portal['id'])
                    return True
                except ValueError:
                    return False
            if password_access:
                assert report['access']['portal_id']==portal['id'],'Abertura e travessia devem usar o mesmo portal'
            else:
                wait(bind_current, 8.)
            proof=device.portal_mechanism_evidence(portal['id'])
            assert proof and proof['state']=='mechanism_open',proof
            report['mechanism_before']=proof
        with node.mapping.lock:rgb=node.mapping.packet[0].copy()
        cv2.imwrite(str(folder/'before.jpg'),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
        epoch=release_control()
        tracer=threading.Thread(target=trace,daemon=True);tracer.start()
        report['portal']=portal
        report['precision_before']=controller_precision()
        state={'action_plan':RobotAction(action_type='cross_door',target_id=portal['id'],
               explanation='Atravessar o vão selecionado na câmera do ensaio'),
               'motion_epoch':epoch,'deadline':time.monotonic()+140.}
        print('CROSSING_START',json.dumps(portal),flush=True)
        initial_token = node.navigation.token
        reply=agent.node_cross_door(state);report['reply']=reply
        after=node.mapping.snapshot(1);save('after.json',after)
        report['navigation']=node.navigation.snapshot()
        report['precision_after']=controller_precision()
        pose=after['semantic_memory']['last_visit_pose'];initial=before['semantic_memory']['last_visit_pose']
        signed=lambda p:(p[0]-portal['x'])*math.cos(portal['yaw'])+(p[1]-portal['y'])*math.sin(portal['yaw'])
        report['signed_before']=signed(initial);report['signed_after']=signed(pose)
        previous_ids={event['event_id'] for event in before['semantic_memory'].get('crossing_events',[])}
        report['room_transition']=next((event for event in after['semantic_memory'].get('crossing_events',[])
            if event.get('event')=='EVENT_ROOM_TRANSITION' and event.get('portal_id')==portal['id']
            and event['event_id'] not in previous_ids),None)
        if expect_blocked_opening:
            report['expected_opening_veto'] = True
            report['passed'] = (report['navigation']['token'] == initial_token
                and report['room_transition'] is None and 'não confirmei uma abertura' in reply['execution_result'])
        else:
            report['passed']=(report['navigation']['status']=='succeeded' and
            report['signed_before']*report['signed_after']<0 and abs(report['signed_after'])>.35 and
            report['precision_before']==report['precision_after'] and report['room_transition'] is not None)
        print('CROSSING_RESULT',json.dumps(report,ensure_ascii=False),flush=True)
        assert report['passed'],reply
    except Exception as exc:
        report['error']=str(exc);raise
    finally:
        save_scan('scan-terminal.json')
        node.stop_robot();done.set()
        if tracer:tracer.join(timeout=2.)
        if automatic_mechanism:
            save('mechanism-trace.json', {'checks': mechanism_checks, 'received': list(feedback_samples.copy())})
        save('terminal-snapshot.json',node.mapping.snapshot(1))
        with node.mapping.lock:
            packet=node.mapping.packet
        if packet is not None:
            import numpy as np
            cv2.imwrite(str(folder/'terminal.jpg'),cv2.cvtColor(packet[0],cv2.COLOR_RGB2BGR))
            np.savez_compressed(folder/'terminal.npz',rgb=packet[0],depth=packet[1],k=packet[2],transform=packet[3])
        save('terminal-detections.json',measured_observations(node.mapping,node.mapping.snapshot(1)))
        if opaque_fixture_aperture:
            context.current_door_observations = original_observations
            save('aperture-checks.json',list(aperture_checks))
        save('result.json',report)
        executor.shutdown(timeout_sec=3);thread.join(timeout=3)
        node.destroy_node();rclpy.shutdown()


if __name__=='__main__':
    run(sys.argv[1],side=next((arg for arg in sys.argv[2:] if arg in {'left','right'}),None),
        automatic_mechanism='--automatic-mechanism' in sys.argv[2:],
        survey_before_crossing='--survey-before-crossing' in sys.argv[2:],
        map_closed_first='--map-closed-first' in sys.argv[2:],reobserve='--reobserve' in sys.argv[2:],
        password_access='--password-access' in sys.argv[2:],
        opaque_fixture_aperture='--opaque-fixture-aperture' in sys.argv[2:],
        expect_blocked_opening='--expect-blocked-opening' in sys.argv[2:])
