"""Real consent + real final writer; transport and physical sensors are fixtures."""
import sys,time,json
from pathlib import Path
from unittest.mock import Mock
from types import SimpleNamespace
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from core.safety_bridge import SafetyNavigationBridge
from core.assisted_traction import AssistedTraction
from core.manual_pull import PullLimits,ArmEnvelopeInterlock
from backend.agent.manual_pull_session import ManualPullSession
from geometry_msgs.msg import Twist
from std_msgs.msg import String


def fixture(authorize=True):
    now=[time.monotonic()]
    scene=dict(map_id='sensor-map',frame_id='map',generation=1,epoch=2,pose=[0.,0.,0.],
        navigation_active=False,navigation_token=7,stop_latched=False)
    session=ManualPullSession(PullLimits(force_n=8.,torque_nm=2.,hand_error_m=.08,
        speed_mps=.04,distance_m=.25,slip_m=.08),clock=lambda:now[0])
    session.begin('alice',scene,'observed-handle',.25)
    for _ in range(5):
        session.observe(grip=True,force_n=1.,torque_nm=.1,hand_error_m=.01);now[0]+=.08
    if authorize:
        for choice in ('confirm_grip','authorize_pull'):
            c=session.context('alice',scene)
            session.apply('alice',scene,c['operation_id'],c['revision'],choice)
    sample=dict(at=time.monotonic(),scene=scene,travel_m=0.,opening_m=0.,clearance_ok=True,direction_ok=True)
    adapter=AssistedTraction(session,'alice',lambda:sample)
    command=Twist();command.linear.x=.3;command.angular.z=.4
    gate=ArmEnvelopeInterlock(required=True);gate.observe(gate.names,[-1.57,-1.57,0.,0.])
    node=SimpleNamespace(estop=False,lease=time.monotonic(),safe_time=0.,raw_time=time.monotonic(),epoch=2,revoked_epoch=1,
        command=command,scans={'front':time.monotonic(),'rear':time.monotonic()},
        points={'front':[],'rear':[]},arm_interlock=gate,assisted_traction=adapter,
        final=Mock(),status=Mock())
    return node,session,sample,now


def written(node):return node.final.publish.call_args.args[0]


def test_authorized_measured_pull_reaches_final_writer_without_replaying_normal_commands():
    node,session,_,_=fixture()
    SafetyNavigationBridge.tick(node)
    assert written(node).linear.x==.04 and written(node).angular.z==0.
    assert node.status.publish.call_args.args[0].data=='ready'


@pytest.mark.parametrize('fault',['estop','lease','front_scan','rear_scan','arm_feedback','collision',
    'force','force_age','grip','pose','epoch','map','frame','generation','nav_token','nav','direction','clearance','measurement_age','measurement_future','measurement_missing','measurement_error'])
def test_final_writer_veto_latches_and_fresh_commands_cannot_resume_old_consent(fault):
    node,session,sample,now=fixture()
    SafetyNavigationBridge.tick(node);assert written(node).linear.x==.04
    if fault=='estop':node.estop=True
    elif fault=='lease':node.lease=0.
    elif fault=='front_scan':node.scans['front']=0.
    elif fault=='rear_scan':node.scans['rear']=0.
    elif fault=='arm_feedback':node.arm_interlock.at=0.
    elif fault=='collision':node.points['front']=[[1.,0.]]
    elif fault=='force':session.observe(grip=True,force_n=9.,torque_nm=.1,hand_error_m=.01)
    elif fault=='force_age':now[0]+=.6
    elif fault=='grip':session.observe(grip=False,force_n=1.,torque_nm=.1,hand_error_m=.01)
    elif fault=='pose':sample['scene']={**sample['scene'],'pose':[float('nan'),0.,0.]}
    elif fault=='epoch':node.epoch=3
    elif fault in {'map','frame','generation','nav_token'}:
        key={'map':'map_id','frame':'frame_id','generation':'generation','nav_token':'navigation_token'}[fault]
        sample['scene']={**sample['scene'],key:100 if key in {'generation','navigation_token'} else 'another'}
    elif fault=='nav':sample['scene']={**sample['scene'],'navigation_active':True}
    elif fault=='direction':sample['direction_ok']=False
    elif fault=='clearance':sample['clearance_ok']=False
    elif fault=='measurement_age':sample['at']=0.
    elif fault=='measurement_future':sample['at']=time.monotonic()+10.
    elif fault=='measurement_missing':sample.clear()
    elif fault=='measurement_error':
        def broken_sensor():raise OSError('Sensor transport failed')
        node.assisted_traction.read=broken_sensor
    SafetyNavigationBridge.tick(node);assert written(node).linear.x==0.
    assert session.pull.state=='interrupted'
    # Even after healthy data and old normal motion return, release is required.
    node.estop=False;node.lease=time.monotonic();node.safe_time=time.monotonic()
    node.scans={k:time.monotonic() for k in ('front','rear')};node.points={'front':[],'rear':[]}
    node.arm_interlock.observe(node.arm_interlock.names,[0.,0.,-1.57,0.])
    session.observe(grip=True,force_n=1.,torque_nm=.1,hand_error_m=.01)
    SafetyNavigationBridge.tick(node);assert written(node).linear.x==0.


def test_waiting_and_completion_hold_normal_motion_until_measured_release():
    node,session,sample,now=fixture(authorize=False)
    SafetyNavigationBridge.tick(node);assert written(node).linear.x==0.
    for choice in ('confirm_grip','authorize_pull'):
        c=session.context('alice',sample['scene']);session.apply('alice',sample['scene'],c['operation_id'],c['revision'],choice)
    SafetyNavigationBridge.tick(node);assert written(node).linear.x==.04
    sample.update(travel_m=.25,opening_m=.25);sample['scene']={**sample['scene'],'pose':[.25,0.,0.]}
    SafetyNavigationBridge.tick(node);assert written(node).linear.x==0.
    assert session.pull.state=='complete'
    node.arm_interlock.observe(node.arm_interlock.names,[0.,0.,-1.57,0.])
    SafetyNavigationBridge.tick(node);assert written(node).linear.x==0.


def test_explicit_stop_interrupts_before_next_timer_tick():
    node,session,_,_=fixture()
    SafetyNavigationBridge.on_lease(node,String(data=json.dumps({'epoch':3,'enabled':False})))
    assert written(node).linear.x==0. and session.pull.state=='interrupted'


def test_release_requires_a_new_normal_command_and_cannot_replay_queued_nav2_velocity():
    node,session,sample,_=fixture()
    normal=Twist();normal.linear.x=.2;normal.angular.z=.3
    SafetyNavigationBridge.on_safe(node,normal)
    SafetyNavigationBridge.tick(node);assert written(node).linear.x==.04 and written(node).angular.z==0.
    sample.update(travel_m=.25,opening_m=.25);sample['scene']={**sample['scene'],'pose':[.25,0.,0.]}
    SafetyNavigationBridge.tick(node);assert written(node).linear.x==0.
    node.arm_interlock.observe(node.arm_interlock.names,[0.,0.,-1.57,0.])
    pending=session.context('alice',sample['scene'])
    session.confirm_release('alice',sample['scene'],pending['operation_id'],separated=True,retracted=True,base_stopped=True)
    SafetyNavigationBridge.tick(node);assert written(node).linear.x==0.
    SafetyNavigationBridge.on_raw(node,normal);SafetyNavigationBridge.on_safe(node,normal);SafetyNavigationBridge.tick(node)
    assert written(node).linear.x==.2 and written(node).angular.z==.3
