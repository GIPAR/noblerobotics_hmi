"""The real consent module, including sensor vetoes and delayed model replies."""
from concurrent.futures import ThreadPoolExecutor
import pytest
from core.manual_pull import PullLimits
from backend.agent.manual_pull_session import ManualPullSession


def fixture():
    clock=[10.]
    limits=PullLimits(force_n=8.,torque_nm=2.,hand_error_m=.08,speed_mps=.04,distance_m=.25,slip_m=.08)
    session=ManualPullSession(limits,clock=lambda:clock[0])
    scene={'map_id':'a','frame_id':'map','generation':1,'epoch':4,'pose':[0.,0.,0.],
        'navigation_token':5,'navigation_active':False,'stop_latched':False}
    session.begin('alice',scene,'door-observed',.25)
    return session,scene,clock


def grip(session,clock):
    for _ in range(5):
        session.observe(grip=True,force_n=1.8,torque_nm=.1,hand_error_m=.01);clock[0]+=.08


def turn(session,scene,choice,context=None,owner='alice'):
    data=context or session.context(owner,scene)
    return session.apply(owner,scene,data['operation_id'],data['revision'],choice)


def tick(session,scene,**kwargs):
    return session.tick(scene,travel_m=kwargs.get('travel',0.),opening_m=kwargs.get('opening',0.),
        clearance_ok=kwargs.get('clearance',True),direction_ok=kwargs.get('direction',True),emergency=kwargs.get('emergency',False))


def test_person_grip_confirmation_and_later_consent_are_distinct_sensor_checked_turns():
    s,scene,clock=fixture();first=s.context('alice',scene)
    assert tick(s,scene)==0.
    with pytest.raises(ValueError):turn(s,scene,'authorize_pull')
    with pytest.raises(ValueError):turn(s,scene,'confirm_grip')
    grip(s,clock);second=turn(s,scene,'confirm_grip',first)
    assert second['stage']=='awaiting_consent' and '?' in second['prompt']
    assert tick(s,scene)==0. and 'token' not in second
    with pytest.raises(ValueError):turn(s,scene,'authorize_pull',first)
    third=turn(s,scene,'authorize_pull',second)
    assert third['stage']=='pulling' and tick(s,scene)==.04
    with pytest.raises(ValueError):turn(s,scene,'authorize_pull',second)
    assert s.context('bob',scene) is None
    with pytest.raises(ValueError):turn(s,scene,'cancel',third,owner='bob')


@pytest.mark.parametrize('fault',['force','grip','age','epoch','map','stop','nav','token','pose','deadline'])
def test_late_authorization_never_survives_fault_or_scene_change(fault):
    s,scene,clock=fixture();grip(s,clock);consent=turn(s,scene,'confirm_grip')
    current=dict(scene)
    if fault=='force':s.observe(grip=True,force_n=8.1,torque_nm=.1,hand_error_m=.01)
    elif fault=='grip':s.observe(grip=False,force_n=1.,torque_nm=.1,hand_error_m=.01)
    elif fault=='age':clock[0]+=.6
    elif fault=='epoch':current['epoch']=5
    elif fault=='map':current['map_id']='other'
    elif fault=='stop':current['stop_latched']=True
    elif fault=='nav':current['navigation_active']=True
    elif fault=='token':current['navigation_token']=6
    elif fault=='pose':current['pose']=[float('nan'),0.,0.]
    elif fault=='deadline':clock[0]+=121
    with pytest.raises(ValueError):turn(s,current,'authorize_pull',consent)
    assert tick(s,current)==0.
    if fault=='age':
        grip(s,clock)
        with pytest.raises(ValueError):turn(s,scene,'authorize_pull',consent)


def test_completed_segment_cannot_restart_or_release_by_a_language_claim():
    s,scene,clock=fixture();grip(s,clock);turn(s,scene,'confirm_grip');turn(s,scene,'authorize_pull')
    assert tick(s,scene)==.04
    assert tick(s,{**scene,'pose':[.25,0.,0.]},travel=.25,opening=.25)==0.
    context=s.context('alice',scene);assert context['stage']=='complete'
    with pytest.raises(ValueError):turn(s,scene,'authorize_pull')
    with pytest.raises(ValueError):s.begin('bob',scene,'other-door',.25)
    for flags in ({'separated':False,'retracted':True,'base_stopped':True},
                  {'separated':True,'retracted':False,'base_stopped':True},
                  {'separated':True,'retracted':True,'base_stopped':False}):
        with pytest.raises(ValueError):s.confirm_release('alice',scene,context['operation_id'],**flags)
    s.confirm_release('alice',scene,context['operation_id'],separated=True,retracted=True,base_stopped=True)
    assert s.context('alice',scene) is None and tick(s,scene)==0.


def test_concurrent_duplicate_consent_is_consumed_once():
    s,scene,clock=fixture();grip(s,clock);context=turn(s,scene,'confirm_grip')
    def authorize():
        try:turn(s,scene,'authorize_pull',context);return True
        except ValueError:return False
    with ThreadPoolExecutor(2) as pool:assert sum(pool.map(lambda _:authorize(),range(2)))==1
    assert tick(s,scene)==.04


def test_next_segment_keeps_base_reserved_and_requires_new_confirmations():
    s,scene,clock=fixture();grip(s,clock)
    turn(s,scene,'confirm_grip')
    consent = s.context('alice',scene)
    turn(s,scene,'authorize_pull',consent)
    assert tick(s,scene)==.04
    current = {**scene,'pose':[.25,0.,0.]}
    assert tick(s,current,travel=.25,opening=.25)==0.
    completed = s.context('alice',current)
    args = ('alice',current,completed['operation_id'],.20)
    with pytest.raises(ValueError):s.prepare_next_segment(*args,base_stopped=False)
    with pytest.raises(ValueError):s.prepare_next_segment('bob',*args[1:],base_stopped=True)
    with pytest.raises(ValueError):s.prepare_next_segment('alice',{**current,'epoch':5},*args[2:],base_stopped=True)
    clock[0] += .6
    with pytest.raises(ValueError):s.prepare_next_segment(*args,base_stopped=True)
    grip(s,clock)
    prepared = s.prepare_next_segment(*args,base_stopped=True)
    assert prepared['operation_id']==completed['operation_id'] and s.active
    assert prepared['revision']>completed['revision'] and prepared['stage']=='awaiting_grip'
    assert tick(s,current,travel=.25,opening=.25)==0.
    with pytest.raises(ValueError):turn(s,current,'authorize_pull',consent)
    with pytest.raises(ValueError):turn(s,current,'confirm_grip')
    grip(s,clock);turn(s,current,'confirm_grip')
    assert tick(s,current,travel=.25,opening=.25)==0.
    turn(s,current,'authorize_pull')
    assert tick(s,current,travel=.25,opening=.25)==.04


def test_sensor_gap_invalidates_pending_consent_even_if_feedback_recovers_before_model_reply():
    s,scene,clock=fixture();grip(s,clock);context=turn(s,scene,'confirm_grip')
    clock[0]+=.6
    grip(s,clock)
    with pytest.raises(ValueError):turn(s,scene,'authorize_pull',context)
    assert tick(s,scene)==0.


@pytest.mark.parametrize('fault',['clearance','direction','emergency'])
def test_adapter_measurements_keep_veto_after_person_consent(fault):
    s,scene,clock=fixture();grip(s,clock);turn(s,scene,'confirm_grip');turn(s,scene,'authorize_pull')
    flags={fault:False if fault!='emergency' else True}
    assert tick(s,scene,**flags)==0.
    assert s.context('alice',scene)['stage']=='interrupted'
