"""Manual-door choices stay tied to observations, not simulator fixtures."""
import copy
import math
import threading
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from unittest.mock import patch

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/smartwheelchair/scripts'))

from backend.agent.graph import NaraAgentSystem
from backend.agent.state import RobotAction


def fixture():
    snapshot = dict(frame_id='map', sensor_age_s=.1,
        persistence={'map_id':'map-a','localization':'slam_live'},
        semantic_memory={'last_visit_pose':[0.,0.,0.]},
        closed_doors=[dict(id='glass-observed', frame_id='map', age_s=1.,
            capture_pose={'x':0.,'y':0.,'yaw':0.}, position=[2.,0.,1.],
            kind='glass_sliding')])
    nav=SimpleNamespace(active=False, frame='map', token=5,send_nav2_goal=Mock(),
        path_cost=Mock(return_value=(2.,'path')), cancel=Mock(),
        snapshot=Mock(return_value={'status':'idle','active':False,'token':5}),
        lock=threading.RLock(), grid=np.zeros((200,200)),
        meta={'origin':[-10.,-10.],'resolution':.1})
    node=SimpleNamespace(mapping=SimpleNamespace(snapshot=Mock(return_value=snapshot),
        generation=2, request_event=Mock()), navigation=nav,
        lock=threading.RLock(),stop_requested=False,motion_epoch=4)
    agent=NaraAgentSystem.__new__(NaraAgentSystem)
    agent.ros_node=node;agent.exploration=SimpleNamespace(active=False)
    state={'conversation_id':'alice','motion_epoch':4,'action_plan':RobotAction(
        action_type='cross_door',target_id='glass-observed',explanation='Atravessar')}
    return agent,state,snapshot,nav


def test_closed_manual_door_offers_two_choices_without_dispatch():
    agent,state,_,nav=fixture()
    reply=agent.node_cross_door(state)['execution_result']
    assert 'auxílio' in reply and 'puxador' in reply
    assert '?' in reply
    nav.send_nav2_goal.assert_not_called()


def test_status_at_handle_reports_current_preflight_veto_without_dispatch():
    from backend.agent.context import scene_identity

    agent,state,snapshot,nav=fixture()
    agent.node_cross_door(state)
    node=agent.ros_node
    node.current_linear_speed=node.current_angular_speed=0.
    node.odom_received=time.monotonic()
    scene=scene_identity(node,snapshot)
    agent.manual_door_dialogues.approach('alice',scene,{'x':0.,'y':0.,'yaw':0.},nav.token)
    nav.snapshot.return_value={'status':'succeeded','active':False,'token':nav.token}
    node.handle_preflight=Mock(return_value='Os sensores ainda não observaram todo o trajeto dos dedos.')
    state['action_plan']=RobotAction(action_type='assist_door',target_id='glass-observed',
        door_assistance='status',explanation='Verificar o alcance')

    response=agent.node_assist_door(state)['execution_result']

    assert 'todo o trajeto dos dedos' in response
    node.handle_preflight.assert_called_once_with('glass-observed',scene,nav.token)
    nav.send_nav2_goal.assert_not_called()


def test_stopped_chair_can_offer_manual_help_and_preserve_choice_after_explicit_release():
    from backend.agent.context import scene_identity
    agent,state,snapshot,nav=fixture();node=agent.ros_node
    node.stop_requested=True
    reply=agent.node_cross_door(state)['execution_result']
    assert 'auxílio' in reply and 'puxador' in reply
    state['action_plan']=RobotAction(action_type='assist_door',target_id='glass-observed',
        door_assistance='approach_handle',explanation='Aproximar')
    assert 'libere o controle' in agent.node_assist_door(state)['execution_result']
    nav.send_nav2_goal.assert_not_called()
    node.stop_requested=False;node.motion_epoch=5;node.last_control_release=(4,5)
    state['motion_epoch']=5
    scene=scene_identity(node,snapshot)
    assert not agent.manual_door_dialogues.context('alice',scene,nav.snapshot())['invalidated']
    response=agent.node_assist_door(state)['execution_result']
    assert 'Solicitei uma observação' in response
    nav.send_nav2_goal.assert_not_called()


def test_a_release_cannot_reuse_an_offer_after_another_stop_or_pose_change():
    from backend.agent.context import scene_identity
    for fault in ('other_stop','position','map','another_goal'):
        agent,state,snapshot,nav=fixture();node=agent.ros_node
        node.stop_requested=True
        agent.node_cross_door(state)
        node.stop_requested=False;node.motion_epoch=5;node.last_control_release=(4,5)
        if fault=='other_stop':node.motion_epoch=6
        elif fault=='position':snapshot['semantic_memory']['last_visit_pose']=[.3,0.,0.]
        elif fault=='map':snapshot['persistence']['map_id']='another-map'
        elif fault=='another_goal':nav.snapshot.return_value={'token':6,'status':'succeeded','active':False}
        scene=scene_identity(node,snapshot)
        assert agent.manual_door_dialogues.context('alice',scene,nav.snapshot())['invalidated']
        nav.send_nav2_goal.assert_not_called()


def test_preapproach_keeps_full_observed_body_corridor_and_follows_goal_orientation():
    from nara_handle_approach import preapproach_pose
    grid=np.zeros((400,400));meta={'origin':[-10.,-10.],'resolution':.05}
    goal={'x':2.,'y':1.,'yaw':math.pi/2}
    stage=preapproach_pose(goal,grid,meta,distance_m=.6)
    assert np.allclose(stage,[2.,.4,math.pi/2])
    grid[208,240]=-1
    assert preapproach_pose(goal,grid,meta,distance_m=.6) is None
    assert preapproach_pose(goal,grid,meta,distance_m=float('nan')) is None


def test_preapproach_follows_rotated_translated_observations_not_world_axes():
    from nara_handle_approach import preapproach_pose
    grid=np.zeros((800,800));meta={'origin':[-20.,-20.],'resolution':.05}
    original={'x':2.,'y':1.,'yaw':.6};a=preapproach_pose(original,grid,meta,distance_m=.6)
    for angle,offset in [(.4,[3.,-2.]),(-1.7,[-4.,5.])]:
        c,s=math.cos(angle),math.sin(angle);rotation=np.array([[c,-s],[s,c]])
        xy=rotation@[original['x'],original['y']]+offset
        b=preapproach_pose({'x':float(xy[0]),'y':float(xy[1]),'yaw':original['yaw']+angle},grid,meta,distance_m=.6)
        assert np.allclose(rotation@np.asarray(a[:2])+offset,b[:2])
        assert abs(b[2]-a[2]-angle)<1e-8


def test_configured_staged_assistance_dispatches_one_route_and_never_a_direct_shortcut():
    agent,state,snapshot,nav=fixture();agent.node_cross_door(state)
    snapshot['closed_doors'][0]['handle']={'position':[2.,0.,1.],
        'source':'visual_rgbd_foreground','multi_view_count':3}
    profile={'lateral_m':.6,'forward_m':.1,'height_min_m':.85,'height_max_m':1.15,
             'staging_distance_m':.6}
    state['action_plan']=RobotAction(action_type='assist_door',target_id='glass-observed',
        door_assistance='approach_handle',explanation='Aproximar')
    nav.send_nav2_route=Mock(return_value=(True,'accepted'))
    with patch('nara_handle_approach.reach_profile',return_value=profile),patch.dict('os.environ',{'NARA_HANDLE_NAV_ROUTE_BT':'/configured/staged.xml'}):
        reply=agent.node_assist_door(state)['execution_result']
    assert 'Enviei' in reply
    route=nav.send_nav2_route.call_args.args[0]
    assert len(route)==2 and abs(math.dist(route[0][:2],route[1][:2])-.6)<1e-8
    first,last=nav.path_cost.call_args_list
    assert first.args==route[0] and 'start_pose' not in first.kwargs
    assert last.args==route[1] and tuple(last.kwargs['start_pose'])==route[0]
    nav.send_nav2_goal.assert_not_called()


def test_missing_route_configuration_refuses_staged_approach_without_direct_fallback():
    agent,state,snapshot,nav=fixture();agent.node_cross_door(state)
    snapshot['closed_doors'][0]['handle']={'position':[2.,0.,1.],
        'source':'visual_rgbd_foreground','multi_view_count':3}
    profile={'lateral_m':.6,'forward_m':.1,'height_min_m':.85,'height_max_m':1.15,'staging_distance_m':.6}
    state['action_plan']=RobotAction(action_type='assist_door',target_id='glass-observed',
        door_assistance='approach_handle',explanation='Aproximar')
    nav.send_nav2_route=Mock()
    with patch('nara_handle_approach.reach_profile',return_value=profile),patch.dict('os.environ',{'NARA_HANDLE_NAV_ROUTE_BT':''}):
        reply=agent.node_assist_door(state)['execution_result']
    assert 'Falta configurar' in reply
    nav.send_nav2_goal.assert_not_called();nav.send_nav2_route.assert_not_called()


def test_recent_handle_can_resume_approach_only_with_current_depth_of_the_selected_door():
    from unittest.mock import call

    agent,state,snapshot,nav=fixture()
    agent.node_cross_door(state)
    mapping = agent.ros_node.mapping
    door = snapshot['closed_doors'][0]
    door.update(age_s=21., semantic_age_s=135., handle={'position':[2.,0.,1.],
        'source':'visual_rgbd_foreground','multi_view_count':3,'visual_age_s':2.})
    mapping.corroborates_handle_door = Mock(side_effect=[True, False, True, True])
    profile={'lateral_m':.6,'forward_m':.1,'height_min_m':.85,'height_max_m':1.15}
    state['action_plan']=RobotAction(action_type='assist_door',target_id='glass-observed',
        door_assistance='approach_handle',explanation='Aproximar')
    nav.send_nav2_goal.return_value = (True, 'accepted')

    with patch('nara_handle_approach.reach_profile',return_value=profile):
        reply=agent.node_assist_door(state)['execution_result']
        assert 'observação do puxador deixou de ser atual' in reply
        nav.send_nav2_goal.assert_not_called()

        reply=agent.node_assist_door(state)['execution_result']
        assert 'Enviei' in reply
    assert mapping.corroborates_handle_door.call_args_list == [call('glass-observed')] * 4
    nav.send_nav2_goal.assert_called_once()


def test_late_model_choice_cannot_approach_after_robot_moves():
    agent,state,snapshot,nav=fixture()
    agent.node_cross_door(state)
    snapshot['semantic_memory']['last_visit_pose'][0]=1.
    state['action_plan']=RobotAction(action_type='assist_door',target_id='glass-observed',
        door_assistance='approach_handle',explanation='Aproximar')
    result=agent.node_assist_door(state)['execution_result']
    assert 'mudou' in result
    nav.send_nav2_goal.assert_not_called()


def test_handle_absence_requests_observation_instead_of_using_glass_background():
    agent,state,_,nav=fixture()
    agent.node_cross_door(state)
    state['action_plan']=RobotAction(action_type='assist_door',target_id='glass-observed',
        door_assistance='approach_handle',explanation='Aproximar')
    result=agent.node_assist_door(state)['execution_result']
    assert 'puxador' in result and 'med' in result
    agent.ros_node.mapping.request_event.assert_called_once()
    nav.send_nav2_goal.assert_not_called()

def test_explicit_new_view_can_survey_a_measured_surface_before_seeing_the_handle():
    agent, state, snapshot, nav = fixture()
    agent.node_cross_door(state)
    door = snapshot['closed_doors'][0]
    door.update(source='rgbd_blocking_surface', normal=[-1., 0., 0.],
                position=[2., 0., 1.], depth_is_door_surface=False)
    mapping = agent.ros_node.mapping
    mapping._prepare_capture = lambda: ((np.zeros((80, 120, 3)), None, np.eye(3), np.eye(4), 0., 0.),
                                        {'x':0., 'y':0., 'yaw':0., 'frame_id':'map'})
    mapping.start_handle_observation = Mock(return_value=True)
    nav.send_nav2_goal.return_value = (True, 'accepted')
    view = {'x':.5, 'y':.4, 'yaw':.1, 'target_semantics':'door_surface_hypothesis'}
    state['action_plan'] = RobotAction(action_type='assist_door', target_id='glass-observed',
                                      door_assistance='inspect_viewpoint', explanation='Mudar o ângulo.')

    with patch('nara_handle_approach.inspection_candidates', return_value=[view]) as choose:
        reply = agent.node_assist_door(state)['execution_result']

    assert choose.call_args.args[0]['source'] == 'rgbd_blocking_surface'
    assert 'nova vista' in reply
    nav.send_nav2_goal.assert_called_once_with(.5, .4, .1, expected_epoch=4)
    mapping.start_handle_observation.assert_called_once_with('glass-observed', navigation_token=5,
                                                            motion_epoch=4, at_viewpoint=True)
    assert agent.manual_door_dialogues.entries['alice']['stage'] == 'inspecting'
    assert 'handle' not in door


def test_another_view_rechecks_current_handle_depth_when_overlay_has_disappeared():
    for support in ((True, True), (False,), (True, False)):
        agent, state, snapshot, nav = fixture()
        agent.node_cross_door(state)
        door = snapshot['closed_doors'][0]
        door.update(age_s=25., semantic_age_s=25., normal=[-1., 0., 0.],
                    handle={'source':'visual_rgbd_foreground', 'position':[2., 0., 1.],
                            'multi_view_count':2, 'visual_age_s':2.})
        mapping = agent.ros_node.mapping
        mapping._prepare_capture = lambda: ((np.zeros((80, 120, 3)), None, np.eye(3), np.eye(4), 0., 0.),
                                            {'x':0., 'y':0., 'yaw':0., 'frame_id':'map'})
        mapping.start_handle_observation = Mock(return_value=True)
        mapping.corroborates_handle_door = Mock(side_effect=support)
        nav.send_nav2_goal.return_value = (True, 'accepted')
        state['action_plan'] = RobotAction(action_type='assist_door', target_id='glass-observed',
                                          door_assistance='inspect_viewpoint', explanation='Mudar o ângulo.')
        with patch('nara_handle_approach.inspection_candidates',
                   return_value=[{'x':.5, 'y':.4, 'yaw':.1}]):
            reply = agent.node_assist_door(state)['execution_result']

        if all(support):
            assert 'nova vista' in reply
            nav.send_nav2_goal.assert_called_once_with(.5, .4, .1, expected_epoch=4)
        else:
            assert 'permanece parada' in reply
            nav.send_nav2_goal.assert_not_called()
        assert mapping.corroborates_handle_door.call_count == len(support)


def test_rejected_capture_does_not_claim_it_was_scheduled():
    agent,state,_,nav=fixture();agent.node_cross_door(state)
    agent.ros_node.mapping.request_event.return_value=False
    state['action_plan']=RobotAction(action_type='assist_door',target_id='glass-observed',
        door_assistance='approach_handle',explanation='Aproximar')
    reply=agent.node_assist_door(state)['execution_result']
    assert 'Não consegui agendar' in reply and 'Solicitei' not in reply
    nav.send_nav2_goal.assert_not_called()


def test_one_handle_view_can_start_only_an_inspection_pose_and_follow_up():
    from backend.agent.context import scene_identity
    agent,state,snapshot,nav=fixture();agent.node_cross_door(state)
    door=snapshot['closed_doors'][0]
    door.update(handle={'source':'visual_rgbd_foreground','position':[2.,0.,1.],'multi_view_count':1},normal=[1.,0.,0.])
    door['handle_views'] = [
        {'camera_origin': [0., 0., 1.6], 'metric_consistent': True},
        {'camera_origin': [0., 1., 1.6], 'metric_consistent': False},
    ]
    mapping=agent.ros_node.mapping
    mapping._prepare_capture=lambda: ((np.zeros((80,120,3)),None,np.eye(3),np.eye(4),0.,0.),
                                     {'x':0.,'y':0.,'yaw':0.,'frame_id':'map'})
    mapping.start_handle_observation=Mock(return_value=True)
    nav.send_nav2_goal.return_value=(True,'accepted')
    state['action_plan']=RobotAction(action_type='assist_door',target_id='glass-observed',
        door_assistance='approach_handle',explanation='Verificar')
    view={'x':.5,'y':.4,'yaw':.1,'camera_origin':[.5,.4,1.4]}
    with patch('nara_handle_approach.inspection_candidates',return_value=[view]) as choose:
        reply=agent.node_assist_door(state)['execution_result']
    assert choose.call_args.kwargs['visited'] == [[0., 0., 1.6]]
    assert 'nova vista' in reply
    nav.send_nav2_goal.assert_called_once_with(.5,.4,.1,expected_epoch=state['motion_epoch'])
    mapping.start_handle_observation.assert_called_once_with('glass-observed',navigation_token=5,motion_epoch=4,at_viewpoint=True)
    dialogues=agent.manual_door_dialogues
    scene=scene_identity(agent.ros_node,snapshot)
    assert dialogues.context('alice',scene,{'active':True,'token':5,'status':'navigating'})['stage']=='inspecting'
    snapshot['semantic_memory']['last_visit_pose']=[.33,.4,.32]
    terminal={'active':False,'token':5,'status':'succeeded'}
    scene=scene_identity(agent.ros_node,snapshot)
    notice=dialogues.completion_notice('alice',scene,terminal)
    assert notice['stage']=='inspection_arrived' and 'nova vista' in notice['text']
    assert dialogues.context('alice',scene,terminal)['stage']=='choice'
    nav.snapshot.return_value = terminal
    nav.send_nav2_goal.reset_mock()
    mapping.request_event.reset_mock()
    snapshot['status'] = {'handle_observation':{'door_id':'glass-observed','navigation_token':5,
                                               'stage':'viewpoint','state':'awaiting_retry'}}
    reply = agent.node_assist_door(state)['execution_result']
    assert 'Estou medindo o puxador' in reply
    nav.send_nav2_goal.assert_not_called()
    mapping.request_event.assert_not_called()
    assert not hasattr(agent.ros_node,'manual_pull_session')


def test_help_request_does_not_claim_external_call_or_actuate():
    agent,state,_,nav=fixture()
    agent.node_cross_door(state)
    state['action_plan']=RobotAction(action_type='assist_door',target_id='glass-observed',
        door_assistance='request_help',explanation='Solicitar auxílio')
    reply=agent.node_assist_door(state)['execution_result']
    assert 'canal' in reply and 'não' in reply
    nav.send_nav2_goal.assert_not_called()


def test_pending_is_private_and_reset_or_stop_invalidate():
    from backend.agent.manual_door import ManualDoorDialogues
    scene={'epoch':4,'generation':2,'map_id':'map-a','frame_id':'map','pose':[0,0,0]}
    clock=[10.]
    d=ManualDoorDialogues(clock=lambda:clock[0])
    d.offer('alice','door-a','glass_sliding',scene)
    assert d.context('bob',scene) is None
    assert not d.context('alice',scene)['invalidated']
    for changed in ({**scene,'epoch':5},{**scene,'map_id':'map-b'},
                    {**scene,'generation':3},{**scene,'frame_id':'odom'}):
        assert d.context('alice',changed)['invalidated']
    clock[0]=200.
    assert d.context('alice',scene)['invalidated']


def test_arrival_belongs_to_exact_nav2_goal_and_current_pose():
    from backend.agent.manual_door import ManualDoorDialogues
    scene={'epoch':4,'generation':2,'map_id':'map-a','frame_id':'map','pose':[0.,0.,0.]}
    goal={'x':2.,'y':1.,'yaw':.4}
    for fault in (None,'another_goal','failed','wrong_pose','reset'):
        d=ManualDoorDialogues();d.offer('alice','door-a','glass_sliding',scene)
        d.approach('alice',scene,goal,17)
        moved={**scene,'pose':[1.,.5,.3]}
        context=d.context('alice',moved,{'token':17,'status':'navigating','active':True})
        assert not context['invalidated'] and context['stage']=='approaching'
        arrived={**scene,'pose':[2.,1.,.4]}
        nav={'token':17,'status':'succeeded','active':False}
        if fault=='another_goal':nav['token']=18
        if fault=='failed':nav['status']='failed'
        if fault=='wrong_pose':arrived['pose']=[3.,1.,.4]
        if fault=='reset':arrived['generation']=3
        context=d.context('alice',arrived,nav)
        assert context['invalidated']==(fault is not None)
        if fault is None:
            assert context['stage']=='at_handle'
            assert d.context('bob',arrived,nav) is None
            assert d.context('alice',{**arrived,'pose':[4.,1.,.4]},nav)['invalidated']
            assert d.context('alice',arrived,{**nav,'token':18,'active':True})['invalidated']


def test_late_arrival_query_waits_for_fresh_pose_after_visual_analysis():
    from backend.agent.manual_door import ManualDoorDialogues

    clock = [10.]
    dialogues = ManualDoorDialogues(clock=lambda: clock[0])
    scene = {'epoch': 4, 'generation': 2, 'map_id': 'map-a', 'frame_id': 'map', 'pose': [0., 0., 0.]}
    dialogues.offer('alice', 'door-a', 'glass_sliding', scene)
    dialogues.approach('alice', scene, {'x': 2., 'y': 1., 'yaw': .4}, 17)
    navigation = {'token': 17, 'status': 'succeeded', 'active': False,
                  'events': [{'event': 'EVENT_NAVIGATION_RESULT', 'token': 17,
                              'received_monotonic_s': 20.}]}
    clock[0] = 37.
    arrived = {**scene, 'pose': [2., 1., .4], 'base_stationary': True, 'pose_received_monotonic_s': 36.2}
    assert dialogues.completion_notice('alice', arrived, navigation) is None
    arrived['pose_received_monotonic_s'] = 37.
    assert dialogues.completion_notice('alice', arrived, navigation)['stage'] == 'at_handle'


def test_cancel_pending_approach_cancels_nav2_not_new_motion():
    agent,state,snapshot,nav=fixture();agent.node_cross_door(state)
    from backend.agent.context import scene_identity
    agent.manual_door_dialogues.approach('alice',scene_identity(agent.ros_node,snapshot),
        {'x':2.,'y':1.,'yaw':0.},5)
    nav.snapshot.return_value={'token':5,'active':True,'status':'navigating'}
    state['action_plan']=RobotAction(action_type='assist_door',target_id='glass-observed',
        door_assistance='cancel',explanation='Cancelar')
    reply=agent.node_assist_door(state)['execution_result']
    nav.cancel.assert_called_once();nav.send_nav2_goal.assert_not_called()
    assert 'cancelada' in reply


def test_observed_handle_uses_nav2_after_route_query_and_rechecks_reset():
    profile={'lateral_m':.60,'forward_m':.1,'height_min_m':.85,'height_max_m':1.15}
    for reset in (False,True):
        agent,state,snapshot,nav=fixture()
        snapshot['closed_doors'][0]['handle']={'position':[2.,0.,1.],
            'source':'visual_rgbd_foreground','multi_view_count':3}
        agent.node_cross_door(state)
        state['action_plan']=RobotAction(action_type='assist_door',target_id='glass-observed',
            door_assistance='approach_handle',explanation='Aproximar')
        def query(x,y,yaw,*,expected_epoch,timeout):
            assert expected_epoch==4
            if reset:agent.ros_node.mapping.generation+=1
            return 2.,'path'
        nav.path_cost.side_effect=query;nav.send_nav2_goal.return_value=(True,'accepted')
        with patch('nara_handle_approach.reach_profile',return_value=profile):
            reply=agent.node_assist_door(state)['execution_result']
        nav.path_cost.assert_called()
        if reset:
            nav.send_nav2_goal.assert_not_called();assert 'mudou' in reply
        else:
            nav.send_nav2_goal.assert_called_once()
            assert nav.send_nav2_goal.call_args.kwargs=={'expected_epoch':4}
            assert 'Aguarde' in reply and 'mão' in reply


def test_handle_free_but_unreachable_never_dispatches():
    agent,state,snapshot,nav=fixture()
    snapshot['closed_doors'][0]['handle']={'position':[2.,0.,1.],
        'source':'visual_rgbd_foreground','multi_view_count':3}
    agent.node_cross_door(state)
    state['action_plan']=RobotAction(action_type='assist_door',target_id='glass-observed',
        door_assistance='approach_handle',explanation='Aproximar')
    nav.path_cost.return_value=(None,'no path')
    profile={'lateral_m':.60,'forward_m':.1,'height_min_m':.85,'height_max_m':1.15}
    with patch('nara_handle_approach.reach_profile',return_value=profile):
        reply=agent.node_assist_door(state)['execution_result']
    nav.send_nav2_goal.assert_not_called();assert 'Não confirmei' in reply


def test_slam_correction_of_the_handle_during_planning_prevents_dispatch():
    agent,state,snapshot,nav=fixture()
    snapshot['closed_doors'][0]['handle']={'position':[2.,0.,1.],
        'source':'visual_rgbd_foreground','multi_view_count':3}
    agent.node_cross_door(state)
    state['action_plan']=RobotAction(action_type='assist_door',target_id='glass-observed',
        door_assistance='approach_handle',explanation='Aproximar')

    def query(*args, **kwargs):
        snapshot['closed_doors'][0]['handle']['position'][1]+=.11
        return 2., 'path'

    nav.path_cost.side_effect=query
    profile={'lateral_m':.60,'forward_m':.1,'height_min_m':.85,'height_max_m':1.15}
    with patch('nara_handle_approach.reach_profile',return_value=profile):
        reply=agent.node_assist_door(state)['execution_result']
    nav.send_nav2_goal.assert_not_called()
    assert 'puxador mudou' in reply


def test_handle_approach_uses_calibrated_reach_and_observed_free_footprint():
    from nara_handle_approach import candidates
    profile={'lateral_m':.60,'forward_m':.1,'height_min_m':.85,'height_max_m':1.15}
    grid=np.zeros((200,200));meta={'origin':[-10.,-10.],'resolution':.1}
    handle={'position':[2.,0.,1.],'multi_view_count':3,'source':'visual_rgbd_foreground'}
    options=candidates(handle,grid,meta,[0.,0.,0.],profile)
    assert options
    for p in options:
        delta=np.array(handle['position'][:2])-np.array([p['x'],p['y']])
        body=np.array([[math.cos(p['yaw']),math.sin(p['yaw'])],
                       [-math.sin(p['yaw']),math.cos(p['yaw'])]])@delta
        assert abs(body[0]-.1)<1e-6
        assert abs(abs(body[1])-.60)<1e-6
    assert candidates(handle,np.full_like(grid,-1),meta,[0,0,0],profile)==[]
    assert candidates({**handle,'multi_view_count':1},grid,meta,[0,0,0],profile)==[]
    assert candidates({**handle,'position':[2,0,1.6]},grid,meta,[0,0,0],profile)==[]
    assert candidates(handle,grid,meta,[0,0,0],None)==[]


def test_handle_approach_is_equivariant_to_rotated_world():
    from nara_handle_approach import candidates
    profile={'lateral_m':.60,'forward_m':.1,'height_min_m':.85,'height_max_m':1.15}
    grid=np.zeros((400,400));meta={'origin':[-20.,-20.],'resolution':.1}
    handle={'position':[2.,0.,1.],'multi_view_count':3,'source':'visual_rgbd_foreground'}
    # Heading sampling is relative to the current robot, never world axes.
    before=candidates(handle,grid,meta,[0.,0.,0.],profile)
    angle=.47;c,s=math.cos(angle),math.sin(angle);R=np.array([[c,-s],[s,c]])
    offset=np.array([4.,-3.]);xy=R@np.array([2.,0.])+offset
    after=candidates({**handle,'position':[*xy,1.]},grid,meta,[*offset,angle],profile)
    assert len(after)==len(before)
    for a,b in zip(before,after):
        assert np.allclose(R@np.array([a['x'],a['y']])+offset,[b['x'],b['y']])


def test_configured_hand_and_measured_surface_limit_handle_approach_without_world_axes():
    from nara_handle_approach import candidates
    profile={'lateral_m':.615,'forward_m':.13395,'height_min_m':.85,'height_max_m':1.15,
        'hand_sides':['right'],'align_to_surface':True}
    grid=np.zeros((400,400));meta={'origin':[-20.,-20.],'resolution':.1}
    handle={'position':[3.,-.62,1.01],'multi_view_count':3,'source':'visual_rgbd_foreground'}
    before=candidates(handle,grid,meta,[0.,0.,0.],profile,normal=[-1.,0.,0.])
    assert before and all(o['hand_side']=='right' for o in before)
    for option in before:
        assert abs(math.cos(option['yaw']))<1e-7
        assert option['x']<handle['position'][0] # Observed side of the surface.
    angle=.47;c,s=math.cos(angle),math.sin(angle);rotation=np.array([[c,-s],[s,c]])
    offset=np.array([4.,-3.]);xy=rotation@np.array(handle['position'][:2])+offset
    normal=rotation@np.array([-1.,0.])
    after=candidates({**handle,'position':[*xy,1.01]},grid,meta,[*offset,angle],profile,normal=[*normal,0.])
    assert len(after)==len(before)
    for a,b in zip(before,after):assert np.allclose(rotation@np.array([a['x'],a['y']])+offset,[b['x'],b['y']])
    for normal in (None,[0.,0.,1.],[float('nan'),0.,0.]):
        assert candidates(handle,grid,meta,[0.,0.,0.],profile,normal=normal)==[]


def test_study_approach_checks_entire_arm_path_with_arrival_margin_before_dispatch():
    import json
    from nara_handle_approach import candidates
    from nara_arm_geometry import vertical_approach
    profile=json.loads((Path(__file__).resolve().parents[1]/'src/smartwheelchair/config/handle_reach_study.json').read_text())
    grid=np.zeros((400,400));meta={'origin':[-20.,-20.],'resolution':.1}
    handle={'position':[2.8576,-.6256,1.0041], 'source':'visual_rgbd_foreground','multi_view_count':3}
    # Recorded Nav2 success was 3.79 cm off. The grip point was reachable but
    # the 25 cm above-handle approach exceeded shoulder pitch; keep that veto.
    assert vertical_approach([-.0982540871,-.6324705647,1.0041]) is None
    old={**profile,'lateral_m':.615,'forward_m':.13395}
    assert candidates(handle,grid,meta,[0.,0.,0.],old,normal=[-1.,0.,0.])==[]
    options=candidates(handle,grid,meta,[0.,0.,0.],profile,normal=[-1.,0.,0.])
    assert options and all(p['arm_path_checked'] for p in options)
    assert all(p['position_margin_m']==.02 and p['yaw_margin_rad']==.02 for p in options)
    # A high handle must not pass just because its height is in the coarse
    # human profile. Full approach needs space above it as well.
    assert candidates({**handle,'position':[2.8576,-.6256,1.14]},grid,meta,[0.,0.,0.],profile,normal=[-1.,0.,0.])==[]


def test_unknown_or_incomplete_arm_calibration_fails_closed():
    from nara_handle_approach import valid_profile
    basic={'lateral_m':.57,'forward_m':.22,'height_min_m':.85,'height_max_m':1.15}
    assert valid_profile(basic)
    assert not valid_profile({**basic,'arm_model':'guess'})
    assert not valid_profile({**basic,'arm_model':'study_avatar_right'})


def test_nav2_success_outside_calibrated_reach_margin_is_not_a_handle_arrival():
    from backend.agent.manual_door import ManualDoorDialogues
    scene={'epoch':4,'generation':2,'map_id':'map-a','frame_id':'map','pose':[0.,0.,0.]}
    goal={'x':2.28657234,'y':-.82714751,'yaw':1.5558346,
          'arm_path_checked':True,'position_margin_m':.02,'yaw_margin_rad':.02}
    for actual,expected in [([2.24849471,-.84154082,1.55435117],True),
                            ([2.28,-.83,1.56],False)]:
        d=ManualDoorDialogues();d.offer('alice','observed','unknown',scene)
        d.approach('alice',scene,goal,17)
        pending=d.context('alice',{**scene,'pose':actual},{'token':17,'status':'succeeded','active':False})
        assert pending['invalidated']==expected


def test_full_study_workspace_is_equivariant_to_unknown_room_orientation_and_position():
    import json
    from nara_handle_approach import candidates
    profile=json.loads((Path(__file__).resolve().parents[1]/'src/smartwheelchair/config/handle_reach_study.json').read_text())
    grid=np.zeros((800,800));meta={'origin':[-40.,-40.],'resolution':.1}
    handle={'position':[2.86,-.62,1.004],'multi_view_count':3,'source':'visual_rgbd_foreground'}
    before=candidates(handle,grid,meta,[0.,0.,0.],profile,normal=[-1.,0.,0.])
    assert before
    for angle,translation in [(.47,[4.,-3.]),(-1.81,[-12.,8.]),(2.42,[6.,12.])]:
        c,s=math.cos(angle),math.sin(angle);rotation=np.array([[c,-s],[s,c]])
        xy=rotation@np.array(handle['position'][:2])+translation;normal=rotation@[-1.,0.]
        after=candidates({**handle,'position':[*xy,1.004]},grid,meta,[*translation,angle],profile,normal=[*normal,0.])
        assert len(after)==len(before)
        for a,b in zip(before,after):
            assert np.allclose(rotation@np.array([a['x'],a['y']])+translation,[b['x'],b['y']])
            assert abs(math.atan2(math.sin(b['yaw']-a['yaw']-angle),math.cos(b['yaw']-a['yaw']-angle)))<1e-7
            assert b['arm_path_checked']


def test_accepted_approach_binds_observation_to_its_actual_nav_token():
    agent,state,snapshot,nav=fixture();agent.node_cross_door(state)
    snapshot['closed_doors'][0]['handle']={'position':[2.,0.,1.],
        'source':'visual_rgbd_foreground','multi_view_count':3}
    agent.ros_node.mapping.start_handle_observation=Mock(return_value=True)
    nav.send_nav2_goal=Mock(return_value=(True,'accepted'))
    state['action_plan']=RobotAction(action_type='assist_door',target_id='glass-observed',
        door_assistance='approach_handle',explanation='Aproximar')
    profile={'lateral_m':.6,'forward_m':.1,'height_min_m':.85,'height_max_m':1.15}
    with patch('nara_handle_approach.reach_profile',return_value=profile):
        assert 'Enviei' in agent.node_assist_door(state)['execution_result']
    agent.ros_node.mapping.start_handle_observation.assert_called_once_with('glass-observed',navigation_token=5,motion_epoch=4)


def test_calibrated_approach_uses_the_precision_tree_on_the_normal_chat_path():
    agent,state,snapshot,nav=fixture()
    agent.node_cross_door(state)
    snapshot['closed_doors'][0]['handle']={'position':[2.,0.,1.],
        'source':'visual_rgbd_foreground','multi_view_count':3}
    nav.send_nav2_goal.return_value=(True,'accepted')
    state['action_plan']=RobotAction(action_type='assist_door',target_id='glass-observed',
        door_assistance='approach_handle',explanation='Aproximar')
    goal={'x':1.,'y':.4,'yaw':.7,'arm_path_checked':True,'position_margin_m':.02,'yaw_margin_rad':.02}
    with (
        patch.dict('os.environ',{'NARA_HANDLE_NAV_BT':''}),
        patch('nara_handle_approach.reach_profile',return_value={'arm_model':'study_avatar_right'}),
        patch('nara_handle_approach.candidates',return_value=[goal]),
    ):
        assert 'Enviei' in agent.node_assist_door(state)['execution_result']
    tree = Path(nav.send_nav2_goal.call_args.kwargs.get('behavior_tree',''))
    assert tree.name == 'handle_approach.xml'
    assert 'goal_checker_id="handle_goal_checker"' in tree.read_text()
    assert 'planner_id="HandleExact"' in tree.read_text()
    assert nav.path_cost.call_args.kwargs['arrival_tolerance']==(.02,.02)

    agent.node_cross_door(state)
    nav.send_nav2_goal.reset_mock()
    nav.send_handle_approach = Mock(return_value=(True,'accepted'))
    nav.send_nav2_route = Mock()
    stage = (.6,.2,.7)
    blocked_stage = (.75,.3,.7)
    nav.path_cost.reset_mock()
    nav.path_cost.side_effect = [(None, 'Obstáculo na grade local'), (.3, 'ok'), (.4, 'ok')]
    with (
        patch('nara_handle_approach.reach_profile',return_value={'arm_model':'study_avatar_right'}),
        patch('nara_handle_approach.candidates',return_value=[
            {**goal,'preapproach_pose':blocked_stage}, {**goal,'preapproach_pose':stage}]),
    ):
        assert 'Enviei' in agent.node_assist_door(state)['execution_result']
    first, second, final = nav.path_cost.call_args_list
    assert first.args == blocked_stage and first.kwargs['require_local_clearance']
    assert second.args == stage and second.kwargs['require_local_clearance']
    assert final.kwargs['start_pose'] == stage
    nav.send_handle_approach.assert_called_once_with(stage,(1.,.4,.7),expected_epoch=4)
    nav.send_nav2_goal.assert_not_called()
    nav.send_nav2_route.assert_not_called()


def test_full_conversational_progression_beyond_at_handle_with_separate_consent_and_release_handoff():
    import json
    from backend.agent.context import scene_identity
    from backend.agent.manual_pull_session import ManualPullSession
    from core.manual_pull import PullLimits

    agent, state, snapshot, nav = fixture()
    agent.text_model_name = 'qwen2.5:3b'
    agent.ollama_base_url = 'http://localhost:11434'
    node = agent.ros_node
    node.last_decision = {}
    node.current_linear_speed = 0.0
    node.current_angular_speed = 0.0
    node.odom_received = time.monotonic()

    # Arrive at handle first.
    snapshot['closed_doors'][0]['observed_portal_id'] = 'portal-glass-1'
    agent.node_cross_door(state)
    scene = scene_identity(node, snapshot)
    agent.manual_door_dialogues.approach('alice', scene, {'x': 0.0, 'y': 0.0, 'yaw': 0.0}, nav.token)
    nav.snapshot.return_value = {'status': 'succeeded', 'active': False, 'token': nav.token}
    assert agent.manual_door_dialogues.context('alice', scene, nav.snapshot())['stage'] == 'at_handle'

    clock = [10.0]
    limits = PullLimits(force_n=8.0, torque_nm=2.0, hand_error_m=0.08, speed_mps=0.04, distance_m=0.25, slip_m=0.08)
    session = ManualPullSession(limits, clock=lambda: clock[0])
    node.manual_pull_session = None

    def start_grip(owner, door_id, current_scene, token, *, observed_portal_id=None):
        assert owner == 'alice' and door_id == 'glass-observed' and token == nav.token
        assert observed_portal_id == 'portal-glass-1'
        node.manual_pull_session = session
        pull_sc = {**current_scene, 'navigation_token': token, 'navigation_active': False, 'stop_latched': False}
        ctx = session.begin(owner, pull_sc, door_id, 0.25, observed_portal_id=observed_portal_id)
        return ctx['prompt']

    release_adapter = Mock(return_value='Adaptador iniciou soltura e recolhimento com a cadeira parada.')
    node.begin_manual_grip = Mock(side_effect=start_grip)
    node.request_manual_pull_release = release_adapter

    def model_choice(choice):
        r = Mock()
        r.json.return_value = {'message': {'content': json.dumps({'choice': choice})}, 'done': True}
        return r

    def run_turn(text, choice):
        st = {'conversation_id': 'alice', 'motion_epoch': 4, 'user_input': text}
        with patch('backend.agent.intent.requests.post', return_value=model_choice(choice)):
            parsed = {**st, **agent.node_parse_intent(st)}
        return parsed, agent.node_assist_door(parsed)['execution_result'] if parsed['action_plan'].action_type == 'assist_door' else parsed['action_plan'].explanation

    # 1) At handle: question/hypothetical verify_grip is vetoed, direct verify_grip starts grip supervision.
    parsed_q, _ = run_turn('Você conseguiria verificar a pegada?', 'verify_grip')
    assert parsed_q['action_plan'].action_type == 'chat'
    node.begin_manual_grip.assert_not_called()

    parsed_v, reply_v = run_turn('Pode verificar a pegada agora.', 'verify_grip')
    assert parsed_v['action_plan'].door_assistance == 'verify_grip'
    assert 'Segure o puxador' in reply_v
    assert session.active
    assert 'alice' not in agent.manual_door_dialogues.entries

    # 2) Stable grip sensors -> confirm_grip -> awaiting_consent (0 velocity before consent!).
    pull_sc = {**scene_identity(node, snapshot), 'navigation_token': nav.token, 'navigation_active': False, 'stop_latched': False}
    for _ in range(5):
        session.observe(grip=True, force_n=1.6, torque_nm=0.1, hand_error_m=0.01)
        clock[0] += 0.08
    assert session.tick(pull_sc, travel_m=0.0, opening_m=0.0, clearance_ok=True, direction_ok=True) == 0.0

    _, reply_g = run_turn('Estou segurando com firmeza.', 'confirm_grip')
    assert '?' in reply_g
    assert session.tick(pull_sc, travel_m=0.0, opening_m=0.0, clearance_ok=True, direction_ok=True) == 0.0

    # 3) Explicit separate consent ("pode ir para frente") -> pulling!
    _, reply_p = run_turn('Pode ir para frente devagar.', 'authorize_pull')
    assert 'andamento' in reply_p
    assert session.tick(pull_sc, travel_m=0.0, opening_m=0.0, clearance_ok=True, direction_ok=True) == 0.04

    # 4) Segment completes -> emits pull_segment_complete notice -> continue_pull resets to awaiting_grip!
    moved_sc = {**pull_sc, 'pose': [0.25, 0.0, 0.0]}
    snapshot['semantic_memory']['last_visit_pose'] = [0.25, 0.0, 0.0]
    assert session.tick(moved_sc, travel_m=0.25, opening_m=0.25, clearance_ok=True, direction_ok=True) == 0.0
    notices = agent.assistance_events('alice')
    assert len(notices) == 1 and notices[0]['stage'] == 'pull_segment_complete'

    _, reply_c = run_turn('Pode puxar mais um trecho.', 'continue_pull')
    assert 'Segure o puxador' in reply_c
    # Segment 2 MUST have zero velocity until brand-new confirm_grip + authorize_pull!
    assert session.tick(moved_sc, travel_m=0.25, opening_m=0.25, clearance_ok=True, direction_ok=True) == 0.0
    assert session.context('alice', moved_sc)['segment_index'] == 2

    # Finish segment 2 and request release_arm -> NEVER clears session until confirm_release()!
    for _ in range(5):
        session.observe(grip=True, force_n=1.6, torque_nm=0.1, hand_error_m=0.01)
        clock[0] += 0.08
    run_turn('Estou segurando firme.', 'confirm_grip')
    run_turn('Pode puxar.', 'authorize_pull')
    assert session.tick(moved_sc, travel_m=0.25, opening_m=0.25, clearance_ok=True, direction_ok=True) == 0.04
    moved2_sc = {**moved_sc, 'pose': [0.50, 0.0, 0.0]}
    snapshot['semantic_memory']['last_visit_pose'] = [0.50, 0.0, 0.0]
    assert session.tick(moved2_sc, travel_m=0.50, opening_m=0.50, clearance_ok=True, direction_ok=True) == 0.0

    op_id = session.context('alice', moved2_sc)['operation_id']
    _, reply_r = run_turn('Pode soltar e recolher o braço.', 'release_arm')
    assert 'soltura' in reply_r.lower()
    release_adapter.assert_called_once()
    assert session.active  # Language alone NEVER unlocks base!

    # 5) Sensor-verified confirm_release emits pull_released notice and allows cross_door cleanly!
    session.confirm_release('alice', moved2_sc, op_id, separated=True, retracted=True, base_stopped=True)
    assert not session.active
    released_notices = agent.assistance_events('alice')
    assert len(released_notices) == 1 and released_notices[0]['stage'] == 'pull_released'

    # Even if a stale manual_door_dialogues entry had lingered, next "atravesse a porta" is NOT hijacked!
    agent.manual_door_dialogues.offer('alice', 'glass-observed', 'glass_sliding', scene, nav.snapshot())
    snapshot['closed_doors'] = []
    snapshot['semantic_memory']['portals'] = [
        {'id': 'portal-glass-1', 'x': 2.0, 'y': 0.0, 'yaw': 0.0, 'width_m': 1.4, 'frame_id': 'map',
         'tracking_status': 'confirmed', 'observation_stamps': [10.0]}
    ]
    snapshot['semantic_memory']['last_visit_stamp'] = 10.5
    cross_reply = Mock()
    cross_reply.json.return_value = {
        'message': {'tool_calls': [{'function': {'name': 'cross_door', 'arguments': {'side': 'front', 'option': None, 'reference_text': 'porta'}}}]},
        'done': True,
    }
    with patch('backend.agent.intent.requests.post', return_value=cross_reply):
        next_turn = agent.node_parse_intent({'conversation_id': 'alice', 'motion_epoch': 4, 'user_input': 'atravesse a porta à frente'})
    assert next_turn['action_plan'].action_type == 'cross_door'
    assert next_turn['action_plan'].target_id == 'portal-glass-1'


def test_sensor_loss_during_awaiting_consent_reports_sensor_fault_not_user_cancel():
    from backend.agent.manual_pull_session import ManualPullSession
    from core.manual_pull import PullLimits

    clock = [10.0]
    session = ManualPullSession(
        PullLimits(force_n=8.0, torque_nm=2.0, hand_error_m=0.08, speed_mps=0.04, distance_m=0.25, slip_m=0.08),
        clock=lambda: clock[0],
    )
    scene = {'map_id': 'a', 'frame_id': 'map', 'generation': 1, 'epoch': 4, 'pose': [0.0, 0.0, 0.0],
             'navigation_token': 5, 'navigation_active': False, 'stop_latched': False}
    session.begin('alice', scene, 'door-observed', 0.25)
    for _ in range(5):
        session.observe(grip=True, force_n=1.8, torque_nm=0.1, hand_error_m=0.01)
        clock[0] += 0.08
    step = session.context('alice', scene)
    session.apply('alice', scene, step['operation_id'], step['revision'], 'confirm_grip')
    clock[0] += 0.6  # Sensor TTL expired without user cancelling!
    ctx = session.context('alice', scene)
    assert ctx['stage'] == 'interrupted'
    assert 'cancelada pela pessoa' not in ctx['detail'].lower()
    assert 'indisponível' in ctx['detail'].lower()


def test_c05_approach_handle_calls_start_handle_observation_outside_node_and_nav_locks():
    agent, state, snapshot, nav = fixture()
    agent.node_cross_door(state)
    snapshot['closed_doors'][0]['handle'] = {
        'position': [2., 0., 1.], 'source': 'visual_rgbd_foreground', 'multi_view_count': 3,
    }
    profile = {'lateral_m': .6, 'forward_m': .1, 'height_min_m': .85, 'height_max_m': 1.15}
    state['action_plan'] = RobotAction(
        action_type='assist_door', target_id='glass-observed',
        door_assistance='approach_handle', explanation='Aproximar',
    )
    nav.send_nav2_goal.return_value = (True, 'accepted')

    locks_free = []

    def check_follow(door_id, *, navigation_token, motion_epoch):
        def _probe():
            got_node = agent.ros_node.lock.acquire(blocking=False)
            if got_node:
                agent.ros_node.lock.release()
            got_nav = nav.lock.acquire(blocking=False)
            if got_nav:
                nav.lock.release()
            locks_free.append((got_node, got_nav, door_id, navigation_token, motion_epoch))
        t = threading.Thread(target=_probe)
        t.start()
        t.join(timeout=1.0)
        return True

    agent.ros_node.mapping.start_handle_observation = check_follow
    with patch('nara_handle_approach.reach_profile', return_value=profile):
        reply = agent.node_assist_door(state)['execution_result']
    assert 'Enviei' in reply
    assert locks_free == [(True, True, 'glass-observed', 5, 4)], (
        f'start_handle_observation must be called outside node.lock & nav.lock, got {locks_free}'
    )
