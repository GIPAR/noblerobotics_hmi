"""Mission-owned asynchronous observation, with real mapping admission/guards."""
import sys,time,copy,threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/smartwheelchair/scripts'))
from nara_rgbd_mapping import MappingService
from nara_perception_events import PerceptionEvents,ViewRequestBudget


def fixture():
    service=MappingService.__new__(MappingService)
    service.lock=threading.RLock();service.suspended=False;service.generation=2
    service.fixed_frame='test/map';service.store=SimpleNamespace(manifest={'map_id':'map-a'})
    service.node=SimpleNamespace(stop_requested=False,motion_epoch=7,
        navigation=SimpleNamespace(token=3,status='navigating',frame='test/map',lock=threading.RLock(),events=[]))
    service.events=PerceptionEvents();service.inspection_budget=ViewRequestBudget()
    service.status={};service.future=None;service.worker=Mock();service.vlm_retry_after=0.
    service.map=object();service.memory=SimpleNamespace()
    camera=np.array([[0.,0,1.,0],[-1.,0,0,0],[0,-1.,0,1.5],[0,0,0,1.]])
    k=np.array([[160.,0,160],[0,160.,120],[0,0,1.]])
    capture={'x':0.,'y':0.,'yaw':0.,'frame_id':'test/map','region_id':'room-a','stamp_s':10.}
    packet=(np.zeros((240,320,3),np.uint8),np.full((240,320),2.),k,camera,10.,time.monotonic())
    service._prepare_capture=Mock(return_value=(packet,capture));service.slam_poses={}
    service.closed_doors=SimpleNamespace(snapshot=Mock(return_value=[{'id':'door-a','frame_id':'test/map',
        'position':[2.,0.,1.],'handle':{'position':[1.85,0.,1.]}}]))
    return service,packet,capture


def bind(service):
    return service.start_handle_observation('door-a',navigation_token=3,motion_epoch=7)


def test_admitted_mission_freezes_its_capture_and_runs_outside_navigation_loop():
    service,packet,capture=fixture()
    with patch.dict('os.environ',{'NARA_AI_ENABLED':'1'}):
        assert bind(service)
        service._dispatch_perception_event()
    service.worker.submit.assert_called_once()
    args=service.worker.submit.call_args.args
    assert args[1] is packet
    assert args[3]['inspection_kind']=='requested_door_handle'
    assert args[3]['handle_mission']['door_id']=='door-a'
    assert args[3]['handle_mission']['navigation_token']==3
    assert args[3]['region_id']=='room-a'
    assert 'handle_mission' not in capture,'Never mutate the shared original capture'
    assert service.node.navigation.status=='navigating'


@pytest.mark.parametrize('change',[lambda s:setattr(s.node,'stop_requested',True),
    lambda s:setattr(s.node,'motion_epoch',8),lambda s:setattr(s,'generation',3),
    lambda s:setattr(s.node.navigation,'token',4),lambda s:setattr(s.node.navigation,'status','canceling'),
    lambda s:setattr(s.node.navigation,'status','failed'),lambda s:s.store.manifest.update(map_id='new-map')])
def test_cancel_reset_or_other_mission_rejects_both_queued_and_late_results(change):
    service,packet,capture=fixture()
    with patch.dict('os.environ',{'NARA_AI_ENABLED':'1'}):
        assert bind(service);service._schedule_handle_observation()
        event=service.events.take();assert event
        guarded=event['payload'][1];change(service)
        with pytest.raises(RuntimeError):service._check_generation({'generation':2,'capture':guarded})
        service._schedule_handle_observation()
        service.worker.submit.assert_not_called()


def test_busy_worker_coalesces_and_budget_rejection_does_not_renew_capture():
    service,packet,capture=fixture();service.future=Mock();service.future.done.return_value=False
    with patch.dict('os.environ',{'NARA_AI_ENABLED':'1'}):
        assert bind(service)
        for _ in range(6):service._dispatch_perception_event()
        assert service.events.snapshot()['pending']==0
        service.worker.submit.assert_not_called()
        assert service.inspection_budget.snapshot('room-a')['requested_in_window']==0
        service.future=None
        for _ in range(12):service.inspection_budget.acquire('room-a')
        service._dispatch_perception_event()
        service.worker.submit.assert_not_called()
        assert service.events.snapshot()['pending']==0


@pytest.mark.parametrize('at_viewpoint', [False, True])
def test_background_inventory_waits_during_explicit_handle_inspection(at_viewpoint):
    service, _, _ = fixture()
    service.memory.active_region = 'room-a'
    service.memory.current_stamp = 10.
    service.inspection_region = 'room-a'
    service.inspection_views = 0
    service.inspection_pose = None
    service.request_event = Mock(return_value=True)

    with patch.dict('os.environ', {'NARA_AI_ENABLED':'1'}):
        assert service.start_handle_observation('door-a', navigation_token=3, motion_epoch=7, at_viewpoint=at_viewpoint)
        service._inspect_region(np.eye(4))
        assert service.inspection_budget.snapshot('room-a')['requested_in_window'] == int(not at_viewpoint)
        assert service.request_event.call_count == int(not at_viewpoint)
        service.request_event.reset_mock()
        service.inspection_pose = None

        service.node.navigation.status = 'succeeded'
        service.status['handle_observation']['state'] = 'awaiting_retry' if at_viewpoint else 'following_approach'
        service._inspect_region(np.eye(4))
        service.request_event.assert_not_called()

        service.status['handle_observation']['state'] = 'observation_completed'
        service._inspect_region(np.eye(4))
        service.request_event.assert_called_once()
        assert service.inspection_views == 1 + int(not at_viewpoint)


def test_disabled_wrong_target_and_out_of_view_do_not_request_model():
    service,packet,capture=fixture()
    with patch.dict('os.environ',{'NARA_AI_ENABLED':'0'}):assert not bind(service)
    with patch.dict('os.environ',{'NARA_AI_ENABLED':'1'}):
        assert not service.start_handle_observation('unobserved',navigation_token=3,motion_epoch=7)
        assert bind(service)
        service.closed_doors.snapshot.return_value[0]['handle']['position']=[-2.,0.,1.]
        service._dispatch_perception_event()
    service.worker.submit.assert_not_called()


def test_new_packet_after_motion_is_admitted_but_repeated_timer_is_not_another_view():
    service,packet,capture=fixture()
    with patch.dict('os.environ',{'NARA_AI_ENABLED':'1'}):
        assert bind(service);service._schedule_handle_observation()
        event=service.events.take();assert event
        for _ in range(10):service._schedule_handle_observation()
        assert service.events.take() is None
        service.handle_observation['last_requested_at']-=13.
        service.events.last.clear()
        later=(*packet[:4],11.,time.monotonic())
        service._prepare_capture.return_value=(later,{**capture,'x':.2,'stamp_s':11.})
        service._schedule_handle_observation();new=service.events.take()
        assert new and new['payload'][0] is later
        assert new['payload'][1]['handle_mission']['id']==event['payload'][1]['handle_mission']['id']


def test_queued_work_is_dropped_before_worker_after_cancel_and_late_store_is_rejected():
    service,packet,capture=fixture()
    service.closed_doors.add=Mock()
    with patch.dict('os.environ',{'NARA_AI_ENABLED':'1'}):
        assert bind(service);service._schedule_handle_observation()
        guard=copy.deepcopy(service.handle_observation)
        service.node.navigation.status='canceling'
        service._dispatch_perception_event()
        service.worker.submit.assert_not_called()
        assert service.events.snapshot()['pending']==0
        with pytest.raises(RuntimeError):
            service._perception_store({'generation':2,'capture':{**capture,'handle_mission':guard}})
    service.closed_doors.add.assert_not_called()


def test_arrival_allows_only_a_short_flush_and_request_count_is_bounded():
    service,packet,capture=fixture()
    with patch.dict('os.environ',{'NARA_AI_ENABLED':'1'}):
        assert bind(service)
        service.handle_observation['requests']=8
        service._dispatch_perception_event();service.worker.submit.assert_not_called()
        service.node.navigation.status='succeeded'
        assert service._handle_mission_valid(service.handle_observation)
        service.handle_observation['arrival_at']-=26.
        assert not service._handle_mission_valid(service.handle_observation)


def test_inspection_view_submits_one_capture_after_arrival_and_rejects_late_results():
    service, packet, capture = fixture()
    with patch.dict('os.environ',{'NARA_AI_ENABLED':'1'}):
        assert service.start_handle_observation('door-a',navigation_token=3,motion_epoch=7,at_viewpoint=True)
        service._schedule_handle_observation()
        assert service.events.take() is None
        service.node.navigation.status='succeeded'
        stopped_at = time.monotonic() - .1
        service.node.navigation.events = [{'event':'EVENT_NAVIGATION_RESULT', 'token':3,
                                           'received_monotonic_s':stopped_at}]
        service.node.odom_received = time.monotonic()
        service.node.current_linear_speed = service.node.current_angular_speed = 0.
        service._prepare_capture.return_value = ((*packet[:4], 11., stopped_at + .05),
                                                 {**capture, 'stamp_s':11.})
        service._schedule_handle_observation()
        event=service.events.take()
        assert event and event['payload'][1]['handle_mission']['door_id']=='door-a'
        service.handle_observation['arrival_at']-=30.
        assert service._handle_mission_valid(service.handle_observation)
        service._schedule_handle_observation()
        assert service.events.take() is None
        service.handle_observation['arrival_at']-=26.
        assert not service._handle_mission_valid(service.handle_observation)
        service.node.navigation.status='navigating';assert bind(service)
        service.handle_observation['started_at']-=181.
        assert not service._handle_mission_valid(service.handle_observation)


@pytest.mark.parametrize('at_viewpoint', [False, True])
def test_final_handle_approach_gets_one_post_arrival_capture_at_the_same_pose(at_viewpoint):
    service, packet, capture = fixture()
    with patch.dict('os.environ', {'NARA_AI_ENABLED': '1'}):
        assert service.start_handle_observation('door-a',navigation_token=3,motion_epoch=7,at_viewpoint=at_viewpoint)
        service._schedule_handle_observation()
        assert bool(service.events.take()) is not at_viewpoint

        service.node.navigation.status = 'succeeded'
        arrived_at = time.monotonic()
        service.node.navigation.events = [{'event': 'EVENT_NAVIGATION_RESULT', 'token': 3,
                                           'received_monotonic_s': arrived_at}]
        service.node.odom_received = arrived_at
        service.node.current_linear_speed = .05
        service.node.current_angular_speed = 0.
        new_packet = (*packet[:4], 11., arrived_at + .005)
        service._prepare_capture.return_value = (new_packet, {**capture, 'stamp_s': 11.})
        service.node.odom_received = arrived_at - 1.
        service._schedule_handle_observation()
        assert service.events.take() is None
        service.node.odom_received = time.monotonic()
        service._schedule_handle_observation()
        assert service.events.take() is None

        service.node.current_linear_speed = 0.
        service._prepare_capture.return_value = (packet, capture)
        service._schedule_handle_observation()
        assert service.events.take() is None

        service._prepare_capture.return_value = (new_packet, {**capture, 'stamp_s': 11.})
        service._schedule_handle_observation()
        event = service.events.take()
        assert event and event['payload'][0] is new_packet
        assert event['payload'][1]['handle_mission']['stage'] == ('viewpoint' if at_viewpoint else 'arrival')
        assert event['payload'][1]['handle_mission']['door_id'] == 'door-a'

        service.events.last.clear()
        service._prepare_capture.return_value = ((*packet[:4], 12., arrived_at + .01), capture)
        service._schedule_handle_observation()
        assert service.events.take() is None


@pytest.mark.parametrize('phase', ['approach', 'arrival'])
def test_uses_registered_auxiliary_rgbd_if_front_does_not_frame_target(phase):
    service, packet, capture = fixture()
    with patch.dict('os.environ', {'NARA_AI_ENABLED': '1'}):
        assert bind(service)
        if phase == 'arrival':
            service.node.navigation.status = 'succeeded'
        arrived_at = time.monotonic() - .2
        service.node.navigation.events = [{'event': 'EVENT_NAVIGATION_RESULT', 'token': 3,
                                           'received_monotonic_s': arrived_at}]
        service.node.odom_received = time.monotonic()
        service.node.current_linear_speed = service.node.current_angular_speed = 0.
        front_transform = np.array(packet[3], copy=True)
        front_transform[0, 3] = 2.2
        front = (*packet[:3], front_transform, 11., arrived_at + .05)
        side = (*packet[:4], 11., arrived_at + .05)
        service._prepare_capture.return_value = (front, {**capture, 'stamp_s': 11.})
        service._prepare_assistance_capture = Mock(return_value=(side, {**capture, 'stamp_s': 11.,
                                                                        'camera_source': 'assistance_rgbd'}))

        service._schedule_handle_observation()

        event = service.events.take()
        assert event and event['payload'][0] is side
        assert event['payload'][1]['camera_source'] == 'assistance_rgbd'
        assert service.status['handle_observation']['stage'] == phase


def test_inconclusive_inspection_view_retries_with_fresh_auxiliary_depth_at_same_pose():
    service, packet, capture = fixture()
    with patch.dict('os.environ', {'NARA_AI_ENABLED':'1'}):
        assert service.start_handle_observation('door-a', navigation_token=3, motion_epoch=7, at_viewpoint=True)
        result_at = time.monotonic() - 1.
        service.node.navigation.status = 'succeeded'
        service.node.navigation.events = [{'event':'EVENT_NAVIGATION_RESULT', 'token':3,
                                           'received_monotonic_s':result_at}]
        service.node.odom_received = time.monotonic()
        service.node.current_linear_speed = service.node.current_angular_speed = 0.
        front = (*packet[:4], 11., result_at + .5)
        service._prepare_capture.return_value = (front, capture)
        service._prepare_assistance_capture = Mock(return_value=None)
        service._schedule_handle_observation()
        first_event = service.events.take()
        assert first_event['payload'][0] is front
        service.save = Mock()
        analysis = {'generation':2, 'target_map':service.map, 'memory':service.memory,
                    'observations':SimpleNamespace(description='Puxador inconclusivo'), 'model':'local',
                    'image_b64':'', 'proposals':[], 'objects':[], 'started':time.monotonic()}
        service._perception_finish({**analysis, 'packet':front, 'capture':first_event['payload'][1],
                                    'frame':{'id':'view-inconclusive'}})
        assert service.status['handle_observation']['state'] == 'awaiting_retry'
        service._schedule_handle_observation()
        assert service.events.take() is None  # Prior frame cannot satisfy the retry.

        auxiliary = (*packet[:4], 12., time.monotonic())
        service._prepare_assistance_capture.return_value = (auxiliary, {**capture, 'camera_source':'assistance_rgbd'})
        service._schedule_handle_observation()
        retry = service.events.take()
        assert retry and retry['payload'][0] is auxiliary
        assert retry['payload'][1]['handle_mission']['navigation_token'] == 3
        assert service.status['handle_observation']['camera_source'] == 'assistance_rgbd'

        service.closed_doors.snapshot.return_value[0]['keyframe_id'] = 'view-confirmed'
        service._perception_finish({**analysis, 'packet':auxiliary, 'capture':retry['payload'][1],
                                    'frame':{'id':'view-confirmed'}})
        assert service.status['handle_observation']['state'] == 'observation_completed'
        assert service.status['handle_observation']['measured_handle'] is True
        service.handle_observation['last_requested_at'] -= 13.
        service.events.last.clear()
        service._prepare_capture.return_value = ((*packet[:4], 13., time.monotonic()), capture)
        service._schedule_handle_observation()
        assert service.events.take() is None


def test_another_lease_or_disabled_ai_invalidates_inflight_work():
    service,packet,capture=fixture()
    with patch.dict('os.environ',{'NARA_AI_ENABLED':'1'}):
        assert bind(service);first=copy.deepcopy(service.handle_observation)
        assert bind(service)
        assert not service._handle_mission_valid(first)
        latest=copy.deepcopy(service.handle_observation)
    with patch.dict('os.environ',{'NARA_AI_ENABLED':'0'}):
        assert not service._handle_mission_valid(latest)


def test_preflight_renews_expired_arrival_observation_and_waits_for_a_new_frame():
    from backend.agent.context import scene_identity
    from nara_assistance_preflight import StudyArmPreflight

    service, packet, capture = fixture()
    node = service.node
    node.mapping = service
    node.lock = threading.RLock()
    node.navigation.snapshot = Mock(return_value={'token': 3, 'status': 'succeeded', 'active': False})
    node.navigation.send_nav2_goal = Mock()
    snapshot = {'frame_id': 'test/map', 'closed_doors': service.closed_doors.snapshot.return_value,
                'persistence': {'map_id': 'map-a'}, 'semantic_memory': {'last_visit_pose': [0., 0., 0.]}}
    service.snapshot = Mock(return_value=snapshot)
    check = StudyArmPreflight.__new__(StudyArmPreflight)
    check.node = node
    check.read_views = Mock()

    with patch.dict('os.environ', {'NARA_AI_ENABLED': '1'}):
        assert bind(service)
        node.navigation.status = 'succeeded'
        arrived_at = time.monotonic() - 26.
        node.navigation.events = [{'event': 'EVENT_NAVIGATION_RESULT', 'token': 3,
                                   'received_monotonic_s': arrived_at}]
        node.odom_received = time.monotonic()
        node.current_linear_speed = node.current_angular_speed = 0.
        service.handle_observation['arrival_at'] = arrived_at
        previous_id = service.handle_observation['id']
        scene = scene_identity(node, snapshot)

        assert 'nova observação' in check('door-a', scene, 3)
        renewed = service.handle_observation
        assert renewed['id'] != previous_id
        assert 'nova observação' in check('door-a', scene, 3)
        assert service.handle_observation is renewed

        # A recent transport packet from before the renewed request is not a new observation.
        service._prepare_capture.return_value = ((*packet[:4], 12., renewed['started_at'] - .01), capture)
        service._prepare_assistance_capture = Mock(return_value=None)
        service._schedule_handle_observation()
        assert service.events.take() is None

        new_packet = (*packet[:4], 13., time.monotonic())
        service._prepare_capture.return_value = (new_packet, {**capture, 'stamp_s': 13.})
        service._schedule_handle_observation()
        event = service.events.take()
        assert event and event['payload'][0] is new_packet
        assert event['payload'][1]['handle_mission']['stage'] == 'arrival'
        assert event['payload'][1]['handle_mission']['navigation_token'] == 3
        assert not service.request_handle_arrival_observation(
            'door-a', navigation_token=3, scene={**scene, 'map_id': 'previous-map'})

        node.stop_requested = True
        assert 'mudou' in check('door-a', scene, 3)
        assert not service._handle_mission_valid(event['payload'][1]['handle_mission'])
    check.read_views.assert_not_called()
    node.navigation.send_nav2_goal.assert_not_called()


def test_preflight_reobserves_the_same_handle_when_current_depth_does_not_support_it():
    from backend.agent.context import scene_identity
    from nara_assistance_preflight import StudyArmPreflight

    service, packet, _ = fixture()
    node = service.node
    node.mapping = service
    node.lock = threading.RLock()
    node.navigation.status = 'succeeded'
    node.navigation.snapshot = Mock(return_value={'token':3, 'status':'succeeded', 'active':False})
    node.navigation.send_nav2_goal = Mock()
    node.odom_received = time.monotonic()
    node.current_linear_speed = node.current_angular_speed = 0.
    door = {'id':'door-a', 'frame_id':'test/map', 'age_s':1.,
            'handle':{'source':'visual_rgbd_foreground', 'position':[-.044,-.586,1.012],
                      'multi_view_count':3, 'visual_age_s':1.}}
    snapshot = {'frame_id':'test/map', 'closed_doors':[door],
                'persistence':{'map_id':'map-a'}, 'semantic_memory':{'last_visit_pose':[0.,0.,0.]}}
    service.snapshot = Mock(return_value=snapshot)
    check = StudyArmPreflight.__new__(StudyArmPreflight)
    check.node = node
    rest = dict(zip(check.joints, (0.,0.,-np.pi/2,0.,0.,0.)))
    check.read_views = Mock(return_value=(rest, [(packet[1],packet[2],packet[3])], np.eye(4)))

    with patch.dict('os.environ', {'NARA_AI_ENABLED':'1'}):
        assert bind(service)
        service.handle_observation['arrival_requested'] = True
        service.status['handle_observation']['state'] = 'observation_completed'
        previous_id = service.handle_observation['id']
        reply = check('door-a', scene_identity(node,snapshot), 3)
        assert 'nova observação' in reply
        assert service.handle_observation['id'] != previous_id
        assert service.handle_observation['door_id'] == 'door-a'
        assert service.handle_observation['navigation_token'] == 3
        assert node.navigation.send_nav2_goal.call_count == 0


def test_actual_background_worker_does_not_block_dispatch_and_discards_result_after_stop():
    from concurrent.futures import ThreadPoolExecutor
    service,packet,capture=fixture();entered=threading.Event();release=threading.Event();discarded=threading.Event()
    def infer(packet,model,capture,generation,target,memory):
        entered.set();assert release.wait(3.)
        try:service._check_generation({'generation':generation,'capture':capture})
        except RuntimeError:discarded.set()
    service._infer=infer
    with ThreadPoolExecutor(max_workers=1) as worker,patch.dict('os.environ',{'NARA_AI_ENABLED':'1'}):
        service.worker=worker
        assert bind(service)
        returned=threading.Event()
        def dispatch():
            service._dispatch_perception_event();returned.set()
        dispatch_thread=threading.Thread(target=dispatch);dispatch_thread.start()
        try:
            assert entered.wait(1.),'The actual executor must start the perception job'
            assert returned.wait(.5),'Dispatch must return while inference is still blocked'
            assert not service.future.done()
            service.node.stop_requested=True
        finally:
            release.set();dispatch_thread.join(timeout=2.)
        service.future.result(timeout=2.)
        assert discarded.is_set(),'An actual late worker must not retain mission validity'


def test_valid_completion_changes_telemetry_but_is_not_grasp_authority():
    service,packet,capture=fixture();service.save=Mock()
    with patch.dict('os.environ',{'NARA_AI_ENABLED':'1'}):
        assert bind(service);service._dispatch_perception_event()
        guarded=service.worker.submit.call_args.args[3]
        assert service.status['handle_observation']['state']=='analyzing'
        state={'generation':2,'packet':packet,'model':'test','capture':guarded,'target_map':service.map,
            'memory':service.memory,'observations':SimpleNamespace(description='Porta observada.'),
            'image_b64':'image','proposals':[],'frame':{'id':'view-1'},'objects':[],'started':time.monotonic()}
        service._perception_finish(state)
        assert service.status['handle_observation']['state']=='observation_completed'
        assert service.status['handle_observation']['measured_handle'] is False
        service.closed_doors.snapshot.return_value[0]['keyframe_id'] = 'view-1'
        service._perception_finish(state)
        assert service.status['handle_observation']['measured_handle'] is True
        assert 'grasp' not in service.status['handle_observation']
        assert service.node.navigation.status=='navigating'


def test_queued_room_inspection_does_not_block_handle_observation_and_tier0_dequeues_first():
    service, packet, capture = fixture()
    with patch.dict('os.environ', {'NARA_AI_ENABLED': '1'}):
        assert service.events.submit('room_inspection', 'bg-1', 'room-a', ('bg',))
        assert bind(service)
        service._schedule_handle_observation()
        first = service.events.take()
        second = service.events.take()
    assert first is not None and first['kind'] == 'requested_door_handle'
    assert second is not None and second['kind'] == 'room_inspection'


def test_consecutive_handle_viewpoints_in_same_region_bypass_12s_cooldown():
    service, packet, capture = fixture()
    with patch.dict('os.environ', {'NARA_AI_ENABLED': '1'}):
        assert service.start_handle_observation('door-a', navigation_token=3, motion_epoch=7, at_viewpoint=True)
        service.node.navigation.status = 'succeeded'
        stopped = time.monotonic() - 0.1
        service.node.navigation.events = [{'event': 'EVENT_NAVIGATION_RESULT', 'token': 3,
                                           'received_monotonic_s': stopped}]
        service.node.odom_received = time.monotonic()
        service.node.current_linear_speed = service.node.current_angular_speed = 0.
        service._prepare_capture.return_value = ((*packet[:4], 11., stopped + 0.05), {**capture, 'stamp_s': 11.})
        service._schedule_handle_observation()
        ev1 = service.events.take()
        assert ev1 and ev1['kind'] == 'requested_door_handle'

        # Token 2 arrives 2 seconds later in the SAME room-a: must NOT hit a 12s stall.
        service.node.navigation.token = 4
        service.node.navigation.events.append({'event': 'EVENT_NAVIGATION_RESULT', 'token': 4,
                                               'received_monotonic_s': stopped + 0.06})
        assert service.start_handle_observation('door-a', navigation_token=4, motion_epoch=7, at_viewpoint=True)
        service._prepare_capture.return_value = ((*packet[:4], 12., stopped + 0.08),
                                                 {**capture, 'x': 0.4, 'stamp_s': 12.})
        service._schedule_handle_observation()
        ev2 = service.events.take()
        assert ev2 and ev2['kind'] == 'requested_door_handle'
        assert ev2['payload'][1]['handle_mission']['navigation_token'] == 4


def test_metric_conflict_skips_retry_and_reports_handle_conflict():
    service, packet, capture = fixture()
    service.save = Mock()
    with patch.dict('os.environ', {'NARA_AI_ENABLED': '1'}):
        assert service.start_handle_observation('door-a', navigation_token=3, motion_epoch=7, at_viewpoint=True)
        service.node.navigation.status = 'succeeded'
        stopped = time.monotonic() - 0.2
        service.node.navigation.events = [{'event': 'EVENT_NAVIGATION_RESULT', 'token': 3,
                                           'received_monotonic_s': stopped}]
        service.node.odom_received = time.monotonic()
        service.node.current_linear_speed = service.node.current_angular_speed = 0.
        front = (*packet[:4], 11., stopped + 0.05)
        service._prepare_capture.return_value = (front, capture)
        service._schedule_handle_observation()
        ev = service.events.take()
        assert ev is not None
        service.closed_doors.snapshot.return_value[0]['handle_conflict_stamp_s'] = 11.
        analysis = {'generation': 2, 'packet': front, 'capture': ev['payload'][1],
                    'target_map': service.map, 'memory': service.memory, 'model': 'local',
                    'observations': SimpleNamespace(description='Conflito métrico'),
                    'image_b64': '', 'proposals': [], 'objects': [], 'started': time.monotonic(),
                    'frame': {'id': 'view-conflict'},
                    'output': {'door_details': [{'image_sha256': 'abc123'}]}}
        service._perception_finish(analysis)
        assert service.status['handle_observation']['state'] == 'observation_completed'
        assert service.status['handle_observation']['handle_conflict'] is True
        assert service.status['handle_observation']['retry_skipped_reason'] == 'metric_conflict'


def test_out_of_fov_auxiliary_camera_skips_duplicate_front_retry_and_completes():
    service, packet, capture = fixture()
    service.save = Mock()
    with patch.dict('os.environ', {'NARA_AI_ENABLED': '1'}):
        assert service.start_handle_observation('door-a', navigation_token=3, motion_epoch=7, at_viewpoint=True)
        result_at = time.monotonic() - 1.
        service.node.navigation.status = 'succeeded'
        service.node.navigation.events = [{'event': 'EVENT_NAVIGATION_RESULT', 'token': 3,
                                           'received_monotonic_s': result_at}]
        service.node.odom_received = time.monotonic()
        service.node.current_linear_speed = service.node.current_angular_speed = 0.
        front = (*packet[:4], 11., result_at + 0.2)
        service._prepare_capture.return_value = (front, capture)
        # Auxiliary camera faces backward: handle lies strictly behind it (z < 0).
        rear_tf = packet[3].copy()
        rear_tf[:3, 2] *= -1.
        rear_tf[:3, 0] *= -1.
        service._prepare_assistance_capture = Mock(return_value=None)
        service._schedule_handle_observation()
        ev = service.events.take()
        assert ev is not None
        analysis = {'generation': 2, 'packet': front, 'capture': ev['payload'][1],
                    'target_map': service.map, 'memory': service.memory, 'model': 'local',
                    'observations': SimpleNamespace(description='Inconclusivo'),
                    'image_b64': '', 'proposals': [], 'objects': [], 'started': time.monotonic(),
                    'frame': {'id': 'view-inc'},
                    'output': {'door_details': [{'image_sha256': 'deadbeef'}]}}
        service._perception_finish(analysis)
        assert service.status['handle_observation']['state'] == 'awaiting_retry'

        # Newer identical-pose front frame AND out-of-FOV rear auxiliary frame arrive.
        service._prepare_capture.return_value = ((*packet[:4], 12., time.monotonic()), capture)
        service._prepare_assistance_capture.return_value = (
            (*packet[:3], rear_tf, 12., time.monotonic()),
            {**capture, 'camera_source': 'assistance_rgbd'},
        )
        service._schedule_handle_observation()
        # Must NOT enqueue duplicate stationary front_rgbd capture; completes immediately!
        assert service.events.take() is None
        assert service.status['handle_observation']['state'] == 'observation_completed'
        assert service.status['handle_observation']['retry_skipped_reason'] == 'auxiliary_camera_out_of_fov'


def test_viewpoint_completion_suppresses_room_inspection_and_summary_until_three_views():
    service, packet, capture = fixture()
    service.save = Mock()
    service.memory.active_region = 'room-a'
    service.memory.current_stamp = 11.
    service.inspection_region = 'room-a'
    service.inspection_views = 0
    service.inspection_pose = None
    service.request_event = Mock(return_value=True)
    service.summary_worker = Mock()
    service.summary_future = None
    with patch.dict('os.environ', {'NARA_AI_ENABLED': '1'}):
        assert service.start_handle_observation('door-a', navigation_token=3, motion_epoch=7, at_viewpoint=True)
        # Active handle lease suppresses summary scheduling.
        assert not service._schedule_summary({'observations': []}, service.memory, 2)
        service.node.navigation.status = 'succeeded'
        stopped = time.monotonic() - 0.1
        service.node.navigation.events = [{'event': 'EVENT_NAVIGATION_RESULT', 'token': 3,
                                           'received_monotonic_s': stopped}]
        service.node.odom_received = time.monotonic()
        service.node.current_linear_speed = service.node.current_angular_speed = 0.
        front = (*packet[:4], 11., stopped + 0.05)
        service._prepare_capture.return_value = (front, capture)
        service._schedule_handle_observation()
        ev = service.events.take()
        service.closed_doors.snapshot.return_value[0]['keyframe_id'] = 'view-1'
        service.closed_doors.snapshot.return_value[0]['handle']['multi_view_count'] = 1
        service._perception_finish({
            'generation': 2, 'packet': front, 'capture': ev['payload'][1],
            'target_map': service.map, 'memory': service.memory, 'model': 'local',
            'observations': SimpleNamespace(description='Vista 1'),
            'image_b64': '', 'proposals': [], 'objects': [], 'started': time.monotonic(),
            'frame': {'id': 'view-1'},
        })
        assert service.status['handle_observation']['active_views'] == 1
        assert service.status['handle_observation']['required_views'] == 3
        # Between viewpoints (<3 views), background room_inspection and summary stay suppressed.
        service._inspect_region(np.eye(4))
        service.request_event.assert_not_called()
        assert not service._schedule_summary({'observations': []}, service.memory, 2)

        # Once 3 views are reached, grace window clears and room inspection/summary may resume.
        service.closed_doors.snapshot.return_value[0]['handle']['multi_view_count'] = 3
        service._perception_finish({
            'generation': 2, 'packet': front, 'capture': ev['payload'][1],
            'target_map': service.map, 'memory': service.memory, 'model': 'local',
            'observations': SimpleNamespace(description='Vista 3'),
            'image_b64': '', 'proposals': [], 'objects': [], 'started': time.monotonic(),
            'frame': {'id': 'view-1'},
        })
        assert service.status['handle_observation']['active_views'] == 3
        service._inspect_region(np.eye(4))
        service.request_event.assert_called_once()


def test_assistance_tf_fallback_and_post_stop_integer_ns_pairing(monkeypatch):
    from collections import deque
    from rclpy.time import Time
    from sensor_msgs.msg import CameraInfo, Image
    from tf2_ros import ExtrapolationException

    service = MappingService.__new__(MappingService)
    service.lock = threading.RLock()
    service.suspended = False
    service.fixed_frame = 'map'
    service.generation = 5
    service.status = {}
    service.assistance_pending = None
    service.assistance_frames = deque(maxlen=64)
    measurement = (np.ones((20, 20)), np.eye(3), np.eye(4))
    # Real-robot Unix epoch timestamp (~1.76e18 ns > 2^53) where float64 loses precision.
    base_ns = 1_760_000_000_000_000_000
    primary_ns = base_ns + 50_000_000
    service.packet = (None, *measurement, primary_ns / 1e9, 94.)
    service.packet_stamp_ns = (service.packet, primary_ns)
    clock = [94.2]
    monkeypatch.setattr('nara_rgbd_mapping.time.monotonic', lambda: clock[0])

    def receive(stamp_ns):
        rgb, depth, info = Image(), Image(), CameraInfo()
        for msg in (rgb, depth, info):
            msg.header.frame_id = 'aux_link'
            msg.header.stamp = Time(nanoseconds=stamp_ns).to_msg()
        service._on_assistance_rgbd(rgb, depth, info)

    # Frame A (pre-stop, 30 ms before primary) vs Frame B (post-stop, 80 ms after primary)
    pre_stop_ns = base_ns - 10_000_000
    post_stop_ns = base_ns + 130_000_000
    latest_bad_tf_ns = base_ns + 500_000_000
    receive(pre_stop_ns)
    receive(post_stop_ns)
    receive(latest_bad_tf_ns)

    def register(rgb, depth, info, received):
        stamp_ns = Time.from_msg(depth.header.stamp).nanoseconds
        if stamp_ns == latest_bad_tf_ns:
            raise ExtrapolationException('Latest frame TF not yet available')
        pkt = (None, np.full((20, 20), float(stamp_ns - base_ns)), *measurement[1:], stamp_ns / 1e9, received)
        service._record_packet_stamp_ns(pkt, stamp_ns)
        return pkt, 'aux_link'

    service._register_rgbd = Mock(side_effect=register)
    service._capture_context = Mock(side_effect=lambda pkt, *a, **kw: (pkt, {'stamp_ns': service._stamp_ns_for_packet(pkt)}))

    # 1) matching_stamp_s=None falls back cleanly from TF-missing newest frame to preceding valid frame!
    fallback = service._prepare_assistance_capture()
    assert fallback is not None
    assert service._stamp_ns_for_packet(fallback[0]) == post_stop_ns

    # 2) Post-stop pairing skips closer pre-stop frame and selects valid post-stop frame!
    assess = Mock(return_value={'status': 'observed_free'})
    monkeypatch.setattr('nara_table_approach.knee_space', assess)
    res = service.table_knee_clearance({}, 'map', 5, captured_after_s=base_ns / 1e9)
    assert res['status'] == 'observed_free'
    extra, = assess.call_args.kwargs['additional_views']
    assert extra[0][0, 0] == float(post_stop_ns - base_ns)
    assert service.status['table_pairing']['views_used'] == 2
    assert service.status['table_pairing']['auxiliary_status'] == 'paired'
    assert service.status['table_pairing']['pair_skew_ms'] == pytest.approx(80.0, abs=0.1)


def test_local_ollama_calls_unify_num_ctx_8192_and_keep_alive(monkeypatch):
    import json
    from nara_rgbd_mapping import OLLAMA_NUM_CTX

    service = MappingService.__new__(MappingService)
    service.lock = threading.RLock()
    service.generation = 1
    service.suspended = False
    service.status = {}
    service.node = SimpleNamespace(get_logger=lambda: SimpleNamespace(debug=Mock()))

    reply = Mock()
    reply.json.return_value = {'message': {'content': json.dumps({
        'room_type': 'sala', 'name': 'Sala', 'description': 'Mesa observada.',
        'evidence_ids': ['view-1', 'view-2'], 'evidence_sufficient': True,
        'exploration_action': 'inspect_more', 'exploration_reason': 'Mais vistas.',
    })}}
    post = Mock(return_value=reply)
    monkeypatch.setattr('nara_rgbd_mapping.requests.post', post)
    memory = SimpleNamespace(apply_summary=Mock())
    service._summarize({'observations': [{'id': 'view-1'}, {'id': 'view-2'}]}, memory, 1)
    sent = post.call_args.kwargs['json']
    assert sent['options']['num_ctx'] == OLLAMA_NUM_CTX == 8192
    assert sent['keep_alive'] == '5m'


def test_perception_finish_uses_async_geometry_worker_when_available():
    service, packet, capture = fixture()
    service.save = Mock()
    service.geometry_worker = Mock()
    service.geometry_future = None
    with patch.dict('os.environ', {'NARA_AI_ENABLED': '1'}):
        assert bind(service)
        service._dispatch_perception_event()
        guarded = service.worker.submit.call_args.args[3]
        state = {
            'generation': 2, 'packet': packet, 'model': 'test', 'capture': guarded,
            'target_map': service.map, 'memory': service.memory,
            'observations': SimpleNamespace(description='Porta observada.'),
            'image_b64': 'img', 'proposals': [], 'frame': {'id': 'view-1'},
            'objects': [], 'started': time.monotonic(),
        }
        service._perception_finish(state)
    service.save.assert_not_called()
    service.geometry_worker.submit.assert_called_once_with(service.save, 2, service.map, service.memory)


def test_c05_save_releases_mapping_lock_before_disk_io():
    service, _, _ = fixture()
    service.slam_continuity = {'graph_nodes': 1}
    service.metric_continuity = {}
    service.persistence_status = {'localization': 'localized'}
    service.surface = SimpleNamespace(persist=lambda: {'patches': 0})
    service.closed_doors = SimpleNamespace(persist=lambda: [])
    service.map = SimpleNamespace(snapshot=lambda _n=12000: {'frame_id': 'test/map', 'objects': []})

    lock_free_during_io = []

    def _probe_mapping_lock():
        got = service.lock.acquire(blocking=False)
        if got:
            service.lock.release()
        lock_free_during_io.append(got)

    def slow_store_save(_snap):
        t = threading.Thread(target=_probe_mapping_lock)
        t.start()
        t.join(timeout=1.0)
        return {'saved_at': 123.0}

    def slow_memory_persist():
        t = threading.Thread(target=_probe_mapping_lock)
        t.start()
        t.join(timeout=1.0)

    service.store = SimpleNamespace(lock=threading.RLock(), manifest={'map_id': 'map-a'}, save=slow_store_save)
    service.memory = SimpleNamespace(persist=slow_memory_persist)

    res = service.save()
    assert res['status'] == 'saved'
    assert lock_free_during_io == [True, True], 'mapping.lock must be released before store.save() and memory.persist()!'
