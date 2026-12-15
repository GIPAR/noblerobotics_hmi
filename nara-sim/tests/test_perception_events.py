import sys, time, unittest
from collections import deque
import numpy as np
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, Mock
from threading import RLock
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/smartwheelchair/scripts'))
from nara_perception_events import PerceptionEvents


class EventTests(unittest.TestCase):
    def setUp(self):
        self.now=0.;self.events=PerceptionEvents(clock=lambda:self.now,capacity=2,cooldown_s=10,ttl_s=20)

    def test_duplicate_cooldown_and_queue_capacity(self):
        self.assertTrue(self.events.submit('entry','one','room-a',1))
        self.assertFalse(self.events.submit('entry','one','room-a',1))
        self.assertFalse(self.events.submit('entry','two','room-a',2))
        self.assertTrue(self.events.submit('entry','two','room-b',2))
        self.assertFalse(self.events.submit('blocked','three','room-b',3))
        self.assertEqual(self.events.take()['payload'],1)
        self.assertTrue(self.events.submit('blocked','three','room-b',3))

    def test_expiry_and_reset_discard_old_work(self):
        self.events.submit('entry','one','room-a',1);self.now=21
        self.assertIsNone(self.events.take())
        self.assertEqual(self.events.snapshot()['events'][-1]['status'],'expired')
        self.events.submit('entry','two','room-a',2);self.events.clear()
        self.assertIsNone(self.events.take())
        self.assertTrue(self.events.submit('entry','two','room-a',2))

    def test_mapping_busy_does_not_drop_or_reassign_capture(self):
        from nara_rgbd_mapping import MappingService
        service=MappingService.__new__(MappingService)
        service.lock=RLock();service.suspended=False;service.generation=1
        service.events=self.events;service.future=Mock();service.future.done.return_value=False
        service.vlm_retry_after=0;service.status={};service.worker=Mock()
        packet=('image-before-door','depth',{},None,10.,time.monotonic())
        capture={'region_id':'room-before','x':1,'stamp_s':10.}
        service.map=object();service.memory=object()
        service._prepare_capture=Mock(return_value=(packet,capture))
        with patch.dict('os.environ',{'NARA_AI_ENABLED':'1'}):
            self.assertTrue(service.request_event('entry','first'))
            service._dispatch_perception_event()
            service.worker.submit.assert_not_called()
            service._prepare_capture.return_value=(('new-image',),{'region_id':'room-after','x':20})
            service.future.done.return_value=True
            service._dispatch_perception_event()
        args=service.worker.submit.call_args.args
        self.assertIs(args[1],packet)
        self.assertEqual(args[3]['region_id'],'room-before')
        self.assertEqual(args[3]['stamp_s'],10.)

    def room_entry_mapping(self):
        from nara_rgbd_mapping import MappingService
        mapping=MappingService.__new__(MappingService)
        transition={'event_id':'door-crossing','stamp_s':11.,'frame_id':'map',
                    'from_region_id':'room-before','target_region_id':'room-after'}
        before=('before-crossing','depth',{},None,10.,0.)
        capture={'region_id':'room-before','visit_time':10.,'frame_id':'map'}
        mapping.memory=SimpleNamespace(lock=RLock(),active_region='room-after',
            visits=[{'region_id':'room-after','start_s':11.}],
            drain_room_events=Mock(side_effect=[[transition],[]]),summary_input=Mock(return_value=None),
            reuse_room_entry_capture=Mock(return_value=None))
        mapping.lock=RLock();mapping.suspended=False;mapping.generation=1;mapping.map=object()
        mapping.room_events_pub=Mock();mapping.status={};mapping.events=self.events
        mapping.pending_room_entries = deque(maxlen=self.events.capacity)
        mapping._prepare_capture=Mock(return_value=(before,capture))
        mapping.future=Mock();mapping.future.done.return_value=False
        mapping.vlm_retry_after=0.;mapping.worker=Mock()
        return mapping

    def test_entry_waits_for_new_room_packet_and_preserves_it_during_inference_backlog(self):
        mapping=self.room_entry_mapping()
        interior=('first-room-image','depth',{},None,11.2,0.)
        with patch.dict('os.environ',{'NARA_AI_ENABLED':'1'}):
            mapping._emit_room_transitions(mapping.memory,1)
            mapping._dispatch_perception_event()
            self.assertEqual(mapping.events.snapshot()['pending'],0)
            mapping._prepare_capture.return_value=(interior,
                {'region_id':'room-after','visit_time':11.2,'frame_id':'map','x':0.,'y':0.,'yaw':0.})
            mapping._dispatch_perception_event()
            self.assertEqual(mapping.events.snapshot()['pending'],1)
            mapping.worker.submit.assert_not_called()
            mapping.memory.active_region='room-next'
            mapping._prepare_capture.return_value=(('next-room-image',),
                {'region_id':'room-next','visit_time':12.,'frame_id':'map'})
            mapping.future.done.return_value=True
            mapping._dispatch_perception_event()
        args=mapping.worker.submit.call_args.args
        self.assertIs(args[1],interior)
        self.assertEqual(args[3]['region_id'],'room-after')
        self.assertEqual(args[3]['entry_event_id'],'door-crossing')
        mapping.room_events_pub.publish.assert_called_once()

    def test_entry_capture_is_retried_after_perception_queue_fills(self):
        mapping=self.room_entry_mapping()
        interior=('first-room-image','depth',{},None,11.2,0.)
        mapping._prepare_capture.return_value=(interior,
            {'region_id':'room-after','visit_time':11.2,'frame_id':'map','x':0.,'y':0.,'yaw':0.})
        self.events.submit('requested_door_handle','one','room-a',1)
        self.events.submit('requested_door_handle','two','room-b',2)
        with patch.dict('os.environ',{'NARA_AI_ENABLED':'1'}):
            mapping._emit_room_transitions(mapping.memory,1)
            mapping._dispatch_perception_event()
            self.assertEqual(self.events.take()['key'],'one')
            mapping._prepare_capture.return_value=(('later-room-image',),
                {'region_id':'room-after','visit_time':11.5,'frame_id':'map'})
            mapping._dispatch_perception_event()
        self.assertEqual(self.events.take()['key'],'two')
        event=self.events.take()
        self.assertIsNotNone(event)
        self.assertEqual(event['key'],'door-crossing')
        self.assertIs(event['payload'][0],interior)

    def test_backlogged_captures_survive_two_crossings_and_keep_their_visits(self):
        mapping = self.room_entry_mapping()
        interior = ('first-room-image', 'depth', {}, None, 11.2, 0.)
        returned = ('return-image', 'depth', {}, None, 15.2, 0.)
        return_event = {'event_id': 'return-crossing', 'stamp_s': 15., 'frame_id': 'map',
                        'from_region_id': 'room-after', 'target_region_id': 'room-before'}
        self.events.submit('requested_door_handle', 'one', 'room-a', 1)
        self.events.submit('requested_door_handle', 'two', 'room-b', 2)
        first = {'region_id': 'room-after', 'visit_time': 11.2, 'frame_id': 'map', 'x': 1., 'y': 0., 'yaw': 0.}
        second = {**first, 'region_id': 'room-before', 'visit_time': 15.2, 'x': 4.}

        with patch.dict('os.environ', {'NARA_AI_ENABLED': '1'}):
            mapping._emit_room_transitions(mapping.memory, 1)
            mapping._prepare_capture.return_value = (interior, first)
            mapping._schedule_room_entry()
            mapping.memory.active_region = 'room-before'
            mapping.memory.visits.append({'region_id': 'room-before', 'start_s': 15.})
            mapping.memory.drain_room_events.side_effect = [[return_event]]
            mapping._emit_room_transitions(mapping.memory, 1)
            mapping._prepare_capture.return_value = (returned, second)
            mapping._schedule_room_entry()
            self.assertEqual(self.events.take()['key'], 'one')
            self.assertEqual(self.events.take()['key'], 'two')
            mapping._schedule_room_entry()

        self.assertEqual(mapping.inspection_region, 'room-before')
        self.assertEqual(mapping.inspection_pose[0], 4.)
        for key, packet, capture in (('door-crossing', interior, first), ('return-crossing', returned, second)):
            queued = self.events.take()
            self.assertIsNotNone(queued)
            self.assertEqual(queued['key'], key)
            self.assertIs(queued['payload'][0], packet)
            self.assertEqual(queued['payload'][1]['region_id'], capture['region_id'])
            self.assertEqual(queued['payload'][1]['visit_time'], capture['visit_time'])

    def test_waiting_entry_cannot_capture_a_later_revisit_of_the_same_room(self):
        mapping = self.room_entry_mapping()
        with patch.dict('os.environ', {'NARA_AI_ENABLED':'1'}):
            mapping._emit_room_transitions(mapping.memory, 1)
            mapping.memory.visits.append({'region_id':'room-after', 'start_s':19.})
            mapping._prepare_capture.return_value = (('revisit-image',),
                {'region_id':'room-after', 'visit_time':19.1, 'frame_id':'map'})
            mapping._dispatch_perception_event()
        self.assertIsNone(self.events.take())
        self.assertFalse(mapping.pending_room_entries)

    def test_room_entry_owns_the_first_view_before_periodic_inspection(self):
        mapping=self.room_entry_mapping()
        mapping.inspection_region='room-before';mapping.inspection_views=0
        mapping.inspection_pose=None;mapping.memory.current_stamp=11.2
        mapping._prepare_capture.return_value=(('first-room-image','depth',{},None,11.2,0.),
            {'region_id':'room-after','visit_time':11.2,'frame_id':'map',
             'x':0.,'y':0.,'yaw':0.,'context_role':'interior'})
        with patch.dict('os.environ',{'NARA_AI_ENABLED':'1'}):
            mapping._emit_room_transitions(mapping.memory,1)
            mapping._inspect_region(np.eye(4))
            mapping._schedule_room_entry()
            mapping._inspect_region(np.eye(4))
            first=self.events.take()
            self.assertEqual(first['kind'],'room_entry')
            self.assertIsNone(self.events.take())
            matrix=np.eye(4);matrix[0,3]=.8
            mapping._prepare_capture.return_value=(('next-room-image','depth',{},None,12.,0.),
                {'region_id':'room-after','visit_time':12.,'frame_id':'map',
                 'x':.8,'y':0.,'yaw':0.,'context_role':'interior'})
            mapping._inspect_region(matrix)
            self.assertEqual(self.events.take()['kind'],'room_inspection')

    def test_periodic_capture_reassigned_by_crossing_does_not_repeat_the_entry_image(self):
        mapping=self.room_entry_mapping()
        packet=('entry-image','depth',{},None,11.2,0.)
        capture={'region_id':'room-after','visit_time':11.2,'frame_id':'map',
                 'x':0.,'y':0.,'yaw':0.,'context_role':'door_transition'}
        stale_assignment={**capture,'region_id':'room-before','context_role':'interior'}
        def reserve(queued, _):
            queued.update(capture)
            return queued['region_id']
        mapping.memory.reserve=reserve
        mapping._associate=Mock()
        mapping._prepare_capture.return_value=(packet,capture)
        self.events.submit('room_inspection','old-region','room-before',
                           (packet,stale_assignment,1,mapping.map,mapping.memory))
        with patch.dict('os.environ',{'NARA_AI_ENABLED':'1'}):
            mapping._emit_room_transitions(mapping.memory,1)
            mapping.future.done.return_value=True
            mapping._dispatch_perception_event()
        args=mapping.worker.submit.call_args.args
        self.assertIs(args[1],packet)
        self.assertEqual(args[3]['entry_event_id'],'door-crossing')
        self.assertEqual(args[3]['region_id'],'room-after')
        self.assertIsNone(self.events.take())

    def test_room_entry_reuses_completed_periodic_capture_from_the_same_sensor(self):
        from nara_visit_memory import VisitMemory

        for camera in ('front_rgbd', 'secondary_rgbd'):
            with self.subTest(camera=camera):
                self.events.clear()
                mapping = self.room_entry_mapping()
                memory = VisitMemory()
                start = {'x': 0., 'y': 0., 'yaw': 0., 'frame_id': 'map', 'stamp_s': 10.}
                memory.reserve(start)
                capture = {**start, 'x': 2., 'stamp_s': 11.2, 'visit_time': 11.2, 'camera_source': 'front_rgbd',
                           'inspection_kind': 'room_inspection'}
                region = memory._create(capture)
                memory.active_region = region
                memory.visits.append({'id': 'visit-2', 'region_id': region, 'start_s': 11.})
                frame = memory.add(capture, {'room_type': 'sala', 'description': 'mesa observada'},
                                   [{'id': 'table-1', 'label': 'mesa'}], '', 'local', 11.2)
                mapping.memory = memory
                mapping.future.done.return_value = True
                entry = {**frame['pose'], 'camera_source': camera,
                         'inspection_kind': 'room_entry', 'entry_event_id': 'door-crossing'}
                packet = ('image', 'depth', {}, None, 11.2, 0.)
                self.events.submit('room_entry', f'door-crossing-{camera}', region,
                                   (packet, entry, 1, mapping.map, memory))
                with patch.dict('os.environ', {'NARA_AI_ENABLED': '1'}):
                    mapping._dispatch_perception_event()
                if camera != 'front_rgbd':
                    mapping.worker.submit.assert_called_once()
                    continue
                mapping.worker.submit.assert_not_called()
                kept, = memory.keyframes
                self.assertEqual(kept['id'], frame['id'])
                self.assertEqual(kept['pose']['entry_event_id'], 'door-crossing')
                self.assertEqual(kept['object_ids'], ['table-1'])
                self.assertEqual(kept['analysis_status'], 'done')

    def test_disabled_mapping_never_calls_inference(self):
        from nara_rgbd_mapping import MappingService
        service=MappingService.__new__(MappingService);service.worker=Mock()
        with patch.dict('os.environ',{'NARA_AI_ENABLED':'0'}):
            self.assertFalse(service.request_event('entry','disabled'))
        service.worker.submit.assert_not_called()

    def test_room_with_three_images_can_request_a_novel_fourth_view(self):
        from nara_rgbd_mapping import MappingService
        service=MappingService.__new__(MappingService)
        service.inspection_region='room-a';service.inspection_views=3
        service.inspection_pose=np.array([0.,0.,0.]);service.memory=SimpleNamespace(active_region='room-a',current_stamp=20.)
        service.request_event=Mock(return_value=True)
        matrix=np.eye(4);matrix[0,3]=2.
        with patch.dict('os.environ',{'NARA_AI_ENABLED':'1'}):service._inspect_region(matrix)
        service.request_event.assert_called_once()

    def test_inspection_rejects_analyzed_rays_and_keeps_a_finite_request_budget(self):
        from nara_rgbd_mapping import MappingService
        from nara_view_coverage import capture_visibility
        service=MappingService.__new__(MappingService)
        depth=np.full((60,80),2.,np.float32);k=np.array([[80.,0,40],[0,80.,30],[0,0,1.]])
        tf=np.array([[0.,0,1,0],[-1.,0,0,0],[0,-1.,0,1.],[0,0,0,1.]])
        packet=(None,depth,k,tf,1.,time.monotonic())
        service.packet=packet;service.slam_poses={};service.status={}
        service.inspection_region='room-a';service.inspection_views=3;service.inspection_pose=np.array([-2.,0.,0.])
        service.memory=SimpleNamespace(active_region='room-a',current_stamp=20.,lock=RLock(),keyframes=[
            {'region_id':'room-a','pose':{'visibility':capture_visibility(packet)},'analysis_status':'done'}])
        service.node=SimpleNamespace(navigation=SimpleNamespace(lock=RLock(),grid=np.zeros((100,100),np.int16),
            meta={'origin':[-5.,-5.],'resolution':.1}))
        service.request_event=Mock(return_value=True)
        with patch.dict('os.environ',{'NARA_AI_ENABLED':'1'}):
            service._inspect_region(np.eye(4));service.request_event.assert_not_called()
            # A real change of the calibrated camera, not a fabricated location,
            # reveals the opposite direction of the same known room.
            rotated=tf.copy();rotated[:2,:]*=-1
            service.packet=(None,depth,k,rotated,2.,time.monotonic());service.last_coverage_check=0.
            service._inspect_region(np.eye(4));service.request_event.assert_called_once()
            from nara_perception_events import ViewRequestBudget
            service.inspection_budget=ViewRequestBudget(limit=12,window_s=300.)
            for _ in range(12):self.assertIsNotNone(service.inspection_budget.acquire('room-a'))
            service.inspection_views=12;service.request_event.reset_mock()
            service.inspection_pose=None;service._inspect_region(np.eye(4));service.request_event.assert_not_called()

    def test_large_room_resumes_novel_view_requests_when_budget_renews(self):
        from nara_rgbd_mapping import MappingService
        from nara_perception_events import ViewRequestBudget
        from nara_view_coverage import capture_visibility
        clock=[10.];service=MappingService.__new__(MappingService)
        service.inspection_budget=ViewRequestBudget(limit=12,window_s=300.,clock=lambda:clock[0])
        for _ in range(12):service.inspection_budget.acquire('large-room')
        service.inspection_region='large-room';service.inspection_views=12;service.inspection_pose=np.array([-2.,0.,0.])
        depth=np.full((60,80),2.,np.float32);k=np.array([[80.,0,40],[0,80.,30],[0,0,1.]])
        transform=np.array([[0.,0,1,0],[-1.,0,0,0],[0,-1.,0,1.],[0,0,0,1.]])
        previous=(None,depth,k,transform,1.,time.monotonic())
        opposite=transform.copy();opposite[:2,:]*=-1
        service.packet=(None,depth,k,opposite,2.,time.monotonic())
        service.status={};service.slam_poses={};service.memory=SimpleNamespace(active_region='large-room',current_stamp=20.,
            lock=RLock(),keyframes=[{'region_id':'large-room','pose':{'visibility':capture_visibility(previous)},'analysis_status':'done'}])
        service.node=SimpleNamespace(navigation=SimpleNamespace(lock=RLock(),grid=np.zeros((100,100),np.int16),
            meta={'origin':[-5.,-5.],'resolution':.1}))
        service.request_event=Mock(return_value=True)
        matrix=np.eye(4);matrix[:2,:2]*=-1
        with patch.dict('os.environ',{'NARA_AI_ENABLED':'1'}):
            service._inspect_region(matrix);service.request_event.assert_not_called()
            clock[0]=311.;service._inspect_region(matrix)
        service.request_event.assert_called_once();self.assertEqual(service.inspection_views,13)
        self.assertGreater(service.status['view_coverage']['new_visible_m2'],.5)

    def test_rejected_queue_does_not_consume_the_rolling_view_budget(self):
        from nara_rgbd_mapping import MappingService
        from nara_perception_events import ViewRequestBudget
        service=MappingService.__new__(MappingService)
        service.inspection_budget=ViewRequestBudget(limit=1,window_s=300.)
        service.inspection_region='room-a';service.inspection_views=0;service.inspection_pose=None
        service.status={};service.memory=SimpleNamespace(active_region='room-a',current_stamp=20.)
        service.request_event=Mock(return_value=False)
        with patch.dict('os.environ',{'NARA_AI_ENABLED':'1'}):
            for _ in range(20):service._inspect_region(np.eye(4))
            service.request_event.return_value=True;service._inspect_region(np.eye(4))
        self.assertEqual(service.inspection_views,1)

    def test_rolling_budget_is_bounded_across_concurrent_regions_and_renews(self):
        from nara_perception_events import ViewRequestBudget
        from concurrent.futures import ThreadPoolExecutor
        clock=[10.];budget=ViewRequestBudget(limit=3,window_s=30.,max_total=4,clock=lambda:clock[0])
        with ThreadPoolExecutor(8) as workers:
            tokens=list(workers.map(lambda region:budget.acquire(region),['a','b']*20))
        self.assertEqual(len([t for t in tokens if t is not None]),4)
        self.assertEqual(budget.snapshot('a')['global_requests_in_window'],4)
        self.assertIsNone(budget.acquire('new-room'))
        old=next(t for t in tokens if t is not None);budget.release(old)
        self.assertIsNotNone(budget.acquire('new-room'))
        clock[0]=41.;self.assertEqual(budget.snapshot('a')['remaining'],3)
        self.assertIsNotNone(budget.acquire('a'))
        budget.clear();new=budget.acquire('a');budget.release(old)
        self.assertEqual(budget.snapshot('a')['requested_in_window'],1)
        self.assertNotEqual(new,old)

    def test_tier0_handle_and_room_entry_preempt_room_inspection_and_summary(self):
        from nara_perception_events import ViewRequestBudget
        budget = ViewRequestBudget(limit=2, window_s=300., clock=lambda: self.now)
        tok1 = budget.acquire('room-a')
        tok2 = budget.acquire('room-b')
        self.assertEqual(budget.snapshot('room-a')['remaining'], 1)
        self.assertTrue(self.events.submit(
            'room_inspection', 'bg-1', 'room-a', 'inspect-1',
            on_evict=lambda _ev: budget.release(tok1),
        ))
        self.assertTrue(self.events.submit(
            'summary', 'bg-2', 'room-b', 'summary-1',
            on_evict=lambda _ev: budget.release(tok2),
        ))
        # Queue is at capacity=2 with Tier-2 events; Tier-0 handle event MUST preempt oldest Tier-2.
        self.assertTrue(self.events.submit('requested_door_handle', 'hdl-1', 'room-a', 'handle-1'))
        self.assertEqual(budget.snapshot('room-a')['requested_in_window'], 0)
        self.assertTrue(self.events.submit('room_entry', 'entry-1', 'room-c', 'entry-payload'))
        self.assertEqual(budget.snapshot('room-b')['requested_in_window'], 0)
        # Queue is now full of Tier-0 events: lower-priority room_inspection cannot preempt Tier-0.
        self.assertFalse(self.events.submit('room_inspection', 'bg-3', 'room-c', 'inspect-3'))
        first = self.events.take()
        second = self.events.take()
        self.assertEqual(first['key'], 'hdl-1')
        self.assertEqual(second['key'], 'entry-1')
        preempted = [item for item in self.events.snapshot()['events'] if item['status'] == 'preempted']
        self.assertEqual(len(preempted), 2)

    def test_distinct_handle_viewpoints_bypass_region_wide_12s_cooldown(self):
        events = PerceptionEvents(clock=lambda: self.now, capacity=4, cooldown_s=12., ttl_s=45.)
        self.assertTrue(events.submit('requested_door_handle', 'lease1:10', 'room-a', 'v1'))
        self.now = 2.0
        self.assertTrue(events.submit('requested_door_handle', 'lease2:12', 'room-a', 'v2'))
        self.now = 3.5
        self.assertTrue(events.submit('handle_view_retry', 'lease2:13', 'room-a', 'retry'))
        self.now = 4.0
        self.assertTrue(events.submit('handle_arrival', 'lease2:14', 'room-a', 'arrival'))
        # Duplicate key is still strictly rejected.
        self.assertFalse(events.submit('requested_door_handle', 'lease1:10', 'room-a', 'dup'))
        # Background room_inspection retains its 12s region cooldown.
        events.clear()
        self.assertTrue(events.submit('room_inspection', 'ins-1', 'room-a', 'i1'))
        self.now = 5.0
        self.assertFalse(events.submit('room_inspection', 'ins-2', 'room-a', 'i2'))

    def test_room_entry_defers_premature_door_transition_while_navigating_into_room(self):
        mapping = self.room_entry_mapping()
        mapping.node = SimpleNamespace(
            navigation=SimpleNamespace(status='navigating', lock=RLock(), events=[]),
            current_linear_speed=0.25,
        )
        near_portal = ('near-portal-img', 'depth', {}, None, 11.2, 0.)
        deep_interior = ('deep-interior-img', 'depth', {}, None, 12.1, 0.)
        with patch.dict('os.environ', {'NARA_AI_ENABLED': '1'}):
            mapping._emit_room_transitions(mapping.memory, 1)
            mapping._prepare_capture.return_value = (
                near_portal,
                {'region_id': 'room-after', 'visit_time': 11.2, 'frame_id': 'map',
                 'x': 3.35, 'y': 0., 'yaw': 0., 'context_role': 'door_transition'},
            )
            mapping._schedule_room_entry()
            # Premature door_transition capture is held back while robot is still crossing.
            self.assertEqual(self.events.snapshot()['pending'], 0)
            self.assertEqual(len(mapping.pending_room_entries), 1)
            mapping._prepare_capture.return_value = (
                deep_interior,
                {'region_id': 'room-after', 'visit_time': 12.1, 'frame_id': 'map',
                 'x': 4.30, 'y': 0., 'yaw': 0., 'context_role': 'interior'},
            )
            mapping._schedule_room_entry()
            queued = self.events.take()
            self.assertIsNotNone(queued)
            self.assertEqual(queued['kind'], 'room_entry')
            self.assertIs(queued['payload'][0], deep_interior)
            self.assertEqual(queued['payload'][1]['context_role'], 'interior')

    def test_requested_door_bypasses_12s_region_cooldown_and_preempts_background_work(self):
        from nara_perception_events import ViewRequestBudget
        events = PerceptionEvents(clock=lambda: self.now, capacity=2, cooldown_s=12., ttl_s=45.)
        budget = ViewRequestBudget(limit=2, window_s=300., clock=lambda: self.now)
        tok1 = budget.acquire('region-1')
        tok2 = budget.acquire('region-1')
        self.assertTrue(events.submit(
            'room_inspection', 'bg-inspect', 'region-1', 'inspect',
            on_evict=lambda _ev: budget.release(tok1),
        ))
        self.assertTrue(events.submit(
            'summary', 'bg-summary', 'region-1', 'summary',
            on_evict=lambda _ev: budget.release(tok2),
        ))
        # Explicit Tier-0 requested_door preempts background Tier-2 events and releases budget tokens.
        res1 = events.submit_detailed('requested_door', 'door-a:1', 'region-1', 'door-a')
        self.assertTrue(res1['accepted'])
        self.assertEqual(res1['reason'], 'queued')
        self.assertEqual(res1['preempted_key'], 'bg-inspect')
        self.assertEqual(budget.snapshot('region-1')['requested_in_window'], 1)
        # Second requested_door in the SAME region 1 s later is exempt from 12 s background cooldown.
        self.now = 1.0
        res2 = events.submit_detailed('requested_door', 'door-b:2', 'region-1', 'door-b')
        self.assertTrue(res2['accepted'])
        self.assertEqual(res2['preempted_key'], 'bg-summary')
        self.assertEqual(budget.snapshot('region-1')['requested_in_window'], 0)
        self.assertEqual(events.take()['payload'], 'door-a')
        self.assertEqual(events.take()['payload'], 'door-b')
        # Background room_inspection retains its 12 s region-wide cooldown.
        events.clear()
        self.assertTrue(events.submit('room_inspection', 'bg-a', 'region-1', 'a'))
        self.now = 6.0
        blocked = events.submit_detailed('room_inspection', 'bg-b', 'region-1', 'b')
        self.assertFalse(blocked['accepted'])
        self.assertEqual(blocked['reason'], 'cooldown')

    def test_requested_door_force_refresh_bypasses_seen_blacklist_and_reports_detailed_reasons(self):
        events = PerceptionEvents(clock=lambda: self.now, capacity=2, cooldown_s=12., ttl_s=45.)
        first = events.submit_detailed('requested_door', 'static:portal-1', 'region-1', 'p1')
        self.assertTrue(first['accepted'])
        self.assertEqual(events.take()['payload'], 'p1')
        # Without force_refresh, duplicate key reports exact rejection reason.
        dup = events.submit_detailed('requested_door', 'static:portal-1', 'region-1', 'p2')
        self.assertFalse(dup['accepted'])
        self.assertEqual(dup['reason'], 'duplicate_key')
        # With force_refresh=True, explicit door inspection bypasses permanent seen blacklisting.
        refreshed = events.submit_detailed(
            'requested_door', 'static:portal-1', 'region-1', 'p2', force_refresh=True,
        )
        self.assertTrue(refreshed['accepted'])
        self.assertEqual(refreshed['reason'], 'queued')
        # Queue filled with Tier-0: rejected without same-tier eviction, accepted with allow_same_tier_evict_kinds.
        self.assertTrue(events.submit('requested_door', 'door-2', 'region-1', 'p3'))
        full = events.submit_detailed('requested_door', 'door-3', 'region-1', 'p4')
        self.assertFalse(full['accepted'])
        self.assertEqual(full['reason'], 'queue_full')
        evicted_events = []
        evicting = events.submit_detailed(
            'requested_door', 'door-3', 'region-1', 'p4',
            allow_same_tier_evict_kinds=('requested_door',),
        )
        self.assertTrue(evicting['accepted'])
        self.assertEqual(evicting['preempted_key'], 'static:portal-1')
        self.assertEqual(events.take()['payload'], 'p3')
        self.assertEqual(events.take()['payload'], 'p4')
        self.assertEqual(evicted_events, [])

    def test_find_pending_take_kinds_and_seen_ttl(self):
        events = PerceptionEvents(clock=lambda: self.now, capacity=4, cooldown_s=12., ttl_s=20., seen_ttl_s=15.)
        self.assertTrue(events.submit('room_entry', 'entry-1', 'room-a', 'e1'))
        self.assertTrue(events.submit('requested_door', 'door-1', 'room-a', 'd1'))
        found = events.find_pending(lambda ev: ev['kind'] == 'requested_door')
        self.assertIsNotNone(found)
        self.assertEqual(found['key'], 'door-1')
        # find_pending must not mutate the queue.
        self.assertEqual(events.snapshot()['pending'], 2)
        # Filtered take(kinds=...) pops ONLY requested_door while leaving room_entry queued.
        only_door = events.take(kinds={'requested_door'})
        self.assertEqual(only_door['key'], 'door-1')
        self.assertEqual(events.take()['key'], 'entry-1')
        # After seen_ttl_s expires, the previously dispatched key may be admitted cleanly again.
        self.now = 16.0
        self.assertTrue(events.submit('requested_door', 'door-1', 'room-a', 'd2'))

    def test_request_door_inspection_structured_admission_dedup_and_background_suppression(self):
        from nara_rgbd_mapping import MappingService
        service = MappingService.__new__(MappingService)
        service.lock = RLock()
        service.suspended = False
        service.generation = 3
        service.fixed_frame = 'map'
        service.store = SimpleNamespace(manifest={'map_id': 'map-1'})
        service.persistence_status = {'localization': 'current_session'}
        service.events = PerceptionEvents(clock=lambda: self.now, capacity=4, cooldown_s=12., ttl_s=45.)
        service.inspection_budget = SimpleNamespace(snapshot=lambda _r: {'remaining': 10, 'limit': 12, 'window_s': 300.})
        service.status = {}
        service.slam_poses = {}
        service.map = object()
        service.memory = SimpleNamespace(lock=RLock(), portals=[], active_region='region-1', current_stamp=10.)
        service.worker = Mock()
        service.future = Mock()
        service.future.done.return_value = False  # Worker busy so request stays queued in events.
        service.summary_worker = Mock()
        service.summary_future = None
        service.vlm_retry_after = 0.
        service.closed_doors = SimpleNamespace(snapshot=Mock(return_value=[]))
        service.inspection_region = 'region-1'
        service.inspection_views = 0
        service.inspection_pose = None
        service.request_event = Mock(return_value=True)

        k = np.array([[160., 0., 160.], [0., 160., 120.], [0., 0., 1.]])
        tf = np.array([[0., 0., 1., 0.], [-1., 0., 0., 0.], [0., -1., 0., 1.2], [0., 0., 0., 1.]])
        now_t = time.monotonic()
        packet = (np.zeros((240, 320, 3), np.uint8), np.full((240, 320), 2.), k, tf, 10., now_t)
        capture = {'x': 0., 'y': 0., 'yaw': 0., 'frame_id': 'map', 'region_id': 'region-1', 'stamp_s': 10.}
        outline = [[2., .8, 0.], [2., .8, 2.4], [2., -.8, 2.4], [2., -.8, 0.]]
        service.detection_frames = deque([
            {'received_at': now_t, 'doors': [{'id': 'portal-1', 'frame_id': 'map', 'x': 2., 'y': 0., 'yaw': 0., 'width_m': 1.6, 'frame_outline_3d': outline}]}
        ], maxlen=12)

        with patch.dict('os.environ', {'NARA_AI_ENABLED': '1'}):
            # 1. Missing camera frame -> structured no_camera_frame with falsy admission!
            service._prepare_capture = Mock(return_value=None)
            no_cam = service.request_door_inspection('portal-1', reason='user_crossing', force=True)
            self.assertEqual(no_cam['status'], 'no_camera_frame')
            self.assertFalse(no_cam['accepted'])
            self.assertFalse(bool(no_cam))

            # 2. Fresh camera frame -> structured queued with truthy admission and done_event!
            service._prepare_capture = Mock(return_value=(packet, capture))
            queued = service.request_door_inspection('portal-1', reason='user_crossing', force=True)
            self.assertEqual(queued['status'], 'queued')
            self.assertTrue(queued['accepted'])
            self.assertTrue(bool(queued))
            self.assertIsNotNone(queued['done_event'])
            self.assertFalse(queued['done_event'].is_set())

            # 3. Duplicate request while already pending on same stamp -> already_pending sharing done_event!
            again = service.request_door_inspection('portal-1', reason='user_crossing', force=True)
            self.assertEqual(again['status'], 'already_pending')
            self.assertTrue(again['accepted'])
            self.assertIs(again['done_event'], queued['done_event'])

            # 4. Background room_inspection and summary pause while door inspection is pending.
            service._inspect_region(np.eye(4))
            service.request_event.assert_not_called()
            self.assertFalse(service._schedule_summary({'observations': []}, service.memory, 3))

            # 5. Once dispatched and completed, a repeat request for the SAME portal-1 succeeds cleanly!
            dispatched = service.events.take()
            self.assertEqual(dispatched['kind'], 'requested_door')
            service._finish_door_inspection_record(queued['inspection_id'], status='completed')
            self.assertTrue(queued['done_event'].is_set())
            packet2 = (packet[0], packet[1], k, tf, 11., time.monotonic())
            service._prepare_capture = Mock(return_value=(packet2, {**capture, 'stamp_s': 11.}))
            second = service.request_door_inspection('portal-1', reason='user_crossing', force=True)
            self.assertEqual(second['status'], 'queued')
            self.assertNotEqual(second['inspection_id'], queued['inspection_id'])

    def test_background_vlm_backoff_does_not_stall_explicit_requested_door(self):
        from nara_rgbd_mapping import MappingService
        service = MappingService.__new__(MappingService)
        service.lock = RLock()
        service.suspended = False
        service.generation = 1
        service.events = PerceptionEvents(clock=lambda: self.now, capacity=4, cooldown_s=12., ttl_s=45.)
        service.future = None
        service.vlm_retry_after = time.monotonic() + 15.
        service._vlm_retry_source = 'background'
        service.status = {}
        service.worker = Mock()
        service.map = object()
        service.memory = SimpleNamespace(
            reserve=Mock(), reuse_room_entry_capture=Mock(return_value=None),
        )
        pkt_bg = ('bg', 'depth', {}, None, 10., time.monotonic())
        pkt_door = ('door', 'depth', {}, None, 11., time.monotonic())
        service.events.submit('room_entry', 'entry-bg', 'room-a', (pkt_bg, {'region_id': 'room-a'}, 1, service.map, service.memory))
        service.events.submit('requested_door', 'door-urgent', 'room-a', (pkt_door, {'region_id': 'room-a', 'inspection_kind': 'requested_door'}, 1, service.map, service.memory))
        with patch.dict('os.environ', {'NARA_AI_ENABLED': '1'}):
            service._dispatch_perception_event()
        service.worker.submit.assert_called_once()
        self.assertIs(service.worker.submit.call_args.args[1], pkt_door)
        # room_entry was preserved in queue rather than popped during background backoff.
        self.assertEqual(service.events.take()['key'], 'entry-bg')

    def test_detection_frames_retains_12_frames_across_5s_wait(self):
        import inspect
        from nara_rgbd_mapping import MappingService
        src = inspect.getsource(MappingService.__init__)
        self.assertIn('deque(maxlen=12)', src)

if __name__=='__main__':unittest.main()
