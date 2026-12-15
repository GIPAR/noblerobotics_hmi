"""Observed portal dispatch: distinguish arrival, transition and cancellation."""
import copy
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'nara-sim/src/smartwheelchair/scripts'))
from backend.agent.graph import NaraAgentSystem
from backend.agent.state import RobotAction


class CrossDoorTests(unittest.TestCase):
    def test_simulated_depth_cannot_override_an_unconfirmed_bound_mechanism(self):
        from unittest.mock import patch

        agent, state, _, nav = self.fixture()
        agent.ros_node.mapping.generation = 1
        view = {'id':'door-1','state':'open_measured','portal_geometry_verified':True,
                'aperture_intervals_m':[(-.6,.6)]}
        device = Mock()
        device.portal_has_binding.return_value = True
        for evidence in (None, {'state':'mechanism_not_open'}):
            with self.subTest(evidence=evidence):
                device.portal_mechanism_evidence.return_value = evidence
                with patch('backend.agent.context.current_door_observations', return_value=[view]), \
                     patch('backend.doors.bound_device_runtime', return_value=device):
                    reply = agent.node_cross_door(state)['execution_result']
                self.assertIn('mecanismo', reply)
                nav.send_nav2_goal.assert_not_called()

    def test_latched_stop_allows_inspection_of_the_selected_uncertain_door(self):
        from unittest.mock import patch

        agent, state, _, nav = self.fixture()
        node = agent.ros_node
        node.stop_requested = True
        node.publish_twist = Mock()
        node.mapping.request_event.return_value = True
        with patch('backend.agent.context.current_door_observations',
                   return_value=[{'id':'door-1', 'state':'opening_uncertain'}]):
            reply = agent.node_cross_door(state)['execution_result']

        node.mapping.request_event.assert_called_once_with(
            'requested_door', 'selected-jamb-needs-current-aperture:door-1', target_id='door-1')
        self.assertIn('parada está ativa', reply)
        self.assertIn('análise', reply)
        self.assertTrue(node.stop_requested)
        nav.send_nav2_goal.assert_not_called()
        node.publish_twist.assert_not_called()

    def test_crossing_rechecks_the_observed_lane_after_a_transient_localization_refusal(self):
        from unittest.mock import patch

        for change in ('recover', 'recover_after_view_gap', 'recover_lidar', 'lidar_expired',
                       'blocked', 'closed', 'stop', 'another_goal', 'expired'):
            with self.subTest(change=change):
                agent, state, snapshot, nav = self.fixture()
                nav.token = 0
                clock = 0.
                view = {'id': 'door-1', 'state': 'open_measured'}

                def dispatch(x, y, yaw, **options):
                    if nav.token and (not clock or change in {'expired', 'lidar_expired'}):
                        reason = ('LiDAR sem dados recentes' if change in {'recover_lidar', 'lidar_expired'}
                                  else 'Localização map→robot_footprint desatualizada')
                        return False, reason
                    nav.token += 1
                    snapshot['semantic_memory']['last_visit_pose'] = [x, y, yaw]
                    if x > 0:
                        snapshot['semantic_memory']['crossing_events'].append(
                            {'portal_id': 'door-1', 'event_id': 'new-crossing'})
                    return True, 'accepted'

                def elapsed(seconds):
                    nonlocal clock
                    clock += seconds
                    if change == 'blocked':
                        nav.grid[:, 100] = 100
                    elif change == 'closed':
                        view['state'] = 'opening_uncertain'
                    elif change == 'recover_after_view_gap':
                        view['state'] = 'opening_uncertain' if clock < .25 else 'open_measured'
                    elif change == 'stop':
                        agent.ros_node.stop_requested = True
                    elif change == 'another_goal':
                        nav.token = 2

                nav.send_nav2_goal.side_effect = dispatch
                with patch('backend.agent.context.current_door_observations', return_value=[view]), \
                     patch('backend.agent.graph.time.monotonic', side_effect=lambda: clock), \
                     patch('backend.agent.graph.time.sleep', side_effect=elapsed):
                    reply = agent.node_cross_door(state)['execution_result']

                events = snapshot['semantic_memory']['crossing_events']
                if change in {'recover', 'recover_after_view_gap', 'recover_lidar'}:
                    self.assertIn('transição de ambiente registrada', reply)
                    self.assertEqual(nav.send_nav2_goal.call_count, 3)
                    self.assertEqual(len(events), 1)
                else:
                    self.assertEqual(nav.token, 2 if change == 'another_goal' else 1)
                    self.assertEqual(events, [])
                    if change not in {'expired', 'lidar_expired'}:
                        self.assertEqual(nav.send_nav2_goal.call_count, 2)
                    self.assertGreater(clock, 0.)
                    if change == 'closed':
                        self.assertIn('não consegui confirmar novamente a abertura', reply)

    def test_alignment_recovers_confirmation_lost_at_the_observation_pose(self):
        from unittest.mock import patch

        for reacquired in (True, False):
            with self.subTest(reacquired=reacquired):
                agent, state, snapshot, nav = self.fixture()
                agent.ros_node.publish_twist = Mock()
                nav.version = 1
                clock = 0.
                turns = []
                view = {'id': 'door-1', 'state': 'open_measured'}

                def arrive(x, y, yaw, **kwargs):
                    snapshot['semantic_memory']['last_visit_pose'] = [x, y, yaw]
                    view['state'] = 'opening_uncertain'
                    if x > 0:
                        snapshot['semantic_memory']['crossing_events'].append(
                            {'portal_id': 'door-1', 'event_id': 'new-crossing'})
                    return True, 'accepted'

                def turn(node, angle, epoch, **kwargs):
                    pose = snapshot['semantic_memory']['last_visit_pose']
                    assert pose[0] <= -1.4
                    pose[2] += angle
                    turns.append(angle)
                    return True, 'turn measured'

                def update(duration):
                    nonlocal clock
                    clock += duration
                    if turns:
                        nav.version += 1
                        snapshot['semantic_memory']['last_visit_stamp'] += duration
                        if reacquired:
                            view['state'] = 'open_measured'

                nav.send_nav2_goal.side_effect = arrive
                with patch('backend.agent.context.current_door_observations', return_value=[view]), \
                     patch('backend.agent.graph.time.monotonic', side_effect=lambda: clock), \
                     patch('backend.agent.graph.time.sleep', side_effect=update), \
                     patch('backend.agent.motion.turn_by_angle', side_effect=turn):
                    reply = agent.node_cross_door(state)['execution_result']

                if reacquired:
                    self.assertIn('transição de ambiente registrada', reply)
                    self.assertEqual(len(turns), 1)
                    self.assertEqual(nav.send_nav2_goal.call_count, 2)
                else:
                    self.assertIn('não consegui confirmar novamente a abertura', reply)
                    self.assertTrue(turns)
                    nav.send_nav2_goal.assert_called_once()

    def test_same_door_resumes_after_a_bounded_turn_reveals_the_exit(self):
        from unittest.mock import patch

        agent, state, snapshot, nav = self.fixture()
        agent.ros_node.publish_twist = Mock()
        nav.version = 1
        clock = 0.
        turns = []

        def arrive(x, y, yaw, **kwargs):
            snapshot['semantic_memory']['last_visit_pose'] = [x, y, yaw]
            if nav.send_nav2_goal.call_count == 1:
                nav.grid[:, 100] = -1
            else:
                snapshot['semantic_memory']['crossing_events'].append(
                    {'portal_id': 'door-1', 'event_id': 'new-crossing'})
            return True, 'accepted'

        def turn(node, angle, epoch, **kwargs):
            turns.append(angle)
            pose = snapshot['semantic_memory']['last_visit_pose']
            assert pose[0] < -1.3 and 0.15 <= abs(angle) <= 0.6
            pose[2] += angle
            return True, 'turn measured'

        def update(duration):
            nonlocal clock
            clock += duration
            if turns:
                nav.version += 1
                nav.grid[:, 100] = 0
                snapshot['semantic_memory']['last_visit_stamp'] += duration

        nav.send_nav2_goal.side_effect = arrive
        with patch('backend.agent.graph.time.monotonic', side_effect=lambda: clock), \
             patch('backend.agent.graph.time.sleep', side_effect=update), \
             patch('backend.agent.motion.turn_by_angle', side_effect=turn):
            reply = agent.node_cross_door(state)['execution_result']

        self.assertIn('transição de ambiente registrada', reply)
        self.assertEqual(len(turns), 1)
        self.assertEqual(nav.send_nav2_goal.call_count, 2)
        self.assertGreater(nav.send_nav2_goal.call_args.args[0], .37)

    def test_new_clear_grid_during_reobservation_does_not_replace_door_confirmation(self):
        from unittest.mock import patch

        agent, state, snapshot, nav = self.fixture()
        agent.ros_node.publish_twist = Mock()
        nav.version = 1
        clock = 0.
        open_view = [{'id': 'door-1', 'state': 'open_measured'}]

        def arrive(x, y, yaw, **kwargs):
            snapshot['semantic_memory']['last_visit_pose'] = [x, y, yaw]
            nav.grid[:, 100] = -1
            return True, 'accepted'

        def turn(node, angle, epoch, **kwargs):
            snapshot['semantic_memory']['last_visit_pose'][2] += angle
            open_view[0]['state'] = 'opening_uncertain'
            return True, 'turn measured'

        def update(duration):
            nonlocal clock
            clock += duration
            if open_view[0]['state'] == 'opening_uncertain':
                nav.grid[:, 100] = 0
                nav.version += 1
                snapshot['semantic_memory']['last_visit_stamp'] += duration

        nav.send_nav2_goal.side_effect = arrive
        with patch('backend.agent.context.current_door_observations', return_value=open_view), \
             patch('backend.agent.graph.time.monotonic', side_effect=lambda: clock), \
             patch('backend.agent.graph.time.sleep', side_effect=update), \
             patch('backend.agent.motion.turn_by_angle', side_effect=turn) as rotate:
            reply = agent.node_cross_door(state)['execution_result']

        self.assertTrue(rotate.called)
        nav.send_nav2_goal.assert_called_once()
        self.assertIn('não consegui confirmar novamente a abertura', reply)

    def test_measured_opening_uses_new_slam_grid_after_approach(self):
        from unittest.mock import patch
        agent,state,snapshot,nav=self.fixture()
        nav.version=1

        def arrive(*args,**kwargs):
            if nav.send_nav2_goal.call_count==1:
                snapshot['semantic_memory']['last_visit_pose']=list(args)
                nav.grid[:,100]=-1
            return True,'accepted'

        def update(_):
            nav.grid[:,100]=0
            nav.version+=1

        nav.send_nav2_goal.side_effect=arrive
        with patch('backend.agent.graph.time.sleep',side_effect=update):
            reply=agent.node_cross_door(state)['execution_result']
        self.assertEqual(nav.send_nav2_goal.call_count,2,reply)
        self.assertGreater(nav.send_nav2_goal.call_args.args[0],.37)

    def test_crossing_remeasures_the_selected_portal_during_a_preview_gap(self):
        from unittest.mock import patch

        for condition in ('open', 'inner_rim', 'inner_rim_missing_jamb', 'gap_before_goal',
                          'blocked', 'unknown_grid', 'missing_jamb', 'stale',
                          'untrusted_sensor', 'closed_view', 'bound'):
            with self.subTest(condition=condition):
                agent, state, snapshot, nav = self.fixture()
                mapping = agent.ros_node.mapping
                mapping.lock = threading.RLock()
                mapping.suspended = False
                mapping.fixed_frame = snapshot['frame_id'] = 'map'
                mapping.generation = 1
                mapping.store = SimpleNamespace(manifest={'map_id':'trial'})
                snapshot['persistence']['map_id'] = 'trial'
                portal = snapshot['semantic_memory']['portals'][0]
                portal.update(width_m=1.8, frame_outline_3d=[
                    [0., .9, 0.], [0., .9, 2.], [0., -.9, 2.], [0., -.9, 0.],
                ])
                if condition.startswith('inner_rim'):
                    portal.update(width_basis='clear_aperture', jambs=[[0., .9, 1.], [0., -.9, 1.]],
                                  frame_outline_3d=[[0., 1.05, 0.], [0., 1.05, 2.],
                                                    [0., -1.05, 2.], [0., -1.05, 0.]])
                k = np.array([[110., 0., 160.], [0., 110., 120.], [0., 0., 1.]])
                transform = np.array([[0., 0., 1., -1.4], [-1., 0., 0., 0.],
                                      [0., -1., 0., .95], [0., 0., 0., 1.]])
                depth = np.full((240, 320), 4.)
                depth[:, 87:91] = 1.4
                if condition not in {'missing_jamb', 'inner_rim_missing_jamb'}:
                    depth[:, 229:233] = 1.4
                if condition == 'blocked':
                    depth[:, 91:229] = 1.6
                clock = 0.
                arrived = False
                device = Mock() if condition == 'bound' else None
                if device is not None:
                    device.portal_has_binding.side_effect = lambda *_: arrived

                def arrive(x, y, yaw, **options):
                    nonlocal arrived
                    arrived = True
                    snapshot['semantic_memory']['last_visit_pose'] = [x, y, yaw]
                    if condition == 'unknown_grid':
                        nav.grid[:, 100] = -1
                    if x > 0:
                        snapshot['semantic_memory']['crossing_events'].append(
                            {'portal_id':'door-1', 'event_id':'new-crossing'})
                    return True, 'accepted'

                def current_view(*_):
                    if not arrived and condition != 'gap_before_goal':
                        return [{'id':'door-1', 'state':'open_measured'}]
                    if condition == 'closed_view':
                        return [{'id':'door-1', 'state':'closed_hypothesis'}]
                    return []

                def elapsed(seconds):
                    nonlocal clock
                    clock += seconds

                mapping.packet = (None, depth, k, transform, 11., -1. if condition == 'stale' else 0.)
                nav.send_nav2_goal.side_effect = arrive
                sim_depth = '0' if condition == 'untrusted_sensor' else '1'
                with patch.dict('os.environ', {'NARA_SIM_OPAQUE_DEPTH_APERTURES':sim_depth}), \
                     patch('backend.agent.context.current_door_observations', side_effect=current_view), \
                     patch('backend.doors.bound_device_runtime', return_value=device), \
                     patch('backend.agent.graph.time.monotonic', side_effect=lambda: clock), \
                     patch('backend.agent.graph.time.sleep', side_effect=elapsed):
                    result = agent.node_cross_door(state)['execution_result']

                if condition in {'open', 'inner_rim', 'gap_before_goal'}:
                    self.assertIn('transição de ambiente registrada', result)
                    self.assertEqual(nav.send_nav2_goal.call_count, 2)
                else:
                    self.assertIn('falta espaço livre observado' if condition == 'unknown_grid'
                                  else 'não está confirmada', result)
                    nav.send_nav2_goal.assert_called_once()

    def test_fresh_free_grid_does_not_override_a_lost_opening_after_approach(self):
        from unittest.mock import patch
        agent,state,snapshot,nav=self.fixture()
        nav.version=1
        view=[{'id':'door-1','state':'open_measured'}]

        def arrive(*args,**kwargs):
            snapshot['semantic_memory']['last_visit_pose']=list(args)
            nav.grid[:,100]=-1
            return True,'accepted'

        def update(_):
            nav.grid[:,100]=0
            nav.version+=1
            view[0]['state']='opening_uncertain'

        nav.send_nav2_goal.side_effect=arrive
        with patch('backend.agent.context.current_door_observations',return_value=view), \
             patch('backend.agent.graph.time.sleep',side_effect=update):
            reply=agent.node_cross_door(state)['execution_result']
        nav.send_nav2_goal.assert_called_once()
        self.assertIn('referência da porta mudou',reply)

    def test_persistent_unknown_cells_end_the_crossing_without_a_second_goal(self):
        from unittest.mock import patch
        agent,state,snapshot,nav=self.fixture()
        nav.version=1
        nav.record_door_clearance=Mock()
        clock=0.

        def arrive(*args,**kwargs):
            snapshot['semantic_memory']['last_visit_pose']=list(args)
            nav.grid[:,100]=-1
            return True,'accepted'

        def update(duration):
            nonlocal clock
            clock+=duration
            nav.version+=1

        nav.send_nav2_goal.side_effect=arrive
        with patch('backend.agent.graph.time.monotonic',side_effect=lambda:clock), \
             patch('backend.agent.graph.time.sleep',side_effect=update):
            reply=agent.node_cross_door(state)['execution_result']
        nav.send_nav2_goal.assert_called_once()
        self.assertIn('falta espaço livre observado',reply)
        nav.record_door_clearance.assert_called_once()
        stage, portal_id, details = nav.record_door_clearance.call_args.args
        self.assertEqual((stage, portal_id), ('alignment', 'door-1'))
        self.assertGreater(details['unknown_lanes'], 0)
        self.assertEqual(details['occupied_lanes'], 0)
        self.assertEqual(details['grid_version'], nav.version)
        self.assertGreaterEqual(clock,4.)
        self.assertTrue(np.all(nav.grid[:,100]==-1))

    def test_camera_loss_during_reobservation_preserves_the_occupied_lane_diagnostic(self):
        from unittest.mock import patch
        agent,state,snapshot,nav=self.fixture()
        nav.version=3
        nav.record_door_clearance=Mock()
        agent.ros_node.publish_twist=Mock()
        views=[{'id':'door-1','state':'open_measured'}]
        clock=0.

        def arrive(*args,**kwargs):
            snapshot['semantic_memory']['last_visit_pose']=list(args)
            nav.grid[:,100]=100
            return True,'accepted'

        def sleep(seconds):
            nonlocal clock
            clock += seconds

        def lose_view(*args,**kwargs):
            views.clear()
            return None

        nav.send_nav2_goal.side_effect=arrive
        with patch('backend.agent.context.current_door_observations',return_value=views), \
             patch('backend.agent.door_crossing.recover_observed_exit',side_effect=lose_view), \
             patch('backend.agent.graph.time.monotonic',side_effect=lambda:clock), \
             patch('backend.agent.graph.time.sleep',side_effect=sleep):
            reply=agent.node_cross_door(state)['execution_result']
        nav.send_nav2_goal.assert_called_once()
        nav.record_door_clearance.assert_called_once()
        stage, _, counts = nav.record_door_clearance.call_args.args
        self.assertEqual(stage,'alignment')
        self.assertGreater(counts['occupied_lanes'],0)
        self.assertIn('mapa ainda mostrava ocupação',reply)

    def test_closed_bound_mechanism_directs_operator_to_access_panel(self):
        from unittest.mock import patch
        from backend.agent.door_dialogue import DoorDialogues
        agent,state,_,nav=self.fixture()
        agent.door_dialogues=DoorDialogues();state['conversation_id']='operator'
        device=Mock()
        device.portal_mechanism_evidence.return_value={'state':'mechanism_not_open'}
        view=[{'id':'door-1','state':'opening_uncertain','portal_geometry_verified':True}]
        with patch('backend.agent.context.current_door_observations',return_value=view), \
             patch('backend.doors.bound_device_runtime',return_value=device):
            reply=agent.node_cross_door(state)['execution_result']
        self.assertIn('Autorizar porta',reply)
        nav.send_nav2_goal.assert_not_called()
        agent.ros_node.mapping.request_event.assert_not_called()
        ticket,pending=agent.door_dialogues.begin('operator',{'epoch':2})
        self.assertIsNone(pending,'A password prompt did not ask the user to choose a door')
        agent.door_dialogues.finish('operator',ticket)

    def test_bound_door_waits_for_a_new_grid_after_approach(self):
        from unittest.mock import patch
        agent,state,_,nav=self.fixture()
        nav.version=1
        current=[{'id':'door-1','state':'opening_uncertain','portal_geometry_verified':True}]
        device=Mock()
        device.portal_mechanism_evidence.return_value={'state':'mechanism_open'}
        device.mechanism_remains_open.return_value=True

        def arrive(*args,**kwargs):
            if nav.send_nav2_goal.call_count==1:
                nav.grid[:,100]=100
            return True,'accepted'

        def update(_):
            nav.grid[:,100]=0
            nav.version+=1

        nav.send_nav2_goal.side_effect=arrive
        with patch('backend.agent.context.current_door_observations',return_value=current), \
             patch('backend.doors.bound_device_runtime',return_value=device), \
             patch('backend.agent.graph.time.sleep',side_effect=update):
            reply=agent.node_cross_door(state)['execution_result']
        self.assertEqual(nav.send_nav2_goal.call_count,2,reply)

    def test_open_bound_door_can_use_current_jamb_depth_after_a_detector_miss(self):
        from unittest.mock import patch
        agent,state,_,nav=self.fixture()
        raw = {'id':'door-1','state':'opening_uncertain','portal_geometry_verified':True}
        device = Mock()
        device.portal_mechanism_evidence.return_value = {'state':'mechanism_open'}
        device.mechanism_remains_open.return_value = True
        for matches, stages in ((True,2),(False,1)):
            with self.subTest(matches=matches):
                nav.send_nav2_goal.reset_mock()
                clock = [0.]
                def sleep(seconds):
                    clock[0] += seconds
                def detections(*_):
                    return [] if nav.send_nav2_goal.called else [raw]
                with patch('backend.agent.context.current_door_observations',side_effect=detections), \
                     patch('backend.agent.context.current_portal_jambs_match',return_value=matches), \
                     patch('backend.doors.bound_device_runtime',return_value=device), \
                     patch('backend.agent.graph.time.monotonic',side_effect=lambda:clock[0]), \
                     patch('backend.agent.graph.time.sleep',side_effect=sleep):
                    agent.node_cross_door(state)
                self.assertEqual(nav.send_nav2_goal.call_count,stages)

    def test_selected_door_can_confirm_the_opening_before_the_first_goal(self):
        from unittest.mock import patch
        from backend.agent.context import scene_identity

        for change in ('opening_returns', 'another_door', 'blocked', 'stop', 'map_changed', 'bound'):
            with self.subTest(change=change):
                agent, state, snapshot, nav = self.fixture()
                snapshot['persistence']['map_id'] = 'current'
                node = agent.ros_node
                node.mapping.generation = 1
                state['reference_scene'] = scene_identity(node, snapshot)
                clock = 10.
                device = None
                if change == 'bound':
                    device = Mock()
                    device.portal_has_binding.return_value = True
                    device.portal_mechanism_evidence.return_value = {'state': 'mechanism_not_open'}

                def read_doors(*_):
                    if clock == 10. or change == 'blocked':
                        return [{'id': 'door-1', 'state': 'opening_uncertain',
                                 'portal_geometry_verified': True}]
                    door_id = 'different-door' if change == 'another_door' else 'door-1'
                    return [{'id': door_id, 'state': 'open_measured',
                             'portal_geometry_verified': True}]

                def sleep(seconds):
                    nonlocal clock
                    clock += seconds
                    if change == 'stop':
                        node.stop_requested = True
                        node.motion_epoch += 1
                    elif change == 'map_changed':
                        snapshot['persistence']['map_id'] = 'different'

                with (patch('backend.agent.context.current_door_observations', side_effect=read_doors),
                      patch('backend.doors.bound_device_runtime', return_value=device),
                      patch('backend.agent.graph.time.monotonic', side_effect=lambda: clock),
                      patch('backend.agent.graph.time.sleep', side_effect=sleep)):
                    result = agent.node_cross_door(state)['execution_result']
                if change == 'opening_returns':
                    self.assertEqual(nav.send_nav2_goal.call_count, 2, result)
                    node.mapping.request_event.assert_not_called()
                else:
                    nav.send_nav2_goal.assert_not_called()
                if change == 'bound':
                    self.assertIn('mecanismo', result)
                    self.assertEqual(clock, 10.)
                else:
                    self.assertGreater(clock, 10.)
                    self.assertLess(clock, 14.)

    def test_new_free_grid_cannot_authorize_a_door_if_feedback_expires_during_wait(self):
        from unittest.mock import patch
        agent,state,_,nav=self.fixture()
        nav.version=1
        current=[{'id':'door-1','state':'opening_uncertain','portal_geometry_verified':True}]
        device=Mock()
        device.portal_mechanism_evidence.return_value={'state':'mechanism_open'}
        device.mechanism_remains_open.return_value=True

        def arrive(*args,**kwargs):
            nav.grid[:,100]=100
            return True,'accepted'

        def update(_):
            nav.grid[:,100]=0
            nav.version+=1
            device.mechanism_remains_open.return_value=False

        nav.send_nav2_goal.side_effect=arrive
        with patch('backend.agent.context.current_door_observations',return_value=current), \
             patch('backend.doors.bound_device_runtime',return_value=device), \
             patch('backend.agent.graph.time.sleep',side_effect=update):
            reply=agent.node_cross_door(state)['execution_result']
        nav.send_nav2_goal.assert_called_once()
        self.assertIn('expirou enquanto',reply)
    def test_verified_geometry_and_bound_opening_allow_approach_but_lost_feedback_cancels(self):
        from unittest.mock import patch
        agent,state,_,nav=self.fixture()
        detector=[{'id':'door-1','state':'opening_uncertain','portal_geometry_verified':True}]
        device=Mock()
        device.portal_mechanism_evidence.return_value={'state':'mechanism_open'}
        device.mechanism_remains_open.side_effect=[True,True,False]
        def dispatch(*args,**kwargs):
            nav.active=True
            return True,'accepted'
        def cancel(*args,**kwargs):
            nav.active=False
        nav.cancel.side_effect=cancel
        nav.send_nav2_goal.side_effect=dispatch
        with patch('backend.agent.context.current_door_observations',return_value=detector), \
             patch('backend.doors.bound_device_runtime',return_value=device):
            reply=agent.node_cross_door(state)['execution_result']
        nav.send_nav2_goal.assert_called_once()
        nav.cancel.assert_called_once()
        self.assertIn('cancelamento', reply)

    def test_open_mechanism_never_authorizes_dispatch_with_ambiguous_geometry(self):
        from unittest.mock import patch
        agent,state,_,nav=self.fixture()
        detector=[{'id':'door-1','state':'opening_uncertain','portal_geometry_verified':False}]
        device=Mock()
        device.portal_mechanism_evidence.return_value={'state':'mechanism_open'}
        with patch('backend.agent.context.current_door_observations',return_value=detector), \
             patch('backend.doors.bound_device_runtime',return_value=device):
            agent.node_cross_door(state)
        nav.send_nav2_goal.assert_not_called()
    def test_unrecognized_live_door_state_never_dispatches_approach(self):
        from unittest.mock import patch
        for door_state in ('unknown', 'closed', None):
            with self.subTest(door_state=door_state):
                agent, state, _, nav = self.fixture()
                with patch('backend.agent.context.current_door_observations',
                           return_value=[{'id': 'door-1', 'state': door_state}]):
                    reply = agent.node_cross_door(state)['execution_result']
                nav.send_nav2_goal.assert_not_called()
                self.assertIn('confirmei', reply.lower())

    def test_missing_live_door_perception_never_dispatches_from_historical_open(self):
        agent,state,snapshot,nav=self.fixture(live=False)
        snapshot['semantic_memory']['portals'][0]['state']='open'
        self.assertFalse(hasattr(agent.ros_node.mapping,'detection_preview'))
        reply=agent.node_cross_door(state)['execution_result']
        nav.send_nav2_goal.assert_not_called()
        self.assertIn('observação',reply.lower())
    def test_approach_waits_for_new_map_when_initial_footprint_is_unknown(self):
        from unittest.mock import patch
        agent,state,snapshot,nav=self.fixture()
        nav.grid[:]=-1;nav.version=1
        def update(_):
            nav.grid[:]=0;nav.version+=1
        with patch('backend.agent.graph.time.sleep',side_effect=update):
            reply=agent.node_cross_door(state)['execution_result']
        self.assertEqual(nav.send_nav2_goal.call_count,2,reply)
        self.assertIn('outro lado',reply)

    def test_stop_during_wait_for_map_prevents_approach(self):
        from unittest.mock import patch
        agent,state,snapshot,nav=self.fixture()
        nav.grid[:]=-1;nav.version=1
        def stopped(_):agent.ros_node.stop_requested=True
        with patch('backend.agent.graph.time.sleep',side_effect=stopped):
            reply=agent.node_cross_door(state)['execution_result']
        nav.send_nav2_goal.assert_not_called()
        self.assertIn('parada',reply.lower())

    def test_unobserved_approach_reports_the_grid_that_prevented_dispatch(self):
        from unittest.mock import patch
        agent,state,_,nav=self.fixture()
        nav.grid[:]=-1;nav.version=3
        nav.record_door_clearance=Mock()
        with patch('backend.agent.graph.time.monotonic',side_effect=[0.,5.]):
            reply=agent.node_cross_door(state)['execution_result']
        nav.send_nav2_goal.assert_not_called()
        nav.record_door_clearance.assert_called_once()
        stage, portal_id, details = nav.record_door_clearance.call_args.args
        self.assertEqual((stage,portal_id),('approach','door-1'))
        self.assertEqual(details['grid_version'],3)
        self.assertEqual(details['candidate_poses'],details['unknown_poses'])
        self.assertGreater(details['unknown_poses'],0)
        self.assertEqual(details['occupied_poses'],0)
        self.assertIn('espaço ainda não observado',reply)

    def test_map_wait_never_dispatches_a_portal_that_disappeared(self):
        from unittest.mock import patch
        agent,state,snapshot,nav=self.fixture()
        nav.grid[:]=-1;nav.version=1
        def update(_):
            nav.grid[:]=0;nav.version+=1
            snapshot['semantic_memory']['portals']=[]
        with patch('backend.agent.graph.time.sleep',side_effect=update):
            reply=agent.node_cross_door(state)['execution_result']
        nav.send_nav2_goal.assert_not_called()
        self.assertIn('porta',reply.lower())

    def test_map_wait_must_not_approach_if_current_opening_becomes_uncertain(self):
        from unittest.mock import patch
        for next_view in ([{'id':'door-1','state':'opening_uncertain'}], [],
                          [{'id':'door-1','state':'closed_hypothesis'}]):
            with self.subTest(next_view=next_view):
                agent,state,snapshot,nav=self.fixture()
                nav.grid[:]=-1;nav.version=1
                mapping=agent.ros_node.mapping;mapping.detection_preview={}
                initial=[{'id':'door-1','state':'open_measured'}]
                clock = 0.
                def update(duration):
                    nonlocal clock
                    clock += duration
                    nav.grid[:]=0;nav.version+=1
                with patch('backend.agent.context.current_door_observations',
                           side_effect=lambda *_: initial if clock == 0. else next_view), \
                     patch('backend.agent.graph.time.monotonic',side_effect=lambda:clock), \
                     patch('backend.agent.graph.time.sleep',side_effect=update):
                    reply=agent.node_cross_door(state)['execution_result']
                nav.send_nav2_goal.assert_not_called()
                self.assertIn('porta',reply.lower())

    def test_shares_the_new_grid_with_an_opening_observed_after_a_short_frame_gap(self):
        from unittest.mock import patch
        agent,state,_,nav=self.fixture()
        nav.grid[:]=-1
        nav.version=1
        clock=0.
        def update(duration):
            nonlocal clock
            clock+=duration
            nav.send_nav2_goal.assert_not_called()
            # Only one new map arrives. The camera recovers between updates.
            nav.grid[:]=0
            nav.version=2

        def current_view(*_):
            if .0 < clock < .25:
                return [{'id':'door-1','state':'opening_uncertain'}]
            return [{'id':'door-1','state':'open_measured'}]

        with patch('backend.agent.context.current_door_observations',side_effect=current_view), \
             patch('backend.agent.graph.time.monotonic',side_effect=lambda:clock), \
             patch('backend.agent.graph.time.sleep',side_effect=update):
            reply=agent.node_cross_door(state)['execution_result']
        self.assertEqual(nav.send_nav2_goal.call_count,2,reply)
        self.assertGreaterEqual(clock,.25)

    def test_map_wait_can_continue_when_same_opening_remains_visible(self):
        from unittest.mock import patch
        agent,state,snapshot,nav=self.fixture()
        nav.grid[:]=-1;nav.version=1
        mapping=agent.ros_node.mapping;mapping.detection_preview={}
        def update(_):
            nav.grid[:]=0;nav.version+=1
        with patch('backend.agent.context.current_door_observations',return_value=[{'id':'door-1','state':'open_measured'}]), \
             patch('backend.agent.graph.time.sleep',side_effect=update):
            reply=agent.node_cross_door(state)['execution_result']
        self.assertEqual(nav.send_nav2_goal.call_count,2,reply)
        self.assertIn('outro lado',reply)

    def test_after_approach_never_crosses_if_opening_is_not_currently_confirmed(self):
        from unittest.mock import patch
        for next_view in ([{'id':'door-1','state':'opening_uncertain'}], [],
                          [{'id':'door-1','state':'closed_hypothesis'}]):
            with self.subTest(next_view=next_view):
                agent,state,snapshot,nav=self.fixture()
                agent.ros_node.mapping.detection_preview={}
                with patch('backend.agent.context.current_door_observations',side_effect=[
                        [{'id':'door-1','state':'open_measured'}],next_view]):
                    state['deadline']=0.
                    reply=agent.node_cross_door(state)['execution_result']
                self.assertEqual(nav.send_nav2_goal.call_count,1,reply)
                self.assertIn('porta',reply.lower())

    def test_fresh_camera_with_delayed_batente_confirmation_is_rechecked(self):
        from unittest.mock import patch
        agent,state,_,nav=self.fixture()
        confirmed=[{'id':'door-1','state':'open_measured'}]
        with patch('backend.agent.context.current_door_observations',
                   side_effect=[confirmed,[],confirmed,confirmed]):
            reply=agent.node_cross_door(state)['execution_result']
        self.assertEqual(nav.send_nav2_goal.call_count,2,reply)

    def test_brief_camera_delay_after_approach_waits_for_fresh_sensor_before_crossing(self):
        agent,state,snapshot,nav=self.fixture()
        stale=copy.deepcopy(snapshot);stale['sensor_age_s']=5.65
        agent.ros_node.mapping.snapshot.side_effect=[snapshot,stale,snapshot,snapshot,snapshot]
        reply=agent.node_cross_door(state)['execution_result']
        self.assertEqual(nav.send_nav2_goal.call_count,2,reply)
        self.assertIn('outro lado',reply)

    def test_stop_during_sensor_wait_never_sends_crossing_goal(self):
        from unittest.mock import patch
        agent,state,snapshot,nav=self.fixture()
        stale=copy.deepcopy(snapshot);stale['sensor_age_s']=5.65
        agent.ros_node.mapping.snapshot.side_effect=[snapshot,stale]
        def stopped(_):
            agent.ros_node.stop_requested=True
        with patch('backend.agent.graph.time.sleep',side_effect=stopped):
            reply=agent.node_cross_door(state)['execution_result']
        self.assertEqual(nav.send_nav2_goal.call_count,1,reply)
        self.assertIn('parada',reply.lower())

    def test_flipped_equivalent_portal_normal_does_not_reverse_or_abort_mission(self):
        agent,state,snapshot,nav=self.fixture()
        portal=snapshot['semantic_memory']['portals'][0]
        def arrive(x,y,yaw,**kwargs):
            if nav.send_nav2_goal.call_count==1:
                # A plane's normal can be represented with the opposite sign.
                portal['yaw']+=np.pi
            return True,'accepted'
        nav.send_nav2_goal.side_effect=arrive
        reply=agent.node_cross_door(state)['execution_result']
        self.assertEqual(nav.send_nav2_goal.call_count,2,reply)
        self.assertGreater(nav.send_nav2_goal.call_args_list[-1].args[0],0.)

    def test_rotated_portal_normal_requires_a_new_reference(self):
        agent,state,snapshot,nav=self.fixture()
        portal=snapshot['semantic_memory']['portals'][0]
        def arrive(*args,**kwargs):
            portal['yaw']+=np.pi/2
            return True,'accepted'
        nav.send_nav2_goal.side_effect=arrive
        result=agent.node_cross_door(state)['execution_result']
        self.assertEqual(nav.send_nav2_goal.call_count,1,result)
        self.assertIn('orientação',result)

    def test_approach_must_not_reverse_crossing_if_pose_jumps_across_portal(self):
        agent,state,snapshot,nav=self.fixture()
        def arrive_on_other_side(*args,**kwargs):
            snapshot['semantic_memory']['last_visit_pose']=[.5,0.,0.]
            return True,'accepted'
        nav.send_nav2_goal.side_effect=arrive_on_other_side
        result=agent.node_cross_door(state)['execution_result']
        self.assertEqual(nav.send_nav2_goal.call_count,1,result)
        self.assertIn('lado',result)

    def test_offcentre_passage_aligns_before_sending_the_exit_goal(self):
        agent,state,snapshot,nav=self.fixture()
        portal=snapshot['semantic_memory']['portals'][0]
        portal['width_m']=1.8
        # A protrusion blocks the nominal line, with enough remaining width for
        # the production 12cm margin on a parallel corridor.
        nav.grid[94:97,99:102]=100
        def arrive(x,y,yaw,**kwargs):
            snapshot['semantic_memory']['last_visit_pose']=[x,y,yaw]
            return True,'accepted'
        nav.send_nav2_goal.side_effect=arrive
        result=agent.node_cross_door(state)
        self.assertEqual(nav.send_nav2_goal.call_count,3,result)
        entry=nav.send_nav2_goal.call_args_list[1].args
        exit=nav.send_nav2_goal.call_args_list[2].args
        import math
        tangent=np.array([-math.sin(portal['yaw']),math.cos(portal['yaw'])])
        self.assertAlmostEqual(float(np.dot(np.array(exit[:2])-np.array(entry[:2]),tangent)),0.,places=5)
        self.assertAlmostEqual(entry[2],exit[2])

    def test_measured_pose_closer_than_standoff_does_not_require_backtracking(self):
        agent, state, snapshot, nav = self.fixture()
        snapshot['semantic_memory']['portals'][0]['width_m'] = 1.8
        nav.grid = np.zeros((200, 200), dtype=np.int8)
        nav.meta = {'origin': [-5., -5.], 'resolution': .05}
        # A new map at arrival has less coverage behind the measured chair,
        # and a protrusion at the door requires a lateral alignment.
        measured_approach_x = -1.25

        def arrive(x, y, yaw, **kwargs):
            memory = snapshot['semantic_memory']
            if nav.send_nav2_goal.call_count == 1:
                nav.grid[:, :67] = -1
                nav.grid[90:95, 99:102] = 100
                x = measured_approach_x
            memory['last_visit_pose'] = [x, y, yaw]
            if x > 0:
                memory['crossing_events'].append({'portal_id': 'door-1', 'event_id': 'arrival'})
            return True, 'accepted'

        nav.send_nav2_goal.side_effect = arrive
        result = agent.node_cross_door(state)['execution_result']
        self.assertIn('transição de ambiente registrada', result)
        approach, alignment, exit_goal = [call.args for call in nav.send_nav2_goal.call_args_list]
        self.assertLess(approach[0], measured_approach_x)
        self.assertAlmostEqual(alignment[0], measured_approach_x)
        self.assertNotAlmostEqual(alignment[1], 0.)
        self.assertAlmostEqual(exit_goal[1], alignment[1])

    def test_uncertain_selected_jamb_is_targeted_and_failed_queue_is_not_reported_as_requested(self):
        from unittest.mock import patch
        agent,state,snapshot,nav=self.fixture()
        mapping=agent.ros_node.mapping;mapping.detection_preview={}
        observation={'id':'door-1','state':'opening_uncertain'}
        with patch('backend.agent.context.current_door_observations',return_value=[observation]):
            for accepted in (True,False):
                mapping.request_event.return_value=accepted
                reply=agent.node_cross_door(state)['execution_result']
                self.assertEqual('Solicitei uma análise focada' in reply,accepted)
                self.assertEqual('Não consegui enfileirar' in reply,not accepted)
                self.assertEqual(mapping.request_event.call_args.kwargs['target_id'],'door-1')
        nav.send_nav2_goal.assert_not_called()

    def test_small_scan_shadow_selects_more_distant_observation_without_ignoring_unknown(self):
        agent,state,snapshot,nav=self.fixture()
        nav.grid[100,95]=-1
        reply=agent.node_cross_door(state)['execution_result']
        self.assertEqual(nav.send_nav2_goal.call_count,1,reply)
        self.assertLess(nav.send_nav2_goal.call_args.args[0],-1.4)
        self.assertGreaterEqual(nav.send_nav2_goal.call_args.args[0],-2.4)
        self.assertIn('falta espaço livre observado',reply)

    def test_unknown_cells_farther_in_room_do_not_prevent_safe_known_crossing(self):
        agent,state,snapshot,nav=self.fixture()
        nav.grid[:,117:]=-1  # enough whole-chair exit including 12cm padding
        reply=agent.node_cross_door(state)['execution_result']
        self.assertEqual(nav.send_nav2_goal.call_count,2,reply)
        self.assertGreater(nav.send_nav2_goal.call_args.args[0],.37)
        self.assertLess(nav.send_nav2_goal.call_args.args[0],.7)
        self.assertIn('percepção ainda não confirmou',reply)

    def test_closed_visual_hypothesis_never_dispatches_or_claims_a_measured_distance_to_glass(self):
        agent,state,snapshot,nav=self.fixture()
        snapshot['frame_id']='map';snapshot['closed_doors']=[{
            'id':'closed-1','age_s':1.,'frame_id':'map','capture_pose':{'x':-2.,'y':0.,'yaw':0.},
            'position':[0.,0.,1.2],'kind':'glass_sliding'}]
        state['action_plan']=RobotAction(action_type='cross_door',target_id='closed-1',explanation='Atravessar porta observada')
        result=agent.node_cross_door(state)['execution_result']
        self.assertIn('parece fechada',result);self.assertIn('Autorizar porta',result)
        nav.send_nav2_goal.assert_not_called()

    def fixture(self,live=True):
        agent = NaraAgentSystem.__new__(NaraAgentSystem)
        agent.exploration = SimpleNamespace(active=False)
        portal = dict(id='door-1', x=0., y=0., yaw=0., width_m=1.2,
                      frame_id='map', tracking_status='confirmed', observation_stamps=[10.])
        snapshot = dict(sensor_age_s=.1, persistence={}, semantic_memory=dict(
            last_visit_pose=[-2., 0., 0.], last_visit_stamp=10., portals=[portal], crossing_events=[]))
        mapping = SimpleNamespace(snapshot=Mock(return_value=snapshot), request_event=Mock())
        if live:
            # Executor tests model an independent current opening verdict.
            # This does not claim the RGB-D detector supplies such evidence.
            from unittest.mock import patch
            mapping.detection_preview={}
            def current_observations(_mapping,current):
                from backend.agent.context import visible_closed_doors
                return ([{'id':p['id'],'state':'open_measured'} for p in current.get('semantic_memory',{}).get('portals',[])]
                        +visible_closed_doors(current))
            patcher=patch('backend.agent.context.current_door_observations',side_effect=current_observations)
            patcher.start();self.addCleanup(patcher.stop)
        nav = SimpleNamespace(active=False, frame='map', lock=threading.RLock(),
            grid=np.zeros((200, 200)), meta={'origin': [-10., -10.], 'resolution': .1},
            send_nav2_goal=Mock(return_value=(True, 'accepted')), cancel=Mock(),
            snapshot=Mock(return_value={'status': 'succeeded'}))
        agent.ros_node = SimpleNamespace(mapping=mapping, navigation=nav, stop_requested=False, motion_epoch=4)
        state = dict(action_plan=RobotAction(action_type='cross_door', target_id='door-1', explanation='Atravessar a porta observada.'), motion_epoch=4)
        return agent, state, snapshot, nav

    def test_arrival_does_not_invent_room_transition(self):
        agent, state, _, nav = self.fixture()
        reply = agent.node_cross_door(state)['execution_result']
        self.assertIn('percepção ainda não confirmou', reply)
        self.assertEqual(nav.send_nav2_goal.call_count, 2)
        self.assertAlmostEqual(nav.send_nav2_goal.call_args_list[0].args[0], -1.4)
        self.assertAlmostEqual(nav.send_nav2_goal.call_args_list[1].args[0], 1.4)
        self.assertTrue(nav.send_nav2_goal.call_args_list[-1].kwargs['behavior_tree'].endswith('door_crossing.xml'))
        for call in nav.send_nav2_goal.call_args_list:
            self.assertEqual(call.kwargs['expected_epoch'],4)

    def test_exit_search_does_not_hold_the_navigation_lock(self):
        from unittest.mock import patch
        from backend.agent.door_crossing import choose_observed_exit
        agent,state,_,nav=self.fixture()

        def calculate(*args,**kwargs):
            self.assertFalse(nav.lock._is_owned())
            return choose_observed_exit(*args,**kwargs)

        with patch('backend.agent.door_crossing.choose_observed_exit',side_effect=calculate):
            agent.node_cross_door(state)
        self.assertEqual(nav.send_nav2_goal.call_count,2)

    def test_dedicated_door_checker_avoids_runtime_parameter_calls(self):
        from unittest.mock import patch
        agent, state, _, nav = self.fixture()
        nav.ensure_door_precision = Mock(return_value=(False,'Nav2 não confirmou a precisão da travessia'))
        nav.restore_door_precision = Mock(return_value=(True,'restored'))
        with patch.dict('os.environ',{'NARA_PRECONFIGURED_DOOR_CHECKER':'1'}):
            reply = agent.node_cross_door(state)['execution_result']
        nav.ensure_door_precision.assert_not_called()
        nav.restore_door_precision.assert_not_called()
        self.assertEqual(nav.send_nav2_goal.call_count,2,reply)
        self.assertTrue(nav.send_nav2_goal.call_args_list[0].kwargs['behavior_tree'].endswith('/door_crossing.xml'))
        precise=Path(nav.send_nav2_goal.call_args_list[1].kwargs['behavior_tree'])
        import xml.etree.ElementTree as ET
        self.assertEqual(ET.parse(precise).find('.//FollowPath').get('goal_checker_id'),'door_goal_checker')

    def test_only_new_event_for_selected_portal_confirms_crossing(self):
        for portal_id, expected in [('door-1', True), ('another-door', False)]:
            with self.subTest(portal_id=portal_id):
                agent, state, before, _ = self.fixture()
                before['semantic_memory']['crossing_events'] = [{'event_id': 'old', 'portal_id': 'door-1'}]
                after = copy.deepcopy(before)
                after['semantic_memory']['crossing_events'].append({'event_id': 'new', 'portal_id': portal_id})
                # Observation/align/cross stages precede the actual arrival.
                agent.ros_node.mapping.snapshot.side_effect = [before, before, before, after]
                reply = agent.node_cross_door(state)['execution_result']
                self.assertEqual('transição de ambiente registrada' in reply, expected)

    def test_stale_visual_observation_requests_new_capture_without_motion(self):
        agent, state, snapshot, nav = self.fixture()
        snapshot['sensor_age_s'] = 10.
        agent.node_cross_door(state)
        nav.send_nav2_goal.assert_not_called()
        agent.ros_node.mapping.request_event.assert_called_once()

    def test_robot_moved_while_model_was_interpreting_does_not_dispatch(self):
        from backend.agent.context import scene_identity
        agent,state,snapshot,nav=self.fixture()
        state['reference_scene']=copy.deepcopy(scene_identity(agent.ros_node,snapshot))
        snapshot['semantic_memory']['last_visit_pose'][2]=1.
        reply=agent.node_cross_door(state)['execution_result']
        self.assertIn('posição mudou',reply)
        nav.send_nav2_goal.assert_not_called()

    def test_relocalization_width_and_unknown_space_veto_dispatch(self):
        for condition in ('localization', 'narrow', 'unknown'):
            with self.subTest(condition=condition):
                agent, state, snapshot, nav = self.fixture()
                if condition == 'localization':
                    snapshot['persistence']['localization'] = 'awaiting_slam_relocalization'
                elif condition == 'narrow':
                    snapshot['semantic_memory']['portals'][0]['width_m'] = .8
                else:
                    nav.grid[:] = -1
                agent.node_cross_door(state)
                nav.send_nav2_goal.assert_not_called()

    def test_stop_during_approach_cancels_without_second_goal(self):
        agent, state, _, nav = self.fixture()
        def begin_goal(*args, **kwargs):
            nav.active = True
            agent.ros_node.stop_requested = True
            agent.ros_node.motion_epoch = 5
            return True, 'accepted'
        nav.send_nav2_goal.side_effect = begin_goal
        reply = agent.node_cross_door(state)['execution_result']
        self.assertIn('cancelada', reply)
        nav.send_nav2_goal.assert_called_once()
        nav.cancel.assert_called_once()

    def test_failed_approach_does_not_dispatch_exit_or_claim_crossing(self):
        agent, state, _, nav = self.fixture()
        nav.snapshot.return_value = {'status': 'aborted', 'detail': 'blocked'}
        reply = agent.node_cross_door(state)['execution_result']
        self.assertIn('não concluiu', reply)
        nav.send_nav2_goal.assert_called_once()
        nav.cancel.assert_called_once()
