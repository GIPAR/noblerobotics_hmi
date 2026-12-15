"""Deterministic tests for Active Frontal Approach-to-Inspect & Real-Sensor Open Confirmation.

Zero simulation cheating: all real-sensor tests run with
NARA_SIM_OPAQUE_DEPTH_APERTURES=0 (disabled) and validate genuine physical
constraints (RGB-D aperture, 2D LiDAR pass-through, local Qwen VLM frontal
classification, SLAM/costmap footprint clearance, and strict fail-closed safety).
"""
import copy
import json
import math
import os
import sys
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'nara-sim/src/smartwheelchair/scripts'))

from backend.agent.context import (
    confirm_real_sensor_opening,
    current_door_observations,
    current_selected_portal_aperture,
    observed_context,
    scene_identity,
)
from backend.agent.conversation import ConversationMemory
from backend.agent.door_crossing import (
    compute_frontal_inspection_pose,
    door_viewing_geometry,
    lidar_doorway_pass_through,
    match_door_by_geometry,
    needs_frontal_inspection,
    path_stays_on_side,
)
from backend.agent.door_detail import inspect_door_region, inspect_local_door_region
from backend.agent.graph import NaraAgentSystem
from backend.agent.state import RobotAction
from backend.agent.visual_observation import VisualDoorRegion, VisualFrontalDoorRegion
from nara_navigation import footprint_clearance
from nara_perception_events import PerceptionEvents
from nara_safety import FOOTPRINT, SAFETY_MARGIN


def _make_frontal_rgbd_packet(portal, robot_pose, *, interior_depth_m=4.5, blocked_depth_m=None, stamp_s=20.0, now=100.0):
    """Build a physically consistent calibrated RGB-D packet facing portal from robot_pose.

    Paints real 3D depth on the two vertical jambs from portal['frame_outline_3d']
    so project_measured_doors, portal_jambs_match_depth, and inspect_aperture all
    run genuine calibrated stereo-depth geometry without mocks.
    """
    rx, ry, ryaw = robot_pose
    c, s = math.cos(ryaw), math.sin(ryaw)
    # Optical frame: +Z forward (robot +X), +X right (robot -Y), +Y down (robot -Z).
    transform = np.array([
        [s, 0.0, c, rx],
        [-c, 0.0, s, ry],
        [0.0, -1.0, 0.0, 0.95],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=float)
    k = np.array([[180.0, 0.0, 160.0], [0.0, 180.0, 120.0], [0.0, 0.0, 1.0]], dtype=float)
    rgb = np.zeros((240, 320, 3), dtype=np.uint8)
    depth = np.full((240, 320), blocked_depth_m if blocked_depth_m is not None else interior_depth_m, dtype=np.float32)
    outline = portal.get('frame_outline_3d')
    if outline is not None:
        pts = np.asarray(outline, dtype=float)
        inv = np.linalg.inv(transform)
        cam = (np.column_stack((pts, np.ones(len(pts)))) @ inv.T)[:, :3]
        for bottom, top in ((cam[0], cam[1]), (cam[3], cam[2])):
            if bottom[2] <= 0.25 or top[2] <= 0.25:
                continue
            uv_b = (bottom @ k.T)
            u_col = int(round(uv_b[0] / uv_b[2]))
            jamb_z = float(0.5 * (bottom[2] + top[2]))
            lo = max(0, u_col - 3)
            hi = min(320, u_col + 4)
            if lo < hi:
                depth[:, lo:hi] = jamb_z
    return (rgb, depth, k, transform, stamp_s, now)


def _make_lidar_rays(*, origin=(0.2, 0.0), range_m=4.0, hit=False, n_rays=25, half_angle=0.6):
    """Build front 2D LiDAR rays in robot_footprint frame."""
    angles = np.linspace(-half_angle, half_angle, n_rays)
    ox, oy = origin
    ends = [[ox + range_m * math.cos(a), oy + range_m * math.sin(a)] for a in angles]
    hits = [bool(hit)] * n_rays
    return {'origin': [ox, oy], 'ends': ends, 'hits': hits}


def _oblique_corridor_fixture(*, door_x=11.76, door_y=-1.79, door_yaw=math.pi / 2,
                              robot_pose=(7.33, 0.0, 0.0), door_id='jamb-0ec1b3727c25',
                              confirmed_initially=False):
    """Replay the real oblique corridor geometry (robot at 4.8-6.7 m oblique to side door)."""
    now = 100.0
    # 20 m x 12 m known-free map covering corridor y in [-1.7, +2.0] and room y in [-6.0, -1.79].
    grid = np.zeros((240, 400), dtype=np.int8)
    meta = {'origin': [0.0, -6.0], 'resolution': 0.05}

    jamb_outline = [
        [door_x - 0.9, door_y, 0.0],
        [door_x - 0.9, door_y, 2.1],
        [door_x + 0.9, door_y, 2.1],
        [door_x + 0.9, door_y, 0.0],
    ]
    door_entry = {
        'id': door_id,
        'x': door_x,
        'y': door_y,
        'yaw': door_yaw,
        'width_m': 1.8 if confirmed_initially else None,
        'frame_span_m': 1.85,
        'frame_id': 'map',
        'frame_outline_3d': jamb_outline,
        'bbox': [0.61, 0.35, 0.67, 0.65],
        'source': 'opencv_rgbd_edges',
        'frame_geometry_status': 'jamb_depth_measured',
        'state': 'opening_uncertain',
        'tracking_status': 'confirmed' if confirmed_initially else 'candidate',
    }
    preview = {
        'received_at': now,
        'capture_pose': list(robot_pose),
        'doors': [door_entry] if confirmed_initially else [],
        'door_candidates': [] if confirmed_initially else [door_entry],
    }
    snapshot = {
        'frame_id': 'map',
        'sensor_age_s': 0.1,
        'last_visit_pose_received_monotonic_s': now,
        'persistence': {'map_id': 'corridor-lab', 'localization': 'slam_live'},
        'semantic_memory': {
            'last_visit_pose': list(robot_pose),
            'last_visit_stamp': 20.0,
            'portals': [door_entry] if confirmed_initially else [],
            'crossing_events': [],
        },
        'closed_doors': [],
    }
    mapping = SimpleNamespace(
        lock=threading.RLock(),
        detection_preview=preview,
        detection_frames=[preview],
        fixed_frame='map',
        suspended=False,
        generation=1,
        store=SimpleNamespace(manifest={'map_id': 'corridor-lab'}),
        memory=SimpleNamespace(lock=threading.RLock(), latest_pose=list(robot_pose)),
        packet=None,
        frontal_door_verdicts={},
        snapshot=Mock(side_effect=lambda limit=1: snapshot),
        request_event=Mock(return_value=True),
        request_door_inspection=Mock(return_value=True),
    )

    nav = SimpleNamespace(
        active=False,
        frame='map',
        token=10,
        status='idle',
        events=[],
        lock=threading.RLock(),
        grid=grid,
        meta=meta,
        version=1,
        path_cost=Mock(return_value=(4.6, 'ok')),
        costmap_snapshot=Mock(return_value=None),
        local_costmap_snapshot=Mock(return_value=None),
        cancel=Mock(),
    )

    def _send_goal(x, y, yaw, **kwargs):
        nav.token += 1
        nav.active = True
        nav.status = 'navigating'
        return True, 'accepted'

    def _cancel(*args, **kwargs):
        nav.active = False
        nav.status = 'canceled'

    nav.send_nav2_goal = Mock(side_effect=_send_goal)
    nav.cancel = Mock(side_effect=_cancel)
    nav.snapshot = Mock(side_effect=lambda: {
        'active': nav.active,
        'token': nav.token,
        'status': nav.status,
        'events': list(nav.events),
    })

    node = SimpleNamespace(
        lock=threading.RLock(),
        mapping=mapping,
        navigation=nav,
        stop_requested=False,
        motion_epoch=7,
        current_linear_speed=0.0,
        current_angular_speed=0.0,
        odom_received=now,
        last_scan_time=now,
        frontal_distance=3.0,
        scan_times={'front': now},
        safety_rays={'front': _make_lidar_rays(range_m=4.0, hit=False)},
        obstacle_points={'front': []},
        last_decision={},
        stop_robot=Mock(),
    )
    mapping.node = node

    agent = NaraAgentSystem.__new__(NaraAgentSystem)
    agent.text_model_name = 'qwen2.5:3b'
    agent.vision_model_name = 'qwen3.5:2b'
    agent.ollama_base_url = 'http://localhost:11434'
    agent.ros_node = node
    agent.exploration = SimpleNamespace(active=False, stop=Mock())
    agent.conversations = ConversationMemory()
    agent.pending_navigation = {}
    agent.pending_routes = {}
    agent.pending_door_inspection = None
    agent._door_inspection_notices = {}
    agent._door_inspection_attempts = {}
    agent._door_inspection_lock = threading.Lock()
    state = {
        'conversation_id': 'alice-session',
        'motion_epoch': 7,
        'action_plan': RobotAction(action_type='cross_door', target_id=door_id, explanation='Atravessar'),
    }
    return agent, state, snapshot, preview, nav, mapping, node, now


class ActiveDoorInspectionTests(unittest.TestCase):
    def test_oblique_open_doorway_approaches_frontal_standoff_auto_confirms_and_auto_crosses_without_sim_cheat(self):
        agent, state, snapshot, preview, nav, mapping, node, now = _oblique_corridor_fixture()

        with (
            patch.dict(os.environ, {'NARA_SIM_OPAQUE_DEPTH_APERTURES': '0'}),
            patch('backend.agent.graph.time.monotonic', return_value=now),
            patch('backend.agent.context.time.monotonic', return_value=now),
        ):
            # 1) Oblique 4.78 m / 69.6° doorway -> dispatches safe frontal standoff instead of freezing!
            reply = agent.node_cross_door(state)['execution_result']
            self.assertEqual(
                reply,
                'Vou me aproximar de frente para a porta para confirmar com a câmera e o LiDAR '
                'se a passagem está livre antes de atravessar.',
            )
            nav.path_cost.assert_called()
            nav.send_nav2_goal.assert_called_once()
            sx, sy, syaw = nav.send_nav2_goal.call_args.args[:3]

            # Standoff MUST be 1.35-1.65 m strictly on robot's corridor side (y > -1.79), facing straight (-pi/2 ±10°).
            standoff_n = sy - (-1.79)
            self.assertGreaterEqual(standoff_n, 1.35 - 1e-6)
            self.assertLessEqual(standoff_n, 1.65 + 1e-6)
            yaw_err_deg = abs(math.degrees(math.remainder(syaw - (-math.pi / 2), math.tau)))
            self.assertLessEqual(yaw_err_deg, 10.1)

            self.assertIsNotNone(agent.pending_door_inspection)
            self.assertEqual(agent.pending_door_inspection['stage'], 'approaching_standoff')
            self.assertEqual(agent.pending_door_inspection['door_id'], 'jamb-0ec1b3727c25')
            self.assertEqual(agent.pending_door_inspection['conversation_id'], 'alice-session')
            self.assertEqual(observed_context(node)['active_mission']['kind'], 'door_inspection')

            # While moving to standoff, polling emits no premature event.
            self.assertEqual(agent.assistance_events('alice-session'), [])
            self.assertEqual(agent.assistance_events('bob-other'), [])

            # 2) Robot arrives at frontal standoff & settles; provisional jamb upgrades to confirmed portal-1!
            standoff_pose = [sx, sy, syaw]
            nav.active = False
            nav.status = 'succeeded'
            nav.events = [{'event': 'EVENT_NAVIGATION_RESULT', 'token': nav.token, 'received_monotonic_s': now - 0.1}]
            snapshot['semantic_memory']['last_visit_pose'] = standoff_pose
            snapshot['last_visit_pose_received_monotonic_s'] = now
            mapping.memory.latest_pose = standoff_pose
            confirmed_portal = {
                'id': 'portal-1',
                'x': 11.76,
                'y': -1.79,
                'yaw': math.pi / 2,
                'width_m': 1.8,
                'frame_id': 'map',
                'tracking_status': 'confirmed',
                'observation_stamps': [20.0],
                'frame_outline_3d': preview['door_candidates'][0]['frame_outline_3d'],
                'bbox': [0.25, 0.15, 0.75, 0.85],
                'source': 'opencv_rgbd_edges',
                'state': 'unknown',
            }
            snapshot['semantic_memory']['portals'] = [confirmed_portal]
            preview['capture_pose'] = standoff_pose
            preview['doors'] = [confirmed_portal]
            preview['door_candidates'] = []
            mapping.packet = _make_frontal_rgbd_packet(confirmed_portal, standoff_pose, interior_depth_m=4.5, now=now)

            # First poll after arrival: automatically calls request_door_inspection('portal-1')!
            events_waiting = agent.assistance_events('alice-session')
            self.assertEqual(events_waiting, [])
            mapping.request_door_inspection.assert_called_once_with('portal-1')
            self.assertEqual(agent.pending_door_inspection['stage'], 'inspecting_frontal')
            self.assertEqual(nav.send_nav2_goal.call_count, 1)  # Still waiting for VLM confirmation!

            # 3) Local VLM completes close frontal classification -> open_passage (NO sim flag!).
            mapping.frontal_door_verdicts['portal-1'] = {
                'portal_id': 'portal-1',
                'frame_id': 'map',
                'map_id': 'corridor-lab',
                'generation': 1,
                'received_at': now,
                'distance_m': standoff_n,
                'incidence_deg': 2.0,
                'candidate': 'door',
                'state': 'open',
                'kind': 'unknown',
                'passage_class': 'open_passage',
                'floor_continues_unbroken': True,
                'glass_cues_visible': False,
                'interior_clearly_visible': True,
                'handle_bbox': None,
            }

            # Verify current_door_observations confirms open_measured with NARA_SIM_OPAQUE_DEPTH_APERTURES=0!
            obs_after = current_door_observations(mapping, snapshot)
            self.assertEqual(obs_after[0]['state'], 'open_measured')
            self.assertTrue(obs_after[0]['opening_confirmed'])
            self.assertEqual(obs_after[0]['aperture_source'], 'frontal_rgbd_lidar_vlm')

            # Next poll: AUTOMATICALLY dispatches crossing & emits door_inspection_confirmed_crossing!
            events_cross = agent.assistance_events('alice-session')
            self.assertEqual(len(events_cross), 1)
            self.assertEqual(events_cross[0]['stage'], 'door_inspection_confirmed_crossing')
            self.assertEqual(
                events_cross[0]['text'],
                'Passagem confirmada livre pelos sensores; iniciando a travessia agora.',
            )
            self.assertEqual(agent.assistance_events('bob-other'), [])
            self.assertEqual(nav.send_nav2_goal.call_count, 2)
            # Crossing goal MUST be strictly on the room side (y < -1.79 - 0.37).
            cx, cy, _ = nav.send_nav2_goal.call_args.args[:3]
            self.assertLess(cy, -1.79 - 0.37)

            # 4) Crossing finishes -> emits door_crossed and clears pending_door_inspection.
            nav.active = False
            nav.status = 'succeeded'
            snapshot['semantic_memory']['last_visit_pose'] = [cx, cy, -math.pi / 2]
            snapshot['semantic_memory']['crossing_events'].append({'portal_id': 'portal-1', 'event_id': 'cross-1'})
            events_done = agent.assistance_events('alice-session')
            self.assertEqual(len(events_done), 1)
            self.assertEqual(events_done[0]['stage'], 'door_crossed')
            self.assertIsNone(agent.pending_door_inspection)
            self.assertIsNone(node.door_inspection_mission)

    def test_closed_glass_doorway_stops_safely_before_threshold_and_offers_help_handle_and_password(self):
        agent, state, snapshot, preview, nav, mapping, node, now = _oblique_corridor_fixture(
            door_x=11.76, door_y=1.79, door_yaw=-math.pi / 2, door_id='jamb-glass-left',
        )

        with (
            patch.dict(os.environ, {'NARA_SIM_OPAQUE_DEPTH_APERTURES': '0'}),
            patch('backend.agent.graph.time.monotonic', return_value=now),
            patch('backend.agent.context.time.monotonic', return_value=now),
        ):
            reply = agent.node_cross_door(state)['execution_result']
            self.assertIn('aproximar de frente', reply)
            self.assertEqual(nav.send_nav2_goal.call_count, 1)
            sx, sy, syaw = nav.send_nav2_goal.call_args.args[:3]
            # Strictly on corridor side (y < 1.79 by 1.35..1.65 m).
            self.assertGreaterEqual(1.79 - sy, 1.35 - 1e-6)
            self.assertLessEqual(1.79 - sy, 1.65 + 1e-6)

            # Arrive at frontal standoff facing transparent glass door:
            # EVEN IF depth AND 2D LiDAR pass straight through transparent glass, VLM says closed_glass!
            standoff_pose = [sx, sy, syaw]
            nav.active = False
            nav.status = 'succeeded'
            snapshot['semantic_memory']['last_visit_pose'] = standoff_pose
            mapping.memory.latest_pose = standoff_pose
            portal_glass = {
                'id': 'portal-glass',
                'x': 11.76,
                'y': 1.79,
                'yaw': -math.pi / 2,
                'width_m': 1.8,
                'frame_id': 'map',
                'tracking_status': 'confirmed',
                'observation_stamps': [20.0],
                'frame_outline_3d': preview['door_candidates'][0]['frame_outline_3d'],
                'bbox': [0.25, 0.15, 0.75, 0.85],
                'source': 'opencv_rgbd_edges',
                'state': 'unknown',
            }
            snapshot['semantic_memory']['portals'] = [portal_glass]
            preview['capture_pose'] = standoff_pose
            preview['doors'] = [portal_glass]
            preview['door_candidates'] = []
            mapping.packet = _make_frontal_rgbd_packet(portal_glass, standoff_pose, interior_depth_m=4.5, now=now)

            def _produce_glass_verdict(door_id):
                mapping.frontal_door_verdicts[door_id] = {
                    'portal_id': door_id,
                    'frame_id': 'map',
                    'map_id': 'corridor-lab',
                    'generation': 1,
                    'received_at': now,
                    'distance_m': 1.5,
                    'incidence_deg': 1.0,
                    'candidate': 'door',
                    'state': 'closed',
                    'kind': 'glass_sliding',
                    'passage_class': 'closed_glass',
                    'floor_continues_unbroken': False,
                    'glass_cues_visible': True,
                    'interior_clearly_visible': True,
                    'handle_bbox': [0.45, 0.4, 0.50, 0.6],
                }
                return True

            mapping.request_door_inspection.side_effect = _produce_glass_verdict

            events = agent.assistance_events('alice-session')
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0]['stage'], 'door_inspection_blocked')
            self.assertIn('vidro', events[0]['text'].lower())
            self.assertIn('Autorizar porta', events[0]['text'])
            self.assertIn('auxílio', events[0]['text'])
            self.assertIn('puxador', events[0]['text'])
            # ZERO crossing goal dispatched — stopped safely BEFORE threshold!
            self.assertEqual(nav.send_nav2_goal.call_count, 1)
            self.assertIsNone(agent.pending_door_inspection)
            # Manual door assistance dialogue MUST be armed immediately at the frontal pose.
            armed = agent.manual_door_dialogues.context('alice-session', scene_identity(node, snapshot), nav.snapshot())
            self.assertIsNotNone(armed)
            self.assertFalse(armed['invalidated'])
            self.assertEqual(armed['stage'], 'choice')
            self.assertEqual(armed['kind'], 'glass_sliding')

    def test_lidar_barrier_and_uncertain_vlm_always_fail_closed_even_if_depth_clear(self):
        for fault in ('lidar_barrier', 'vlm_uncertain', 'rgbd_blocking_surface'):
            with self.subTest(fault=fault):
                agent, state, snapshot, preview, nav, mapping, node, now = _oblique_corridor_fixture()
                with (
                    patch.dict(os.environ, {'NARA_SIM_OPAQUE_DEPTH_APERTURES': '0'}),
                    patch('backend.agent.graph.time.monotonic', return_value=now),
                    patch('backend.agent.context.time.monotonic', return_value=now),
                ):
                    agent.node_cross_door(state)
                    sx, sy, syaw = nav.send_nav2_goal.call_args.args[:3]
                    standoff_pose = [sx, sy, syaw]
                    nav.active = False
                    nav.status = 'succeeded'
                    snapshot['semantic_memory']['last_visit_pose'] = standoff_pose
                    mapping.memory.latest_pose = standoff_pose
                    portal = {
                        'id': 'portal-1',
                        'x': 11.76,
                        'y': -1.79,
                        'yaw': math.pi / 2,
                        'width_m': 1.8,
                        'frame_id': 'map',
                        'tracking_status': 'confirmed',
                        'observation_stamps': [20.0],
                        'frame_outline_3d': preview['door_candidates'][0]['frame_outline_3d'],
                        'bbox': [0.25, 0.15, 0.75, 0.85],
                        'source': 'opencv_rgbd_edges',
                        'state': 'unknown',
                    }
                    snapshot['semantic_memory']['portals'] = [portal]
                    preview['capture_pose'] = standoff_pose
                    preview['doors'] = [portal]
                    preview['door_candidates'] = []
                    if fault == 'rgbd_blocking_surface':
                        mapping.packet = _make_frontal_rgbd_packet(portal, standoff_pose, blocked_depth_m=1.5, now=now)
                    else:
                        mapping.packet = _make_frontal_rgbd_packet(portal, standoff_pose, interior_depth_m=4.5, now=now)

                    if fault == 'lidar_barrier':
                        # LiDAR hits a barrier right at doorway plane (1.5 m ahead of standoff)!
                        node.safety_rays['front'] = _make_lidar_rays(origin=(0.0, 0.0), range_m=1.5, hit=True)
                        # Even if VLM mistakenly claimed open_passage, LiDAR barrier MUST veto!
                        mapping.frontal_door_verdicts['portal-1'] = {
                            'portal_id': 'portal-1', 'frame_id': 'map', 'map_id': 'corridor-lab',
                            'generation': 1, 'received_at': now, 'candidate': 'door', 'state': 'open',
                            'passage_class': 'open_passage', 'glass_cues_visible': False,
                            'floor_continues_unbroken': True, 'interior_clearly_visible': True,
                        }
                    elif fault == 'vlm_uncertain':
                        mapping.frontal_door_verdicts['portal-1'] = {
                            'portal_id': 'portal-1', 'frame_id': 'map', 'map_id': 'corridor-lab',
                            'generation': 1, 'received_at': now, 'candidate': 'door', 'state': 'unknown',
                            'passage_class': 'uncertain', 'glass_cues_visible': None,
                        }
                    else:
                        mapping.frontal_door_verdicts['portal-1'] = {
                            'portal_id': 'portal-1', 'frame_id': 'map', 'map_id': 'corridor-lab',
                            'generation': 1, 'received_at': now, 'candidate': 'door', 'state': 'open',
                            'passage_class': 'open_passage', 'glass_cues_visible': False,
                            'floor_continues_unbroken': True, 'interior_clearly_visible': True,
                        }

                    events = agent.assistance_events('alice-session')
                    self.assertEqual(len(events), 1)
                    self.assertEqual(events[0]['stage'], 'door_inspection_blocked')
                    self.assertEqual(nav.send_nav2_goal.call_count, 1)  # NEVER crosses!
                    self.assertIsNone(agent.pending_door_inspection)

    def test_estop_epoch_map_switch_and_user_cancel_immediately_cancel_mid_standoff(self):
        for trigger in ('estop', 'epoch', 'map_switch', 'generation', 'user_cancel'):
            with self.subTest(trigger=trigger):
                agent, state, snapshot, preview, nav, mapping, node, now = _oblique_corridor_fixture()
                with (
                    patch.dict(os.environ, {'NARA_SIM_OPAQUE_DEPTH_APERTURES': '0'}),
                    patch('backend.agent.graph.time.monotonic', return_value=now),
                    patch('backend.agent.context.time.monotonic', return_value=now),
                ):
                    agent.node_cross_door(state)
                    self.assertIsNotNone(agent.pending_door_inspection)
                    self.assertTrue(nav.active)

                    if trigger == 'estop':
                        node.stop_requested = True
                        events = agent.assistance_events('alice-session')
                    elif trigger == 'epoch':
                        node.motion_epoch += 1
                        events = agent.assistance_events('alice-session')
                    elif trigger == 'map_switch':
                        snapshot['persistence']['map_id'] = 'other-map'
                        events = agent.assistance_events('alice-session')
                    elif trigger == 'generation':
                        mapping.generation += 1
                        events = agent.assistance_events('alice-session')
                    else:
                        cancel_resp = Mock()
                        cancel_resp.json.return_value = {
                            'message': {'tool_calls': [{'function': {'name': 'cancel_clarification', 'arguments': {}}}]},
                            'done': True,
                        }
                        with patch('backend.agent.intent.requests.post', return_value=cancel_resp):
                            agent.node_parse_intent({'user_input': 'cancela', 'conversation_id': 'alice-session'})
                        events = agent.assistance_events('alice-session')

                    self.assertIsNone(agent.pending_door_inspection)
                    self.assertIsNone(node.door_inspection_mission)
                    nav.cancel.assert_called_once()
                    self.assertEqual(nav.send_nav2_goal.call_count, 1)
                    self.assertEqual(len(events), 1)
                    self.assertEqual(events[0]['stage'], 'door_inspection_interrupted')

    def test_second_retry_is_never_blacklisted_by_static_dedup_key(self):
        # 1) Real PerceptionEvents with cooldown_s=0: static key would return False on 2nd call!
        clock = [50.0]
        events = PerceptionEvents(clock=lambda: clock[0], cooldown_s=0.0)
        submitted_keys = []

        def _real_submit_request_event(kind, key, *, target_id=None):
            submitted_keys.append(key)
            return events.submit(kind, key, 'region-1', ('payload', target_id))

        agent = NaraAgentSystem.__new__(NaraAgentSystem)
        agent.exploration = SimpleNamespace(active=False)
        snapshot = {
            'frame_id': 'map',
            'sensor_age_s': 0.1,
            'persistence': {'map_id': 'lab'},
            'semantic_memory': {'last_visit_pose': [-2.0, 0.0, 0.0], 'portals': []},
        }
        mapping = SimpleNamespace(
            snapshot=Mock(return_value=snapshot),
            detection_preview={},
            packet=(None, None, None, None, 12.345, 50.0),
            request_event=Mock(side_effect=_real_submit_request_event),
        )
        nav = SimpleNamespace(active=False, send_nav2_goal=Mock())
        agent.ros_node = SimpleNamespace(mapping=mapping, navigation=nav, stop_requested=False, motion_epoch=1)
        state = {
            'action_plan': RobotAction(action_type='cross_door', target_id='jamb-1', explanation='Atravessar'),
            'motion_epoch': 1,
        }
        obs = [{'id': 'jamb-1', 'state': 'opening_uncertain'}]
        with patch('backend.agent.context.current_door_observations', return_value=obs):
            r1 = agent.node_cross_door(state)['execution_result']
            clock[0] = 51.0
            mapping.packet = (None, None, None, None, 13.345, 51.0)
            r2 = agent.node_cross_door(state)['execution_result']
            clock[0] = 52.0
            r3 = agent.node_cross_door(state)['execution_result']

        self.assertIn('Solicitei uma análise focada', r1)
        self.assertIn('Solicitei uma análise focada', r2)
        self.assertIn('Solicitei uma análise focada', r3)
        self.assertEqual(len(set(submitted_keys)), 3, f'Keys must be unique across retries: {submitted_keys}')
        nav.send_nav2_goal.assert_not_called()

        # 2) When mapping.request_door_inspection exists, it is invoked directly on every retry!
        mapping.request_door_inspection = Mock(return_value=True)
        with patch('backend.agent.context.current_door_observations', return_value=obs):
            r4 = agent.node_cross_door(state)['execution_result']
            r5 = agent.node_cross_door(state)['execution_result']
        self.assertIn('Solicitei uma análise focada', r4)
        self.assertIn('Solicitei uma análise focada', r5)
        self.assertEqual(mapping.request_door_inspection.call_count, 2)

    def test_compute_frontal_inspection_pose_strict_side_standoff_angle_clearance_and_equivariance(self):
        grid = np.zeros((400, 400), dtype=np.int8)
        meta = {'origin': [-10.0, -10.0], 'resolution': 0.05}
        base_portal = {'x': 2.0, 'y': -1.0, 'yaw': math.pi / 2, 'width_m': 1.8}
        base_robot = (-2.5, 0.8, 0.0)

        # Verify both sides (+1 and -1) and arbitrary world rotation + translation.
        for side_sign in (1, -1):
            robot = (-2.5, -1.0 + side_sign * 1.8, 0.0)
            pose = compute_frontal_inspection_pose(base_portal, robot, grid, meta)
            self.assertIsNotNone(pose)
            gx, gy, gyaw = pose
            standoff = side_sign * (gy - base_portal['y'])
            self.assertGreaterEqual(standoff, 1.35 - 1e-6)
            self.assertLessEqual(standoff, 1.65 + 1e-6)
            expected_yaw = math.atan2(base_portal['y'] - gy, base_portal['x'] - gx)
            self.assertAlmostEqual(math.remainder(gyaw - expected_yaw, math.tau), 0.0, places=6)
            normal_yaw = math.atan2(-side_sign, 0.0)
            self.assertLessEqual(abs(math.degrees(math.remainder(gyaw - normal_yaw, math.tau))), 10.1)
            self.assertEqual(footprint_clearance(grid, meta['origin'], meta['resolution'], gx, gy, gyaw, padding=SAFETY_MARGIN), 'free')
            # Front bumper + margin must remain strictly before the doorway plane!
            bumper_margin = standoff - (FOOTPRINT[1] + SAFETY_MARGIN)
            self.assertGreater(bumper_margin, 0.20)

        # Unknown map or occupied costmap MUST fail closed (return None).
        self.assertIsNone(compute_frontal_inspection_pose(base_portal, base_robot, np.full_like(grid, -1), meta))
        occupied_cm = (np.full_like(grid, 100), meta)
        self.assertIsNone(compute_frontal_inspection_pose(base_portal, base_robot, grid, meta, costmap=occupied_cm))

        # Rotation/translation equivariance check.
        ref = compute_frontal_inspection_pose(base_portal, base_robot, grid, meta)
        angle = 0.63
        offset = np.array([1.7, -2.3])
        rot = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
        p_xy = rot @ np.array([base_portal['x'], base_portal['y']]) + offset
        r_xy = rot @ np.array([base_robot[0], base_robot[1]]) + offset
        rot_portal = {'x': float(p_xy[0]), 'y': float(p_xy[1]), 'yaw': base_portal['yaw'] + angle, 'width_m': 1.8}
        rot_robot = (float(r_xy[0]), float(r_xy[1]), base_robot[2] + angle)
        got = compute_frontal_inspection_pose(rot_portal, rot_robot, grid, meta)
        self.assertIsNotNone(got)
        expected_xy = rot @ np.array(ref[:2]) + offset
        self.assertTrue(np.allclose(got[:2], expected_xy, atol=0.10))

        # path_stays_on_side accepts same-side path and rejects threshold-crossing detour.
        same_side_path = [(-2.0, 0.8), (0.0, 0.8), (2.0, 0.5)]
        self.assertTrue(path_stays_on_side(same_side_path, base_portal, side=1))
        crossing_detour = [(-2.0, 0.8), (2.0, -1.2), (2.0, 0.5)]
        self.assertFalse(path_stays_on_side(crossing_detour, base_portal, side=1))

        # Viewing geometry & trigger check: close frontal does NOT re-trigger, oblique DOES trigger.
        need_far, g_far = needs_frontal_inspection(base_portal, base_robot)
        self.assertTrue(need_far)
        self.assertGreater(g_far['incidence_deg'], 35.0)
        need_close, _ = needs_frontal_inspection(base_portal, ref, portal_geometry_verified=True)
        self.assertFalse(need_close)

    def test_local_frontal_vlm_schema_and_classifier_distinguish_open_solid_glass_uncertain(self):
        # Tight Pydantic validation catches every contradictory open/glass combination.
        valid_open = {
            'candidate': 'door', 'bbox': [0.1, 0.1, 0.9, 0.9], 'state': 'open', 'kind': 'unknown',
            'passage_class': 'open_passage', 'floor_continues_unbroken': True,
            'glass_cues_visible': False, 'interior_clearly_visible': True,
            'description': 'Vão aberto com piso contínuo e interior visível.',
        }
        self.assertEqual(VisualFrontalDoorRegion.model_validate(valid_open).passage_class, 'open_passage')

        for bad_override in (
            {'glass_cues_visible': True},
            {'floor_continues_unbroken': False},
            {'interior_clearly_visible': False},
            {'kind': 'glass_sliding'},
            {'kind': 'solid'},
            {'handle_bbox': [0.4, 0.4, 0.5, 0.6]},
            {'passage_class': 'closed_glass'},
            {'passage_class': 'closed_solid'},
            {'passage_class': 'uncertain'},
            {'cmd_vel': 0.2},
        ):
            with self.subTest(bad_override=bad_override):
                with self.assertRaises(ValidationError):
                    VisualDoorRegion.model_validate({**valid_open, **bad_override})

        # Valid closed_solid + kind='solid' parses cleanly into VisualFrontalDoorRegion and inspect_local_door_region.
        valid_closed_solid = {
            'candidate': 'door', 'bbox': [0.1, 0.1, 0.9, 0.9], 'state': 'closed', 'kind': 'solid',
            'passage_class': 'closed_solid', 'floor_continues_unbroken': False,
            'glass_cues_visible': False, 'interior_clearly_visible': False,
            'description': 'Porta sólida opaca fechada bloqueando o vão.',
        }
        parsed_solid = VisualFrontalDoorRegion.model_validate(valid_closed_solid)
        self.assertEqual(parsed_solid.passage_class, 'closed_solid')
        self.assertEqual(parsed_solid.kind, 'solid')

        ollama_solid = Mock()
        ollama_solid.json.return_value = {
            'done': True,
            'message': {'content': json.dumps({
                'candidate': 'door', 'bbox': [100, 100, 900, 950], 'handle_bbox': None,
                'state': 'closed', 'kind': 'solid', 'passage_class': 'closed_solid',
                'floor_continues_unbroken': False, 'glass_cues_visible': False,
                'interior_clearly_visible': False, 'description': 'Folha sólida fechada.',
            })},
        }
        with patch('backend.agent.door_detail.requests.post', return_value=ollama_solid):
            out_solid = inspect_local_door_region('ZmFrZQ==', 'qwen3.5:2b')
        self.assertEqual(out_solid['answer']['passage_class'], 'closed_solid')
        self.assertEqual(out_solid['answer']['kind'], 'solid')
        self.assertEqual(out_solid['answer']['state'], 'closed')

        # Contradictory open_passage + kind='solid' fails closed via inspect_door_region!
        ollama_open_solid = Mock()
        ollama_open_solid.json.return_value = {
            'done': True,
            'message': {'content': json.dumps({
                'candidate': 'door', 'bbox': [100, 100, 900, 950], 'handle_bbox': None,
                'state': 'open', 'kind': 'solid', 'passage_class': 'open_passage',
                'floor_continues_unbroken': True, 'glass_cues_visible': False,
                'interior_clearly_visible': True, 'description': 'Contraditório.',
            })},
        }
        img_check = np.zeros((240, 320, 3), dtype=np.uint8)
        reg_check = {'bbox': [0.2, 0.1, 0.8, 0.9], 'prior_observation_id': 'portal-1', 'proposal_origin': 'current_rgbd_jamb'}
        with patch('backend.agent.door_detail.requests.post', return_value=ollama_open_solid):
            bad_props, bad_rec = inspect_door_region(img_check, reg_check, lambda b64: inspect_local_door_region(b64, 'qwen3.5:2b'))
        self.assertEqual(bad_props, [])
        self.assertEqual(bad_rec['error'], 'ValidationError')

        # inspect_local_door_region parses integer 0..1000 boxes cleanly for open_passage and closed_glass.
        ollama_open = Mock()
        ollama_open.json.return_value = {
            'done': True,
            'message': {'content': json.dumps({
                'candidate': 'door', 'bbox': [100, 100, 900, 950], 'handle_bbox': None,
                'state': 'open', 'kind': 'unknown', 'passage_class': 'open_passage',
                'floor_continues_unbroken': True, 'glass_cues_visible': False,
                'interior_clearly_visible': True, 'description': 'Passagem aberta livre.',
            })},
        }
        with patch('backend.agent.door_detail.requests.post', return_value=ollama_open) as post:
            out = inspect_local_door_region('ZmFrZQ==', 'qwen3.5:2b')
        self.assertEqual(out['answer']['passage_class'], 'open_passage')
        self.assertEqual(out['answer']['bbox'], [0.1, 0.1, 0.9, 0.95])
        payload = post.call_args.kwargs['json']
        self.assertIs(payload['think'], False)
        self.assertEqual(payload['options']['temperature'], 0)
        prompt_text = payload['messages'][0]['content']
        for label in ('open_passage', 'closed_solid', 'closed_glass', 'uncertain'):
            self.assertIn(label, prompt_text)

        # Contradictory glass answer through inspect_door_region fails closed (returns empty proposals).
        ollama_bad = Mock()
        ollama_bad.json.return_value = {
            'done': True,
            'message': {'content': json.dumps({
                'candidate': 'door', 'bbox': [100, 100, 900, 950], 'handle_bbox': None,
                'state': 'open', 'kind': 'unknown', 'passage_class': 'open_passage',
                'floor_continues_unbroken': True, 'glass_cues_visible': True,
                'interior_clearly_visible': True, 'description': 'Vidro mas disse aberto.',
            })},
        }
        image = np.zeros((240, 320, 3), dtype=np.uint8)
        region = {'bbox': [0.2, 0.1, 0.8, 0.9], 'prior_observation_id': 'portal-1', 'proposal_origin': 'current_rgbd_jamb'}
        with patch('backend.agent.door_detail.requests.post', return_value=ollama_bad):
            proposals, record = inspect_door_region(image, region, lambda b64: inspect_local_door_region(b64, 'qwen3.5:2b'))
        self.assertEqual(proposals, [])
        self.assertEqual(record['error'], 'ValidationError')

    def test_real_sensor_confirmation_and_lidar_passthrough_work_with_sim_flag_disabled(self):
        now = 200.0
        portal = {
            'id': 'portal-1', 'x': 2.0, 'y': 0.0, 'yaw': 0.0, 'width_m': 1.8,
            'frame_id': 'map', 'tracking_status': 'confirmed',
            'frame_outline_3d': [[2.0, 0.9, 0.0], [2.0, 0.9, 2.1], [2.0, -0.9, 2.1], [2.0, -0.9, 0.0]],
        }
        pose = [0.5, 0.0, 0.0]
        packet = _make_frontal_rgbd_packet(portal, pose, interior_depth_m=4.5, now=now)
        snapshot = {
            'frame_id': 'map',
            'sensor_age_s': 0.1,
            'persistence': {'map_id': 'real-map', 'localization': 'slam_live'},
            'semantic_memory': {'last_visit_pose': pose, 'portals': [portal]},
            'closed_doors': [],
        }
        node = SimpleNamespace(
            lock=threading.RLock(),
            scan_times={'front': now},
            safety_rays={'front': _make_lidar_rays(origin=(0.0, 0.0), range_m=3.5, hit=False)},
        )
        mapping = SimpleNamespace(
            lock=threading.RLock(),
            fixed_frame='map',
            suspended=False,
            generation=1,
            store=SimpleNamespace(manifest={'map_id': 'real-map'}),
            packet=packet,
            node=node,
            frontal_door_verdicts={
                'portal-1': {
                    'portal_id': 'portal-1', 'frame_id': 'map', 'map_id': 'real-map',
                    'generation': 1, 'received_at': now - 1.0, 'distance_m': 1.5, 'incidence_deg': 0.0,
                    'candidate': 'door', 'state': 'open', 'passage_class': 'open_passage',
                    'glass_cues_visible': False, 'floor_continues_unbroken': True, 'interior_clearly_visible': True,
                }
            },
        )
        with patch.dict(os.environ, {'NARA_SIM_OPAQUE_DEPTH_APERTURES': '0'}):
            verdict = confirm_real_sensor_opening(mapping, snapshot, portal, node=node, now=now)
            self.assertTrue(verdict['confirmed'])
            self.assertEqual(verdict['state'], 'open_measured')
            self.assertEqual(verdict['aperture_source'], 'frontal_rgbd_lidar_vlm')

            # Oblique/far vantage MUST NOT confirm open even with VLM dict!
            far_snap = copy.deepcopy(snapshot)
            far_snap['semantic_memory']['last_visit_pose'] = [-2.5, 2.0, 0.0]
            far_verdict = confirm_real_sensor_opening(mapping, far_snap, portal, node=node, now=now)
            self.assertFalse(far_verdict['confirmed'])
            self.assertEqual(far_verdict['reason'], 'vantage_not_frontal')

            # Stale VLM verdict (> 20 s) MUST fail closed!
            mapping.frontal_door_verdicts['portal-1']['received_at'] = now - 25.0
            stale_verdict = confirm_real_sensor_opening(mapping, snapshot, portal, node=node, now=now)
            self.assertFalse(stale_verdict['confirmed'])

        # LiDAR helper directly distinguishes clear, blocked, and insufficient rays.
        clear = lidar_doorway_pass_through(portal, pose, _make_lidar_rays(origin=(0.0, 0.0), range_m=3.5, hit=False))
        self.assertEqual(clear['status'], 'clear_pass_through')
        blocked = lidar_doorway_pass_through(portal, pose, _make_lidar_rays(origin=(0.0, 0.0), range_m=1.5, hit=True))
        self.assertEqual(blocked['status'], 'blocked_barrier')
        insuff = lidar_doorway_pass_through(portal, pose, _make_lidar_rays(origin=(0.0, 0.0), range_m=0.8, hit=False))
        self.assertEqual(insuff['status'], 'insufficient_rays')

        # Geometry re-association uniquely matches jamb -> portal and fails closed on ambiguity.
        self.assertEqual(match_door_by_geometry({'x': 2.05, 'y': -0.05, 'yaw': 0.02}, [portal], frame_id='map')['id'], 'portal-1')
        portal2 = {**portal, 'id': 'portal-2', 'x': 2.10}
        self.assertIsNone(match_door_by_geometry({'x': 2.05, 'y': 0.0, 'yaw': 0.0}, [portal, portal2], frame_id='map'))


if __name__ == '__main__':
    unittest.main()
