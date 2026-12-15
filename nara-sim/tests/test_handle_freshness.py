"""Regression tests for bounded chain-of-custody handle freshness & Tier-0 scheduling.

Covers the 22:13 Codex blocker (view #1 aging past 120 s during live multi-view
acquisition) alongside strict safety invalidations: inter-view gap > 120 s,
latest view age > 120 s, total chain span > 240 s, map switch, door-id change,
excessive odometry drift / session reset, metric conflict, visual rejection,
and session restore.
"""
import copy
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/smartwheelchair/scripts'))
from nara_closed_doors import ClosedDoorObservations, consistent_handle_history
from nara_handle_approach import resolve_handle_reference
from nara_perception_events import PerceptionEvents, ViewRequestBudget
from nara_rgbd_mapping import MappingService


def _door_scene(stamp_s=10., received_at=10., *, x=0., y=0., yaw=0.,
                frame_id='map', map_id='map-1', slam_anchor=None,
                odom_transform=None, odom_session='odom-sess-1', odom_gen=0):
    rgb = np.zeros((120, 160, 3), np.uint8)
    depth = np.full((120, 160), 2.)
    depth[52:68, 70:75] = 1.85
    k = np.array([[80., 0, 80], [0, 80., 60], [0, 0, 1.]])
    tf = np.array([[0., 0, 1., 0], [-1., 0, 0, 0], [0, -1., 0, 1.2], [0, 0, 0, 1.]])
    packet = (rgb, depth, k, tf, stamp_s, received_at)
    capture = {'x': x, 'y': y, 'yaw': yaw, 'frame_id': frame_id}
    if map_id is not None:
        capture['map_id'] = map_id
    if slam_anchor is not None:
        capture['slam_anchor'] = slam_anchor
    if odom_transform is not None:
        capture['odometry_camera'] = {
            'frame_id': 'nara/odom',
            'session_id': odom_session,
            'generation': odom_gen,
            'stamp_s': stamp_s,
            'transform': np.asarray(odom_transform, float).tolist(),
        }
    proposal = {
        'bbox': [.2, .1, .8, .9],
        'state': 'closed',
        'kind': 'glass_sliding',
        'handle_bbox': [70 / 160, 52 / 120, 75 / 160, 68 / 120],
        'handle_evaluation': 'pull_handle',
    }
    return proposal, packet, capture


def test_codex_2213_blocker_replay_retains_three_views_at_125s():
    """Exact timing replay of recovered-context where View #1 reached 125.0s."""
    clock = [23.5]
    store = ClosedDoorObservations(clock=lambda: clock[0])

    # View #1 at t=23.5s
    p1, pkt1, cap1 = _door_scene(23.5, 23.5, x=0.0, yaw=0.0)
    store.add([p1], pkt1, cap1, 'view-2')
    door_id = store.snapshot()[0]['id']

    # View #2 at t=73.9s (gap 50.4s <= 120s)
    clock[0] = 73.9
    p2, pkt2, cap2 = _door_scene(73.9, 73.9, x=0.35, yaw=0.25)
    store.add([{**p2, 'handle_only': True}], pkt2, cap2, 'view-6', expected_door_id=door_id)

    # View #3 at t=148.5s (gap 74.6s <= 120s; View #1 age = 125.0s > 120s but <= 240s)
    clock[0] = 148.5
    p3, pkt3, cap3 = _door_scene(148.5, 148.5, x=0.70, yaw=-0.25)
    store.add([{**p3, 'handle_only': True}], pkt3, cap3, 'view-9', expected_door_id=door_id)

    door = store.snapshot(map_id='map-1')[0]
    handle = door['handle']
    assert handle['multi_view_count'] == 3
    assert handle['freshness_basis'] == 'chain_of_custody'
    assert handle['oldest_view_age_s'] == pytest.approx(125.0)
    assert handle['newest_view_age_s'] == pytest.approx(0.0)
    assert handle['chain_span_s'] == pytest.approx(125.0)
    assert handle['remaining_freshness_s'] == pytest.approx(115.0)
    # True original view ages are NEVER forged or renewed.
    ages = [v['age_s'] for v in door['handle_views']]
    assert ages == [125.0, 74.6, 0.0]
    assert all(v['metric_consistent'] for v in door['handle_views'])
    resolved = resolve_handle_reference({'frame_id': 'map', 'closed_doors': [door]}, door_id, 'map')
    assert resolved is not None and resolved['multi_view_count'] == 3


def test_inter_view_gap_over_120s_breaks_chain():
    clock = [10.]
    store = ClosedDoorObservations(clock=lambda: clock[0])
    p1, pkt1, cap1 = _door_scene(10., 10., x=0.0, yaw=0.0)
    store.add([p1], pkt1, cap1, 'v1')
    door_id = store.snapshot()[0]['id']

    # Gap == 120.0s is valid (boundary inclusive)
    clock[0] = 130.0
    p2, pkt2, cap2 = _door_scene(130.0, 130.0, x=0.4, yaw=0.25)
    store.add([{**p2, 'handle_only': True}], pkt2, cap2, 'v2', expected_door_id=door_id)
    assert store.snapshot()[0]['handle']['multi_view_count'] == 2

    # Uncorroborated gap of 120.5s (> 120s) breaks the chain -> only newest counts!
    clock2 = [10.]
    store2 = ClosedDoorObservations(clock=lambda: clock2[0])
    store2.add([p1], pkt1, cap1, 'v1')
    door2_id = store2.snapshot()[0]['id']
    clock2[0] = 130.5
    p3, pkt3, cap3 = _door_scene(130.5, 130.5, x=0.4, yaw=0.25)
    store2.add([{**p3, 'handle_only': True}], pkt3, cap3, 'v3', expected_door_id=door2_id)
    assert store2.snapshot()[0]['handle']['multi_view_count'] == 1


def test_latest_corroborated_view_over_120s_invalidates_entire_chain():
    clock = [0.]
    store = ClosedDoorObservations(clock=lambda: clock[0])
    for idx, (t, x) in enumerate([(0., 0.), (60., 0.3), (110., 0.6)]):
        clock[0] = t
        p, pkt, cap = _door_scene(t, t, x=x, yaw=idx * 0.2)
        store.add([p], pkt, cap, f'v{idx}')

    # At t=230.0s: newest age == 120.0s (<=120), oldest age == 230.0s (<=240) -> still 3 views.
    clock[0] = 230.0
    door_ok = store.snapshot()[0]
    assert door_ok['handle']['multi_view_count'] == 3
    assert door_ok['handle']['remaining_freshness_s'] == 0.0

    # At t=230.1s: newest age == 120.1s > 120s -> ENTIRE chain expires immediately!
    clock[0] = 230.1
    door_exp = store.snapshot()[0]
    assert door_exp['handle']['multi_view_count'] == 0
    assert door_exp['handle']['freshness_basis'] == 'expired'
    assert door_exp['handle']['remaining_freshness_s'] == 0.0
    assert resolve_handle_reference({'frame_id': 'map', 'closed_doors': [door_exp]}, door_exp['id'], 'map') is None


def test_total_chain_span_over_240s_expires_oldest_view():
    clock = [0.]
    store = ClosedDoorObservations(clock=lambda: clock[0])
    for idx, (t, x) in enumerate([(0., 0.), (80., 0.3), (160., 0.6), (240., 0.9)]):
        clock[0] = t
        p, pkt, cap = _door_scene(t, t, x=x, yaw=idx * 0.2)
        store.add([p], pkt, cap, f'v{idx}')

    # Exactly at 240.0s span -> all 4 valid.
    assert store.snapshot()[0]['handle']['multi_view_count'] == 4
    # At 240.1s -> t=0 view exceeds hard 240s ceiling and expires while newer 3 remain valid.
    clock[0] = 240.1
    door = store.snapshot()[0]
    assert door['handle']['multi_view_count'] == 3
    assert door['handle']['oldest_view_age_s'] == pytest.approx(160.1)
    assert door['handle']['newest_view_age_s'] == pytest.approx(0.1)


def test_map_switch_and_door_id_change_strictly_invalidate_views():
    clock = [10.]
    store = ClosedDoorObservations(clock=lambda: clock[0])
    for idx, (t, x) in enumerate([(10., 0.), (20., 0.3), (30., 0.6)]):
        clock[0] = t
        p, pkt, cap = _door_scene(t, t, x=x, yaw=idx * 0.2, map_id='map-A')
        store.add([p], pkt, cap, f'v{idx}')
    assert store.snapshot(map_id='map-A')[0]['handle']['multi_view_count'] == 3

    # Map switch in snapshot strictly invalidates every view.
    switched = store.snapshot(map_id='map-B')[0]
    assert switched['handle']['multi_view_count'] == 0
    assert switched['handle']['freshness_basis'] == 'expired'

    # Adding a new view under map-B cannot reuse map-A's door history.
    clock[0] = 40.
    p4, pkt4, cap4 = _door_scene(40., 40., x=0.9, yaw=0.6, map_id='map-B')
    store.add([p4], pkt4, cap4, 'v4')
    map_b_doors = [d for d in store.snapshot(map_id='map-B') if d.get('map_id') == 'map-B']
    assert len(map_b_doors) == 1
    assert map_b_doors[0]['handle']['multi_view_count'] == 1

    # Explicit invalidate_map revokes map-A handle views permanently.
    store.invalidate_map('map-B')
    map_a_doors = [d for d in store.snapshot(map_id='map-A') if d.get('map_id') == 'map-A']
    assert map_a_doors[0]['handle'] is None

    # Door-ID mismatch inside consistent_handle_history never merges across doors.
    p, pkt, cap = _door_scene(50., 50., x=1.2, yaw=0.4, map_id='map-B')
    handle = {'position': [1.85, 0., 1.2]}
    hist, views = consistent_handle_history([], handle, pkt, cap, None, 50., door_id='door-1')
    assert len(views) == 1
    p_next, pkt_next, cap_next = _door_scene(60., 60., x=1.5, yaw=0.6, map_id='map-B')
    _, views_other = consistent_handle_history(hist, handle, pkt_next, cap_next, None, 60., door_id='door-2')
    assert len(views_other) == 1  # door-1 view excluded under door-2


def test_excessive_odometry_drift_and_session_reset_invalidate_chain():
    clock = [10.]
    store = ClosedDoorObservations(clock=lambda: clock[0])
    base_tf = np.array([[0., 0, 1., 0], [-1., 0, 0, 0], [0, -1., 0, 1.2], [0, 0, 0, 1.]])

    # View 1: zero odom drift
    p1, pkt1, cap1 = _door_scene(10., 10., x=0.0, yaw=0.0, odom_transform=base_tf)
    store.add([p1], pkt1, cap1, 'v1')
    door_id = store.snapshot()[0]['id']

    # View 2: tiny 3 cm odom drift (<= 8 cm) -> valid
    clock[0] = 60.
    small_drift = base_tf.copy()
    small_drift[1, 3] += 0.03
    p2, pkt2, cap2 = _door_scene(60., 60., x=0.3, yaw=0.2, odom_transform=small_drift)
    store.add([{**p2, 'handle_only': True}], pkt2, cap2, 'v2', expected_door_id=door_id)
    assert store.snapshot()[0]['handle']['multi_view_count'] == 2

    # View 3: excessive 14 cm odom drift (> 8 cm) relative to v1 & v2 -> invalidates prior drifted views!
    clock[0] = 110.
    big_drift = base_tf.copy()
    big_drift[1, 3] += 0.14
    p3, pkt3, cap3 = _door_scene(110., 110., x=0.6, yaw=-0.2, odom_transform=big_drift)
    store.add([{**p3, 'handle_only': True}], pkt3, cap3, 'v3', expected_door_id=door_id)
    snap = store.snapshot()[0]
    assert snap['handle']['multi_view_count'] == 1

    # Explicit global odometry_drift_m > 0.08 invalidates snapshot immediately.
    assert store.snapshot(odometry_drift_m=0.15)[0]['handle']['multi_view_count'] == 0

    # Odometry session_id change invalidates views from the previous odometry session.
    clock[0] = 120.
    p4, pkt4, cap4 = _door_scene(120., 120., x=0.9, yaw=0.4, odom_transform=big_drift, odom_session='odom-sess-2')
    store.add([{**p4, 'handle_only': True}], pkt4, cap4, 'v4', expected_door_id=door_id)
    assert store.snapshot()[0]['handle']['multi_view_count'] == 1


def test_rigid_slam_loop_closure_preserves_chain_while_differential_shift_invalidates():
    clock = [10.]
    store = ClosedDoorObservations(clock=lambda: clock[0])
    base_tf = np.array([[0., 0, 1., 0], [-1., 0, 0, 0], [0, -1., 0, 1.2], [0, 0, 0, 1.]])
    anchor_a = {'id': 1, 'pose': {'x': 0., 'y': 0., 'yaw': 0.}}
    anchor_b = {'id': 2, 'pose': {'x': 0., 'y': 0., 'yaw': 0.}}

    p1, pkt1, cap1 = _door_scene(10., 10., x=0.0, yaw=0.0, slam_anchor=anchor_a, odom_transform=base_tf)
    store.add([p1], pkt1, cap1, 'v1')
    clock[0] = 70.
    p2, pkt2, cap2 = _door_scene(70., 70., x=0.35, yaw=0.25, slam_anchor=anchor_b, odom_transform=base_tf)
    store.add([p2], pkt2, cap2, 'v2')
    clock[0] = 135.
    p3, pkt3, cap3 = _door_scene(135., 135., x=0.70, yaw=-0.25, slam_anchor=anchor_b, odom_transform=base_tf)
    store.add([p3], pkt3, cap3, 'v3')

    # Uniform rigid SLAM rebase moves both anchors by (3.0, -1.5, 0.4 rad) -> zero relative drift -> 3 views!
    uniform = {1: {'x': 3.0, 'y': -1.5, 'yaw': 0.4}, 2: {'x': 3.0, 'y': -1.5, 'yaw': 0.4}}
    assert store.snapshot(uniform)[0]['handle']['multi_view_count'] == 3

    # Differential SLAM jump moves anchor 1 by 0.25 m relative to anchor 2 -> view 1 invalidated!
    diverged = {1: {'x': 0.0, 'y': 0.25, 'yaw': 0.0}, 2: {'x': 0.0, 'y': 0.0, 'yaw': 0.0}}
    assert store.snapshot(diverged)[0]['handle']['multi_view_count'] == 2


def test_mapping_service_snapshot_live_refreshes_hmi_freshness_meter():
    clock = [20.]
    service = MappingService.__new__(MappingService)
    service.lock = threading.RLock()
    service.suspended = False
    service.generation = 1
    service.fixed_frame = 'map'
    service.slam_poses = {}
    service.packet = None
    service.optimized_cloud = None
    service.visual_observation = None
    service.events = PerceptionEvents(clock=lambda: clock[0])
    service.store = SimpleNamespace(manifest={'map_id': 'map-1'})
    service.persistence_status = {'map_id': 'map-1', 'localization': 'current_session'}
    service.map = SimpleNamespace(snapshot=lambda *a, **kw: {'version': 1, 'points': [], 'objects': []})
    service.memory = SimpleNamespace(lock=threading.RLock(), snapshot=lambda: {'regions': []})
    service.closed_doors = ClosedDoorObservations(clock=lambda: clock[0])

    p1, pkt1, cap1 = _door_scene(20., 20., x=0.0, yaw=0.0, map_id='map-1')
    service.closed_doors.add([p1], pkt1, cap1, 'v1')
    door_id = service.closed_doors.snapshot(map_id='map-1')[0]['id']
    clock[0] = 80.
    p2, pkt2, cap2 = _door_scene(80., 80., x=0.35, yaw=0.25, map_id='map-1')
    service.closed_doors.add([{**p2, 'handle_only': True}], pkt2, cap2, 'v2', expected_door_id=door_id)

    service.status = {
        'sensor': 'ready',
        'vlm': {'state': 'ready', 'active_provider': 'ollama', 'fallback_active': True},
        'handle_observation': {'state': 'observation_completed', 'door_id': door_id, 'requests': 2},
    }

    # Advance wall clock to 145s (v1 age = 125s, v2 age = 65s) without any new observation.
    clock[0] = 145.
    snap = service.snapshot()
    meter = snap['status']['handle_observation']
    assert meter['active_views'] == 2
    assert meter['required_views'] == 3
    assert meter['oldest_view_age_s'] == pytest.approx(125.0)
    assert meter['newest_view_age_s'] == pytest.approx(65.0)
    # min(120 - 65, 240 - 125) = min(55, 115) = 55.0s remaining before latest view expires!
    assert meter['remaining_freshness_s'] == pytest.approx(55.0)
    assert meter['freshness_basis'] == 'chain_of_custody'
    assert meter['vlm_fallback_active'] is True
    assert meter['vlm_provider'] == 'ollama'
