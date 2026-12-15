"""Deterministic regression suite for core.assisted_door_fsm.AssistedDoorFSM."""
import json
import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core.assisted_door_fsm import AssistedDoorConfig, AssistedDoorFSM, AssistedDoorState


def _scene(**overrides):
    base = {
        'map_id': 'map-alpha',
        'frame_id': 'noblenara/alfa/map',
        'generation': 1,
        'motion_epoch': 10,
        'navigation_token': 4,
        'stop_latched': False,
        'navigation_active': False,
        'localized': True,
        'pose': (0.0, 0.0, 0.0),
    }
    base.update(overrides)
    return base


def _advance_to_pulling(fsm, scene, owner='alice', *, direction=1, distance_m=0.30, speed_mps=0.04):
    started = fsm.detect_blocked_door(owner, 'door-obs-1', scene, observed_portal_id='portal-1')
    token_mission = started['mission_token']
    snap = fsm.offer_user_choice(scene)
    fsm.choose_assist_handle(owner, snap['revision'], scene, views_ready=False, mission_token=token_mission)
    fsm.record_handle_view(scene, view_count=3, all_consistent=True, max_anchor_drift_m=0.01)
    fsm.start_handle_approach(scene, nav_token=5)
    scene_arr = {**scene, 'navigation_token': 5}
    fsm.confirm_handle_arrival(scene_arr, position_error_m=0.017, yaw_error_rad=0.008)
    fsm.start_grip_preflight(scene_arr, adapter_configured=True)
    snap = fsm.record_preflight_result(scene_arr, clearance_ok=True, unknown_samples=0, surface_samples=0)
    snap = fsm.confirm_grip(owner, snap['revision'], scene_arr, grip_stable=True, grip_stable_s=0.35, force_n=1.2)
    consent_token, snap = fsm.request_pull_consent(scene_arr, distance_m=distance_m, direction=direction, speed_mps=speed_mps)
    snap = fsm.authorize_pull(owner, snap['revision'], scene_arr, consent_token=consent_token, confirmed=True)
    return scene_arr, token_mission, consent_token, snap


def test_full_happy_path_single_token_and_zero_motion_before_both_consents():
    clock = [100.0]
    fsm = AssistedDoorFSM(clock=lambda: clock[0])
    scene = _scene()

    assert fsm.state == AssistedDoorState.IDLE
    assert not fsm.traction_allowed and not fsm.navigation_allowed

    s1 = fsm.detect_blocked_door('alice', 'door-1', scene, door_kind='sliding', observed_portal_id='portal-1')
    mission_id = s1['mission_id']
    mission_token = s1['mission_token']
    assert fsm.state == AssistedDoorState.DOOR_BLOCKED
    assert fsm.commanded_speed_mps == 0.0 and not fsm.traction_allowed

    s2 = fsm.offer_user_choice(scene)
    assert fsm.state == AssistedDoorState.AWAITING_USER_CHOICE
    assert s2['mission_id'] == mission_id and s2['revision'] > s1['revision']

    s3 = fsm.choose_assist_handle('alice', s2['revision'], scene, views_ready=False, mission_token=mission_token)
    assert fsm.state == AssistedDoorState.OBSERVING_HANDLE
    assert not fsm.traction_allowed

    fsm.record_handle_view(scene, view_count=2, all_consistent=True)
    assert not fsm.views_ready
    with pytest.raises(ValueError):
        fsm.start_handle_approach(scene)

    fsm.record_handle_view(scene, view_count=3, all_consistent=True, max_anchor_drift_m=0.01)
    assert fsm.views_ready
    fsm.start_handle_approach(scene, nav_token=8)
    assert fsm.state == AssistedDoorState.APPROACHING_HANDLE
    assert fsm.navigation_allowed and not fsm.traction_allowed

    scene_arr = {**scene, 'navigation_token': 8}
    fsm.confirm_handle_arrival(scene_arr, position_error_m=0.016, yaw_error_rad=0.006)
    assert fsm.state == AssistedDoorState.AT_HANDLE
    assert fsm.commanded_speed_mps == 0.0 and not fsm.traction_allowed

    fsm.start_grip_preflight(scene_arr, adapter_configured=True)
    assert fsm.state == AssistedDoorState.GRIP_PREFLIGHT
    s_pre = fsm.record_preflight_result(scene_arr, clearance_ok=True, unknown_samples=0, surface_samples=0)
    assert s_pre['preflight_passed'] and not fsm.traction_allowed

    # Step 1 consent: grip confirmation MUST NOT authorize traction.
    s_grip = fsm.confirm_grip('alice', s_pre['revision'], scene_arr, grip_stable=True, grip_stable_s=0.35, force_n=1.5)
    assert fsm.state == AssistedDoorState.GRIP_CONFIRMED
    assert not fsm.traction_allowed and fsm.commanded_speed_mps == 0.0

    # Step 2 consent request: single-use token MUST NOT leak in snapshot.
    consent_token, s_wait = fsm.request_pull_consent(scene_arr, distance_m=0.45, direction=1, speed_mps=0.04)
    assert fsm.state == AssistedDoorState.AWAITING_PULL_CONSENT
    assert not fsm.traction_allowed and fsm.commanded_speed_mps == 0.0
    assert consent_token not in json.dumps(s_wait)
    assert 'mission_token' not in s_wait

    # Step 2 explicit authorization enables bounded traction.
    s_pull = fsm.authorize_pull('alice', s_wait['revision'], scene_arr, consent_token=consent_token, confirmed=True)
    assert fsm.state == AssistedDoorState.PULLING_SEGMENT
    assert fsm.traction_allowed and s_pull['segment_index'] == 1
    assert fsm.step_pull(scene_arr, travel_m=0.10, opening_m=0.10, clearance_ok=True, direction_ok=True) == 0.04
    assert fsm.step_pull(scene_arr, travel_m=0.45, opening_m=0.45, clearance_ok=True, direction_ok=True) == 0.0
    assert fsm.segment_complete and not fsm.traction_allowed

    # Release arm before crossing.
    fsm.begin_release(scene_arr, base_stopped=True)
    assert fsm.state == AssistedDoorState.RELEASING_ARM and fsm.commanded_speed_mps == 0.0
    fsm.confirm_arm_released(scene_arr, separated=True, retracted=True, base_stopped=True, arm_interlock_clear=True)
    assert fsm.state == AssistedDoorState.CONFIRMING_OPENING and not fsm.arm_deployed

    # Independent opening confirmation enables CROSSING -> COMPLETED.
    ok, _ = fsm.confirm_opening(scene_arr, opening_confirmed=True, clear_width_m=1.45, costmap_clear=True)
    assert ok and fsm.state == AssistedDoorState.CROSSING and fsm.navigation_allowed
    final_snap = fsm.complete_crossing(scene_arr, room_transition_confirmed=True)
    assert fsm.state == AssistedDoorState.COMPLETED
    assert final_snap['mission_id'] == mission_id
    assert final_snap['commanded_speed_mps'] == 0.0
    assert not fsm.active


def test_multi_segment_reverse_pull_requires_fresh_consent_token_per_segment():
    clock = [50.0]
    fsm = AssistedDoorFSM(clock=lambda: clock[0])
    scene_arr, _, first_token, _ = _advance_to_pulling(fsm, _scene(), direction=-1, distance_m=0.35, speed_mps=0.04)

    # Reverse traction produces signed -0.04 m/s.
    assert fsm.step_pull(scene_arr, travel_m=0.10, opening_m=0.10, clearance_ok=True, direction_ok=True) == -0.04
    assert fsm.step_pull(scene_arr, travel_m=0.35, opening_m=0.35, clearance_ok=True, direction_ok=True) == 0.0
    assert fsm.segment_complete

    # Prepare segment 2 -> returns to GRIP_CONFIRMED and requires brand-new consent token.
    s_next = fsm.prepare_next_segment('alice', fsm.revision, scene_arr, base_stopped=True, grip_stable=True)
    assert fsm.state == AssistedDoorState.GRIP_CONFIRMED and not fsm.traction_allowed
    second_token, s_wait2 = fsm.request_pull_consent(scene_arr, distance_m=0.35, direction=-1, speed_mps=0.04)
    assert second_token != first_token

    # Replaying segment 1 token MUST fail!
    with pytest.raises(ValueError):
        fsm.authorize_pull('alice', s_wait2['revision'], scene_arr, consent_token=first_token, confirmed=True)
    assert fsm.state == AssistedDoorState.AWAITING_PULL_CONSENT

    fsm.authorize_pull('alice', s_wait2['revision'], scene_arr, consent_token=second_token, confirmed=True)
    assert fsm.segment_index == 2
    assert fsm.step_pull(scene_arr, travel_m=0.20, opening_m=0.20, clearance_ok=True, direction_ok=True) == -0.04


def test_help_requested_branch_survives_stationary_estop_and_gates_crossing():
    clock = [10.0]
    fsm = AssistedDoorFSM(clock=lambda: clock[0])
    scene = _scene()
    fsm.detect_blocked_door('alice', 'door-glass', scene, door_kind='glass')
    s_offer = fsm.offer_user_choice(scene)
    s_help = fsm.choose_help('alice', s_offer['revision'], scene)
    assert fsm.state == AssistedDoorState.HELP_REQUESTED
    req_id = s_help['help_request_id']
    assert req_id

    # Stationary e-stop & epoch change MUST NOT destroy pending operator help!
    stopped_scene = {**scene, 'stop_latched': True, 'motion_epoch': 11}
    s_ack = fsm.acknowledge_help(req_id, stopped_scene, acknowledged_by='gipar')
    assert fsm.state == AssistedDoorState.HELP_REQUESTED
    assert s_ack['help_acknowledged'] and s_ack['help_acknowledged_by'] == 'gipar'
    assert any(n['stage'] == 'door_help_received' for n in s_ack['notices'])

    # After operator opens door & releases control, sensors still verify opening before crossing.
    released_scene = {**scene, 'stop_latched': False, 'motion_epoch': 12}
    fsm.proceed_from_help_to_confirm_opening(released_scene)
    assert fsm.state == AssistedDoorState.CONFIRMING_OPENING
    ok_closed, _ = fsm.confirm_opening(released_scene, opening_confirmed=False, clear_width_m=0.40)
    assert not ok_closed and fsm.state == AssistedDoorState.CONFIRMING_OPENING
    ok_open, _ = fsm.confirm_opening(released_scene, opening_confirmed=True, clear_width_m=1.50)
    assert ok_open and fsm.state == AssistedDoorState.CROSSING
    fsm.complete_crossing(released_scene, room_transition_confirmed=True)
    assert fsm.state == AssistedDoorState.COMPLETED


def test_help_request_invalidates_on_ttl_or_base_motion():
    for mode in ('ttl', 'moved'):
        clock = [10.0]
        fsm = AssistedDoorFSM(clock=lambda: clock[0])
        scene = _scene(pose=(0.0, 0.0, 0.0))
        fsm.detect_blocked_door('alice', 'door-glass', scene)
        s_offer = fsm.offer_user_choice(scene)
        s_help = fsm.choose_help('alice', s_offer['revision'], scene)
        req_id = s_help['help_request_id']
        if mode == 'ttl':
            clock[0] += 125.0
            check_scene = scene
        else:
            check_scene = {**scene, 'pose': (0.30, 0.0, 0.0)}
        with pytest.raises(ValueError):
            fsm.acknowledge_help(req_id, check_scene)
        assert fsm.state == AssistedDoorState.VETOED


def test_separate_consent_owner_revision_token_and_ttl_enforcement():
    clock = [20.0]
    fsm = AssistedDoorFSM(clock=lambda: clock[0])
    scene = _scene()
    started = fsm.detect_blocked_door('alice', 'door-1', scene)
    s_offer = fsm.offer_user_choice(scene)
    # Wrong owner rejected
    with pytest.raises(ValueError):
        fsm.choose_assist_handle('bob', s_offer['revision'], scene)
    # Wrong mission token rejected
    with pytest.raises(ValueError):
        fsm.choose_assist_handle('alice', s_offer['revision'], scene, mission_token='forged')
    fsm.choose_assist_handle('alice', s_offer['revision'], scene, views_ready=True, handle_view_count=3)
    fsm.confirm_handle_arrival(scene, position_error_m=0.01, yaw_error_rad=0.01)
    fsm.start_grip_preflight(scene, adapter_configured=True)
    s_pre = fsm.record_preflight_result(scene, clearance_ok=True)
    # Grip stability < 0.30 s rejected
    with pytest.raises(ValueError):
        fsm.confirm_grip('alice', s_pre['revision'], scene, grip_stable=True, grip_stable_s=0.15)
    s_grip = fsm.confirm_grip('alice', s_pre['revision'], scene, grip_stable=True, grip_stable_s=0.35)
    token, s_wait = fsm.request_pull_consent(scene, distance_m=0.25, direction=1, speed_mps=0.04)
    # Unauthorized owner snapshot hides state
    assert fsm.snapshot('bob')['state'] == 'UNAVAILABLE'
    # Explicit confirmed=False, wrong owner, stale revision, wrong token all rejected
    for kwargs in (
        {'owner': 'bob', 'revision': s_wait['revision'], 'consent_token': token, 'confirmed': True},
        {'owner': 'alice', 'revision': s_wait['revision'] - 1, 'consent_token': token, 'confirmed': True},
        {'owner': 'alice', 'revision': s_wait['revision'], 'consent_token': 'wrong', 'confirmed': True},
        {'owner': 'alice', 'revision': s_wait['revision'], 'consent_token': token, 'confirmed': False},
    ):
        with pytest.raises(ValueError):
            fsm.authorize_pull(scene=scene, **kwargs)
    assert fsm.commanded_speed_mps == 0.0 and not fsm.traction_allowed
    # Consent TTL expiry fails closed -> RELEASING_ARM (since arm is deployed)
    clock[0] += 125.0
    with pytest.raises(ValueError):
        fsm.authorize_pull('alice', s_wait['revision'], scene, consent_token=token, confirmed=True)
    assert fsm.state == AssistedDoorState.RELEASING_ARM
    assert fsm.commanded_speed_mps == 0.0


@pytest.mark.parametrize('fault', [
    'estop', 'contact_lost', 'force_limit', 'clearance', 'direction', 'slip',
    'map_changed', 'epoch_changed', 'generation_changed', 'frame_changed',
    'nav_token_changed', 'relocalizing',
])
def test_pull_faults_force_zero_velocity_release_and_never_auto_resume(fault):
    fsm = AssistedDoorFSM()
    scene_arr, _, _, _ = _advance_to_pulling(fsm, _scene())
    assert fsm.step_pull(scene_arr, travel_m=0.05, opening_m=0.05, clearance_ok=True, direction_ok=True) == 0.04

    kwargs = dict(travel_m=0.06, opening_m=0.06, clearance_ok=True, direction_ok=True,
                  grip_stable=True, force_ok=True, estop=False)
    cur = dict(scene_arr)
    if fault == 'estop':
        kwargs['estop'] = True
    elif fault == 'contact_lost':
        kwargs['grip_stable'] = False
    elif fault == 'force_limit':
        kwargs['force_ok'] = False
    elif fault == 'clearance':
        kwargs['clearance_ok'] = False
    elif fault == 'direction':
        kwargs['direction_ok'] = False
    elif fault == 'slip':
        kwargs['travel_m'] = 0.20
    elif fault == 'map_changed':
        cur['map_id'] = 'map-beta'
    elif fault == 'epoch_changed':
        cur['motion_epoch'] = 99
    elif fault == 'generation_changed':
        cur['generation'] = 2
    elif fault == 'frame_changed':
        cur['frame_id'] = 'other/map'
    elif fault == 'nav_token_changed':
        cur['navigation_token'] = 999
    elif fault == 'relocalizing':
        cur['localized'] = False

    assert fsm.step_pull(cur, **kwargs) == 0.0
    assert fsm.state == AssistedDoorState.RELEASING_ARM
    assert not fsm.traction_allowed and fsm.commanded_speed_mps == 0.0
    # Cannot resume pulling or skip release.
    assert fsm.step_pull(scene_arr, travel_m=0.06, opening_m=0.06, clearance_ok=True, direction_ok=True) == 0.0
    with pytest.raises(ValueError):
        fsm.confirm_arm_released(scene_arr, separated=False, retracted=True, base_stopped=True)
    # Measured release after fault terminates in VETOED (never CONFIRMING_OPENING/CROSSING).
    fsm.confirm_arm_released(scene_arr, separated=True, retracted=True, base_stopped=True, arm_interlock_clear=True)
    assert fsm.state == AssistedDoorState.VETOED
    assert fsm.last_veto is not None


def test_traction_complete_cannot_bypass_release_or_opening_confirmation():
    fsm = AssistedDoorFSM()
    scene_arr, _, _, _ = _advance_to_pulling(fsm, _scene(), distance_m=0.30)
    assert fsm.step_pull(scene_arr, travel_m=0.30, opening_m=0.30, clearance_ok=True, direction_ok=True) == 0.0
    # Cannot jump directly to opening confirmation or crossing without arm release.
    with pytest.raises(ValueError):
        fsm.confirm_opening(scene_arr, opening_confirmed=True, clear_width_m=1.50)
    with pytest.raises(ValueError):
        fsm.complete_crossing(scene_arr, room_transition_confirmed=True)

    fsm.begin_release(scene_arr, base_stopped=True)
    fsm.confirm_arm_released(scene_arr, separated=True, retracted=True, base_stopped=True)
    # Partially closed leaf (< 1.03 m) or occupied costmap vetoes CROSSING!
    ok1, snap1 = fsm.confirm_opening(scene_arr, opening_confirmed=True, clear_width_m=0.80, costmap_clear=True)
    assert not ok1 and fsm.state == AssistedDoorState.CONFIRMING_OPENING
    assert snap1['last_veto']['code'] == 'aperture_not_confirmed'
    ok2, snap2 = fsm.confirm_opening(scene_arr, opening_confirmed=True, clear_width_m=1.50, costmap_clear=False, veto_on_failure=True)
    assert not ok2 and fsm.state == AssistedDoorState.VETOED
    assert snap2['last_veto']['code'] == 'costmap_not_clear'


def test_unconfigured_adapter_halts_cleanly_at_handle_without_faking_grip():
    fsm = AssistedDoorFSM()
    scene = _scene()
    fsm.detect_blocked_door('alice', 'door-1', scene)
    s_offer = fsm.offer_user_choice(scene)
    fsm.choose_assist_handle('alice', s_offer['revision'], scene, views_ready=True, handle_view_count=3)
    fsm.confirm_handle_arrival(scene, position_error_m=0.01, yaw_error_rad=0.005)
    snap = fsm.start_grip_preflight(scene, adapter_configured=False)
    assert fsm.state == AssistedDoorState.AT_HANDLE
    assert snap['last_veto']['code'] == 'assistance_adapter_unavailable'
    assert not snap['grip_confirmed'] and not snap['traction_allowed']


def test_bounded_recovery_sensor_hold_replan_and_preflight_reobserve():
    # 1) Transient sensor hold < 2s preserves mission_id at 0 speed; >= 2s or base motion fails closed.
    clock = [10.0]
    fsm = AssistedDoorFSM(clock=lambda: clock[0])
    scene_arr, _, _, _ = _advance_to_pulling(fsm, _scene())
    mission_id = fsm.mission_id
    fsm.set_sensor_hold(True, reason='odom_pause', base_motion_detected=False)
    assert fsm.state == AssistedDoorState.PULLING_SEGMENT
    assert fsm.step_pull(scene_arr, travel_m=0.05, opening_m=0.05, clearance_ok=True, direction_ok=True) == 0.0
    clock[0] += 1.2
    fsm.set_sensor_hold(False)
    assert fsm.mission_id == mission_id
    assert fsm.step_pull(scene_arr, travel_m=0.05, opening_m=0.05, clearance_ok=True, direction_ok=True) == 0.04

    # Prolonged hold >= 2s fails closed to RELEASING_ARM.
    fsm.set_sensor_hold(True, reason='odom_pause')
    clock[0] += 2.1
    fsm.set_sensor_hold(True, reason='odom_pause')
    assert fsm.state == AssistedDoorState.RELEASING_ARM

    # 2) Approach replan bounded to 1 retry then falls back to AWAITING_USER_CHOICE.
    fsm2 = AssistedDoorFSM()
    scene = _scene()
    fsm2.detect_blocked_door('alice', 'door-1', scene)
    s = fsm2.offer_user_choice(scene)
    fsm2.choose_assist_handle('alice', s['revision'], scene, views_ready=True, handle_view_count=3)
    fsm2.replan_approach(scene, reason='no_valid_control')
    assert fsm2.state == AssistedDoorState.APPROACHING_HANDLE
    fsm2.replan_approach(scene, reason='no_valid_control')
    assert fsm2.state == AssistedDoorState.AWAITING_USER_CHOICE

    # 3) Preflight inconclusive allows 1 re-observation, second fails closed; surface obstacle vetoes immediately.
    fsm3 = AssistedDoorFSM()
    fsm3.detect_blocked_door('alice', 'door-1', scene)
    s = fsm3.offer_user_choice(scene)
    fsm3.choose_assist_handle('alice', s['revision'], scene, views_ready=True, handle_view_count=3)
    fsm3.confirm_handle_arrival(scene, position_error_m=0.01, yaw_error_rad=0.005)
    fsm3.start_grip_preflight(scene, adapter_configured=True)
    fsm3.record_preflight_result(scene, clearance_ok=False, unknown_samples=42, surface_samples=0)
    assert fsm3.state == AssistedDoorState.GRIP_PREFLIGHT
    fsm3.record_preflight_result(scene, clearance_ok=False, unknown_samples=10, surface_samples=0)
    assert fsm3.state == AssistedDoorState.VETOED

    fsm4 = AssistedDoorFSM()
    fsm4.detect_blocked_door('alice', 'door-1', scene)
    s = fsm4.offer_user_choice(scene)
    fsm4.choose_assist_handle('alice', s['revision'], scene, views_ready=True, handle_view_count=3)
    fsm4.confirm_handle_arrival(scene, position_error_m=0.01, yaw_error_rad=0.005)
    fsm4.start_grip_preflight(scene, adapter_configured=True)
    fsm4.record_preflight_result(scene, clearance_ok=False, unknown_samples=0, surface_samples=5)
    assert fsm4.state == AssistedDoorState.VETOED
    assert fsm4.last_veto['code'] == 'grip_preflight_surface_obstacle'


def test_cancel_with_deployed_arm_requires_release_and_enforces_single_mission():
    fsm = AssistedDoorFSM()
    scene_arr, _, _, _ = _advance_to_pulling(fsm, _scene())
    # Single-mission exclusivity: cannot start second mission while active.
    with pytest.raises(ValueError):
        fsm.detect_blocked_door('bob', 'door-2', _scene())
    # Cancel during active pull moves to RELEASING_ARM first!
    fsm.cancel('alice', fsm.revision)
    assert fsm.state == AssistedDoorState.RELEASING_ARM
    assert fsm.commanded_speed_mps == 0.0
    # Cannot reset until arm release is measured.
    with pytest.raises(ValueError):
        fsm.reset()
    fsm.confirm_arm_released(scene_arr, separated=True, retracted=True, base_stopped=True)
    assert fsm.state == AssistedDoorState.CANCELLED
    fsm.reset()
    assert fsm.state == AssistedDoorState.IDLE
    # Now a new mission can begin cleanly.
    fsm.detect_blocked_door('bob', 'door-2', _scene())
    assert fsm.state == AssistedDoorState.DOOR_BLOCKED and fsm.owner == 'bob'


def test_config_enforces_operational_bounds():
    with pytest.raises(ValueError):
        AssistedDoorConfig(max_speed_mps=0.12)
    with pytest.raises(ValueError):
        AssistedDoorConfig(max_segment_distance_m=0.90)
    with pytest.raises(ValueError):
        AssistedDoorConfig(min_grip_stable_s=0.10)
    with pytest.raises(ValueError):
        AssistedDoorConfig(consent_ttl_s=200.0)


@pytest.mark.parametrize('stage', ['preflight', 'grip_confirmed', 'awaiting_consent'])
def test_inv3_pose_drift_gt_10cm_fails_closed_even_without_navigation_token(stage):
    clock = [100.0]
    fsm = AssistedDoorFSM(clock=lambda: clock[0])
    sc = {
        'map_id': 'map-A',
        'frame_id': 'noblenara/alfa/map',
        'generation': 1,
        'motion_epoch': 10,
        'navigation_token': None,
        'pose': (1.0, 2.0, 0.0),
    }
    started = fsm.detect_blocked_door('u1', 'door-1', sc)
    mtok = started['mission_token']
    snap = fsm.offer_user_choice(sc)
    fsm.choose_assist_handle('u1', snap['revision'], sc, views_ready=True, handle_view_count=3, mission_token=mtok)
    fsm.confirm_handle_arrival(sc, position_error_m=0.01, yaw_error_rad=0.01)
    fsm.start_grip_preflight(sc, adapter_configured=True)
    fsm.record_preflight_result(sc, clearance_ok=True, unknown_samples=0, surface_samples=0)

    drifted = {**sc, 'pose': (1.25, 2.0, 0.0)}  # 0.25 m > 0.10 m drift on same map/epoch!
    if stage == 'preflight':
        with pytest.raises(ValueError, match='base_moved'):
            fsm.confirm_grip('u1', fsm.revision, drifted, grip_stable=True, grip_stable_s=0.35, mission_token=mtok)
    elif stage == 'grip_confirmed':
        fsm.confirm_grip('u1', fsm.revision, sc, grip_stable=True, grip_stable_s=0.35, mission_token=mtok)
        with pytest.raises(ValueError, match='base_moved'):
            fsm.request_pull_consent(drifted, distance_m=0.30, direction=1, speed_mps=0.04)
    else:
        fsm.confirm_grip('u1', fsm.revision, sc, grip_stable=True, grip_stable_s=0.35, mission_token=mtok)
        ctok, snap_c = fsm.request_pull_consent(sc, distance_m=0.30, direction=1, speed_mps=0.04)
        teleported = {**sc, 'pose': (5.0, 5.0, 1.5)}
        with pytest.raises(ValueError, match='base_moved'):
            fsm.authorize_pull('u1', snap_c['revision'], teleported, consent_token=ctok, confirmed=True, mission_token=mtok)

    assert fsm.traction_allowed is False
    assert fsm.commanded_speed_mps == 0.0
    assert fsm.state == AssistedDoorState.RELEASING_ARM
    assert fsm.last_veto is not None and fsm.last_veto['code'] == 'base_moved'


def test_inv3_prepare_next_segment_reanchors_pose_for_segment_2_and_blocks_drift():
    clock = [100.0]
    fsm = AssistedDoorFSM(clock=lambda: clock[0])
    sc1 = _scene(navigation_token=None, pose=(1.0, 2.0, 0.0))
    started = fsm.detect_blocked_door('alice', 'door-1', sc1)
    mtok = started['mission_token']
    snap = fsm.offer_user_choice(sc1)
    fsm.choose_assist_handle('alice', snap['revision'], sc1, views_ready=True, handle_view_count=3, mission_token=mtok)
    fsm.confirm_handle_arrival(sc1, position_error_m=0.01, yaw_error_rad=0.01)
    fsm.start_grip_preflight(sc1, adapter_configured=True)
    fsm.record_preflight_result(sc1, clearance_ok=True)
    fsm.confirm_grip('alice', fsm.revision, sc1, grip_stable=True, grip_stable_s=0.35, mission_token=mtok)
    ctok1, s_c1 = fsm.request_pull_consent(sc1, distance_m=0.40, direction=1, speed_mps=0.04)
    fsm.authorize_pull('alice', s_c1['revision'], sc1, consent_token=ctok1, confirmed=True, mission_token=mtok)
    # Segment 1 pulls 0.40 m -> arrives at x=1.40
    sc2 = {**sc1, 'pose': (1.40, 2.0, 0.0)}
    assert fsm.step_pull(sc2, travel_m=0.40, opening_m=0.40, clearance_ok=True, direction_ok=True) == 0.0
    assert fsm.segment_complete is True
    # Prepare segment 2 re-anchors pose to (1.40, 2.0, 0.0)
    fsm.prepare_next_segment('alice', fsm.revision, sc2, base_stopped=True, grip_stable=True, mission_token=mtok)
    ctok2, s_c2 = fsm.request_pull_consent(sc2, distance_m=0.30, direction=1, speed_mps=0.04)
    # Staying at sc2 passes cleanly; drifting >0.10m from sc2 fails closed!
    with pytest.raises(ValueError, match='base_moved'):
        fsm.authorize_pull('alice', s_c2['revision'], {**sc2, 'pose': (1.65, 2.0, 0.0)},
                           consent_token=ctok2, confirmed=True, mission_token=mtok)
    assert fsm.traction_allowed is False
