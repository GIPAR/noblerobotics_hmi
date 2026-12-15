import math
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/smartwheelchair/scripts'))
from nara_arm_geometry import forward,inverse,JOINTS,vertical_approach,grip_position


def test_study_geometry_roundtrips_reachable_sensor_points():
    for yaw in (-1.57,-.5,0.,.5):
        for pitch,elbow in ((0.,-1.57),(-1.4,-.2),(-1.,-.6)):
            actual=dict(zip(JOINTS,(yaw,pitch,elbow)))
            point=forward(actual);solution=inverse(point)
            assert solution is not None
            assert np.allclose(forward(solution),point)


def test_unreachable_behind_shoulder_nonfinite_or_outside_limits_do_not_produce_targets():
    for point in ([2,0,1],[-.12,-2.,.99],[float('nan'),0,1],[1,2],[-.12,-.195,2.]):
        assert inverse(point) is None


def test_rest_and_extended_right_hand_match_the_exported_chain():
    rest=dict(zip(JOINTS,(0.,0.,-math.pi/2)))
    extended=dict(zip(JOINTS,(-math.pi/2,-math.pi/2,0.)))
    assert np.allclose(forward(rest),[.15,-.195,.73])
    assert np.allclose(forward(extended),[-.12,-.725,.99])


def test_vertical_approach_checks_every_pose_and_keeps_the_hand_parallel():
    for target in ([-.12,-.615,.99],[.30,-.195,.99]):
        path=vertical_approach(target)
        assert path and np.allclose(grip_position(path[-1]),target)
        positions=[grip_position(j) for j in path]
        assert max(np.linalg.norm(b-a) for a,b in zip(positions,positions[1:]))<=.010001
        for j in path:
            assert abs(j['occupant_shoulder_pitch']+j['occupant_elbow']+j['occupant_wrist_pitch']+math.pi/2)<1e-6
    # A fully extended hand lacks workspace to first approach from above.
    assert vertical_approach([-.12,-.75,.99]) is None
    assert vertical_approach([float('nan'),0,1]) is None


def test_staged_grip_finishes_sideways_and_joins_the_measured_start():
    from nara_arm_geometry import staged_grip_approach

    start = [-.04, -.41, 1.25]
    target = [-.035, -.61, .98]
    path = staged_grip_approach(target, start_grip=start, setback_m=.07, sidestep_m=.06, rise_m=.1)
    positions = np.asarray([grip_position(joints) for joints in path])

    np.testing.assert_allclose(positions[0], start)
    np.testing.assert_allclose(positions[-1], target)
    assert np.max(np.linalg.norm(np.diff(positions, axis=0), axis=1)) <= .010001
    assert np.allclose(positions[-4:, 2], target[2])
    assert np.linalg.norm(positions[-4, :2] - positions[-1, :2]) > .02
    assert not staged_grip_approach(target, start_grip=[2., 0., 1.], setback_m=.07,
                                   sidestep_m=.06, rise_m=.1)

def test_release_waypoint_does_not_reverse_controller_target_when_joint_feedback_lags():
    from nara_arm_geometry import joint_reference_ramp
    # Captured failure: the previous reference was -0.926 while the joint was
    # -0.910. Restarting from feedback sent -0.912 and produced a >9 N peak.
    name='occupant_shoulder_pitch';previous={name:-.926};measured={name:-.910}
    ramp=joint_reference_ramp({name:-.952},measured,previous)
    commands=np.array([previous[name],*[point[name] for point in ramp]])
    assert np.max(np.abs(np.diff(commands)))<=.002001
    assert np.all(np.diff(commands)<0),'A rising release path must not reverse its controller target at the boundary'
    assert abs(commands[-1]+.952)<1e-10
    assert previous[name]==-.926 and measured[name]==-.910


def test_joint_reference_initialization_and_invalid_feedback_do_not_send_unbounded_targets():
    import pytest
    from nara_arm_geometry import joint_reference_ramp
    name='occupant_wrist_pitch'
    ramp=joint_reference_ramp({name:.01},{name:0.},{})
    assert len(ramp)==5 and ramp[-1][name]==.01
    for measured,previous,target in [({name:float('nan')},{},{name:0.}),
                                     ({name:0.},{name:float('inf')},{name:0.}),
                                     ({name:0.},{},{name:float('inf')})]:
        with pytest.raises(ValueError):joint_reference_ramp(target,measured,previous)
    with pytest.raises(ValueError):joint_reference_ramp({name:0.},{name:0.},{},step_rad=0.)


def test_preparation_turns_toward_measured_handle_only_after_the_folded_lift():
    from nara_arm_geometry import raised_preparation
    for target in ([-.0525,-.5699,1.0055],[.02,-.55,1.01]):
        sequence=raised_preparation(target)
        assert sequence
        joints=dict(zip(JOINTS,(0.,0.,-math.pi/2)))
        joints['occupant_wrist_pitch']=0.
        for point in sequence:
            if abs(point.get('occupant_shoulder_yaw',0.))>.1:
                assert grip_position(joints)[2]>target[2]+.15
            joints.update(point)
        assert vertical_approach(target,start_grip=grip_position(joints))
    assert raised_preparation([-.12,-.80,1.]) is None


def test_link_frames_match_forward_kinematics_and_reject_invalid_joints():
    import pytest
    from nara_arm_geometry import link_frames

    pose = {
        'occupant_shoulder_yaw': -.6,
        'occupant_shoulder_pitch': -.8,
        'occupant_elbow': -.7,
        'occupant_wrist_pitch': .2,
    }
    frames = link_frames(pose)
    assert set(frames) == {
        'occupant_shoulder',
        'occupant_upper_arm',
        'occupant_forearm',
        'occupant_wrist',
        'occupant_hand',
    }
    np.testing.assert_allclose(frames['occupant_wrist']['origin'], forward(pose))
    for frame in frames.values():
        r = frame['rotation']
        np.testing.assert_allclose(r.T @ r, np.eye(3), atol=1e-12)
        assert np.isclose(np.linalg.det(r), 1.0)
    with pytest.raises(ValueError):
        link_frames({**pose, 'occupant_elbow': float('nan')})
    with pytest.raises(ValueError):
        link_frames({**pose, 'occupant_shoulder_yaw': 2.5})


def test_lift_before_open_preparation_keeps_jaws_closed_above_thigh_and_reverses_cleanly():
    from nara_arm_geometry import lift_before_open_preparation, raised_preparation
    from nara_gripper_clearance import grip_reference_steps, grip_trajectory

    rest = {
        'occupant_shoulder_yaw': 0.,
        'occupant_shoulder_pitch': -.105,
        'occupant_elbow': -1.75,
        'occupant_wrist_pitch': .10,
        'occupant_front_clamp': 0.,
        'occupant_back_clamp': 0.,
    }
    open_jaws = {'occupant_front_clamp': -.018, 'occupant_back_clamp': .02}
    target = [-.035, -.609, .978]
    prep = raised_preparation(target)
    assert prep

    lift_first = lift_before_open_preparation(rest, open_jaws, prep)
    open_first = grip_trajectory(rest, open_jaws, prep, [], open_after_lift=False)
    assert lift_first[0] == rest
    assert lift_first[-1] == open_first[-1]
    assert grip_trajectory(rest, open_jaws, prep, [], open_after_lift=True) == lift_first

    # Jaws must stay closed during folded lift until hand height exceeds target[2] + 0.15 m
    for pose in lift_first:
        jaws_opened = (
            pose['occupant_front_clamp'] != rest['occupant_front_clamp']
            or pose['occupant_back_clamp'] != rest['occupant_back_clamp']
        )
        if jaws_opened:
            assert grip_position(pose)[2] > target[2] + .15

    # Reversing restores exact rest pose and closes jaws before lowering onto the lap
    observed = dict(lift_first[-1])
    for _wp, command in grip_reference_steps(lift_first[::-1]):
        observed.update(command)
    assert observed == rest


def test_pre_straddle_standoff_approach_enforces_standoff_clearance():
    from nara_arm_geometry import pre_straddle_standoff_approach

    start = [-.04, -.41, 1.25]
    target = [-.035, -.61, .98]
    split = pre_straddle_standoff_approach(
        target, start_grip=start, standoff_m=.05, setback_m=.04, sidestep_m=.08, rise_m=.10
    )
    assert split is not None
    assert np.linalg.norm(split['standoff_point'] - np.asarray(target)) >= .0499
    np.testing.assert_allclose(grip_position(split['standoff_path'][-1]), split['standoff_point'], atol=1e-5)
    np.testing.assert_allclose(grip_position(split['straddle_path'][0]), split['standoff_point'], atol=1e-5)
    np.testing.assert_allclose(grip_position(split['straddle_path'][-1]), target, atol=1e-5)
    # Invalid standoff (<40 mm) must fail closed
    assert pre_straddle_standoff_approach(
        target, start_grip=start, standoff_m=.02, setback_m=.04, sidestep_m=.08, rise_m=.10
    ) is None


def test_analytical_arm_self_collision_passes_stowed_preparation_and_vetoes_thigh_or_torso_penetration():
    from nara_arm_geometry import raised_preparation
    from nara_gripper_clearance import grip_trajectory
    from nara_self_geometry import arm_self_collision_clearance, trajectory_self_collision_clearance

    rest = {
        'occupant_shoulder_yaw': 0.,
        'occupant_shoulder_pitch': -.105,
        'occupant_elbow': -1.75,
        'occupant_wrist_pitch': .10,
        'occupant_front_clamp': 0.,
        'occupant_back_clamp': 0.,
    }
    open_jaws = {'occupant_front_clamp': -.018, 'occupant_back_clamp': .02}
    prep = raised_preparation([-.035, -.609, .978])
    assert prep

    for open_after_lift in (False, True):
        traj = grip_trajectory(rest, open_jaws, prep, [], open_after_lift=open_after_lift)
        report = trajectory_self_collision_clearance(traj)
        assert report['ok'] is True
        assert report['min_end_effector_clearance_m'] >= .020

    # Negative control 1: legacy thigh-penetrating stow (0, 0, -pi/2, 0) MUST fail closed
    legacy_thigh_hit = {**rest, 'occupant_shoulder_pitch': 0., 'occupant_elbow': -math.pi / 2, 'occupant_wrist_pitch': 0.}
    bad_thigh = arm_self_collision_clearance(legacy_thigh_hit)
    assert bad_thigh['ok'] is False
    assert bad_thigh['min_end_effector_clearance_m'] < 0.0
    assert any(v['static_link'] == 'right_thigh' for v in bad_thigh['violations'])

    # Negative control 2: arm swung inward into torso MUST fail closed
    torso_hit = {**rest, 'occupant_shoulder_yaw': 1.35, 'occupant_shoulder_pitch': -.45, 'occupant_elbow': -1.2}
    bad_torso = arm_self_collision_clearance(torso_hit)
    assert bad_torso['ok'] is False
    assert any(v['static_link'] in ('torso', 'hips') for v in bad_torso['violations'])


def test_full_arm_corridor_obstacle_touching_forearm_or_palm_always_vetoes_with_self_mask():
    from nara_gripper_clearance import inspect_arm_path
    from nara_self_geometry import distal_arm_primitives, SelfPrimitive, ray_primitive_depth, render_self_depth_map

    rest = {
        'occupant_shoulder_yaw': 0.,
        'occupant_shoulder_pitch': -.105,
        'occupant_elbow': -1.75,
        'occupant_wrist_pitch': .10,
        'occupant_front_clamp': 0.,
        'occupant_back_clamp': 0.,
    }
    lifted = {**rest, 'occupant_shoulder_pitch': -1.15, 'occupant_wrist_pitch': 1.15}
    # Target the swept forearm center at the lifted pose (well separated from the finger pads)
    lifted_prims = {p.name: p for p in distal_arm_primitives(lifted)}
    forearm_mid = lifted_prims['occupant_forearm'].center

    # Build camera looking at the lifted arm corridor from the front-right
    origin = np.array([0.55, -0.55, 1.30])
    z_axis = forearm_mid - origin
    z_axis /= np.linalg.norm(z_axis)
    x_axis = np.cross(z_axis, np.array([0., 0., 1.]))
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    cam = np.eye(4)
    cam[:3, 0], cam[:3, 1], cam[:3, 2], cam[:3, 3] = x_axis, y_axis, z_axis, origin
    k = np.array([[180., 0., 100.], [0., 180., 80.], [0., 0., 1.]])
    h, w = 160, 200

    # Render resting arm + synthetic external box sitting directly on the lifted forearm corridor
    rendered = render_self_depth_map((h, w), k, cam, rest)
    depth = np.minimum(rendered['t_min'], 3.0)
    k_inv = np.linalg.inv(k)
    yy, xx = np.mgrid[:h, :w]
    rays = (np.column_stack((xx.ravel() + .5, yy.ravel() + .5, np.ones(h * w))) @ k_inv.T) @ cam[:3, :3].T
    obstacle = SelfPrimitive(
        name='forearm_obstacle',
        partition='chair',
        kind='box',
        center=forearm_mid,
        rotation=np.eye(3),
        half_size=np.array([0.02, 0.02, 0.02]),
    )
    depth = np.minimum(depth, ray_primitive_depth(origin, rays, obstacle).reshape(h, w))

    report = inspect_arm_path([rest, lifted], depth, k, cam, self_occlusion_joints=rest)
    assert report['scope'] == 'sampled_study_arm_and_finger_volumes'
    assert report['status'] == 'near_observed_surface'
    assert report['classification']['external_surface'] > 0
    assert report['first_surface']['pad'] in ('occupant_forearm', 'occupant_hand', 'front', 'back')


