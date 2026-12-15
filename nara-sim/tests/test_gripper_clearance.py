"""Observed free space is distinct from a collision-free claim on hidden space."""
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/smartwheelchair/scripts'))
from nara_gripper_clearance import classify_space, pad_geometry, inspect_pad_path
from nara_arm_geometry import vertical_approach


def test_unreachable_handle_centroid_can_offer_a_nearby_observed_reachable_point():
    from nara_arm_geometry import observed_grip_paths

    centre = [-.0408939, -.61091408, 1.0263]
    observed = [-.04089983, -.61241406, 1.0118]
    farther = [-.041, -.61, .96]
    assert not vertical_approach(centre)
    assert vertical_approach(farther)

    options = list(observed_grip_paths(centre, [centre, observed, observed, farther]))

    assert len(options) == 1
    target, path, preparation = options[0]
    np.testing.assert_allclose(target, observed)
    assert path == vertical_approach(observed, clearance_m=.25)
    assert preparation
    assert list(observed_grip_paths(centre, [farther])) == []


def test_long_approach_checks_preparation_and_reach_with_a_shared_pose(monkeypatch):
    import nara_gripper_clearance as clearance
    from nara_arm_geometry import grip_position, raised_preparation

    rest = dict(zip(('occupant_shoulder_yaw', 'occupant_shoulder_pitch', 'occupant_elbow',
                     'occupant_wrist_pitch', 'occupant_front_clamp', 'occupant_back_clamp'),
                    (0., -.10, -1.745, .10, 0., 0.)))
    target = [-.034825286, -.609230676, .9784]
    jaws = {'occupant_front_clamp': -.01, 'occupant_back_clamp': .02}
    preparation = raised_preparation(target)
    prepared = clearance.grip_trajectory(rest, jaws, preparation, [])
    approach = vertical_approach(target, start_grip=grip_position(prepared[-1]))
    monkeypatch.setattr(clearance, 'inspect_grip_target', lambda *_: {'status':'nearby_surface'})
    monkeypatch.setattr(clearance, 'classify_space',
                        lambda points, *_args, **_kwargs: {'states':['free']*len(points)})
    views = [(None, None, None)]
    unchecked = clearance.grip_trajectory(rest, jaws, preparation, approach)
    assert clearance.inspect_pad_path(unchecked, *views[0])['reason'] == 'sampling_budget_exceeded'

    plan, _ = clearance.plan_observed_grip(rest, target, [], views)

    assert plan is not None
    assert plan['trajectory'] == unchecked
    assert plan['inspection']['status'] == 'observed_free'


def test_wider_jaw_preparation_is_checked_even_if_nominal_path_is_blocked(monkeypatch):
    import nara_gripper_clearance as clearance
    from nara_arm_geometry import JOINTS

    rest = dict(zip((*JOINTS, 'occupant_wrist_pitch', 'occupant_front_clamp', 'occupant_back_clamp'),
                    (0., -.10, -1.745, .10, 0., 0.)))
    target = [-.034825286, -.609230676, .9784]
    monkeypatch.setattr(clearance, 'inspect_grip_target', lambda *_: {'status':'nearby_surface'})
    checked = []

    def inspect(path, *_args, **_kwargs):
        checked.append(path)
        if path[-1]['occupant_front_clamp'] == -.01:
            return {'status':'near_observed_surface'}
        return {'status':'observed_free'}

    monkeypatch.setattr(clearance, 'inspect_pad_path', inspect)
    plan, records = clearance.plan_observed_grip(rest, target, [], [(None, None, None)])
    assert plan is not None
    assert records[0]['clearance'] == 'observed_free'
    assert records[0]['attempts'][0]['status'] == 'near_observed_surface'
    assert plan['open_jaws']['occupant_front_clamp'] == -.018
    assert len(checked) == 3
    assert checked[1][0] == rest
    assert checked[1][-1] == checked[2][0]


def test_registered_depth_distinguishes_free_surface_and_occluded_space():
    depth=np.full((40,40),2.)
    k=np.array([[30.,0,20],[0,30.,20],[0,0,1.]])
    result=classify_space([[0,0,1.5],[0,0,2.],[0,0,2.5]],depth,k,np.eye(4))
    assert result['states']==['free','surface','unknown']
    depth[19:22,19:22]=np.nan
    assert classify_space([[0,0,1.5]],depth,k,np.eye(4))['states']==['unknown']
    assert classify_space([[50.,0,1.5]],depth,k,np.eye(4))['states']==['unknown']


def test_invalid_calibration_never_claims_observed_free_space():
    depth=np.full((40,40),2.);k=np.eye(3)
    bad=np.eye(4);bad[0,0]=2.
    for matrix in (bad,np.zeros((4,4)),np.full((4,4),np.nan)):
        result=classify_space([[0,0,1.]],depth,k,matrix)
        assert result['states']==['unknown']


def test_available_clearance_does_not_confirm_surface_at_the_grip_target():
    from nara_gripper_clearance import inspect_grip_target

    k = np.array([[120., 0, 40], [0, 120., 40], [0, 0, 1.]])
    target = [0., 0., 1.]
    free_view = (np.full((80, 80), 1.30), k, np.eye(4))
    occluded_view = (np.full((80, 80), .75), k, np.eye(4))
    supported_view = (np.full((80, 80), 1.015), k, np.eye(4))
    assert inspect_grip_target(target, [free_view, occluded_view])['status'] == 'no_surface_support'
    recovered = inspect_grip_target(target, [free_view, supported_view])
    assert recovered['status'] == 'nearby_surface'
    assert recovered['surface_samples_by_view'][0] == 0
    assert recovered['surface_samples_by_view'][1] >= 3


def test_pad_kinematics_preserve_urdf_gap_and_wrist_orientation():
    joints={'occupant_shoulder_yaw':-.8,'occupant_shoulder_pitch':-1.,'occupant_elbow':-.7,
            'occupant_wrist_pitch':.4,'occupant_front_clamp':-.01,'occupant_back_clamp':.02}
    boxes=pad_geometry(joints)
    assert len(boxes)==2
    assert np.isclose(np.linalg.norm(boxes[0]['center']-boxes[1]['center']),.128)
    assert np.allclose(boxes[0]['rotation'].T@boxes[0]['rotation'],np.eye(3))
    assert np.allclose(boxes[0]['half_size'],[.06,.035,.004])


def test_changing_reference_coordinates_does_not_change_ray_evidence():
    depth=np.full((40,40),2.);k=np.array([[30.,0,20],[0,30.,20],[0,0,1.]])
    points=np.array([[0,0,1.],[0,0,2.],[0,0,2.5],[12,0,1.]])
    original=classify_space(points,depth,k,np.eye(4))
    a=.63;c,s=np.cos(a),np.sin(a)
    transform=np.array([[c,-s,0,4.],[s,c,0,-3.],[0,0,1,2.],[0,0,0,1.]])
    shifted=(np.column_stack((points,np.ones(len(points))))@transform.T)[:,:3]
    assert classify_space(shifted,depth,k,transform)['states']==original['states']


def test_volume_model_matches_configured_study_urdf_instead_of_object_dimensions():
    import xml.etree.ElementTree as ET
    path=Path(__file__).resolve().parents[1]/'src/smartwheelchair/urdf/occupant_arm.xacro'
    source=ET.parse(path).getroot();namespace={'x':'http://www.ros.org/wiki/xacro'}
    finger=source.find("x:macro[@name='occupant_finger']",namespace)
    size=np.fromstring(finger.find('link/collision/geometry/box').get('size'),sep=' ')
    jaws=source.findall('.//x:occupant_finger',namespace)
    offsets={jaw.get('name'):float(jaw.get('offset')) for jaw in jaws}
    joints={'occupant_shoulder_yaw':0.,'occupant_shoulder_pitch':0.,'occupant_elbow':0.,
            'occupant_wrist_pitch':0.,'occupant_front_clamp':0.,'occupant_back_clamp':0.}
    boxes=pad_geometry(joints)
    assert np.allclose(2*boxes[0]['half_size'],size)
    assert np.isclose(boxes[0]['center'][2]-boxes[1]['center'][2],offsets['front']-offsets['back'])


def test_large_joint_sweep_fails_closed_when_sampling_budget_is_exhausted():
    rest={'occupant_shoulder_yaw':-1.7,'occupant_shoulder_pitch':0.,'occupant_elbow':-1.5,
          'occupant_wrist_pitch':0.,'occupant_front_clamp':0.,'occupant_back_clamp':0.}
    path=[{**rest,'occupant_shoulder_yaw':yaw} for yaw in (-1.7,1.7,-1.7,1.7)]
    result=inspect_pad_path(path,np.full((40,40),2.),np.eye(3),np.eye(4))
    assert result['status']=='unknown' and result['reason']=='sampling_budget_exceeded'


def test_grip_trajectory_checks_rest_jaw_opening_preparation_and_actual_join():
    from nara_gripper_clearance import grip_trajectory

    rest = {'occupant_shoulder_yaw': 0., 'occupant_shoulder_pitch': 0.,
            'occupant_elbow': -1.57, 'occupant_wrist_pitch': 0.,
            'occupant_front_clamp': 0., 'occupant_back_clamp': 0.}
    open_jaws = {'occupant_front_clamp': -.01, 'occupant_back_clamp': .02}
    preparation = [{'occupant_elbow': -1.75}, {'occupant_shoulder_yaw': -1.}]
    first = {key: rest[key] for key in rest if key not in open_jaws}
    first.update(occupant_shoulder_yaw=-1.1, occupant_elbow=-1.7)
    approach = [first, {**first, 'occupant_shoulder_pitch': -.05}]
    trajectory = grip_trajectory(rest, open_jaws, preparation, approach)

    assert trajectory == [rest, {**rest, **open_jaws}, {**rest, **open_jaws, 'occupant_elbow': -1.75},
                          {**rest, **open_jaws, 'occupant_elbow': -1.75, 'occupant_shoulder_yaw': -1.},
                          {**first, **open_jaws}, {**approach[-1], **open_jaws}]
    unavailable = np.full((100, 100), np.nan)
    assert inspect_pad_path(trajectory, unavailable, np.eye(3), np.eye(4))['status'] == 'unknown'

def test_reversing_the_checked_grip_trajectory_restores_the_initial_finger_positions():
    from nara_gripper_clearance import grip_reference_steps, grip_trajectory

    arm = ('occupant_shoulder_yaw', 'occupant_shoulder_pitch', 'occupant_elbow', 'occupant_wrist_pitch')
    rest = dict.fromkeys(arm, 0.)
    rest.update(occupant_front_clamp=0., occupant_back_clamp=0.)
    open_jaws = {'occupant_front_clamp': -.018, 'occupant_back_clamp': .02}
    lift = {'occupant_shoulder_pitch': -.45}
    approach = [{**rest, **lift, 'occupant_shoulder_yaw': -.9}]
    checked = grip_trajectory(rest, open_jaws, [lift], approach)

    observed = dict(checked[-1])
    returned = []
    for waypoint, command in grip_reference_steps(checked[::-1]):
        observed.update(command)
        assert observed == checked[::-1][waypoint]
        returned.append(command)

    assert returned[0] == {'occupant_shoulder_yaw': 0.}
    assert returned[-1] == {'occupant_front_clamp': 0., 'occupant_back_clamp': 0.}
    assert observed == rest


def test_recorded_premature_contact_pose_is_not_certified_free_by_partial_depth():
    with np.load(Path(__file__).parent/'fixtures/observed_grasp_packet.npz',allow_pickle=False) as packet:
        joints=json.loads(str(packet['first_contact_joints']))
        result=inspect_pad_path([joints],packet['depth'],packet['k'],packet['optical_to_base'])
        assert result['status']!='observed_free'
        assert result['surface_samples']+result['unknown_samples']>0
        path=vertical_approach(packet['target'])
        assert path
        result=inspect_pad_path(path,packet['depth'],packet['k'],packet['optical_to_base'],
                                clamps={'occupant_front_clamp':-.01,'occupant_back_clamp':.02})
        assert result['status']!='observed_free'


def test_additional_calibrated_view_can_fill_unseen_space_without_erasing_surface_returns():
    joints={**vertical_approach([-.04,-.57,1.003])[0],
            'occupant_front_clamp': -.01, 'occupant_back_clamp': .02}
    k=np.array([[120.,0,160],[0,120.,120],[0,0,1.]])
    uncovered=np.full((240,320),np.nan)
    far=np.full_like(uncovered,4.)
    assert inspect_pad_path([joints],uncovered,k,np.eye(4))['status']=='unknown'
    filled=inspect_pad_path([joints],uncovered,k,np.eye(4),additional_views=[(far,k,np.eye(4))])
    assert filled['status']=='observed_free'
    surface=np.full_like(uncovered,pad_geometry(joints)[0]['center'][2])
    blocked=inspect_pad_path([joints],surface,k,np.eye(4),additional_views=[(far,k,np.eye(4))])
    assert blocked['status']=='near_observed_surface'
    from_second=inspect_pad_path([joints],uncovered,k,np.eye(4),additional_views=[(surface,k,np.eye(4))])
    first_surface=from_second['first_surface']
    assert first_surface['waypoint']==0
    assert first_surface['pad']=='front'
    assert first_surface['view_indices']==[1]
    depth_point=first_surface['sample_base_m']
    assert classify_space([depth_point],surface,k,np.eye(4))['states']==['surface']
    return_record, = first_surface['returns']
    assert return_record['view_index'] == 1
    assert np.isclose(return_record['point_base_m'][2], surface[0, 0])
    assert np.linalg.norm(np.array(return_record['point_base_m']) - depth_point) < .04
    assert 'first_surface' not in filled


def test_unknown_pad_diagnostic_survives_when_another_pad_has_surface_returns():
    joints={**vertical_approach([-.04,-.57,1.003])[0],
            'occupant_front_clamp':-.01, 'occupant_back_clamp':.02}
    k = np.array([[120.,0.,160.],[0.,120.,120.],[0.,0.,1.]])
    depth = np.full((240,320), np.nan)
    point = pad_geometry(joints)[0]['center']
    u, v = np.floor((k @ point)[:2]/point[2]).astype(int)
    depth[v-5:v+6, u-5:u+6] = point[2]
    clearance = inspect_pad_path([joints], depth, k, np.eye(4))

    assert clearance['status'] == 'near_observed_surface'
    missing = clearance['first_unknown']
    assert missing['waypoint'] == 0
    assert classify_space([missing['sample_base_m']], depth, k, np.eye(4))['states'] == ['unknown']


def test_rest_pad_diagnostic_distinguishes_a_second_nearby_surface_without_clearing_either():
    rest = dict.fromkeys(('occupant_shoulder_yaw', 'occupant_shoulder_pitch',
                          'occupant_elbow', 'occupant_wrist_pitch',
                          'occupant_front_clamp', 'occupant_back_clamp'), 0.)
    front, back = pad_geometry(rest)
    pose = np.eye(4)
    pose[:2, 3] = front['center'][:2]
    k = np.array([[250., 0., 160.], [0., 250., 120.], [0., 0., 1.]])
    own_depth = front['center'][2] - front['half_size'][2]
    nearby_depth = own_depth + .013
    primary = (np.full((240, 320), own_depth), k, pose)
    other = (np.full((240, 320), nearby_depth), k, pose)
    moved = {**rest, 'occupant_back_clamp': .02}
    path = [rest, moved]

    own_only = inspect_pad_path(path, *primary, diagnose_rest_pads=True)
    combined = inspect_pad_path(path, *primary, additional_views=[other], diagnose_rest_pads=True)
    baseline = inspect_pad_path(path, *primary, additional_views=[other])
    own_diagnostic = own_only['rest_pad_diagnostic']
    mixed_diagnostic = combined.pop('rest_pad_diagnostic')

    assert combined == baseline
    assert combined['status'] == 'near_observed_surface'
    assert own_diagnostic['surface_samples_exclusively_near_rest_pads'] > 0
    assert own_diagnostic['surface_samples_with_unmatched_return'] == 0
    assert own_diagnostic['surface_samples_exclusively_matching_arm'] > 0
    assert mixed_diagnostic['surface_samples_with_unmatched_return'] > 0
    assert mixed_diagnostic['surface_samples_with_unmodeled_arm_return'] > 0
    outside = mixed_diagnostic['first_unknown_outside_rest_pads']
    assert outside['pad'] == 'back'
    assert outside['sample_base_m'][2] > back['center'][2] + back['half_size'][2]
    assert any(item['view_index'] == 1 for item in mixed_diagnostic['first_unmatched_surface']['returns'])


# ---------------------------------------------------------------------------
# Wave 2 — Pixel-Center Calibration, Calibrated Self-Geometry & Fail-Closed
# Negative Controls (NC-1 .. NC-8) + Preflight Explainability Tests
# ---------------------------------------------------------------------------

def _synthetic_rest_joints():
    return {
        'occupant_shoulder_yaw': 0.,
        'occupant_shoulder_pitch': -.105,
        'occupant_elbow': -1.75,
        'occupant_wrist_pitch': .10,
        'occupant_front_clamp': 0.,
        'occupant_back_clamp': 0.,
    }


def _look_at_optical_to_base(cam_pos, target, up=(0., 0., 1.)):
    """Build rigid 4x4 optical_to_base transform (+Z forward, +X right, +Y down)."""
    origin = np.asarray(cam_pos, dtype=float)
    z_axis = np.asarray(target, dtype=float) - origin
    z_axis = z_axis / np.linalg.norm(z_axis)
    up_vec = np.asarray(up, dtype=float)
    x_axis = np.cross(z_axis, up_vec)
    if np.linalg.norm(x_axis) < 1e-6:
        x_axis = np.cross(z_axis, np.array([1., 0., 0.]))
    x_axis = x_axis / np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    mat = np.eye(4, dtype=float)
    mat[:3, 0] = x_axis
    mat[:3, 1] = y_axis
    mat[:3, 2] = z_axis
    mat[:3, 3] = origin
    return mat


def _render_synthetic_scene(
    shape,
    k,
    optical_to_base,
    joints,
    *,
    background_depth=3.0,
    extra_boxes=(),
    include_occupant=True,
    include_chair=True,
    pixel_center_offset=.5,
):
    """Render exact analytic depth of self-model + optional synthetic external OBBs."""
    from nara_self_geometry import SelfPrimitive, ray_primitive_depth, render_self_depth_map

    h, w = shape
    rendered = render_self_depth_map(
        shape,
        k,
        optical_to_base,
        joints,
        pixel_center_offset=pixel_center_offset,
        include_occupant=include_occupant,
        include_chair=include_chair,
    )
    depth = np.minimum(rendered['t_min'], float(background_depth))
    if extra_boxes:
        k_inv = np.linalg.inv(k)
        yy, xx = np.mgrid[:h, :w]
        optics = np.column_stack((
            xx.ravel().astype(float) + pixel_center_offset,
            yy.ravel().astype(float) + pixel_center_offset,
            np.ones(h * w, dtype=float),
        )) @ k_inv.T
        rays = optics @ optical_to_base[:3, :3].T
        origin = optical_to_base[:3, 3]
        for center, half_size in extra_boxes:
            prim = SelfPrimitive(
                name='external_box',
                partition='chair',
                kind='box',
                center=np.asarray(center, dtype=float),
                rotation=np.eye(3, dtype=float),
                half_size=np.asarray(half_size, dtype=float),
            )
            hit = ray_primitive_depth(origin, rays, prim).reshape(h, w)
            depth = np.minimum(depth, hit)
    return depth


def test_pixel_center_backprojection_eliminates_half_pixel_bias_roundtrip():
    h, w = 120, 160
    k = np.array([[180., 0., w / 2.], [0., 180., h / 2.], [0., 0., 1.]])
    pose = _look_at_optical_to_base([0.5, -0.5, 1.3], [0.1, -0.1, 0.8])
    # Exact pixel center (80.5, 60.5) at depth 0.80 m; surrounding pixels farther so argmin selects (80, 60)
    ray_opt = np.linalg.inv(k) @ np.array([80.5, 60.5, 1.0])
    pt_cam = ray_opt * 0.80
    pt_base = pose[:3, :3] @ pt_cam + pose[:3, 3]
    depth = np.full((h, w), 2.0, dtype=float)
    depth[60, 80] = 0.80

    fixed = classify_space([pt_base], depth, k, pose, include_surface_returns=True)
    legacy = classify_space([pt_base], depth, k, pose, include_surface_returns=True, pixel_center_offset=0.0)

    assert fixed['states'] == ['surface']
    # Default +0.5 px offset hits exact pixel center with zero bias
    err_fixed = np.linalg.norm(np.asarray(fixed['surface_returns'][0]) - pt_base)
    err_legacy = np.linalg.norm(np.asarray(legacy['surface_returns'][0]) - pt_base)
    assert err_fixed < 1e-12
    assert err_legacy > 0.0025

    # Configurable z_min_m supports assistance_depth near-clip (0.15 m) while failing closed on invalid bounds
    close_depth = np.full((h, w), 2.0, dtype=float)
    close_depth[60, 80] = 0.18
    pt_close = pose[:3, :3] @ (ray_opt * 0.18) + pose[:3, 3]
    assert classify_space([pt_close], close_depth, k, pose)['states'] == ['unknown']
    assert classify_space([pt_close], close_depth, k, pose, z_min_m=0.15)['states'] == ['surface']
    assert classify_space([pt_close], close_depth, k, pose, z_min_m=0.01)['reason'] == 'invalid_calibration'
    assert classify_space([pt_close], close_depth, k, pose, pixel_center_offset=1.5)['reason'] == 'invalid_calibration'


def test_urdf_self_geometry_matches_xacro_dimensions_and_excludes_lap_workspace():
    import xml.etree.ElementTree as ET
    from nara_self_geometry import build_self_model, point_primitive_signed_distance

    urdf_dir = Path(__file__).resolve().parents[1] / 'src/smartwheelchair/urdf'
    ns = {'x': 'http://www.ros.org/wiki/xacro'}
    arm_root = ET.parse(urdf_dir / 'occupant_arm.xacro').getroot()
    occ_root = ET.parse(urdf_dir / 'seated_occupant.xacro').getroot()

    rest = _synthetic_rest_joints()
    prims = {p.name: p for p in build_self_model(rest)}
    partitions = {p.partition for p in prims.values()}
    assert partitions == {'distal', 'proximal', 'occupant', 'chair'}

    # Cross-check forearm and upper_arm cylinders against occupant_arm.xacro
    for link_name in ('occupant_upper_arm', 'occupant_forearm'):
        cyl = arm_root.find(f".//link[@name='{link_name}']/visual/geometry/cylinder", ns)
        assert np.isclose(prims[link_name].radius, float(cyl.get('radius')))
        assert np.isclose(prims[link_name].half_length, float(cyl.get('length')) / 2.)

    # Cross-check right_thigh and torso against seated_occupant.xacro
    for vis_name in ('right_thigh', 'torso'):
        vis = occ_root.find(f".//link[@name='seated_occupant']/visual[@name='{vis_name}']", ns)
        cyl = vis.find('geometry/cylinder')
        xyz = np.fromstring(vis.find('origin').get('xyz'), sep=' ')
        assert np.allclose(prims[vis_name].center, xyz)
        assert np.isclose(prims[vis_name].radius, float(cyl.get('radius')))
        assert np.isclose(prims[vis_name].half_length, float(cyl.get('length')) / 2.)

    # Verify lap workspace control point is strictly outside ALL chair & occupant primitives
    lap_control = np.array([[0.14, -0.134, 1.05]])
    for prim in prims.values():
        if prim.partition in ('occupant', 'chair'):
            assert float(point_primitive_signed_distance(lap_control, prim)[0]) > 0.05


def test_nc1_external_obstacle_in_cast_shadow_behind_arm_always_vetoes():
    rest = _synthetic_rest_joints()
    front_pad = pad_geometry(rest)[0]
    k = np.array([[220., 0., 80.], [0., 220., 60.], [0., 0., 1.]])
    # Front view looking at the front pad so space behind the pad is in its cast shadow
    cam_front = _look_at_optical_to_base([0.55, -0.12, 0.82], front_pad['center'])
    # Place a hidden 2 cm external obstacle 12 cm directly behind the resting pad along the camera ray
    ray_dir = front_pad['center'] - cam_front[:3, 3]
    ray_dir /= np.linalg.norm(ray_dir)
    hidden_obstacle = front_pad['center'] + 0.12 * ray_dir
    depth_front = _render_synthetic_scene(
        (120, 160), k, cam_front, rest, extra_boxes=[(hidden_obstacle, [0.010, 0.010, 0.010])]
    )

    # Query point right at the hidden obstacle inside the arm's cast shadow
    res = classify_space(
        [hidden_obstacle], depth_front, k, cam_front, self_model=rest, return_detailed_states=True
    )
    assert res['self_mask_active'] is True
    assert res['states'] == ['unknown']
    assert res['detailed_states'] == ['self_occluded_shadow']

    # Oblique second camera looking around the arm detects the hidden obstacle as a hard external_surface veto
    cam_oblique = _look_at_optical_to_base([0.05, -0.65, 1.10], hidden_obstacle)
    depth_oblique = _render_synthetic_scene(
        (120, 160), k, cam_oblique, rest, extra_boxes=[(hidden_obstacle, [0.010, 0.010, 0.010])]
    )
    res_oblique = classify_space(
        [hidden_obstacle], depth_oblique, k, cam_oblique, self_model=rest, return_detailed_states=True
    )
    assert res_oblique['states'] == ['surface']
    assert res_oblique['detailed_states'] == ['external_surface']


def test_nc2_external_obstacle_anywhere_along_finger_corridor_always_triggers_hard_veto():
    from nara_arm_geometry import raised_preparation
    from nara_gripper_clearance import grip_trajectory

    rest = _synthetic_rest_joints()
    jaws = {'occupant_front_clamp': -.01, 'occupant_back_clamp': .02}
    prep = raised_preparation([-.04, -.58, .98])
    assert prep
    path = grip_trajectory(rest, jaws, prep, [], open_after_lift=True)
    # Build two calibrated cameras observing the full preparation corridor
    k = np.array([[140., 0., 120.], [0., 140., 90.], [0., 0., 1.]])
    cam_a = _look_at_optical_to_base([0.55, -0.35, 1.55], [0.05, -0.18, 0.95])
    cam_b = _look_at_optical_to_base([-0.35, -0.45, 1.55], [0.05, -0.18, 0.95])

    # Place a synthetic obstacle at 4 distinct points spanning the entire finger corridor:
    # (0) 8 mm in front of resting front pad (Front-Guard!),
    # (1) mid-lift above thigh, (2) raised before yaw turn, (3) terminal yaw-turned pose.
    rest_front = pad_geometry(rest)[0]['center']
    ray_to_cam_a = cam_a[:3, 3] - rest_front
    ray_to_cam_a /= np.linalg.norm(ray_to_cam_a)
    corridor_obstacles = [
        rest_front + 0.012 * ray_to_cam_a,  # 8 mm in front of pad face (Case A Front-Guard!)
        pad_geometry(path[2])[0]['center'],
        pad_geometry(path[4])[0]['center'],
        pad_geometry(path[-1])[0]['center'],
    ]
    full_gate = {
        'contacts_clear': True,
        'contact_age_s': 0.02,
        'wrench_within_rest_band': True,
        'wrench_age_s': 0.02,
        'max_encoder_drift_rad': 0.0005,
        'encoder_age_s': 0.02,
    }
    for obstacle_center in corridor_obstacles:
        extra = [(obstacle_center, [0.012, 0.012, 0.012])]
        da = _render_synthetic_scene((180, 240), k, cam_a, rest, extra_boxes=extra)
        db = _render_synthetic_scene((180, 240), k, cam_b, rest, extra_boxes=extra)
        report = inspect_pad_path(
            path,
            da,
            k,
            cam_a,
            additional_views=[(db, k, cam_b)],
            self_occlusion_joints=rest,
            resting_interior_gate=full_gate,
        )
        assert report['status'] == 'near_observed_surface'
        assert report['classification']['external_surface'] > 0
        assert report['resting_interior_gate']['granted'] is False


def test_nc3_flush_plate_2mm_above_resting_pad_never_clears_and_vetoes_from_oblique():
    rest = _synthetic_rest_joints()
    front = pad_geometry(rest)[0]
    # 3 mm thin plate sitting 2 mm above front pad (outside V_pads(q0), since zero outward padding!)
    plate_center = front['center'] + front['rotation'] @ np.array([0., 0., front['half_size'][2] + 0.0035])
    plate_half = np.array([0.04, 0.025, 0.0015])
    k = np.array([[260., 0., 100.], [0., 260., 80.], [0., 0., 1.]])
    # Top view perpendicular to pad
    cam_top = _look_at_optical_to_base(front['center'] + np.array([0., 0., 0.55]), front['center'], up=(1., 0., 0.))
    # Oblique side view seeing the plate separated from the pad
    cam_oblique = _look_at_optical_to_base(front['center'] + np.array([0.45, -0.35, 0.25]), front['center'])
    d_top = _render_synthetic_scene((160, 200), k, cam_top, rest, extra_boxes=[(plate_center, plate_half)])
    d_obl = _render_synthetic_scene((160, 200), k, cam_oblique, rest, extra_boxes=[(plate_center, plate_half)])

    # Path lifting slightly through the 2 mm gap above the resting pad
    lifted = {**rest, 'occupant_shoulder_pitch': rest['occupant_shoulder_pitch'] - 0.04}
    full_gate = {
        'contacts_clear': True,
        'contact_age_s': 0.02,
        'wrench_within_rest_band': True,
        'wrench_age_s': 0.02,
        'max_encoder_drift_rad': 0.0005,
        'encoder_age_s': 0.02,
    }
    top_only = inspect_pad_path([rest, lifted], d_top, k, cam_top, self_occlusion_joints=rest, resting_interior_gate=full_gate)
    assert top_only['status'] != 'observed_free'
    assert top_only['resting_interior_gate']['granted'] is False

    both = inspect_pad_path(
        [rest, lifted],
        d_top,
        k,
        cam_top,
        additional_views=[(d_obl, k, cam_oblique)],
        self_occlusion_joints=rest,
        resting_interior_gate=full_gate,
    )
    assert both['status'] == 'near_observed_surface'
    assert both['classification']['external_surface'] > 0


def test_nc4_obstacle_on_right_thigh_always_vetoes_while_thigh_background_preserves_free():
    rest = _synthetic_rest_joints()
    k = np.array([[220., 0., 100.], [0., 220., 80.], [0., 0., 1.]])
    # Top-down camera looking straight past the space above right_thigh (top z = 0.703) onto right_thigh
    cam = _look_at_optical_to_base([0.16, -0.105, 1.35], [0.16, -0.105, 0.63], up=(1., 0., 0.))
    query_above_thigh = np.array([[0.16, -0.105, 0.730]])

    # Clean scene (no obstacle): ray terminates on right_thigh behind query -> MUST certify observed_free!
    depth_clean = _render_synthetic_scene((160, 200), k, cam, rest, include_occupant=True, include_chair=True)
    res_clean = classify_space(query_above_thigh, depth_clean, k, cam, self_model=rest, return_detailed_states=True)
    assert res_clean['self_mask_active'] is True
    assert res_clean['states'] == ['free']
    assert res_clean['detailed_states'] == ['observed_free']

    # Now place a 25 mm external obstacle resting directly on top of right_thigh (z in [0.703, 0.728])
    obstacle_on_thigh = ([0.16, -0.105, 0.7155], [0.025, 0.025, 0.0125])
    depth_obs = _render_synthetic_scene(
        (160, 200), k, cam, rest, extra_boxes=[obstacle_on_thigh], include_occupant=True, include_chair=True
    )
    res_obs = classify_space(query_above_thigh, depth_obs, k, cam, self_model=rest, return_detailed_states=True)
    assert res_obs['states'] == ['surface']
    assert res_obs['detailed_states'] == ['external_surface']


def test_nc5_adversarial_return_behind_front_pad_interior_fails_silhouette_edge_guard():
    from nara_self_geometry import evaluate_self_mask, render_self_depth_map

    rest = _synthetic_rest_joints()
    front, back = pad_geometry(rest)
    # Camera aligned along the normal connecting front pad -> back pad so front pad solidly occludes back pad
    axis = back['center'] - front['center']
    axis /= np.linalg.norm(axis)
    cam = _look_at_optical_to_base(front['center'] - 0.45 * axis, front['center'], up=(1., 0., 0.))
    k = np.array([[300., 0., 100.], [0., 300., 80.], [0., 0., 1.]])
    depth = _render_synthetic_scene((160, 200), k, cam, rest, include_occupant=False, include_chair=False)

    rendered = render_self_depth_map((160, 200), k, cam, rest, include_occupant=False, include_chair=False)
    prims = rendered['primitives']
    front_idx = next(i for i, p in enumerate(prims) if p.name == 'occupant_front_finger')
    back_slot = next(s for s, i in enumerate(rendered['distal_indices']) if prims[i].name == 'occupant_back_finger')
    back_depth_map = rendered['distal_depths'][back_slot]

    # Pick the dead-center interior pixel of front_finger where back_finger sits directly behind it
    center_v, center_u = 80, 100
    assert rendered['min_link_index'][center_v, center_u] == front_idx
    assert np.isfinite(back_depth_map[center_v, center_u])
    assert back_depth_map[center_v, center_u] > rendered['t_min'][center_v, center_u] + 0.05

    # Inject adversarial return equal to back_finger's exact depth at front_finger's non-silhouette interior!
    adversarial = depth.copy()
    adversarial[center_v, center_u] = back_depth_map[center_v, center_u]
    buf = evaluate_self_mask(adversarial, k, cam, rest, include_occupant=False, include_chair=False)
    assert buf.calibration_ok is True
    # Silhouette-Edge Guard MUST reject the interior pixel (all 4 corners solidly hit front_finger!)
    assert bool(buf.is_self_distal[center_v, center_u]) is False
    assert bool(buf.is_distal_silhouette_match[center_v, center_u]) is False

    # And querying a point at that adversarial depth MUST return external_surface!
    ray_opt = np.linalg.inv(k) @ np.array([center_u + 0.5, center_v + 0.5, 1.0])
    adv_pt = cam[:3, :3] @ (ray_opt * adversarial[center_v, center_u]) + cam[:3, 3]
    res = classify_space([adv_pt], adversarial, k, cam, self_model=buf, return_detailed_states=True)
    assert res['states'] == ['surface']
    assert res['detailed_states'] == ['external_surface']


def test_nc6_case_c_perturbed_tf_triggers_calibration_mismatch_and_fails_closed():
    from nara_self_geometry import evaluate_self_mask

    rest = _synthetic_rest_joints()
    front = pad_geometry(rest)[0]
    k = np.array([[240., 0., 100.], [0., 240., 80.], [0., 0., 1.]])
    cam_true = _look_at_optical_to_base([0.50, -0.35, 1.20], front['center'])
    depth = _render_synthetic_scene((160, 200), k, cam_true, rest)

    # Perturb camera-to-base TF by +3 cm laterally
    cam_perturbed = cam_true.copy()
    cam_perturbed[:3, 3] += np.array([0.0, 0.03, 0.0])

    buf_ok = evaluate_self_mask(depth, k, cam_true, rest)
    buf_bad = evaluate_self_mask(depth, k, cam_perturbed, rest)
    assert buf_ok.calibration_ok is True
    assert buf_bad.calibration_ok is False
    assert buf_bad.calibration_reason == 'self_model_calibration_mismatch'
    assert int(buf_bad.is_self_distal.sum()) == 0

    report = inspect_pad_path([rest], depth, k, cam_perturbed, self_occlusion_joints=rest)
    assert report['status'] != 'observed_free'
    assert report['classification']['calibration_mismatch_views'] == [0]
    assert report['classification']['self_mask_active_views'] == 0
    assert report.get('reason') == 'self_model_calibration_mismatch'


def test_nc7_resting_interior_gate_strictly_enforces_all_physical_and_freshness_preconditions():
    rest = _synthetic_rest_joints()
    front = pad_geometry(rest)[0]
    k = np.array([[200., 0., 100.], [0., 200., 80.], [0., 0., 1.]])
    # Two opposing views observe the resting pad surfaces cleanly with zero external obstacles
    cam_a = _look_at_optical_to_base([0.50, -0.35, 1.30], front['center'])
    cam_b = _look_at_optical_to_base([-0.25, -0.55, 1.15], front['center'])
    da = _render_synthetic_scene((160, 200), k, cam_a, rest)
    db = _render_synthetic_scene((160, 200), k, cam_b, rest)

    valid_gate = {
        'contacts_clear': True,
        'contact_age_s': 0.03,
        'wrench_within_rest_band': True,
        'wrench_age_s': 0.03,
        'max_encoder_drift_rad': 0.0005,
        'encoder_age_s': 0.03,
    }
    # Without resting_interior_gate, resting pad samples stay non-free (fail closed!)
    no_gate = inspect_pad_path([rest], da, k, cam_a, additional_views=[(db, k, cam_b)], self_occlusion_joints=rest)
    assert no_gate['status'] == 'unknown'
    assert no_gate['classification']['self_occupied_at_rest'] == 0

    # With ALL preconditions valid on [rest], samples strictly inside V_pads(q0) transition to self_occupied_at_rest
    ok_res = inspect_pad_path(
        [rest],
        da,
        k,
        cam_a,
        additional_views=[(db, k, cam_b)],
        self_occlusion_joints=rest,
        resting_interior_gate=valid_gate,
    )
    assert ok_res['resting_interior_gate']['granted'] is True
    assert ok_res['classification']['self_occupied_at_rest'] > 0
    assert ok_res['status'] == 'observed_free'

    # Mutate EVERY single precondition individually -> EVERY ONE must fail closed!
    failing_mutations = [
        {'contacts_clear': False},
        {'contact_age_s': 0.16},
        {'wrench_within_rest_band': False},
        {'wrench_age_s': 0.20},
        {'max_encoder_drift_rad': 0.003},
        {'encoder_age_s': 0.18},
        {'contract_m': -0.001},  # outward padding strictly forbidden!
    ]
    for override in failing_mutations:
        bad_gate = {**valid_gate, **override}
        res = inspect_pad_path(
            [rest],
            da,
            k,
            cam_a,
            additional_views=[(db, k, cam_b)],
            self_occlusion_joints=rest,
            resting_interior_gate=bad_gate,
        )
        assert res['resting_interior_gate']['granted'] is False, f'Should have denied for {override}'
        assert res['classification']['self_occupied_at_rest'] == 0
        assert res['status'] != 'observed_free'


def test_nc8_observed_grasp_packet_and_conflicting_views_stay_vetoed_with_self_mask():
    with np.load(Path(__file__).parent / 'fixtures/observed_grasp_packet.npz', allow_pickle=False) as packet:
        joints = json.loads(str(packet['first_contact_joints']))
        result = inspect_pad_path(
            [joints],
            packet['depth'],
            packet['k'],
            packet['optical_to_base'],
            self_occlusion_joints=joints,
        )
        assert result['status'] != 'observed_free'
        path = vertical_approach(packet['target'])
        assert path
        result_path = inspect_pad_path(
            path,
            packet['depth'],
            packet['k'],
            packet['optical_to_base'],
            clamps={'occupant_front_clamp': -.01, 'occupant_back_clamp': .02},
            self_occlusion_joints=joints,
        )
        assert result_path['status'] != 'observed_free'

    # Conflicting two-view test: view 0 sees free, view 1 sees external surface -> MUST veto unconditionally!
    rest = _synthetic_rest_joints()
    lifted = {**rest, 'occupant_shoulder_pitch': -1.0}
    target_pt = pad_geometry(lifted)[0]['center']
    k = np.array([[130., 0., 100.], [0., 130., 80.], [0., 0., 1.]])
    cam = _look_at_optical_to_base([0.65, -0.55, 1.35], 0.5 * (pad_geometry(rest)[0]['center'] + target_pt))
    d_free = _render_synthetic_scene((160, 200), k, cam, rest)
    d_blocked = _render_synthetic_scene((160, 200), k, cam, rest, extra_boxes=[(target_pt, [0.02, 0.02, 0.02])])
    assert inspect_pad_path([lifted], d_free, k, cam, self_occlusion_joints=rest)['status'] == 'observed_free'
    conflict = inspect_pad_path(
        [lifted],
        d_free,
        k,
        cam,
        additional_views=[(d_blocked, k, cam)],
        self_occlusion_joints=rest,
    )
    assert conflict['status'] == 'near_observed_surface'
    assert conflict['classification']['external_surface'] > 0


def test_archived_gazebo_gap_coverage_replay_eliminates_arm_false_positives_and_preserves_external_veto():
    from nara_arm_geometry import JOINTS, raised_preparation
    from nara_gripper_clearance import grip_trajectory

    evidence_root = Path(__file__).resolve().parents[1] / 'evidence/glass-grip-stow-20261203'
    if not (evidence_root / 'gap-coverage/views.npz').exists():
        return
    names = (*JOINTS, 'occupant_wrist_pitch', 'occupant_front_clamp', 'occupant_back_clamp')
    jaws = {'occupant_front_clamp': -.018, 'occupant_back_clamp': .02}
    prep = raised_preparation([-.034825286, -.609230676, .9784])

    def load_scene(scene_name):
        scene = evidence_root / scene_name
        raw = json.loads((scene / 'joints.json').read_text())['positions']
        rest = {n: raw[n] for n in names}
        with np.load(scene / 'views.npz') as f:
            views = [
                tuple(f[n[:-6] + s] for s in ('_depth', '_k', '_optical_to_base'))
                for n in sorted(f.files)
                if n.endswith('_depth')
            ]
        return rest, views

    rest_gc, views_gc = load_scene('gap-coverage')
    path_gc = grip_trajectory(rest_gc, jaws, prep, [])
    # Archived Dec 3 2026 capture used legacy oversized palm (0, 0.04, 0) r=0.038,
    # whereas current occupant_arm.xacro:43 uses compact palm (0, 0.005, 0) r=0.024.
    # The compact URDF-truth model MUST fail closed on the unmodeled legacy palm
    # protrusion and on views with < min_interior_pixels (views 10 and 15).
    diag = inspect_pad_path(path_gc, *views_gc[0], additional_views=views_gc[1:], diagnose_rest_pads=True)
    assert diag['rest_pad_diagnostic']['surface_samples_with_unmodeled_arm_return'] > 0
    masked_gc = inspect_pad_path(path_gc, *views_gc[0], additional_views=views_gc[1:], self_occlusion_joints=rest_gc)
    assert masked_gc['status'] == 'near_observed_surface'
    assert masked_gc['classification']['external_surface'] > 0
    assert masked_gc['classification']['self_mask_active_views'] == 14
    assert masked_gc['classification']['calibration_mismatch_views'] == [10, 15]

    rest_ext, views_ext = load_scene('gap-coverage-external')
    path_ext = grip_trajectory(rest_ext, jaws, prep, [])
    masked_ext = inspect_pad_path(path_ext, *views_ext[0], additional_views=views_ext[1:], self_occlusion_joints=rest_ext)
    assert masked_ext['status'] == 'near_observed_surface'
    assert masked_ext['classification']['external_surface'] >= 6195

    rest_opt, views_opt = load_scene('gap-forearm-optical-control')
    path_opt = grip_trajectory(rest_opt, jaws, prep, [])
    masked_opt = inspect_pad_path(path_opt, *views_opt[0], additional_views=views_opt[1:], self_occlusion_joints=rest_opt)
    assert masked_opt['status'] == 'observed_free'
    assert masked_opt['classification']['observed_free'] == 209920


def test_inv2_urdf_occupant_hand_palm_parity_and_zero_phantom_air():
    import xml.etree.ElementTree as ET
    from nara_arm_geometry import forward
    from nara_self_geometry import (
        arm_rotation,
        build_self_model,
        distal_arm_primitives,
        evaluate_self_mask,
        render_self_depth_map,
    )

    urdf_path = Path(__file__).resolve().parents[1] / 'src/smartwheelchair/urdf/occupant_arm.xacro'
    ns = {'x': 'http://www.ros.org/wiki/xacro'}
    arm_root = ET.parse(urdf_path).getroot()
    hand_link = arm_root.find(".//link[@name='occupant_hand']", ns)
    assert hand_link is not None

    # gripper=True branch in occupant_arm.xacro:43
    if_vis = hand_link.find("x:if[@value='${gripper}']/visual", ns)
    assert if_vis is not None
    urdf_gripper_origin = np.fromstring(if_vis.find('origin').get('xyz'), sep=' ')
    urdf_gripper_radius = float(if_vis.find('geometry/sphere').get('radius'))
    assert np.allclose(urdf_gripper_origin, [0.0, 0.005, 0.0])
    assert np.isclose(urdf_gripper_radius, 0.024)

    # gripper=False branch in occupant_arm.xacro:44
    unless_vis = hand_link.find("x:unless[@value='${gripper}']/visual", ns)
    assert unless_vis is not None
    urdf_nogrip_radius = float(unless_vis.find('geometry/sphere').get('radius'))
    assert np.isclose(urdf_nogrip_radius, 0.038)

    rest = _synthetic_rest_joints()
    wrist_pos = forward(rest)
    r_hand = arm_rotation(
        rest['occupant_shoulder_yaw'],
        rest['occupant_shoulder_pitch'] + rest['occupant_elbow'] + rest['occupant_wrist_pitch'],
    )

    hand_grip = next(p for p in distal_arm_primitives(rest, gripper=True) if p.name == 'occupant_hand')
    assert np.allclose(hand_grip.center, wrist_pos + r_hand @ urdf_gripper_origin)
    assert np.isclose(hand_grip.radius, urdf_gripper_radius)

    hand_nogrip = next(p for p in distal_arm_primitives(rest, gripper=False) if p.name == 'occupant_hand')
    assert np.allclose(hand_nogrip.center, wrist_pos)
    assert np.isclose(hand_nogrip.radius, urdf_nogrip_radius)

    # Render PIBIC front camera against exact URDF primitives: zero phantom-air pixels!
    h, w = 120, 160
    k = np.array([[220.0, 0.0, 80.0], [0.0, 220.0, 60.0], [0.0, 0.0, 1.0]], dtype=float)
    cam = _look_at_optical_to_base([0.55, -0.12, 0.82], pad_geometry(rest)[0]['center'])
    rendered = render_self_depth_map((h, w), k, cam, rest, gripper=True)
    depth_urdf = np.where(np.isfinite(rendered['t_min']), rendered['t_min'], 3.0)
    buf = evaluate_self_mask(depth_urdf, k, cam, rest, gripper=True)
    assert buf.calibration_ok is True
    assert buf.absence_ratio == 0.0


def test_inv2_20x20x4mm_bracket_and_7mm_obstacle_in_palm_gap_never_mask_or_flip_corridor():
    from nara_arm_geometry import forward
    from nara_gripper_clearance import _fuse_detailed_states
    from nara_self_geometry import (
        SelfPrimitive,
        arm_rotation,
        build_self_model,
        evaluate_self_mask,
        point_primitive_signed_distance,
        ray_primitive_depth,
        render_self_depth_map,
    )

    rest = _synthetic_rest_joints()
    h, w = 120, 160
    k = np.array([[220.0, 0.0, 80.0], [0.0, 220.0, 60.0], [0.0, 0.0, 1.0]], dtype=float)
    cam = _look_at_optical_to_base([0.55, -0.12, 0.82], pad_geometry(rest)[0]['center'])
    cam_origin = cam[:3, 3]
    cam_rot = cam[:3, :3]
    k_inv = np.linalg.inv(k)
    vv, uu = np.mgrid[0:h, 0:w]
    rays_base = (np.column_stack((uu.ravel() + 0.5, vv.ravel() + 0.5, np.ones(h * w))) @ k_inv.T) @ cam_rot.T

    urdf_prims = build_self_model(rest, gripper=True)
    rendered_urdf = render_self_depth_map((h, w), k, cam, rest, gripper=True)
    depth_urdf = np.minimum(rendered_urdf['t_min'], rendered_urdf['t_min_static'])
    depth_urdf = np.where(np.isfinite(depth_urdf), depth_urdf, 3.0)

    # Locate the surface point of the legacy phantom palm (0, 0.04, 0) r=0.038 farthest from ALL real URDF links
    wrist_pos = forward(rest)
    r_hand = arm_rotation(
        rest['occupant_shoulder_yaw'],
        rest['occupant_shoulder_pitch'] + rest['occupant_elbow'] + rest['occupant_wrist_pitch'],
    )
    legacy_prims = tuple(
        SelfPrimitive(
            name='occupant_hand',
            partition='distal',
            kind='sphere',
            center=wrist_pos + r_hand @ np.array([0.0, 0.04, 0.0]),
            rotation=r_hand,
            radius=0.038,
        ) if p.name == 'occupant_hand' else p
        for p in urdf_prims
    )
    rendered_legacy = render_self_depth_map((h, w), k, cam, rest, primitives=legacy_prims)
    hand_idx = next(i for i, p in enumerate(rendered_legacy['primitives']) if p.name == 'occupant_hand')
    phantom_air = (
        (rendered_legacy['min_link_index'] == hand_idx)
        & np.isfinite(rendered_legacy['t_min'])
        & (depth_urdf > rendered_legacy['t_min'] + 0.015)
    )
    pa_ys, pa_xs = np.nonzero(phantom_air)
    assert len(pa_ys) > 100
    best = None
    for py, px in zip(pa_ys, pa_xs):
        ray = (np.array([px + 0.5, py + 0.5, 1.0]) @ k_inv.T) @ cam_rot.T
        p_surf = cam_origin + ray * float(rendered_legacy['t_min'][py, px])
        min_clr = min(float(point_primitive_signed_distance(p_surf.reshape(1, 3), p)[0]) for p in urdf_prims)
        if best is None or min_clr > best[0]:
            best = (min_clr, p_surf, ray)
    _, p_surf, ray0 = best
    ray0_unit = ray0 / np.linalg.norm(ray0)

    # (A) 20x20x4 mm external bracket placed in the legacy phantom palm gap (>10 mm clear of all real URDF links)
    bracket_half = np.array([0.010, 0.010, 0.002], dtype=float)
    bracket_center = p_surf + ray0_unit * 0.002
    min_bracket_clr = min(
        float(point_primitive_signed_distance(bracket_center.reshape(1, 3), p)[0]) - float(np.linalg.norm(bracket_half))
        for p in urdf_prims
    )
    assert min_bracket_clr > 0.010, f'Bracket must sit strictly in empty air (>10mm), got {min_bracket_clr}'

    bracket = SelfPrimitive(
        name='external_20x20x4mm_bracket',
        partition='chair',
        kind='box',
        center=bracket_center,
        rotation=cam_rot,
        half_size=bracket_half,
    )
    t_bracket = ray_primitive_depth(cam_origin, rays_base, bracket).reshape(h, w)
    vis_b = np.isfinite(t_bracket) & (t_bracket < depth_urdf)
    assert int(np.count_nonzero(vis_b)) >= 20
    depth_b = np.where(vis_b, t_bracket, depth_urdf)
    buf_b = evaluate_self_mask(depth_b, k, cam, rest, gripper=True)
    assert int(np.count_nonzero(vis_b & buf_b.is_self_distal)) == 0

    by, bx = np.nonzero(vis_b)
    rays_b = (np.column_stack((bx + 0.5, by + 0.5, np.ones(len(bx)))) @ k_inv.T) @ cam_rot.T
    pts_b = cam_origin + rays_b * t_bracket[by, bx, None]
    cls_b = classify_space(pts_b, depth_b, k, cam, self_model=buf_b, return_detailed_states=True)
    assert all(s == 'external_surface' for s in cls_b['detailed_states'])
    fused = np.asarray(cls_b['detailed_states'], dtype='<U28')
    _fuse_detailed_states(fused, np.full(len(fused), 'observed_free', dtype='<U28'))
    assert int(np.count_nonzero(fused == 'observed_free')) == 0

    # (B) 7 mm diameter external obstacle (radius=3.5 mm) in empty air (>20 mm clear of all real URDF links)
    rod_rad = 0.0035
    rod_center = p_surf + ray0_unit * 0.002
    min_rod_clr = min(
        float(point_primitive_signed_distance(rod_center.reshape(1, 3), p)[0]) - rod_rad
        for p in urdf_prims
    )
    assert min_rod_clr > 0.020, f'7 mm obstacle must sit strictly in empty air (>20mm), got {min_rod_clr}'
    rod = SelfPrimitive(
        name='external_7mm_rod',
        partition='chair',
        kind='sphere',
        center=rod_center,
        rotation=np.eye(3),
        radius=rod_rad,
    )
    t_rod = ray_primitive_depth(cam_origin, rays_base, rod).reshape(h, w)
    vis_r = np.isfinite(t_rod) & (t_rod < depth_urdf)
    assert int(np.count_nonzero(vis_r)) >= 4
    depth_r = np.where(vis_r, t_rod, depth_urdf)
    buf_r = evaluate_self_mask(depth_r, k, cam, rest, gripper=True)
    assert int(np.count_nonzero(vis_r & buf_r.is_self_distal)) == 0

    # No adjacent 3x3 corridor sample may flip from raw surface-veto to observed_free!
    ry, rx = np.nonzero(vis_r)
    adj_pts = []
    for y, x in zip(ry, rx):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                ny, nx = int(y + dy), int(x + dx)
                if 1 <= ny < h - 1 and 1 <= nx < w - 1 and not vis_r[ny, nx] and depth_r[ny, nx] > t_rod[y, x] + 0.05:
                    ray_n = (np.array([nx + 0.5, ny + 0.5, 1.0]) @ k_inv.T) @ cam_rot.T
                    adj_pts.append(cam_origin + ray_n * float(t_rod[y, x]))
    assert len(adj_pts) > 0
    adj_arr = np.asarray(adj_pts)
    cls_raw = classify_space(adj_arr, depth_r, k, cam, self_model=None)
    cls_masked = classify_space(adj_arr, depth_r, k, cam, self_model=buf_r, return_detailed_states=True)
    flipped = sum(1 for r, m in zip(cls_raw['states'], cls_masked['states']) if r == 'surface' and m == 'free')
    assert flipped == 0


def test_inv2_case_c_fails_closed_below_min_interior_pixels():
    from nara_self_geometry import evaluate_self_mask, render_self_depth_map

    rest = _synthetic_rest_joints()
    h, w = 120, 160
    k = np.array([[220.0, 0.0, 80.0], [0.0, 220.0, 60.0], [0.0, 0.0, 1.0]], dtype=float)
    cam = _look_at_optical_to_base([0.55, -0.12, 0.82], pad_geometry(rest)[0]['center'])
    rendered = render_self_depth_map((h, w), k, cam, rest, gripper=True)
    t_min = rendered['t_min']
    distal_idx = rendered['distal_indices']
    is_distal_px = np.isin(rendered['min_link_index'], distal_idx) & np.isfinite(t_min)

    distal_in_range = is_distal_px & (t_min >= 0.25) & (t_min <= 8.0)
    geom_interior = np.zeros((h, w), dtype=bool)
    with np.errstate(invalid='ignore'):
        geom_interior[1:-1, 1:-1] = (
            distal_in_range[1:-1, 1:-1]
            & distal_in_range[:-2, 1:-1] & (np.abs(t_min[:-2, 1:-1] - t_min[1:-1, 1:-1]) <= .02)
            & distal_in_range[2:, 1:-1] & (np.abs(t_min[2:, 1:-1] - t_min[1:-1, 1:-1]) <= .02)
            & distal_in_range[1:-1, :-2] & (np.abs(t_min[1:-1, :-2] - t_min[1:-1, 1:-1]) <= .02)
            & distal_in_range[1:-1, 2:] & (np.abs(t_min[1:-1, 2:] - t_min[1:-1, 1:-1]) <= .02)
        )
    gi_ys, gi_xs = np.nonzero(geom_interior)
    assert len(gi_ys) >= 8

    # Only 5 interior pixels have valid depth (all 5 showing 2.0 m background -> 100% absent),
    # plus 1 foreign obstacle pixel sitting at modeled distal depth -> MUST fail closed!
    depth_small = np.full((h, w), 2.0, dtype=float)
    depth_small[is_distal_px] = np.nan
    for idx in range(5):
        depth_small[gi_ys[idx], gi_xs[idx]] = 2.0
    non_int_y, non_int_x = np.nonzero(is_distal_px & ~geom_interior)
    oy, ox = int(non_int_y[0]), int(non_int_x[0])
    depth_small[oy, ox] = float(t_min[oy, ox])

    buf_absent = evaluate_self_mask(depth_small, k, cam, rest, gripper=True)
    assert buf_absent.interior_distal_pixels == 5
    assert buf_absent.calibration_ok is False
    assert bool(buf_absent.is_self_distal[oy, ox]) is False

    # Even with 0% absence ratio on only 5 interior pixels (< min_interior_pixels=8), MUST still fail closed!
    for idx in range(5):
        depth_small[gi_ys[idx], gi_xs[idx]] = float(t_min[gi_ys[idx], gi_xs[idx]])
    buf_too_few = evaluate_self_mask(depth_small, k, cam, rest, gripper=True)
    assert buf_too_few.interior_distal_pixels == 5
    assert buf_too_few.absence_ratio == 0.0
    assert buf_too_few.calibration_ok is False
    assert buf_too_few.calibration_reason == 'self_model_insufficient_interior'
    assert int(buf_too_few.is_self_distal.sum()) == 0


def test_inv2_silhouette_edge_guard_checks_union_of_all_closer_links():
    from nara_self_geometry import SelfPrimitive, evaluate_self_mask

    rest = _synthetic_rest_joints()
    # 3-link occlusion stack at pixel (16, 16):
    # - k* (proximal, z=0.59) hits center ray but misses corner (17, 16)
    # - k_mid (proximal, z=0.79) covers ALL 4 corners of pixel (16, 16)
    # - k_far (distal, z=0.99) is 100% occluded by k_mid even though k* grazed one corner!
    # Also include a visible distal patch off to the side so Case C calibration passes (>=8 interior pixels),
    # verifying the secondary Silhouette-Edge Guard ITSELF rejects (16, 16)!
    p_kstar = SelfPrimitive('kstar', 'proximal', 'box', np.array([0.0, 0.0, 0.60]), np.eye(3), half_size=np.array([0.002, 0.05, 0.01]))
    p_kmid = SelfPrimitive('kmid', 'proximal', 'box', np.array([0.0, 0.0, 0.80]), np.eye(3), half_size=np.array([0.04, 0.04, 0.01]))
    p_kfar = SelfPrimitive('kfar', 'distal', 'box', np.array([0.0, 0.0, 1.00]), np.eye(3), half_size=np.array([0.04, 0.04, 0.01]))
    p_visible = SelfPrimitive('kvis', 'distal', 'box', np.array([0.09, 0.0, 0.80]), np.eye(3), half_size=np.array([0.04, 0.04, 0.01]))
    k_simple = np.array([[200.0, 0.0, 16.0], [0.0, 200.0, 16.0], [0.0, 0.0, 1.0]])
    cam_id = np.eye(4)

    depth_3link = np.full((32, 48), 0.79, dtype=float)
    depth_3link[16, 16] = 0.99  # impossible return at p_kfar behind solid p_kmid
    buf = evaluate_self_mask(depth_3link, k_simple, cam_id, rest, primitives=(p_kstar, p_kmid, p_kfar, p_visible))
    assert buf.calibration_ok is True
    assert buf.interior_distal_pixels >= 8
    assert bool(buf.is_distal_silhouette_match[16, 16]) is False
    assert bool(buf.is_self_distal[16, 16]) is False


def test_preflight_clock_skew_and_structured_explainability_reports(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from rclpy.time import Time
    from sensor_msgs.msg import JointState
    import threading
    import nara_assistance_preflight as preflight_mod
    from nara_assistance_preflight import StudyArmPreflight

    # 1. Verify clock-skew parity in on_joints (-0.02..+0.15 s accepted; stale & excessive future rejected)
    clock_now_ns = [10_000_000_000]
    node = SimpleNamespace(
        robot_codename='alfa',
        lock=threading.RLock(),
        get_clock=lambda: SimpleNamespace(now=lambda: Time(nanoseconds=clock_now_ns[0])),
        create_subscription=Mock(),
        navigation=SimpleNamespace(frame='map', snapshot=lambda: {'token': 7, 'status': 'succeeded', 'active': False}),
    )
    preflight = StudyArmPreflight(node)

    def make_js(stamp_ns):
        msg = JointState()
        msg.header.stamp = Time(nanoseconds=stamp_ns).to_msg()
        msg.name = list(StudyArmPreflight.joints)
        msg.position = [0., -.105, -1.75, .10, 0., 0.]
        return msg

    # Fresh with -15 ms /clock jitter -> ACCEPTED
    preflight.on_joints(make_js(10_015_000_000))
    assert len(preflight.samples) == 1
    # Excessive future (-30 ms) -> REJECTED
    preflight.on_joints(make_js(10_030_000_000))
    assert len(preflight.samples) == 1
    # Stale (+160 ms) -> REJECTED
    preflight.on_joints(make_js(9_840_000_000))
    assert len(preflight.samples) == 1
    # Fresh (+50 ms) -> ACCEPTED
    preflight.on_joints(make_js(9_950_000_000))
    assert len(preflight.samples) == 2

    # 2. Verify structured veto breakdown & stage metrics across external_surface, self_occlusion, calibration_mismatch, approved
    scene = {'pose': [0., 0., 0.], 'map_id': 'm1', 'frame_id': 'map', 'generation': 1, 'epoch': 1}
    node.mapping = SimpleNamespace(
        lock=threading.RLock(),
        slam_poses={},
        snapshot=lambda _n=1: {'frame_id': 'map', 'closed_doors': []},
        request_handle_arrival_observation=Mock(return_value=False),
    )
    rest = _synthetic_rest_joints()
    preflight.same_arrival = Mock(return_value=True)
    preflight.read_views = Mock(return_value=(rest, [(None, None, None)], np.eye(4)))
    monkeypatch.setattr(preflight_mod, 'resolve_handle_reference', lambda *a, **kw: {'position': [0., -.58, 1.0], 'points': []})

    # (a) Self-occlusion blocking camera view
    monkeypatch.setattr(
        preflight_mod,
        'plan_observed_grip',
        lambda *a, **kw: (None, [{
            'surface': 'nearby_surface',
            'clearance': 'unknown',
            'stage': 'preparation',
            'attempts': [{
                'stage': 'preparation',
                'status': 'unknown',
                'classification': {
                    'observed_free': 100, 'self_occupied_at_rest': 0, 'self_distal_surface': 12,
                    'self_occluded_shadow': 5, 'external_occluded_shadow': 0, 'external_surface': 0,
                    'unknown_unobserved': 0, 'fov_uncovered': 0, 'calibration_mismatch_views': [],
                    'self_mask_active_views': 1,
                },
                'stage_metrics': {
                    'preparation': {'status': 'unknown', 'free_samples': 100, 'surface_samples': 0, 'unknown_samples': 17, 'sampled_poses': 10},
                    'approach': None,
                },
            }],
        }]),
    )
    rep_occ = preflight.evaluate('door-1', scene, 7)
    assert rep_occ['veto_code'] == 'self_occlusion_blocking_view'
    assert rep_occ['blocking_stage'] == 'preparation'
    assert 'ocluindo' in rep_occ['reply_pt']
    assert preflight.snapshot()['stage_metrics']['preparation']['unknown_samples'] == 17

    # (b) External surface detected on path
    monkeypatch.setattr(
        preflight_mod,
        'plan_observed_grip',
        lambda *a, **kw: (None, [{
            'surface': 'nearby_surface',
            'clearance': 'near_observed_surface',
            'stage': 'approach',
            'attempts': [{'stage': 'approach', 'status': 'near_observed_surface'}],
            'stage_metrics': {
                'preparation': {'status': 'observed_free', 'free_samples': 200, 'surface_samples': 0, 'unknown_samples': 0, 'sampled_poses': 20},
                'approach': {'status': 'near_observed_surface', 'free_samples': 80, 'surface_samples': 14, 'unknown_samples': 0, 'sampled_poses': 15},
            },
        }]),
    )
    rep_ext = preflight.evaluate('door-1', scene, 7)
    assert rep_ext['veto_code'] == 'external_surface_on_path'
    assert rep_ext['blocking_stage'] == 'approach'
    assert 'superfície externa' in rep_ext['reply_pt']
    assert rep_ext['stage_metrics']['preparation']['status'] == 'observed_free'
    assert rep_ext['stage_metrics']['approach']['surface_samples'] == 14

    # (c) Calibration mismatch
    monkeypatch.setattr(
        preflight_mod,
        'plan_observed_grip',
        lambda *a, **kw: (None, [{
            'surface': 'nearby_surface',
            'clearance': 'unknown',
            'stage': 'preparation',
            'attempts': [{'stage': 'preparation', 'status': 'unknown', 'reason': 'self_model_calibration_mismatch'}],
        }]),
    )
    rep_cal = preflight.evaluate('door-1', scene, 7)
    assert rep_cal['veto_code'] == 'self_model_calibration_mismatch'
    assert 'calibração' in rep_cal['reply_pt']

    # (d) Approved with both preparation and approach stage metrics
    monkeypatch.setattr(
        preflight_mod,
        'plan_observed_grip',
        lambda *a, **kw: ({
            'preparation_order': 'lift_before_open',
            'inspection': {
                'checked_segments': {
                    'preparation': {'status': 'observed_free', 'free_samples': 300, 'surface_samples': 0, 'unknown_samples': 0, 'sampled_poses': 30},
                    'approach': {'status': 'observed_free', 'free_samples': 120, 'surface_samples': 0, 'unknown_samples': 0, 'sampled_poses': 12},
                }
            },
        }, [{'surface': 'nearby_surface', 'clearance': 'observed_free'}]),
    )
    rep_ok = preflight.evaluate('door-1', scene, 7)
    assert rep_ok['verdict'] == 'approved'
    assert rep_ok['veto_code'] == 'none'
    assert rep_ok['stage_metrics']['preparation']['preparation_order'] == 'lift_before_open'
    assert rep_ok['stage_metrics']['approach']['free_samples'] == 120
