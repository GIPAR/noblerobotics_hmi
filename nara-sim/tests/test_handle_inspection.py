"""Calibrated next-view selection uses observed geometry, never world fixtures."""
import sys,math
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/smartwheelchair/scripts'))
from nara_handle_approach import inspection_candidates


def fixture():
    grid=np.zeros((180,180),np.int8);meta={'origin':[-4.,-4.],'resolution':.05}
    handle={'source':'visual_rgbd_foreground','position':[2.,0.,1.],
            'points':[[2.,y,z] for y in [-.02,.02] for z in [.85,1.15]]}
    sensor=np.array([[0.,0,1.,-.41],[-1.,0,0,0.],[0,-1.,0,1.6],[0,0,0,1.]])
    k=np.array([[224.,0,320],[0,224.,240],[0,0,1.]])
    return grid,meta,handle,sensor,k


def test_next_view_changes_optical_origin_and_stays_on_observed_free_side():
    grid,meta,handle,sensor,k=fixture()
    goals=inspection_candidates(handle,[-1.,0,0],grid,meta,[0,0,0],sensor,k,(640,480))
    assert goals
    for g in goals:
        assert g['camera_baseline_m']>=.25 and g['view_parallax_rad']>=.20
        assert g['x']<handle['position'][0]-.25
        assert g['source']=='observed_handle_next_view' and not g.get('traversable')
        assert all(0.08<=p[0]<=.92 and .08<=p[1]<=.92 for p in g['projected_handle'])


def test_inspection_is_equivariant_under_map_translation_and_rotation():
    grid,meta,h,sensor,k=fixture();original=inspection_candidates(h,[-1.,0,0],grid,meta,[0,0,0],sensor,k,(640,480))
    a=math.pi/2;r=np.array([[0.,-1],[1.,0.]])
    shifted={**h,'position':[1.,4.,1.], 'points':[[1.-y,2.+x,z] for x,y,z in h['points']]}
    other_meta={'origin':[-3.,-3.],'resolution':.05}
    moved=inspection_candidates(shifted,[0,-1.,0],grid,other_meta,[1.,2.,a],sensor,k,(640,480))
    assert len(moved)==len(original)
    for before,after in zip(original,moved):
        assert np.allclose([after['x'],after['y']],r@np.array([before['x'],before['y']])+[1.,2.])
        assert np.isclose(after['camera_baseline_m'],before['camera_baseline_m'])


def test_occupied_unknown_no_calibration_or_handle_does_not_propose_a_view():
    grid,meta,h,sensor,k=fixture()
    for value in [-1,100]:
        assert inspection_candidates(h,[-1.,0,0],np.full_like(grid,value),meta,[0,0,0],sensor,k,(640,480))==[]
    assert inspection_candidates({**h,'source':'world_fixture'},[-1.,0,0],grid,meta,[0,0,0],sensor,k,(640,480))==[]
    assert inspection_candidates(h,[-1.,0,0],grid,meta,[0,0,0],np.zeros((4,4)),k,(640,480))==[]
    assert inspection_candidates(h,[float('nan'),0,0],grid,meta,[0,0,0],sensor,k,(640,480))==[]


def test_prior_camera_views_make_repeated_vantage_uninteresting():
    grid,meta,h,sensor,k=fixture();args=(h,[-1.,0,0],grid,meta,[0,0,0],sensor,k,(640,480))
    original=inspection_candidates(*args);chosen=original[0]
    fresh=inspection_candidates(*args,visited=[chosen['camera_origin']])
    assert fresh
    assert all(np.linalg.norm(np.asarray(g['camera_origin'])-chosen['camera_origin'])>=.25 for g in fresh)


def test_optical_parallax_distinguishes_yaw_radial_motion_and_lateral_baseline():
    from nara_closed_doors import handle_view_diversity
    handle=[2.,0.,1.]
    same=[{'camera_origin':[0.,0.,1.6],'yaw':yaw} for yaw in [0.,.3,.6]]
    assert handle_view_diversity(same,handle)['max_baseline_m']==0.
    radial=[{'camera_origin':[0.,0.,1.]},{'camera_origin':[.5,0.,1.]}]
    r=handle_view_diversity(radial,handle)
    assert r['max_baseline_m']==.5 and r['max_parallax_rad']==0.
    lateral=[{'camera_origin':[0.,-.5,1.]},{'camera_origin':[0.,.5,1.]}]
    r=handle_view_diversity(lateral,handle)
    assert r['max_baseline_m']==1. and r['max_parallax_rad']>.4
    assert 'opposing_surface' in r['scope']


def test_legacy_handle_views_do_not_invent_camera_geometry():
    from nara_closed_doors import handle_view_diversity
    d=handle_view_diversity([{'x':1.,'y':2.,'yaw':.3}], [2.,0.,1.])
    assert d['optical_views']==0 and d['max_baseline_m']==0.



def test_handle_reference_uses_current_snapshot_and_retains_only_source_provenance():
    from nara_handle_approach import resolve_handle_reference
    import copy
    frozen={'position':[2.,0.,1.],'source':'visual_rgbd_foreground','multi_view_count':3}
    updated={**frozen,'position':[5.,2.,1.]}
    snapshot={'frame_id':'map','persistence':{'localization':'slam_live'},'closed_doors':[
        {'id':'door-a','frame_id':'map','semantic_age_s':2.,'handle':updated,'keyframe_id':'view-3',
         'anchor':{'id':3,'pose':{'x':0.,'y':0.,'yaw':0.}}}]}
    before=copy.deepcopy(snapshot)
    handle=resolve_handle_reference(snapshot,'door-a','map',anchor_poses={3:{'x':3.,'y':2.,'yaw':0.}})
    assert handle['position']==[5.,2.,1.] and frozen['position']==[2.,0.,1.]
    assert handle['geometry_reference']['anchor']['pose']=={'x':3.,'y':2.,'yaw':0.}
    assert handle['geometry_reference']['position_scope']=='current_snapshot_map'
    handle['position'][0]=900.
    assert snapshot==before


def test_stale_ambiguous_unlocalized_or_wrong_frame_handle_reference_is_not_actionable():
    from nara_handle_approach import resolve_handle_reference
    import copy
    door={'id':'door-a','frame_id':'map','semantic_age_s':1.,'handle':{
        'position':[2.,0.,1.],'source':'visual_rgbd_foreground','multi_view_count':3}}
    snapshot={'frame_id':'map','closed_doors':[door],'persistence':{'localization':'slam_live'}}
    assert resolve_handle_reference(snapshot,'missing','map') is None
    assert resolve_handle_reference(snapshot,'door-a','odom') is None
    for delta in [{'semantic_age_s':None},{'semantic_age_s':121.},{'frame_id':'odom'},
                  {'handle':{**door['handle'],'multi_view_count':True}},
                  {'handle':{**door['handle'],'position':[float('nan'),0.,1.]}}]:
        changed={**snapshot,'closed_doors':[{**door,**delta}]}
        assert resolve_handle_reference(changed,'door-a','map') is None
    assert resolve_handle_reference({**snapshot,'closed_doors':[door,copy.deepcopy(door)]},'door-a','map') is None
    assert resolve_handle_reference({**snapshot,'persistence':{'localization':'awaiting_slam_relocalization'}},'door-a','map') is None


def test_later_handle_graph_update_uses_snapshot_anchor_once_and_requires_its_node():
    from nara_handle_approach import handle_points_in_graph, handle_position_in_graph
    h={'position':[5.,2.,1.], 'geometry_reference':{'anchor':{'id':3,'pose':{'x':3.,'y':2.,'yaw':0.}}}}
    assert np.allclose(handle_position_in_graph(h,{3:{'x':3.,'y':2.,'yaw':0.}}),h['position'])
    assert np.allclose(handle_position_in_graph(h,{3:{'x':3.,'y':2.,'yaw':math.pi/2}}),[3.,4.,1.])
    assert handle_position_in_graph(h,{}) is None
    assert handle_position_in_graph(h,{3:{'x':float('nan'),'y':2.,'yaw':0.}}) is None
    assert h['position']==[5.,2.,1.]
    sites=[[5.,2.,1.],[5.,2.02,1.01]]
    updated=handle_points_in_graph(h,{3:{'x':3.,'y':2.,'yaw':math.pi/2}},sites)
    np.testing.assert_allclose(updated,[[3.,4.,1.],[2.98,4.,1.01]])
    assert sites[1]==[5.,2.02,1.01]


def test_uncertain_door_plane_can_request_another_view_without_becoming_a_handle():
    grid,meta,h,sensor,k=fixture()
    target={'position':h['position'],'source':'vlm_with_rgbd_surface_support',
            'depth_is_door_surface':False,'traversable':False}
    goals=inspection_candidates(target,[-1.,0,0],grid,meta,[0,0,0],sensor,k,(640,480))
    assert goals and all(g['target_semantics']=='door_surface_hypothesis' for g in goals)
    assert all('multi_view_count' not in g and 'grip' not in g for g in goals)
    assert 'handle' not in target


def test_next_view_retains_observed_door_context_without_loosening_handle_or_map_gates():
    import cv2
    grid,meta,h,sensor,k=fixture()
    context=np.array([[2.,-.15,.3],[2.,-.15,2.1],[2.,1.6,2.1],[2.,1.6,.3]])
    args=(h,[-1.,0,0],grid,meta,[0,0,0],sensor,k,(640,480))
    candidates=inspection_candidates(*args,context_points=context)
    assert candidates
    for g in candidates:
        c,s=np.cos(g['yaw']),np.sin(g['yaw'])
        body=np.array([[c,-s,0,g['x']],[s,c,0,g['y']],[0,0,1,0],[0,0,0,1.]])
        optical=np.column_stack((context,np.ones(4)))@np.linalg.inv(body@sensor).T
        pix=optical[:,:3]@k.T;uv=pix[:,:2]/pix[:,2,None]/[640,480]
        hull=cv2.convexHull(uv.astype(np.float32));area=cv2.contourArea(hull)
        intersection,_=cv2.intersectConvexConvex(hull,np.array([[.02,.02],[.98,.02],[.98,.98],[.02,.98]],np.float32))
        assert intersection/area>=.75
        assert np.isclose(g['context_visible_fraction'],intersection/area)
        assert g['view_parallax_rad']>=.20 and g['camera_baseline_m']>=.25
        assert 'traversable' not in g and 'grasp' not in g
    assert inspection_candidates(h,[-1.,0,0],np.full_like(grid,-1),meta,[0,0,0],sensor,k,(640,480),context_points=context)==[]


def test_invalid_or_unobservable_context_cannot_generate_a_context_checked_view():
    grid,meta,h,sensor,k=fixture();args=(h,[-1.,0,0],grid,meta,[0,0,0],sensor,k,(640,480))
    for context in [[],[[1,2,3]],[[float('nan'),0,1]]*4,[[2,-100,-100],[2,-100,100],[2,100,100],[2,100,-100]]]:
        assert inspection_candidates(*args,context_points=context)==[]


def test_context_checked_views_keep_the_same_framing_under_a_different_map_origin():
    grid,meta,h,sensor,k=fixture()
    context=np.array([[2.,-.15,.3],[2.,-.15,2.1],[2.,1.6,2.1],[2.,1.6,.3]])
    original=inspection_candidates(h,[-1.,0,0],grid,meta,[0,0,0],sensor,k,(640,480),context_points=context)
    shifted={**h,'position':[1.,4.,1.],'points':[[1.-y,2.+x,z] for x,y,z in h['points']]}
    moved_context=[[1.-y,2.+x,z] for x,y,z in context]
    moved=inspection_candidates(shifted,[0,-1.,0],grid,{'origin':[-3.,-3.],'resolution':.05},
        [1.,2.,np.pi/2],sensor,k,(640,480),context_points=moved_context)
    assert len(moved)==len(original)>0
    for before,after in zip(original,moved):
        assert np.allclose([after['x'],after['y']],[1.-before['y'],2.+before['x']])
        assert np.isclose(before['context_visible_fraction'],after['context_visible_fraction'],atol=1e-6)


def test_next_view_does_not_return_to_an_already_observed_optical_bearing():
    grid,meta,handle,sensor,k=fixture()
    start=[0.,0.,0.]
    initial_origin=sensor[:3,3]
    first=inspection_candidates(handle,[-1.,0,0],grid,meta,start,sensor,k,(640,480))[0]
    previous=[initial_origin,first['camera_origin']]
    goals=inspection_candidates(handle,[-1.,0,0],grid,meta,
        [first['x'],first['y'],first['yaw']],sensor,k,(640,480),visited=previous)
    assert goals, 'There are still distinct, free viewpoints around this observed handle'
    target=np.asarray(handle['position'])
    for goal in goals:
        ray=np.asarray(goal['camera_origin'])-target
        for origin in previous:
            old=np.asarray(origin)-target
            angle=math.acos(float(np.clip(np.dot(ray,old)/(np.linalg.norm(ray)*np.linalg.norm(old)),-1.,1.)))
            assert angle>=.20, 'Radial return to a previous view is not new inspection evidence'


def test_third_view_can_take_a_small_parallax_step_without_returning_to_a_known_view():
    grid,meta,handle,sensor,k=fixture()
    position=np.asarray(handle['position'][:2])
    rays=(.18,.43)
    previous=[np.r_[position+2.*np.array([-math.cos(angle),math.sin(angle)]),1.6]
              for angle in rays]
    last=np.asarray(previous[-1][:2])
    yaw=math.atan2(*(position-last)[::-1])
    base=last-sensor[0,3]*np.array([math.cos(yaw),math.sin(yaw)])
    goals=inspection_candidates(handle,[-1.,0,0],grid,meta,[*base,yaw],sensor,k,(640,480),visited=previous)
    assert goals
    assert .20 <= goals[0]['view_parallax_rad'] < .33
    assert goals[0]['min_observed_parallax_rad']>=.20
    assert goals[0]['camera_baseline_m']>=.25


def test_third_view_can_keep_a_verified_bearing_with_a_new_elevation_angle():
    grid, meta, handle, sensor, k = fixture()
    sensor[0, 3] = -.156
    point = np.asarray(handle['position'])
    bearings = np.deg2rad([10., 25.])
    previous = [point + [-distance * np.cos(angle), distance * np.sin(angle), .6]
                for distance, angle in zip((3.04, 2.29), bearings)]
    last = previous[-1]
    yaw = math.atan2(point[1] - last[1], point[0] - last[0])
    robot = last[:2] - sensor[0, 3] * np.array([math.cos(yaw), math.sin(yaw)])
    goals = inspection_candidates(handle, [-1., 0., 0.], grid, meta, [*robot, yaw],
                                  sensor, k, (640, 480), visited=previous)
    ray = np.asarray(goals[0]['camera_origin']) - point
    heading = math.atan2(ray[1], -ray[0])
    assert min(abs(heading - angle) for angle in bearings) < math.radians(5)
    for origin in previous:
        old = origin - point
        angle = math.acos(float(np.clip(np.dot(ray, old) / np.linalg.norm(ray) / np.linalg.norm(old), -1, 1)))
        assert angle >= .20
        assert np.linalg.norm(ray - old) >= .25


def test_frontal_cone_is_normal_centered_symmetric_and_never_spirals_from_oblique_pose():
    grid, meta, handle, sensor, k = fixture()
    sensor[0, 3] = -.156
    # Symmetrical head-on pose yields balanced left/right diversity around normal.
    diag_sym = {}
    sym_goals = inspection_candidates(handle, [-1., 0., 0.], grid, meta, [0., 0., 0.],
                                      sensor, k, (640, 480), diagnostics=diag_sym)
    assert sym_goals
    assert diag_sym['sector_counts']['left'] == diag_sym['sector_counts']['right'] > 0
    assert all(abs(g['normal_azimuth_rad']) <= .66 for g in sym_goals)
    assert all(g['incidence_rad'] <= .66 for g in sym_goals)

    # Starting from a failed 45 deg oblique vantage must jump back into the
    # bounded frontal cone instead of spiraling further oblique to 60+ deg.
    point = np.asarray(handle['position'])
    oblique = math.radians(45.)
    cam_oblique = point + np.array([-2. * math.cos(oblique), 2. * math.sin(oblique), .6])
    yaw_oblique = math.atan2(point[1] - cam_oblique[1], point[0] - cam_oblique[0])
    robot_oblique = cam_oblique[:2] - sensor[0, 3] * np.array([math.cos(yaw_oblique), math.sin(yaw_oblique)])
    visited = [point + np.array([-2., 0., .6])]
    diag_ob = {}
    goals = inspection_candidates(handle, [-1., 0., 0.], grid, meta, [*robot_oblique, yaw_oblique],
                                  sensor, k, (640, 480), visited=visited, diagnostics=diag_ob)
    assert goals
    assert all(g['incidence_deg'] <= 38. for g in goals)
    assert goals[0]['incidence_deg'] < 30.
    assert diag_ob['sector_counts']['left'] > 0 and diag_ob['sector_counts']['right'] > 0


def test_off_center_handle_prefers_frontal_low_incidence_side_over_oblique_side():
    grid = np.zeros((240, 240), np.int8)
    meta = {'origin': [-5., -5.], 'resolution': .05}
    handle = {'source': 'visual_rgbd_foreground', 'position': [2.866, -.595, 1.004],
              'points': [[2.866, -.595 + y, 1.004 + z] for y in [-.02, .02] for z in [-.15, .15]]}
    sensor = np.array([[0., 0, 1., -.156], [-1., 0, 0, 0.], [0, -1., 0, 1.6], [0, 0, 0, 1.]])
    k = np.array([[224., 0, 320], [0, 224., 240], [0, 0, 1.]])
    diag = {}
    goals = inspection_candidates(handle, [-1., 0., 0.], grid, meta, [0., 0., 0.],
                                  sensor, k, (640, 480), diagnostics=diag)
    assert goals
    top = goals[0]
    assert top['incidence_deg'] < 15.
    assert top['fisher_info_gain'] > 0.
    assert top['min_observed_parallax_rad'] >= .20
    assert diag['top_candidate']['incidence_deg'] == top['incidence_deg']
    assert diag['feasible_count'] == len(goals)
    assert diag['total_sampled'] == 55


def test_fisher_triangulation_diagnostics_tracks_spread_balance_and_se2_invariance():
    from nara_handle_approach import triangulation_diagnostics
    handle = np.array([2., 0., 1.])
    normal = np.array([-1., 0., 0.])
    v_center = np.array([0., 0., 1.6])
    v_left = handle + np.array([-1.8 * math.cos(.35), -1.8 * math.sin(.35), .6])
    v_right_close = handle + np.array([-1.2 * math.cos(.35), 1.2 * math.sin(.35), .6])

    d1 = triangulation_diagnostics([v_center], handle, normal=normal)
    assert d1['unique_view_count'] == 1
    assert d1['fisher_min_eigenvalue'] == 0.
    assert d1['fisher_condition_number'] is None
    assert not d1['balanced_sides']

    d2_one_side = triangulation_diagnostics([v_center, v_left], handle, normal=normal)
    d3_balanced = triangulation_diagnostics([v_center, v_left, v_right_close], handle, normal=normal)
    assert d3_balanced['unique_view_count'] == 3
    assert d3_balanced['balanced_sides'] is True
    assert d3_balanced['left_count'] == 1 and d3_balanced['right_count'] == 1 and d3_balanced['center_count'] == 1
    assert d3_balanced['fisher_det'] > d2_one_side['fisher_det']
    assert d3_balanced['fisher_min_eigenvalue'] > d2_one_side['fisher_min_eigenvalue']
    assert d3_balanced['fisher_condition_number'] is not None and d3_balanced['fisher_condition_number'] > 1.

    # SE(2) invariance check
    angle = .73
    c, s = math.cos(angle), math.sin(angle)
    rot = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
    shift = np.array([3.5, -2.1, 0.])
    rot_views = [rot @ v + shift for v in (v_center, v_left, v_right_close)]
    d3_rot = triangulation_diagnostics(rot_views, rot @ handle + shift, normal=rot @ normal)
    for field in ('fisher_det', 'fisher_min_eigenvalue', 'min_pairwise_parallax_rad',
                  'max_pairwise_parallax_rad', 'mean_incidence_rad', 'max_incidence_rad',
                  'left_count', 'center_count', 'right_count', 'balanced_sides'):
        assert np.isclose(d3_rot[field], d3_balanced[field], atol=1e-5) if isinstance(d3_balanced[field], float) else d3_rot[field] == d3_balanced[field]


def test_rejected_origins_costmap_and_arrival_envelope_filter_candidates_fail_closed():
    from nara_handle_approach import candidates, preapproach_pose
    grid, meta, handle, sensor, k = fixture()
    args = (handle, [-1., 0., 0.], grid, meta, [0., 0., 0.], sensor, k, (640, 480))
    baseline_goals = inspection_candidates(*args)
    assert baseline_goals
    first = baseline_goals[0]

    # Excluding a previously failed camera origin prevents looping back to it.
    diag_rej = {}
    after_reject = inspection_candidates(*args, rejected_origins=[first['camera_origin']], diagnostics=diag_rej)
    assert after_reject
    assert diag_rej['rejected_counts']['rejected_origin'] > 0
    assert all(np.linalg.norm(np.asarray(g['camera_origin']) - first['camera_origin']) >= .25 for g in after_reject)
    assert inspection_candidates(*args, rejected_origins=[[float('nan'), 0., 1.]]) == []

    # Costmap obstacle blocks the top viewpoint even when the static map is free.
    costmap_grid = grid.copy()
    gx = int(math.floor((first['x'] - meta['origin'][0]) / meta['resolution']))
    gy = int(math.floor((first['y'] - meta['origin'][1]) / meta['resolution']))
    costmap_grid[gy, gx] = 100
    diag_cm = {}
    after_cm = inspection_candidates(*args, costmap=(costmap_grid, meta), diagnostics=diag_cm)
    assert after_cm
    assert diag_cm['rejected_counts']['costmap_blocked'] > 0
    assert not any(math.isclose(g['x'], first['x'], abs_tol=1e-5) and math.isclose(g['y'], first['y'], abs_tol=1e-5) for g in after_cm)
    assert inspection_candidates(*args, costmap=('bad',)) == []

    # Arrival-envelope robustness verifies framing + parallax under Nav2 scatter.
    diag_env = {}
    robust = inspection_candidates(*args, arrival_envelope=(.12, .10), diagnostics=diag_env)
    assert robust and len(robust) <= len(baseline_goals)
    assert inspection_candidates(*args, arrival_envelope=(-.1, .1)) == []

    # Staging corridor and approach candidates also honor live costmap vetoes.
    goal = {'x': 1.5, 'y': 0., 'yaw': 0.}
    assert preapproach_pose(goal, grid, meta, distance_m=.6) is not None
    blocked_cm = grid.copy()
    bx = int(math.floor((1.2 - meta['origin'][0]) / meta['resolution']))
    by = int(math.floor((0. - meta['origin'][1]) / meta['resolution']))
    blocked_cm[by, bx] = 100
    assert preapproach_pose(goal, grid, meta, distance_m=.6, costmap=(blocked_cm, meta)) is None
    profile = {'lateral_m': .6, 'forward_m': .1, 'height_min_m': .85, 'height_max_m': 1.15, 'staging_distance_m': .6}
    full_handle = {**handle, 'multi_view_count': 3}
    assert candidates(full_handle, grid, meta, [0., 0., 0.], profile)
    assert candidates(full_handle, grid, meta, [0., 0., 0.], profile, costmap=(np.full_like(grid, 100), meta)) == []


def test_off_center_context_yaw_centering_preserves_framing_and_se2_equivariance():
    grid, meta, handle, sensor, k = fixture()
    sensor[0, 3] = -.156
    # Wide off-center door panel extending to y = +1.9 m while handle sits at y = 0.
    context = np.array([[2., -.1, .3], [2., -.1, 2.1], [2., 1.9, 2.1], [2., 1.9, .3]])
    original = inspection_candidates(handle, [-1., 0., 0.], grid, meta, [0., 0., 0.],
                                     sensor, k, (640, 480), context_points=context)
    assert original
    assert all(g['context_visible_fraction'] >= .75 for g in original)
    assert all(0.08 <= uv[0] <= .92 and 0.08 <= uv[1] <= .92 for g in original for uv in g['projected_handle'])

    shifted = {**handle, 'position': [1., 4., 1.], 'points': [[1. - y, 2. + x, z] for x, y, z in handle['points']]}
    moved_context = [[1. - y, 2. + x, z] for x, y, z in context]
    moved = inspection_candidates(shifted, [0., -1., 0.], grid, {'origin': [-3., -3.], 'resolution': .05},
                                  [1., 2., math.pi / 2], sensor, k, (640, 480), context_points=moved_context)
    assert len(moved) == len(original)
    for before, after in zip(original, moved):
        assert np.allclose([after['x'], after['y']], [1. - before['y'], 2. + before['x']])
        assert np.isclose(after['context_visible_fraction'], before['context_visible_fraction'], atol=1e-6)
        assert np.isclose(after['utility_score'], before['utility_score'], atol=1e-5)
