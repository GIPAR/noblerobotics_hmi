from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/smartwheelchair/scripts'))
from nara_view_coverage import capture_visibility,forecast_rays,visible_mask,analyzed_coverage,best_heading
from nara_exploration import choose_viewpoint


def scene():
    grid=np.zeros((120,120),np.int16);grid[[0,-1],:]=100;grid[:,[0,-1]]=100
    return grid,{'origin':[-6.,-6.],'resolution':.1}, {'offset':[0.,0.],'yaw_offset':0.,'fov':1.,'range_m':4.}


def test_visibility_stops_at_occupied_and_unknown_cells_without_modifying_map():
    grid,meta,model=scene();grid[:,70]=100;original=grid.copy()
    visible=visible_mask(grid,meta,forecast_rays((0,0,0),model))
    assert visible.any() and not visible[:,71:].any()
    np.testing.assert_array_equal(grid,original)
    grid[:,70]=-1;assert not visible_mask(grid,meta,forecast_rays((0,0,0),model))[:,71:].any()


def test_duplicate_views_have_no_gain_but_rotation_reveals_new_cells():
    grid,meta,model=scene();rays=forecast_rays((0,0,0),model)
    seen=analyzed_coverage([{'pose':{'visibility':rays},'analysis_status':'done'}],grid,meta)
    assert not (visible_mask(grid,meta,rays)&~seen).any()
    other=best_heading(grid,meta,(0,0),0.,seen,model)
    assert other['gain_m2']>1. and abs(other['yaw'])>.5
    assert not analyzed_coverage([{'pose':{'visibility':rays},'analysis_status':'pending'}],grid,meta).any()


def test_room_coverage_uses_full_scene_captures_and_excludes_focused_door_views():
    grid,meta,model=scene()
    rays=forecast_rays((0,0,0),model)
    metadata=[{'context_role':'door_detail'}, {'pose':{'inspection_kind':'requested_door_handle'}},
              {'pose':{'jamb_target_region':{'prior_observation_id':'portal-1'}}}]
    for detail in metadata:
        frame={'region_id':'room-a','analysis_status':'done',**detail}
        frame['pose']={**frame.get('pose',{}),'visibility':rays}
        assert not analyzed_coverage([frame],grid,meta,region_id='room-a').any()
    entrance={'region_id':'room-a','analysis_status':'done','context_role':'door_transition',
              'pose':{'inspection_kind':'room_entry','visibility':rays}}
    seen=analyzed_coverage([entrance],grid,meta,region_id='room-a')
    np.testing.assert_equal(seen,visible_mask(grid,meta,rays))


def test_capture_visibility_respects_real_depth_not_an_assumed_empty_cone():
    grid,meta,model=scene();depth=np.full((60,80),1.,np.float32)
    k=np.array([[80.,0,40],[0,80.,30],[0,0,1.]])
    tf=np.array([[0.,0,1,0],[-1.,0,0,0],[0,-1.,0,1.],[0,0,0,1.]])
    rays=capture_visibility((None,depth,k,tf,1.,0.))
    assert np.max(np.linalg.norm(np.asarray(rays['ends'])-rays['origin'],axis=1))<1.2
    seen=visible_mask(grid,meta,rays);assert not seen[:,73:].any()


def test_known_room_survey_can_revisit_a_position_to_see_a_new_direction():
    grid,meta,model=scene();pose=(0.,0.,0.)
    seen=visible_mask(grid,meta,forecast_rays(pose,model))
    # Every position has been traversed; that does not mean every direction
    # at that position has already been visually analyzed.
    visited=[(x,y) for x in np.arange(-5,5,.4) for y in np.arange(-5,5,.4)]
    goal,_=choose_viewpoint(grid,meta,pose,visited=visited,view_coverage=seen,view_model=model)
    assert goal is not None
    assert goal['predicted_new_visible_m2']>=1.5


def test_history_respects_room_and_slam_anchor_identity():
    grid,meta,model=scene();rays=forecast_rays((0,0,0),model)
    frame={'region_id':'one','analysis_status':'done','pose':{'visibility':rays,
        'slam_anchor':{'id':1,'pose':{'x':0.,'y':0.,'yaw':0.}}}}
    assert not analyzed_coverage([frame],grid,meta,region_id='other').any()
    corrected=analyzed_coverage([frame],grid,meta,{1:{'x':0.,'y':0.,'yaw':np.pi}})
    assert corrected[:,:60].any() and not corrected[:,65:].any()


def test_survey_does_not_choose_reverse_view_requiring_turn_through_corridor_wall():
    from nara_view_coverage import best_heading
    from nara_navigation import footprint_is_free
    grid,meta,model=scene()
    # Both endpoint footprints fit this narrow passage, but halfway through
    # a 180-degree turn the chair's long front would enter a measured wall.
    y=meta['origin'][1]+(np.arange(grid.shape[0])+.5)*meta['resolution']
    grid[np.abs(y)>.55,:]=100
    seen=visible_mask(grid,meta,forecast_rays((0,0,0),model))
    assert footprint_is_free(grid,meta['origin'],meta['resolution'],0,0,0)
    assert footprint_is_free(grid,meta['origin'],meta['resolution'],0,0,np.pi)
    view=best_heading(grid,meta,(0,0),0.,seen,model)
    assert view is not None
    assert abs(view['yaw'])<.1,'A useful view behind the chair is not a feasible in-place turn'


def test_object_inspection_can_revisit_known_space_for_a_distinct_unconfirmed_observation():
    from nara_view_coverage import object_viewpoint
    from nara_navigation import footprint_is_free
    grid,meta,model=scene()
    obj={'id':'a','x':2.,'y':0.,'semantic_status':'vlm_proposal','table_surface_evidence':[{'points':[[2,0,.8]]}]}
    frames=[{'object_ids':['a'],'pose':{'x':0.,'y':0.,'yaw':0.}},
            {'object_ids':['a'],'pose':{'x':.8,'y':0.,'yaw':0.}}]
    goal=object_viewpoint(grid,meta,(0,0,0),[obj],frames,model)
    assert goal is not None and goal['object_id']=='a' and goal['kind']=='object_inspection'
    assert footprint_is_free(grid,meta['origin'],meta['resolution'],goal['x'],goal['y'],goal['yaw'])
    assert all(np.hypot(goal['x']-f['pose']['x'],goal['y']-f['pose']['y'])>=.65 or abs(goal['yaw'])>=.55 for f in frames)
    assert object_viewpoint(grid,meta,(0,0,0),[obj],frames,model,attempts={'a':4}) is None
    assert object_viewpoint(grid,meta,(0,0,0),[{**obj,'semantic_status':'multi_view_supported'}],frames,model) is None
    assert object_viewpoint(np.full_like(grid,-1),meta,(0,0,0),[obj],frames,model) is None


def test_angular_heading_diversity_information_theoretic_bounds_and_circular_wrap():
    import math
    from nara_view_coverage import angular_heading_diversity

    # Empty or single view -> zero entropy and zero span.
    empty = angular_heading_diversity([])
    assert empty['distinct_heading_bins'] == 0
    assert empty['angular_coverage_ratio'] == 0.0
    assert empty['heading_entropy_normalized'] == 0.0
    assert empty['yaw_span_deg'] == 0.0

    # Two co-directional views (delta yaw < 5 deg) -> 1 sector, zero entropy.
    codir = [
        {'region_id': 'r1', 'analysis_status': 'done', 'pose': {'yaw': 0.0}},
        {'region_id': 'r1', 'analysis_status': 'done', 'pose': {'yaw': math.radians(3.0)}},
    ]
    m_codir = angular_heading_diversity(codir)
    assert m_codir['distinct_heading_bins'] == 1
    assert m_codir['angular_coverage_ratio'] == round(1 / 6, 4)
    assert m_codir['heading_entropy_normalized'] == 0.0
    assert m_codir['yaw_span_deg'] == 3.0
    assert m_codir['unobserved_arc_deg'] == 357.0

    # Circular wraparound across +/-180 deg (+170 deg and -170 deg -> 20 deg span, not 340).
    wrap = [
        {'region_id': 'r1', 'analysis_status': 'done', 'pose': {'yaw': math.radians(170.0)}},
        {'region_id': 'r1', 'analysis_status': 'done', 'pose': {'yaw': math.radians(-170.0)}},
    ]
    m_wrap = angular_heading_diversity(wrap)
    assert m_wrap['yaw_span_deg'] == 20.0
    assert m_wrap['unobserved_arc_deg'] == 340.0

    # Uniform 6-sector 360 deg sweep -> full coverage ratio and unit normalized entropy.
    sweep = [
        {'region_id': 'r1', 'analysis_status': 'done',
         'pose': {'yaw': math.radians(-150.0 + 60.0 * i)}}
        for i in range(6)
    ]
    m_sweep = angular_heading_diversity(sweep)
    assert m_sweep['distinct_heading_bins'] == 6
    assert m_sweep['angular_coverage_ratio'] == 1.0
    assert m_sweep['heading_entropy_normalized'] == 1.0
    assert m_sweep['yaw_span_deg'] == 300.0

    # door_detail, pending, and door_transition views are excluded by default.
    filtered = [
        *codir,
        {'region_id': 'r1', 'analysis_status': 'done', 'context_role': 'door_detail', 'pose': {'yaw': math.pi / 2}},
        {'region_id': 'r1', 'analysis_status': 'done', 'context_role': 'door_transition', 'pose': {'yaw': math.pi}},
        {'region_id': 'r1', 'analysis_status': 'pending', 'pose': {'yaw': -math.pi / 2}},
    ]
    assert angular_heading_diversity(filtered)['distinct_heading_bins'] == 1


def test_object_viewpoint_rejects_wall_occluded_poses_and_prefers_novel_azimuth():
    import math
    from nara_view_coverage import object_viewpoint

    grid, meta, model = scene()
    # Place an occupied barrier at x=3.0 (column 90) so poses on x > 3.0 are
    # occluded from the target at (2.0, 0.0).
    grid[:, 90] = 100
    # Mark the target's own cell occupied to verify we stop 0.35 m short and do not self-block.
    grid[60, 80] = 100
    obj = {'id': 'chair-1', 'x': 2.0, 'y': 0.0, 'semantic_status': 'vlm_proposal',
           'instance_evidence': [{'points': [[2.0, 0.0, 0.8]]}]}
    # Historical observations all came straight along -x (bearing pi from target).
    frames = [{'object_ids': ['chair-1'], 'pose': {'x': 0.2, 'y': 0.0, 'yaw': 0.0}}]
    goal = object_viewpoint(grid, meta, (0.2, 0.0, 0.0), [obj], frames, model)
    assert goal is not None
    # Must NEVER pick a pose behind the x=3.0 wall.
    assert goal['x'] < 2.9
    # Must prefer a novel viewing azimuth around the chair over stepping straight back collinearly.
    bearing = math.atan2(goal['y'] - obj['y'], goal['x'] - obj['x'])
    delta_az = abs(math.degrees(math.remainder(bearing - math.pi, math.tau)))
    assert delta_az >= 30.0
    assert goal['min_azimuth_diff_deg'] >= 30.0
