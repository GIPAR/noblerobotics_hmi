"""The operator's actual map had a free doorway and unknown cells farther in."""
import json,math
from pathlib import Path
import numpy as np
from backend.agent.door_crossing import choose_observed_exit,choose_observed_approach,crossing_frame
from nara_navigation import footprint_is_free


def test_operator_map_reveals_the_five_vs_twelve_cm_margin_mismatch():
    data=np.load(Path(__file__).parent/'fixtures/door_offcentre_observed.npz')
    grid=data['grid'];original=grid.copy()
    portal=dict(zip(('x','y','yaw','width_m'),map(float,data['portal'])))
    meta={'origin':data['origin'],'resolution':float(data['resolution'])}
    pose=data['pose'];side,point=crossing_frame(portal,pose)
    assert not footprint_is_free(grid,meta['origin'],meta['resolution'],*point(0.))
    # Diagnostic only: the old 5cm margin suggests a lane, but production must
    # agree with the 12cm final writer/Nav2 envelope, which cannot fit here.
    assert choose_observed_exit(portal,side,grid,meta,robot_pose=pose) is None
    goal=choose_observed_exit(portal,side,grid,meta,robot_pose=pose,padding=.05)
    assert goal is not None
    tangent=np.array([-math.sin(portal['yaw']),math.cos(portal['yaw'])])
    offset=float(np.dot(np.array(goal[:2])-np.array([portal['x'],portal['y']]),tangent))
    assert .18<offset<.28
    for distance in np.arange(1.4,-1.401,-.025):
        x,y,yaw=point(side*distance)
        assert footprint_is_free(grid,meta['origin'],meta['resolution'],
                                 x+offset*tangent[0],y+offset*tangent[1],yaw)
    assert np.array_equal(grid,original)
    assert choose_observed_exit(portal,side,np.full_like(grid,-1),meta,robot_pose=pose) is None


def test_lateral_exit_cannot_escape_the_measured_jamb_width():
    grid=np.zeros((200,200),np.int8);meta={'origin':[-5.,-5.],'resolution':.05}
    # Centre blocked, otherwise free: no detour through the measured jambs.
    grid[90:110,99:102]=100
    portal={'x':0.,'y':0.,'yaw':0.,'width_m':.9}
    assert choose_observed_exit(portal,1,grid,meta,robot_pose=[1.4,0.,math.pi]) is None


def test_free_grid_lanes_must_fit_in_the_current_depth_interval():
    grid=np.zeros((200,200),np.int8);meta={'origin':[-5.,-5.],'resolution':.05}
    portal={'x':0.,'y':0.,'yaw':0.,'width_m':1.8}
    pose=[1.4,0.,math.pi]
    assert choose_observed_exit(portal,1,grid,meta,robot_pose=pose)[1] == 0.
    goal=choose_observed_exit(portal,1,grid,meta,robot_pose=pose,aperture_intervals=[(-.3,.9)])
    assert goal and goal[1] > .15
    assert choose_observed_exit(portal,1,grid,meta,robot_pose=pose,aperture_intervals=[(.1,.9)]) is None


def test_offcentre_passage_uses_map_geometry_after_rotation_and_translation():
    data=np.load(Path(__file__).parent/'fixtures/door_offcentre_observed.npz')
    grid=data['grid'];resolution=float(data['resolution']);ox,oy=data['origin']
    portal=dict(zip(('x','y','yaw','width_m'),map(float,data['portal'])))
    pose=data['pose'];side,_=crossing_frame(portal,pose)
    expected=choose_observed_exit(portal,side,grid,{'origin':[ox,oy],'resolution':resolution},robot_pose=pose,padding=.05)
    assert expected is not None
    dx,dy=4.3,-2.1
    rotate=lambda p:[-p[1]+dx,p[0]+dy,p[2]+math.pi/2]
    x,y,yaw=rotate([portal['x'],portal['y'],portal['yaw']])
    transformed={**portal,'x':x,'y':y,'yaw':yaw}
    # Grid rows increase with world Y (opposite to displayed image rows).
    target=choose_observed_exit(transformed,side,np.rot90(grid,-1),
        {'origin':[-oy-grid.shape[0]*resolution+dx,ox+dy],'resolution':resolution},robot_pose=rotate(pose),padding=.05)
    assert target is not None
    assert np.allclose(target[:2],rotate(expected)[:2],atol=resolution)


def test_lateral_exit_requires_a_free_join_from_the_actual_robot_pose():
    data=np.load(Path(__file__).parent/'fixtures/door_offcentre_observed.npz')
    grid=data['grid'].copy();resolution=float(data['resolution']);origin=data['origin'];pose=data['pose']
    portal=dict(zip(('x','y','yaw','width_m'),map(float,data['portal'])))
    ix,iy=np.floor((pose[:2]-origin)/resolution).astype(int)
    grid[iy,ix]=100
    side,_=crossing_frame(portal,pose)
    assert choose_observed_exit(portal,side,grid,{'origin':origin,'resolution':resolution},robot_pose=pose) is None


def test_oblique_portal_scan_shadow_can_be_observed_from_known_lateral_pose():
    data=np.load(Path(__file__).parent/'fixtures/lateral_door_scan_shadow.npz')
    metadata=json.loads(str(data['metadata']));grid=data['grid'];original=grid.copy()
    portal,meta,pose=(metadata[k] for k in ('portal','meta','pose'))
    side,point=crossing_frame(portal,pose)
    assert all(not footprint_is_free(grid,meta['origin'],meta['resolution'],*point(side*float(d)))
               for d in np.arange(1.4,2.41,.2))
    # Historical 5cm-margin fixture is retained without weakening production.
    goal=choose_observed_approach(portal,pose,grid,meta,padding=.05)
    assert goal is not None
    assert footprint_is_free(grid,meta['origin'],meta['resolution'],*goal)
    assert np.array_equal(grid,original)
    # Completely unknown maps never acquire an observation goal.
    assert choose_observed_approach(portal,pose,np.full_like(grid,-1),meta) is None


def test_known_passage_is_not_rejected_for_an_unseen_far_endpoint():
    grid=np.zeros((200,200),np.int8);meta={'origin':[-5.,-5.],'resolution':.05}
    portal={'x':0.,'y':0.,'yaw':0.}
    # Travel from positive X to negative X. The doorway/whole chair's exit is
    # known (including 12cm padding), but farther interior is still unknown.
    grid[:,:67]=-1
    assert not footprint_is_free(grid,meta['origin'],meta['resolution'],-1.4,0.,math.pi)
    goal=choose_observed_exit(portal,1,grid,meta)
    assert goal and -.65<goal[0]<-.43
    assert footprint_is_free(grid,meta['origin'],meta['resolution'],*goal)


def test_no_full_chair_exit_or_occupied_passage_cannot_be_shortened_into_success():
    meta={'origin':[-5.,-5.],'resolution':.05};portal={'x':0.,'y':0.,'yaw':0.}
    for blocked, reason in ((-1, 'unknown_lanes'), (100, 'occupied_lanes')):
        grid=np.zeros((200,200),np.int8);grid[:,:82]=blocked
        diagnostics = {}
        assert choose_observed_exit(portal,1,grid,meta,diagnostics=diagnostics) is None
        assert diagnostics[reason] == diagnostics['candidate_lanes'] == 1


def test_diagnostics_identify_a_blocked_join_before_checking_the_passage():
    grid=np.zeros((200,200),np.int8);meta={'origin':[-5.,-5.],'resolution':.05}
    grid[99:102,159:162]=100
    portal={'x':0.,'y':0.,'yaw':0.,'width_m':1.6}
    diagnostics = {}
    assert choose_observed_exit(portal,1,grid,meta,robot_pose=(3.,0.,math.pi),diagnostics=diagnostics) is None
    assert diagnostics['join_blocked_lanes'] == diagnostics['candidate_lanes'] > 0
    assert diagnostics['occupied_lanes'] == 0


def test_observed_exit_is_invariant_to_map_translation_and_opposite_side():
    meta={'origin':[-5.,-5.],'resolution':.05};grid=np.zeros((200,200),np.int8)
    for side in (-1,1):
        goal=choose_observed_exit({'x':0.,'y':0.,'yaw':0.},side,grid,meta)
        shifted=choose_observed_exit({'x':3.,'y':2.,'yaw':0.},side,grid,{**meta,'origin':[-2.,-3.]})
        assert np.allclose(np.asarray(shifted)[:2]-np.asarray(goal)[:2],[3.,2.])
