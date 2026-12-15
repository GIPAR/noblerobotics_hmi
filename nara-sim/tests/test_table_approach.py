import sys,unittest,math
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/smartwheelchair/scripts'))
from nara_table_approach import candidates
class TableApproachTests(unittest.TestCase):
 def table(self):
  x,y=np.meshgrid(np.linspace(-1.2,1.2,30),np.linspace(-.6,.6,20));return np.column_stack((x.ravel(),y.ravel(),np.full(x.size,.8)))
 def test_chooses_empty_side_when_other_three_sides_have_chairs(self):
  grid=np.zeros((200,200),np.int8);meta={'origin':[-5,-5],'resolution':.05}
  # Geometric occupied zones: tabletop plus chairs on west, east and north.
  grid[88:113,76:125]=100;grid[112:144,65:136]=100;grid[72:120,59:78]=100;grid[72:120,124:144]=100
  result=candidates(self.table(),grid,meta,[0,-3,0]);self.assertTrue(result)
  self.assertTrue(all(r['y']<-.6 for r in result));self.assertEqual(result[0]['knee_clearance'],'unverified')
 def test_unknown_or_occupied_space_does_not_offer_docking(self):
  for value in (-1,100):self.assertFalse(candidates(self.table(),np.full((200,200),value,np.int8),{'origin':[-5,-5],'resolution':.05},[0,-3,0]))
 def test_finds_a_narrow_offset_bay_between_the_original_sample_positions(self):
  resolution=.025;origin=[-5.,-5.]
  rows,columns=np.mgrid[:400,:400]
  x=origin[0]+(columns+.5)*resolution
  y=origin[1]+(rows+.5)*resolution
  # A positively observed bay between two obstacles, off the centreline.
  # The remainder is unknown and must not yield a different approach.
  free=(x>=-.85)&(x<.225)&(y>=-3.3)&(y<-.62)
  grid=np.where(free,0,-1).astype(np.int8)
  result=candidates(self.table(),grid,{'origin':origin,'resolution':resolution},[-.27,-3.,math.pi/2])
  self.assertTrue(result)
  self.assertTrue(all(-.40<goal['x']<-.21 and goal['y']<-.6 for goal in result))
  self.assertTrue(all(abs(goal['yaw']-math.pi/2)<1e-6 for goal in result))
 def test_a_label_or_too_few_points_is_not_a_table_surface(self):
  self.assertEqual(candidates([[0,0,.8]],np.zeros((10,10)),{'origin':[0,0],'resolution':.1},[0,0,0]),[])
 def test_prefers_a_wider_bay_over_a_closer_corner(self):
  resolution=.025;origin=[-5.,-5.]
  rows,columns=np.mgrid[:400,:400]
  x=origin[0]+(columns+.5)*resolution
  y=origin[1]+(rows+.5)*resolution
  # Leave a tight approach near a west corner and a wide approach on the north.
  occupied=(x>=-2.3)&(x< -1.2)&(y>=-.20)&(y<.05)
  grid=np.where(occupied,100,0).astype(np.int8)
  goals=candidates(self.table(),grid,{'origin':origin,'resolution':resolution},[-3.,.55,0.])
  self.assertTrue(any(goal['x'] < -1.2 for goal in goals))
  self.assertGreater(goals[0]['y'],.6)
 def test_ranks_centres_of_contiguous_bays_after_the_second_grid_veto(self):
  from unittest.mock import patch

  grid = np.zeros((200,200),np.int8)
  costs = np.zeros_like(grid)
  meta = {'origin':[-5.,-5.],'resolution':.05}
  pose = [0.,-3.,0.]
  # The south edge is continuous in SLAM. Nav2 splits it into smaller bays, each
  # narrower than the surviving part of the north edge.
  def free(goal, tested_grid, _):
   if goal['y'] < -.6:
    return tested_grid is grid or abs(goal['x']) > .7 or abs(goal['x']) < .07
   return goal['y'] > .6 and abs(goal['x']) < .60

  with patch('nara_table_approach.approach_is_free', side_effect=free):
   old_order = [goal for goal in candidates(self.table(),grid,meta,pose) if free(goal,costs,meta)]
   self.assertLess(old_order[0]['y'],0.)
   result = candidates(self.table(),grid,meta,pose,costmap=(costs,meta))
  self.assertGreater(result[0]['y'],0.)
  self.assertLess(abs(result[0]['x']),.06)
  self.assertTrue(all(free(goal,grid,meta) and free(goal,costs,meta) for goal in result))
 def test_candidates_respect_safety_margin_around_entire_chair(self):
  from nara_navigation import footprint_is_free
  from nara_safety import FOOTPRINT, SAFETY_MARGIN
  grid=np.zeros((400,400),np.int8);meta={'origin':[-5,-5],'resolution':.025};robot=[0,-3,0]
  initial=candidates(self.table(),grid,meta,robot)[0]
  # An obstacle is outside the old 5 cm padding but inside the supervisor's
  # 12 cm safety margin, next to the chair in the selected destination pose.
  lateral=FOOTPRINT[3]+.085;yaw=initial['yaw']
  x=initial['x']-math.sin(yaw)*lateral;y=initial['y']+math.cos(yaw)*lateral
  grid[math.floor((y+5)/.025),math.floor((x+5)/.025)]=100
  result=candidates(self.table(),grid,meta,robot)
  self.assertTrue(result)
  self.assertTrue(all(footprint_is_free(grid,meta['origin'],meta['resolution'],
       goal['x'],goal['y'],goal['yaw'],padding=SAFETY_MARGIN) for goal in result))
 def test_free_side_tracks_observed_geometry_after_scene_rotation_and_translation(self):
  # Test-only scene transforms. The planner receives only points and occupancy,
  # never a table name, expected free-side direction, or simulator coordinates.
  yy,xx=np.mgrid[:360,:360];world=np.column_stack((-.0+xx.ravel()*.05-9+.025,yy.ravel()*.05-9+.025))
  for angle in (0.,.4,1.25,2.7):
   with self.subTest(angle=angle):
    rotation=np.array([[math.cos(angle),-math.sin(angle)],[math.sin(angle),math.cos(angle)]])
    offset=np.array([1.7,-1.1]);local=(world-offset)@rotation
    occupied=np.zeros(len(local),bool)
    for left,right,bottom,top in ((-1.2,1.25,-.6,.65),(-1.75,1.8,.6,2.2),(-2.05,-1.1,-1.4,1.),(1.2,2.2,-1.4,1.)):
     occupied|=(local[:,0]>=left)&(local[:,0]<=right)&(local[:,1]>=bottom)&(local[:,1]<=top)
    grid=np.where(occupied,100,0).reshape(360,360).astype(np.int8)
    points=self.table();points[:,:2]=points[:,:2]@rotation.T+offset
    robot=np.array([0.,-3.])@rotation.T+offset
    result=candidates(points,grid,{'origin':[-9,-9],'resolution':.05},[*robot,angle])
    self.assertTrue(result)
    for goal in result:
     target=(np.array([goal['x'],goal['y']])-offset)@rotation
     self.assertLess(target[1],-.6)
def test_partial_entry_surface_aligns_the_approach_to_the_measured_edge():
    import json
    from nara_table_approach import TABLE_STANDOFF_M

    fixture = Path(__file__).with_name('fixtures') / 'table_entry_partial_surface.json'
    observation = json.loads(fixture.read_text())
    grid = np.zeros((340, 340), dtype=np.int8)
    meta = {'origin':[-8.,-8.], 'resolution':.05}
    for angle in (0., .4, 1.2):
        c, s = math.cos(angle), math.sin(angle)
        rotation = np.array([[c,-s],[s,c]])
        points = np.array(observation['points'])
        points[:,:2] = points[:,:2] @ rotation.T
        xy = rotation @ observation['robot_pose'][:2]
        goals = candidates(points, grid, meta, [*xy, angle])
        assert goals
        yaw = goals[0]['yaw'] - angle
        assert abs(math.remainder(yaw + math.pi/2, math.tau)) < math.radians(5)
        assert goals[0]['standoff_m'] == TABLE_STANDOFF_M


def test_table_under_edge_requires_three_dimensional_observation_beyond_the_edge():
    from nara_table_approach import TABLE_STANDOFF_M, knee_space
    from nara_safety import FOOTPRINT

    goal = {'x': -FOOTPRINT[1] - TABLE_STANDOFF_M, 'y': 0., 'yaw': 0.,
            'table_height_m': .84, 'standoff_m': TABLE_STANDOFF_M}
    optical_to_map = np.array([[0., 0., 1., -1.5], [-1., 0., 0., 0.],
                               [0., -1., 0., .52], [0., 0., 0., 1.]])
    k = np.array([[120., 0., 160.], [0., 120., 120.], [0., 0., 1.]])
    rear_wall = np.full((240, 320), 2.6)
    below_table = np.full_like(rear_wall, 1.65)
    occlusion = np.full_like(rear_wall, 1.2)
    assert knee_space(goal, (rear_wall, k, optical_to_map))['status'] == 'observed_free'
    assert knee_space(goal, (below_table, k, optical_to_map))['status'] == 'occupied'
    assert knee_space(goal, (occlusion, k, optical_to_map))['status'] == 'unknown'
    assert knee_space(goal, None)['status'] == 'unknown'
    assert knee_space({**goal, 'table_height_m': .64}, (rear_wall, k, optical_to_map))['status']=='occupied'
    rear_wall_view=(rear_wall, k, optical_to_map)
    assert knee_space(goal, (occlusion, k, optical_to_map), additional_views=(rear_wall_view,))['status']=='observed_free'
    assert knee_space(goal, (below_table, k, optical_to_map), additional_views=(rear_wall_view,))['status']=='occupied'
    assert knee_space(goal, (np.full_like(rear_wall, 10.), k, optical_to_map))['status']=='unknown'


def test_table_measurement_rejects_wrong_map_epoch_and_unsynchronized_depth(monkeypatch):
    import threading
    from unittest.mock import Mock
    from nara_rgbd_mapping import MappingService

    service = MappingService.__new__(MappingService)
    service.lock = threading.RLock()
    service.suspended = False
    service.fixed_frame = 'map'
    service.generation = 5
    measurement = (np.ones((20, 20)), np.eye(3), np.eye(4))
    service.packet = (None, *measurement, 15., 94.)
    service._prepare_assistance_capture = Mock(return_value=None)
    assess = Mock(return_value={'status': 'observed_free'})
    monkeypatch.setattr('nara_table_approach.knee_space', assess)
    monkeypatch.setattr('nara_rgbd_mapping.time.monotonic', lambda: 95.)
    assert service.table_knee_clearance({}, 'odom', 5)['status'] == 'unknown'
    assert service.table_knee_clearance({}, 'map', 4)['status'] == 'unknown'
    assert service.table_knee_clearance({}, 'map', 5, captured_after_s=15.)['reason'] == 'no_current_depth'
    assess.assert_not_called()
    assert service.table_knee_clearance({}, 'map', 5)['status'] == 'observed_free'
    service._prepare_assistance_capture.assert_called_once_with(matching_stamp_s=15.)
    assert assess.call_args.kwargs['additional_views'] == ()

    service._prepare_assistance_capture.return_value=((None, *measurement, 15.1, 94.), {})

    def reset_map(*args, **kwargs):
        service.generation += 1
        return {'status': 'observed_free'}

    assess.side_effect = reset_map
    assert service.table_knee_clearance({}, 'map', 5)['status'] == 'unknown'
    assert len(assess.call_args.kwargs['additional_views']) == 1


def test_table_uses_buffered_auxiliary_capture_near_the_primary_timestamp(monkeypatch):
    from collections import deque
    import threading
    from types import SimpleNamespace
    from unittest.mock import Mock

    from rclpy.time import Time
    from sensor_msgs.msg import CameraInfo, Image
    from tf2_ros import ExtrapolationException
    from nara_rgbd_mapping import MappingService

    service = MappingService.__new__(MappingService)
    service.lock = threading.RLock()
    service.suspended = False
    service.fixed_frame = 'map'
    service.generation = 5
    service.assistance_pending = None
    service.assistance_frames = deque(maxlen=32)
    measurement = (np.ones((20, 20)), np.eye(3), np.eye(4))
    service.packet = (None, *measurement, 15., 94.)
    clock = [94.]
    monkeypatch.setattr('nara_rgbd_mapping.time.monotonic', lambda: clock[0])

    def receive(stamp):
        rgb, depth, info = Image(), Image(), CameraInfo()
        for msg in (rgb, depth, info):
            msg.header.frame_id = 'aux_link'
            msg.header.stamp = Time(nanoseconds=stamp).to_msg()
        service._on_assistance_rgbd(rgb, depth, info)

    def register(rgb, depth, info, received):
        stamp = Time.from_msg(depth.header.stamp).nanoseconds
        if stamp < 15_130_000_000:
            raise ExtrapolationException('TF not available for the closest captures')
        return (None, np.full((20, 20), stamp), *measurement[1:], stamp / 1e9, received), 'aux_link'

    service._register_rgbd = Mock(side_effect=register)
    service._capture_context = Mock(side_effect=lambda packet, *args, **kwargs: (packet, {}))
    receive(14_990_000_000)
    receive(15_010_000_000)
    receive(15_130_000_000)
    # The closest captures cannot be registered. The next one is usable.
    clock[0] = 95.
    receive(15_800_000_000)
    assess = Mock(return_value={'status': 'unknown'})
    monkeypatch.setattr('nara_table_approach.knee_space', assess)

    service.table_knee_clearance({}, 'map', 5)
    extra, = assess.call_args.kwargs['additional_views']
    assert extra[0][0, 0] == 15_130_000_000
    assert service._prepare_assistance_capture()[0][4] == 15.8
    assert service._prepare_assistance_capture(matching_stamp_s=15.4) is None
    clock[0] = 96.1
    assert service._prepare_assistance_capture(matching_stamp_s=15.) is None

    # A fresh primary pose can never reuse a historical auxiliary view across a reset.
    service.suspended = True
    service.node = SimpleNamespace(get_clock=lambda: SimpleNamespace(now=lambda: Time(seconds=16)))
    service.end_reset()
    assert not service.assistance_frames
    receive(15_900_000_000)
    assert not service.assistance_frames
    assert service._prepare_assistance_capture(matching_stamp_s=15.) is None


def test_replay_archived_approach_inputs_eliminates_shrinkage_and_clears_legs():
    import json
    from nara_safety import FOOTPRINT

    archive = (
        Path(__file__).resolve().parents[1]
        / 'evidence' / 'table-paired-cameras-20261203' / 'live' / 'run' / 'approach-inputs.npz'
    )
    if not archive.exists():
        return
    data = np.load(archive, allow_pickle=True)
    surface = data['surface']
    grid = data['grid']
    meta = json.loads(str(data['meta']))
    pose = data['pose']

    goals = candidates(surface, grid, meta, pose)
    assert goals
    north = [g for g in goals if g['edge_point'][1] > 1.0]
    assert north
    primary = north[0]
    # North edge error vs furthest observed surface point (1.163 m) drops from 6.2 cm to <=1.5 cm,
    # and total error vs true 1.20 m table edge drops from 9.9 cm to <=5.0 cm despite archived input erosion.
    assert primary['edge_point'][1] >= 1.148
    # Detached east drift strip (x~4.40 m) must not pull the bay center east into the east leg.
    assert abs(primary['edge_point'][0] - 3.60) <= .03
    # Asymmetric footprint centering keeps the full knee box strictly between both legs (~3.15 & 4.05 m).
    front = np.array([math.cos(primary['yaw']), math.sin(primary['yaw'])])
    side = np.array([-front[1], front[0]])
    edge = np.array([primary['x'], primary['y']]) + (FOOTPRINT[1] + primary['standoff_m']) * front
    knee_x_left = float((edge + FOOTPRINT[3] * side)[0])
    knee_x_right = float((edge + FOOTPRINT[2] * side)[0])
    assert min(knee_x_left, knee_x_right) > 3.19
    assert max(knee_x_left, knee_x_right) < 4.01


def test_density_skewed_surface_preserves_unbiased_edges_and_asymmetric_centering():
    from nara_safety import FOOTPRINT

    # Heavily skewed density: 20x more points on the west/south side plus 2 detached outliers.
    nx, ny = np.meshgrid(np.linspace(-1.2, -.4, 80), np.linspace(-.6, .6, 60))
    fx, fy = np.meshgrid(np.linspace(-.35, 1.2, 24), np.linspace(-.6, .6, 18))
    outliers = np.array([[1.48, 0.0, .8], [1.50, 0.05, .8]])
    pts = np.vstack([
        np.column_stack((nx.ravel(), ny.ravel(), np.full(nx.size, .8))),
        np.column_stack((fx.ravel(), fy.ravel(), np.full(fx.size, .8))),
        outliers,
    ])
    grid = np.zeros((240, 240), dtype=np.int8)
    meta = {'origin': [-6., -6.], 'resolution': .05}
    goals = candidates(pts, grid, meta, [0., -3., math.pi / 2])
    assert goals
    # Check east edge (normal ~ +X, approaching westward yaw ~ pi) stays near x=1.20 (outliers ignored).
    east = [g for g in goals if g['edge_normal'][0] > .9]
    assert east
    assert abs(east[0]['edge_point'][0] - 1.20) <= .03
    # On the narrow 1.2 m east edge (y in [-0.6, +0.6]), asymmetric footprint centering aligns
    # the physical chair body/knee center to y=0.0 rather than shifting +4.5 cm to robot-left.
    e0 = east[0]
    front = np.array([math.cos(e0['yaw']), math.sin(e0['yaw'])])
    side = np.array([-front[1], front[0]])
    edge = np.array([e0['x'], e0['y']]) + (FOOTPRINT[1] + e0['standoff_m']) * front
    y_a = float((edge + FOOTPRINT[2] * side)[1])
    y_b = float((edge + FOOTPRINT[3] * side)[1])
    assert abs((y_a + y_b) / 2.0) <= .03


def test_stratified_multi_edge_candidates_cover_all_four_free_edges_fairly():
    from nara_table_approach import stratify_candidates

    x, y = np.meshgrid(np.linspace(-1.2, 1.2, 30), np.linspace(-.6, .6, 20))
    table = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, .8)))
    grid = np.zeros((240, 240), dtype=np.int8)
    meta = {'origin': [-6., -6.], 'resolution': .05}
    # Put a small chair obstacle splitting the south edge into two bays; all 4 edges stay reachable.
    grid[76:86, 118:123] = 100
    goals = candidates(table, grid, meta, [0., -3.5, math.pi / 2])
    assert len(goals) > 48
    # Top 4 candidates must represent ALL FOUR distinct free edges (N/S/E/W) fairly.
    top4_edges = {g['edge_index'] for g in goals[:4]}
    assert top4_edges == {0, 1, 2, 3}
    # Required edge/bay metadata present on every candidate.
    for g in goals[:12]:
        assert 'edge_index' in g and 'edge_id' in g and 'bay_index' in g
        assert 'bay_span_m' in g and 'edge_point' in g and 'edge_normal' in g
        assert 'lateral_offset_m' in g
    # Stratified survey cap of 48 keeps balanced representation across all 4 edges AND wide lateral spread.
    surveyed = stratify_candidates(goals, max_candidates=48)
    assert len(surveyed) == 48
    counts_by_edge = {e: sum(1 for g in surveyed if g['edge_index'] == e) for e in range(4)}
    assert all(c >= 8 for c in counts_by_edge.values())
    # Wide north edge (2.4 m) must sample well beyond +/-0.25 m within the first 48 stratified candidates.
    north_offsets = [abs(g['lateral_offset_m']) for g in surveyed if g['edge_normal'][1] > .9]
    assert max(north_offsets) >= .45


def test_knee_space_diagnostics_breakdown_surface_bounds_and_telemetry():
    from nara_table_approach import (
        TABLE_STANDOFF_M,
        classify_lateral_obstruction,
        knee_space,
    )
    from nara_safety import FOOTPRINT

    goal = {
        'x': -FOOTPRINT[1] - TABLE_STANDOFF_M,
        'y': 0.,
        'yaw': 0.,
        'table_height_m': .84,
        'standoff_m': TABLE_STANDOFF_M,
        'edge_index': 2,
        'edge_id': 'normal_180',
        'bay_index': 0,
    }
    optical_to_map = np.array([
        [0., 0., 1., -1.5],
        [-1., 0., 0., 0.],
        [0., -1., 0., .52],
        [0., 0., 0., 1.],
    ])
    k = np.array([[120., 0., 160.], [0., 120., 120.], [0., 0., 1.]])

    # 1) Mixed unknown causes in one depth image (knee volume projects to rows ~[105, 149]):
    # +inf (nonfinite), 10.0 m (range_oob), 1.2 m (occluded).
    mixed = np.full((240, 320), 2.6)
    mixed[:115, :] = np.inf
    mixed[115:132, :160] = 10.0
    mixed[132:, 160:] = 1.2
    res_mixed = knee_space(
        goal,
        (mixed, k, optical_to_map),
        camera_sources=['primary_rgbd'],
        camera_pair_skew_s=0.012,
        fallback_edges_remaining=2,
    )
    assert res_mixed['status'] == 'unknown'
    assert res_mixed['free_samples'] + res_mixed['surface_samples'] + res_mixed['unknown_samples'] == 8928
    assert res_mixed['sampled_points'] == 8928
    assert res_mixed['edge_index'] == 2
    assert res_mixed['camera_pair_skew_s'] == 0.012
    assert res_mixed['pair_skew_ms'] == 12.0
    assert res_mixed['fallback_edges_remaining'] == 2
    bd = res_mixed['unknown_breakdown']
    assert sum(bd.values()) == res_mixed['unknown_samples']
    assert bd['nonfinite_depth'] > 0 and bd['range_oob'] > 0 and bd['occluded'] > 0
    assert sum(res_mixed['per_view'][0]['unknown_breakdown'].values()) == res_mixed['per_view'][0]['unknown_samples']
    # Ergonomic sub-bands partition the entire 8,928-point volume cleanly.
    bands = res_mixed['ergonomic_bands']
    assert sum(b['free_samples'] + b['surface_samples'] + b['unknown_samples'] for b in bands.values()) == 8928
    # Diagnostics must never leak simulator/world metadata keys.
    assert not any(forbidden in res_mixed for forbidden in ('world', 'gazebo', 'scenario', 'room_name'))

    # 2) Surface local bounds accurately distinguish left-edge leg clip vs right-edge leg clip vs central crossbar.
    # For yaw=0, optical +X = -Y_world (robot right), optical -X = +Y_world (robot left).
    # Project u=0.15 -> x_cam=1.65; left leg v in [+0.37, +0.42] -> u_px ~ 160 - 120*(v/1.65) in [129, 133].
    left_leg_depth = np.full((240, 320), 2.6)
    left_leg_depth[:, 124:134] = 1.65
    res_left = knee_space(goal, (left_leg_depth, k, optical_to_map))
    assert res_left['status'] == 'occupied'
    assert res_left['surface_local_bounds_m'] is not None
    assert classify_lateral_obstruction(res_left)['kind'] == 'left_edge_clip'
    assert classify_lateral_obstruction(res_left)['shift_direction'] == -1

    # Right leg v in [-0.33, -0.28] -> u_px ~ 160 - 120*(v/1.65) in [180, 184].
    right_leg_depth = np.full((240, 320), 2.6)
    right_leg_depth[:, 180:190] = 1.65
    res_right = knee_space(goal, (right_leg_depth, k, optical_to_map))
    assert res_right['status'] == 'occupied'
    assert classify_lateral_obstruction(res_right)['kind'] == 'right_edge_clip'
    assert classify_lateral_obstruction(res_right)['shift_direction'] == 1

    # Central crossbar v around 0 -> u_px around 160.
    center_bar_depth = np.full((240, 320), 2.6)
    center_bar_depth[:, 145:175] = 1.65
    res_center = knee_space(goal, (center_bar_depth, k, optical_to_map))
    assert res_center['status'] == 'occupied'
    assert classify_lateral_obstruction(res_center)['kind'] == 'central_obstruction'


def test_multi_pose_accumulator_fuses_views_rebases_slam_and_clears_on_reset():
    from nara_table_approach import TABLE_STANDOFF_M, TableClearanceAccumulator
    from nara_safety import FOOTPRINT

    goal = {
        'x': -FOOTPRINT[1] - TABLE_STANDOFF_M,
        'y': 0.,
        'yaw': 0.,
        'table_height_m': .84,
        'standoff_m': TABLE_STANDOFF_M,
        'edge_index': 0,
    }
    optical_to_map = np.array([
        [0., 0., 1., -1.5],
        [-1., 0., 0., 0.],
        [0., -1., 0., .52],
        [0., 0., 0., 1.],
    ])
    k = np.array([[120., 0., 160.], [0., 120., 120.], [0., 0., 1.]])
    # Primary view has upper/lower self-occlusion (rows >= 140 are +inf); low camera clears rows >= 100.
    high_view = np.full((240, 320), 2.6)
    high_view[130:, :] = np.inf
    low_view = np.full((240, 320), 2.6)
    low_view[:90, :] = np.inf

    acc = TableClearanceAccumulator(max_views=4, map_id='map-1', generation=3, frame_id='map', table_id='table-7')
    # Unix-epoch nanosecond stamps (~1.76e18 ns > 2^53) test exact integer-ns skew precision.
    t_primary = 1_760_000_000_123_456_000
    t_low = 1_760_000_000_141_456_000  # exactly 18.0 ms skew
    anchor = {'id': 11, 'pose': {'x': 0., 'y': 0., 'yaw': 0.}}
    pair_info = acc.add_pair(
        (high_view, k, optical_to_map),
        (low_view, k, optical_to_map),
        primary_stamp_ns=t_primary,
        auxiliary_stamp_ns=t_low,
        slam_anchor=anchor,
        phase='alignment',
        map_id='map-1',
        generation=3,
        frame_id='map',
        table_id='table-7',
    )
    assert pair_info['accepted'] and pair_info['auxiliary_status'] == 'paired'
    assert abs(pair_info['camera_pair_skew_s'] - 0.018) < 1e-9

    fused = acc.evaluate(goal, map_id='map-1', generation=3, frame_id='map', table_id='table-7', fallback_edges_remaining=2)
    assert fused['status'] == 'observed_free'
    assert fused['free_samples'] == 8928
    assert fused['surface_samples'] == 0
    assert fused['unknown_samples'] == 0
    assert fused['views_used'] == 2
    assert fused['camera_sources'] == ['primary_rgbd', 'low_rgbd']
    assert abs(fused['camera_pair_skew_s'] - 0.018) < 1e-9
    assert fused['fallback_edges_remaining'] == 2

    # SLAM pose rebase: shift map anchor by (+2.0, -1.5) and verify rebased views track shifted table goal.
    shifted_goal = {**goal, 'x': goal['x'] + 2.0, 'y': goal['y'] - 1.5}
    rebased = acc.evaluate(
        shifted_goal,
        slam_poses={11: {'x': 2.0, 'y': -1.5, 'yaw': 0.}},
        map_id='map-1',
        generation=3,
        frame_id='map',
        table_id='table-7',
    )
    assert rebased['status'] == 'observed_free'

    # Conservative veto: adding ONE view with a surface hit immediately vetoes to 'occupied'.
    obstacle_view = np.full((240, 320), 1.65)
    acc.add_view(obstacle_view, k, optical_to_map, slam_anchor=anchor, phase='arrival')
    vetoed = acc.evaluate(goal, map_id='map-1', generation=3, frame_id='map', table_id='table-7')
    assert vetoed['status'] == 'occupied'
    assert vetoed['surface_samples'] > 0

    # Map reset / generation increment immediately invalidates and clears accumulated views.
    after_reset = acc.evaluate(goal, map_id='map-1', generation=4, frame_id='map', table_id='table-7')
    assert after_reset['status'] == 'unknown'
    assert after_reset['reason'] == 'invalid_table_context'
    assert len(acc) == 0


def test_settled_alignment_entry_gate_enforces_safety_and_pre_entry_clearance():
    from nara_table_approach import (
        EVENT_TABLE_KNEE_BLOCKED,
        EVENT_TABLE_KNEE_CLEAR,
        EVENT_TABLE_KNEE_INCONCLUSIVE,
        TABLE_STANDOFF_M,
        TableClearanceAccumulator,
        table_alignment_pose,
        verify_alignment_entry_gate,
    )
    from nara_safety import FOOTPRINT

    goal = {
        'x': -FOOTPRINT[1] - TABLE_STANDOFF_M,
        'y': 0.,
        'yaw': 0.,
        'table_height_m': .84,
        'standoff_m': TABLE_STANDOFF_M,
        'edge_index': 1,
        'edge_id': 'normal_180',
    }
    align_pose = table_alignment_pose(goal)
    optical_to_map = np.array([
        [0., 0., 1., -1.5],
        [-1., 0., 0., 0.],
        [0., -1., 0., .52],
        [0., 0., 0., 1.],
    ])
    k = np.array([[120., 0., 160.], [0., 120., 120.], [0., 0., 1.]])
    high_partial = np.full((240, 320), 2.6); high_partial[130:, :] = np.inf
    low_clear = np.full((240, 320), 2.6); low_clear[:90, :] = np.inf
    blocked = np.full((240, 320), 1.65)
    grid = np.zeros((200, 200), dtype=np.int8)
    meta = {'origin': [-5., -5.], 'resolution': .05}
    t0 = 1_760_000_000_000_000_000

    # Moving robot must wait to settle before running depth clearance.
    moving = verify_alignment_entry_gate(
        goal, (high_partial, k, optical_to_map),
        auxiliary_view=(low_clear, k, optical_to_map),
        robot_pose=align_pose, linear_speed_mps=.08,
    )
    assert not moving['allow_entry'] and moving['decision'] == 'wait_settle'

    # E-stop immediately vetoes entry even with clear views.
    stopped = verify_alignment_entry_gate(
        goal, (low_clear, k, optical_to_map),
        robot_pose=align_pose, stop_requested=True,
    )
    assert not stopped['allow_entry'] and stopped['decision'] == 'abort_stop'

    # Pre-cutoff frame is rejected (wait_depth).
    stale = verify_alignment_entry_gate(
        goal, (low_clear, k, optical_to_map),
        robot_pose=align_pose, primary_stamp_ns=t0 - 1, captured_after_ns=t0,
    )
    assert not stale['allow_entry'] and stale['decision'] == 'wait_depth'

    # Excessive skew drops low camera -> partial high view alone remains inconclusive -> abort!
    skewed = verify_alignment_entry_gate(
        goal, (high_partial, k, optical_to_map),
        auxiliary_view=(low_clear, k, optical_to_map),
        robot_pose=align_pose,
        primary_stamp_ns=t0 + 50_000_000,
        auxiliary_stamp_ns=t0 + 400_000_000,
        captured_after_ns=t0,
        fallback_edges_remaining=2,
    )
    assert not skewed['allow_entry']
    assert skewed['auxiliary_status'] == 'skew_exceeded'
    assert skewed['event'] == EVENT_TABLE_KNEE_INCONCLUSIVE
    assert skewed['fallback_edges_remaining'] == 2

    # Hidden under-table obstacle detected by low camera -> abort before 0.60 m entry!
    obs_gate = verify_alignment_entry_gate(
        goal, (high_partial, k, optical_to_map),
        auxiliary_view=(blocked, k, optical_to_map),
        robot_pose=align_pose,
        primary_stamp_ns=t0 + 50_000_000,
        auxiliary_stamp_ns=t0 + 60_000_000,
        captured_after_ns=t0,
        grid=grid, meta=meta,
        fallback_edges_remaining=3,
    )
    assert not obs_gate['allow_entry']
    assert obs_gate['decision'] == 'abort_blocked'
    assert obs_gate['event'] == EVENT_TABLE_KNEE_BLOCKED
    assert obs_gate['surface_samples'] > 0
    assert obs_gate['surface_local_bounds_m'] is not None
    assert obs_gate['telemetry']['edge_index'] == 1
    assert abs(obs_gate['telemetry']['camera_pair_skew_s'] - 0.010) < 1e-9

    # Settled alignment with fresh paired primary + low auxiliary views confirming free -> allow entry!
    acc = TableClearanceAccumulator(max_views=4, map_id='m1', generation=1, frame_id='map', table_id='t1')
    ok_gate = verify_alignment_entry_gate(
        goal, (high_partial, k, optical_to_map),
        auxiliary_view=(low_clear, k, optical_to_map),
        accumulator=acc,
        robot_pose=align_pose,
        primary_stamp_ns=t0 + 100_000_000,
        auxiliary_stamp_ns=t0 + 115_000_000,
        captured_after_ns=t0,
        map_id='m1', generation=1, frame_id='map', table_id='t1',
        grid=grid, meta=meta,
        fallback_edges_remaining=2,
    )
    assert ok_gate['allow_entry'] is True
    assert ok_gate['decision'] == 'proceed_entry'
    assert ok_gate['event'] == EVENT_TABLE_KNEE_CLEAR
    tel = ok_gate['telemetry']
    assert tel['status'] == 'observed_free'
    assert tel['free_samples'] == 8928
    assert tel['surface_samples'] == 0
    assert tel['unknown_samples'] == 0
    assert tel['edge_index'] == 1
    assert abs(tel['camera_pair_skew_s'] - 0.015) < 1e-9
    assert tel['fallback_edges_remaining'] == 2


def test_select_alternate_table_bay_lateral_shift_and_multi_edge_fallback():
    from nara_table_approach import (
        rank_table_candidates_with_clearance,
        select_alternate_table_bay,
    )

    x, y = np.meshgrid(np.linspace(-1.2, 1.2, 30), np.linspace(-.6, .6, 20))
    table = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, .8)))
    grid = np.zeros((240, 240), dtype=np.int8)
    meta = {'origin': [-6., -6.], 'resolution': .05}
    opts = candidates(table, grid, meta, [0., -3.5, math.pi / 2])
    primary = opts[0]

    # 1) Hard occupied veto during ranking: observed_free > unknown, occupied excluded.
    fake_clearances = [
        {'status': 'occupied'} if i == 0 else
        {'status': 'observed_free'} if i == 2 else
        {'status': 'unknown'}
        for i in range(len(opts))
    ]
    ranked = rank_table_candidates_with_clearance(opts, fake_clearances, veto_occupied=True)
    assert ranked[0][0] is opts[2]
    assert all(clr['status'] != 'occupied' for _, clr in ranked)

    # 2) Strict lateral corner-leg clip triggers in-bay shift (>= 0.15 m away from leg) on the same edge.
    leg_clip_measurement = {
        'status': 'occupied',
        'surface_samples': 40,
        'free_samples': 8888,
        'unknown_samples': 0,
        'sampled_points': 8928,
        'surface_local_bounds_m': [[.05, .36, .15], [.18, .42, .70]],
    }
    shifted = select_alternate_table_bay(
        opts,
        failed_goal=primary,
        failed_measurement=leg_clip_measurement,
        grid=grid, meta=meta,
        attempts_used=0,
    )
    assert shifted['strategy'] == 'in_bay_lateral_shift'
    assert shifted['selected']['edge_index'] == primary['edge_index']
    assert math.hypot(
        shifted['selected']['x'] - primary['x'],
        shifted['selected']['y'] - primary['y'],
    ) >= .15 - 1e-9
    assert shifted['fallback_edges_remaining'] == 3

    # 3) Central under-table crossbar excludes the entire primary edge and switches to the best alternate edge.
    crossbar_measurement = {
        'status': 'occupied',
        'surface_samples': 400,
        'free_samples': 8528,
        'unknown_samples': 0,
        'sampled_points': 8928,
        'surface_local_bounds_m': [[.05, -.15, .22], [.20, .20, .68]],
    }
    alt1 = select_alternate_table_bay(
        opts,
        failed_goal=primary,
        failed_measurement=crossbar_measurement,
        grid=grid, meta=meta,
        attempts_used=1,
        max_edge_attempts=3,
    )
    assert alt1['strategy'] == 'alternate_edge'
    assert alt1['selected'] is not None
    assert alt1['selected']['edge_index'] != primary['edge_index']
    assert alt1['fallback_edges_remaining'] == 2
    assert alt1['telemetry']['edge_index'] == alt1['selected']['edge_index']
    assert alt1['telemetry']['fallback_edges_remaining'] == 2

    # 4) Inconclusive (unknown) on alt1 excludes alt1 too and moves to a 3rd distinct edge.
    unknown_measurement = {'status': 'unknown', 'unknown_samples': 500, 'surface_samples': 0, 'free_samples': 8428}
    alt2 = select_alternate_table_bay(
        opts,
        failed_goal=alt1['selected'],
        failed_measurement=unknown_measurement,
        excluded_edges=alt1['excluded_edges'],
        excluded_bays=alt1['excluded_bays'],
        grid=grid, meta=meta,
        attempts_used=2,
        max_edge_attempts=3,
    )
    assert alt2['strategy'] == 'alternate_edge'
    assert alt2['selected']['edge_index'] not in {primary['edge_index'], alt1['selected']['edge_index']}
    assert alt2['fallback_edges_remaining'] == 1

    # 5) Exhausting max_edge_attempts halts cleanly with selected=None.
    exhausted = select_alternate_table_bay(
        opts,
        failed_goal=alt2['selected'],
        failed_measurement=crossbar_measurement,
        excluded_edges=alt2['excluded_edges'],
        excluded_bays=alt2['excluded_bays'],
        attempts_used=3,
        max_edge_attempts=3,
    )
    assert exhausted['selected'] is None
    assert exhausted['strategy'] == 'exhausted'
    assert exhausted['fallback_edges_remaining'] == 0

    # 6) All edges already observed occupied -> no_free_edge, never returns an occupied bay.
    all_occ = select_alternate_table_bay(
        opts,
        clearances=[{'status': 'occupied'} for _ in opts],
        attempts_used=0,
    )
    assert all_occ['selected'] is None
    assert all_occ['strategy'] == 'no_free_edge'
    assert all_occ['fallback_edges_remaining'] == 0
