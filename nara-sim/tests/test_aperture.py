"""Optical geometry of the sampled doorway slab."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/smartwheelchair/scripts'))
from nara_aperture import inspect_aperture


def test_depth_beyond_jamb_does_not_clear_a_recessed_leaf():
    frame = {'x': 2., 'y': 0., 'yaw': 0., 'width_m': 1.8}
    k = np.array([[110., 0., 160.], [0., 110., 120.], [0., 0., 1.]])
    transform = np.array([[0., 0., 1., 0.], [-1., 0., 0., 0.],
                          [0., -1., 0., .95], [0., 0., 0., 1.]])
    far = np.full((240, 320), 4.)
    assert inspect_aperture(frame, far, k, transform)['width_m'] == pytest.approx(1.8)

    for value in (2.30, np.inf, np.nan):
        report = inspect_aperture(frame, np.full_like(far, value), k, transform)
        assert report['width_m'] == 0.
        assert report['unknown_columns'] == report['sampled_columns']

    partial = far.copy()
    partial[:, 132:] = 2.30
    measured = inspect_aperture(frame, partial, k, transform)
    assert measured['width_m'] == pytest.approx(.20)
    assert measured['intervals_m'][0][0] == pytest.approx(.70)


def test_missing_or_unregistered_image_never_supports_an_aperture():
    frame = {'x': 2., 'y': 0., 'yaw': 0., 'width_m': 1.8}
    values = np.full((240, 320), 4.)
    assert inspect_aperture(frame, values, np.eye(3), np.zeros((4, 4))) is None
    assert inspect_aperture(frame, None, np.eye(3), np.eye(4)) is None


def test_open_doorway_facing_deep_room_beyond_8m_recovers_full_aperture():
    frame = {'x': 2., 'y': 0., 'yaw': 0., 'width_m': 1.8}
    k = np.array([[110., 0., 160.], [0., 110., 120.], [0., 0., 1.]])
    transform = np.array([[0., 0., 1., 0.], [-1., 0., 0., 0.],
                          [0., -1., 0., .95], [0., 0., 0., 1.]])

    for far_m in (8.5, 12.5, 25.0):
        report = inspect_aperture(frame, np.full((240, 320), far_m), k, transform)
        assert report['width_m'] == pytest.approx(1.8)
        assert report['column_reasons']['free'] == report['sampled_columns']
        assert report['column_reasons']['range_exceeded'] == 0

    # Returns above max_return_m, NaN, inf, and recessed leaves still fail closed.
    beyond = inspect_aperture(frame, np.full((240, 320), 35.0), k, transform, max_return_m=30.0)
    assert beyond['width_m'] == 0.
    assert beyond['column_reasons']['range_exceeded'] == beyond['sampled_columns']

    for value, expected_reason in ((np.nan, 'depth_missing'), (np.inf, 'depth_missing'),
                                   (2.35, 'occluded'), (2.55, 'occluded')):
        report = inspect_aperture(frame, np.full((240, 320), value), k, transform)
        assert report['width_m'] == 0.
        assert report['column_reasons'][expected_reason] == report['sampled_columns']


def test_real_oblique_fixture_with_8m_far_wall_and_recessed_glass_fixture():
    from nara_door_vision import detect_doors

    fixtures = Path(__file__).parent / 'fixtures'
    with np.load(fixtures / 'door_oblique_jamb_rgbd.npz') as data:
        doors = detect_doors(data['rgb'], data['depth'], data['k'], data['transform'])
        assert len(doors) == 2
        for door in doors:
            report = inspect_aperture(door, data['depth'], data['k'], data['transform'])
            assert report is not None
            assert report['width_m'] >= .65
            assert report['column_reasons']['range_exceeded'] == 0

    with np.load(fixtures / 'recessed_glass_with_visible_frame_rgbd.npz') as data:
        doors = detect_doors(data['rgb'], data['depth'], data['k'], data['transform'])
        assert len(doors) == 1
        report = inspect_aperture(doors[0], data['depth'], data['k'], data['transform'])
        assert report is not None
        assert report['width_m'] == 0.
        assert report['column_reasons']['occluded'] > 0


def test_elevated_ramp_and_varied_camera_heights_anchor_to_jamb_base():
    k = np.array([[110., 0., 160.], [0., 110., 120.], [0., 0., 1.]])
    # Ramp floor sits at map z = +0.40 m; doorway spans z in [0.40, 2.50].
    ramp_frame = {
        'x': 2.2, 'y': 0., 'yaw': 0., 'width_m': 1.6,
        'frame_outline_3d': [
            [2.2, -.8, .40], [2.2, -.8, 2.50], [2.2, .8, 2.50], [2.2, .8, .40],
        ],
    }
    for cam_z in (1.35, 1.80):
        transform = np.array([[0., 0., 1., 0.], [-1., 0., 0., 0.],
                              [0., -1., 0., cam_z], [0., 0., 0., 1.]])
        # Build depth map where rays hitting below map z = 0.40 hit the ramp floor at x <= 2.2.
        vv, uu = np.mgrid[:240, :320]
        rays_opt = np.stack([(uu - 160.) / 110., (vv - 120.) / 110., np.ones_like(uu, float)], axis=-1)
        rays_map = rays_opt @ transform[:3, :3].T
        t_floor = np.where(rays_map[..., 2] < -1e-6, (.40 - cam_z) / np.where(rays_map[..., 2] < -1e-6, rays_map[..., 2], -1.), np.inf)
        depth = np.where((t_floor > .25) & (t_floor < 10.), t_floor, 10.).astype(np.float32)

        report = inspect_aperture(ramp_frame, depth, k, transform)
        assert report is not None
        assert report['floor_z_m'] == pytest.approx(.40)
        assert report['width_m'] == pytest.approx(1.6)

    # Safety negative control: FOV-clipped short jamb bottom must NOT raise floor_z.
    clipped_frame = {
        'x': 2.2, 'y': 0., 'yaw': 0., 'width_m': 1.6,
        'frame_outline_3d': [
            [2.2, -.8, .85], [2.2, -.8, 2.00], [2.2, .8, 2.00], [2.2, .8, .85],
        ],
    }
    cam_tf = np.array([[0., 0., 1., 0.], [-1., 0., 0., 0.],
                       [0., -1., 0., 1.20], [0., 0., 0., 1.]])
    clipped_report = inspect_aperture(clipped_frame, np.full((240, 320), 6.), k, cam_tf)
    assert clipped_report['floor_z_m'] == 0.


def test_speckle_tolerance_is_opt_in_and_never_ignores_surface_obstacles():
    frame = {'x': 2., 'y': 0., 'yaw': 0., 'width_m': 1.8}
    k = np.array([[110., 0., 160.], [0., 110., 120.], [0., 0., 1.]])
    transform = np.array([[0., 0., 1., 0.], [-1., 0., 0., 0.],
                          [0., -1., 0., .95], [0., 0., 0., 1.]])
    speckled = np.full((240, 320), 5., dtype=np.float32)
    speckled[120, 160] = np.nan

    strict = inspect_aperture(frame, speckled, k, transform)
    assert strict['width_m'] < 1.8
    assert strict['column_reasons']['depth_missing'] >= 1

    tolerant = inspect_aperture(frame, speckled, k, transform, min_finite_neighbors=8)
    assert tolerant['width_m'] == pytest.approx(1.8)

    # Even with min_finite_neighbors=8, a single obstacle pixel in the 3x3 patch MUST veto!
    speckled_with_bar = speckled.copy()
    speckled_with_bar[120, 161] = 2.20
    blocked = inspect_aperture(frame, speckled_with_bar, k, transform, min_finite_neighbors=8)
    assert blocked['width_m'] < 1.8
    assert blocked['column_reasons']['surface'] + blocked['column_reasons']['occluded'] >= 1
    assert blocked['aperture_status'] == 'blocked_surface'
    assert blocked['blocking_ratio'] > 0.


def test_inspect_aperture_structured_real_sensor_metrics_and_statuses():
    from nara_aperture import portal_view_geometry

    k = np.array([[224., 0., 320.], [0., 224., 240.], [0., 0., 1.]])
    tf = np.array([[0., 0., 1., 0.], [-1., 0., 0., 0.],
                   [0., -1., 0., 1.2], [0., 0., 0., 1.]])

    # 1. Frontal close open doorway -> open_rgbd_clear
    frontal_frame = {'x': 2.0, 'y': 0.0, 'yaw': 0.0, 'width_m': 1.6}
    open_rep = inspect_aperture(frontal_frame, np.full((480, 640), 5.0), k, tf)
    assert open_rep['aperture_status'] == 'open_rgbd_clear'
    assert open_rep['frontal_suitable'] is True
    assert open_rep['clear_ratio'] == pytest.approx(1.0)
    assert open_rep['blocking_ratio'] == pytest.approx(0.0)
    assert open_rep['incidence_deg'] == pytest.approx(0.0, abs=.05)
    assert open_rep['range_m'] == pytest.approx(2.0, abs=.01)

    # 2. Frontal closed/recessed surface -> blocked_surface
    recessed_rep = inspect_aperture(frontal_frame, np.full((480, 640), 2.30), k, tf)
    assert recessed_rep['aperture_status'] == 'blocked_surface'
    assert recessed_rep['frontal_suitable'] is True
    assert recessed_rep['clear_ratio'] == pytest.approx(0.0)
    assert recessed_rep['blocking_ratio'] == pytest.approx(1.0)

    # 3. Frontal missing/NaN depth -> insufficient_depth
    missing_rep = inspect_aperture(frontal_frame, np.full((480, 640), np.nan), k, tf)
    assert missing_rep['aperture_status'] == 'insufficient_depth'
    assert missing_rep['frontal_suitable'] is True
    assert missing_rep['clear_ratio'] == pytest.approx(0.0)
    assert missing_rep['blocking_ratio'] == pytest.approx(0.0)

    # 4. Oblique (~68 deg) AND far frontal (5.0 m) open views -> oblique_or_far
    oblique_frame = {'x': 4.8, 'y': -2.0, 'yaw': np.pi / 2, 'width_m': 1.6}
    oblique_rep = inspect_aperture(oblique_frame, np.full((480, 640), 12.0), k, tf)
    assert oblique_rep['aperture_status'] == 'oblique_or_far'
    assert oblique_rep['frontal_suitable'] is False
    assert oblique_rep['incidence_deg'] == pytest.approx(67.38, abs=.1)
    assert oblique_rep['range_m'] == pytest.approx(5.2, abs=.02)
    assert oblique_rep['max_observable_width_m'] < 1.03

    far_frame = {'x': 5.0, 'y': 0.0, 'yaw': 0.0, 'width_m': 1.6}
    far_rep = inspect_aperture(far_frame, np.full((480, 640), 10.0), k, tf)
    assert far_rep['aperture_status'] == 'oblique_or_far'
    assert far_rep['frontal_suitable'] is False
    assert far_rep['range_m'] == pytest.approx(5.0, abs=.01)

    # 5. portal_view_geometry handles jamb_depth_measured candidates and fails closed on invalid input.
    cand_view = portal_view_geometry({'x': 4.8, 'y': -2.0, 'yaw': np.pi / 2, 'frame_span_m': 1.8}, tf, k)
    assert cand_view is not None and cand_view['needs_frontal_inspection'] is True
    assert portal_view_geometry({'x': float('nan'), 'y': 0., 'yaw': 0., 'width_m': 1.6}, tf, k) is None


def test_inspect_aperture_real_fixtures_report_clear_oblique_and_blocked_statuses():
    from nara_door_vision import detect_doors

    fixtures = Path(__file__).parent / 'fixtures'
    with np.load(fixtures / 'door_inner_jamb_rgbd.npz') as data:
        doors = detect_doors(data['rgb'], data['depth'], data['k'], data['transform'])
        assert len(doors) == 1
        rep = inspect_aperture(doors[0], data['depth'], data['k'], data['transform'])
        assert rep['aperture_status'] == 'open_rgbd_clear'
        assert rep['frontal_suitable'] is True
        assert rep['clear_ratio'] >= .95
        assert rep['blocking_ratio'] == 0.

    with np.load(fixtures / 'door_oblique_jamb_rgbd.npz') as data:
        doors = detect_doors(data['rgb'], data['depth'], data['k'], data['transform'])
        assert len(doors) == 2
        for door in doors:
            rep = inspect_aperture(door, data['depth'], data['k'], data['transform'])
            assert rep['aperture_status'] == 'oblique_or_far'
            assert rep['frontal_suitable'] is False
            assert rep['incidence_deg'] > 50.

    with np.load(fixtures / 'recessed_glass_with_visible_frame_rgbd.npz') as data:
        doors = detect_doors(data['rgb'], data['depth'], data['k'], data['transform'])
        assert len(doors) == 1
        rep = inspect_aperture(doors[0], data['depth'], data['k'], data['transform'])
        assert rep['aperture_status'] == 'blocked_surface'
        assert rep['frontal_suitable'] is True
        assert rep['blocking_ratio'] >= .90
        assert rep['clear_ratio'] == 0.
