import json
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import rclpy
from cv_bridge import CvBridge
from rclpy.parameter import Parameter
from rclpy.qos import ReliabilityPolicy
from sensor_msgs.msg import CameraInfo
from tf2_ros import LookupException

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/smartwheelchair/scripts'))
from nara_depth_filter import (
    SelfDepthFilter,
    build_depth_qos,
    mask_self_depth,
    resolve_base_frame,
)
from nara_mapping import project_pixels
from nara_safety import FOOTPRINT


def test_removes_only_registered_points_inside_the_configured_body_not_front_obstacles():
    depth=np.array([[.5,2.,np.nan],[.5,2.,np.inf]],np.float32)
    k=np.array([[100.,0,1.],[0,100.,0.],[0,0,1.]])
    tf=np.array([[0.,0,1,0],[-1.,0,0,0],[0,-1.,0,.7],[0,0,0,1.]])
    output,count=mask_self_depth(depth,k,tf)
    assert count==2 and np.isnan(output[:,0]).all()
    np.testing.assert_array_equal(output[:,1],depth[:,1])
    assert np.isnan(output[:,2]).all()
    assert depth[0,0]==.5,'Do not mutate the source camera packet'


def test_floor_and_points_outside_custom_body_are_preserved():
    depth=np.full((3,3),.5,np.float32);k=np.array([[100.,0,1],[0,100.,1],[0,0,1.]])
    tf=np.eye(4);tf[0,3]=2.
    output,count=mask_self_depth(depth,k,tf);assert count==0
    np.testing.assert_array_equal(output,depth)
    tf=np.diag([1.,-1.,-1.,1.]);tf[2,3]=.5
    assert mask_self_depth(depth,k,tf)[1]==0
    with pytest.raises(ValueError):mask_self_depth(depth,np.zeros((3,3)),tf)


def test_depth_outside_the_mapping_range_stays_unobserved():
    depth = np.array([[np.inf, -np.inf, 0., .09, .1, 8., 8.1, 70.]], np.float32)
    k = np.array([[100., 0., 0.], [0., 100., 0.], [0., 0., 1.]])
    tf = np.eye(4)
    tf[0, 3] = 2.

    output, count = mask_self_depth(depth, k, tf)

    assert count == 0
    assert np.isnan(output[0, [0, 1, 2, 3, 6, 7]]).all()
    np.testing.assert_array_equal(output[0, 4:6], depth[0, 4:6])
    assert np.isposinf(depth[0, 0]) and depth[0, 7] == 70.


def test_cached_rays_match_reference_projection_and_support_configurable_max_range():
    rng = np.random.default_rng(42)
    depth = rng.uniform(.2, 6., size=(60, 80)).astype(np.float32)
    depth[0, 0] = np.nan
    depth[0, 1] = np.inf
    depth[0, 2] = 12.5
    k = np.array([[140., 0., 40.], [0., 140., 30.], [0., 0., 1.]])
    pitch = .25
    r0 = np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])
    ry = np.array([[math.cos(pitch), 0., math.sin(pitch)], [0., 1., 0.], [-math.sin(pitch), 0., math.cos(pitch)]])
    tf = np.eye(4)
    tf[:3, :3] = ry @ r0
    tf[:3, 3] = [.15, -.04, 1.34]

    # Reference implementation using project_pixels directly.
    vv, uu = np.mgrid[:depth.shape[0], :depth.shape[1]]
    valid = np.isfinite(depth) & (depth >= .1) & (depth <= 8.)
    pts = project_pixels(uu[valid], vv[valid], depth[valid], k, tf)
    xmin, xmax, ymin, ymax = FOOTPRINT
    inside = ((pts[:, 0] >= xmin) & (pts[:, 0] <= xmax)
              & (pts[:, 1] >= ymin) & (pts[:, 1] <= ymax)
              & (pts[:, 2] >= .08) & (pts[:, 2] <= 1.4))
    ref = depth.copy()
    ref[~valid] = np.nan
    px = np.argwhere(valid)[inside]
    ref[px[:, 0], px[:, 1]] = np.nan

    out, count = mask_self_depth(depth, k, tf)
    assert count == len(px)
    np.testing.assert_allclose(out, ref, equal_nan=True)

    # Configurable max_range_m preserves 12.5 m far returns for doorway raytracing.
    far_out, _ = mask_self_depth(depth, k, tf, max_range_m=20.)
    assert far_out[0, 2] == pytest.approx(12.5)
    assert np.isnan(far_out[0, 1])

    with pytest.raises(ValueError):
        mask_self_depth(depth, k, tf, max_range_m=.05)


def test_negative_controls_tilted_elevated_mounts_never_mask_external_obstacles():
    xmin, xmax, ymin, ymax = FOOTPRINT
    # Standard 320x240 wide-angle camera (~77 deg H-FOV, ~2 mm/px quantization at 1 m).
    h, w = 240, 320
    k = np.array([[200., 0., 160.], [0., 200., 120.], [0., 0., 1.]])
    r0 = np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])

    for pitch, cam_z in ((.60, 1.60), (.25, 1.34)):
        ry = np.array([[math.cos(pitch), 0., math.sin(pitch)], [0., 1., 0.], [-math.sin(pitch), 0., math.cos(pitch)]])
        tf = np.eye(4)
        tf[:3, :3] = ry @ r0
        tf[:3, 3] = [-.30, 0., cam_z]
        inv_tf = np.linalg.inv(tf)

        # Place obstacles 1 cm outside FOOTPRINT/height boundaries and along an extended front arm.
        external_points = [
            [xmax + .01, 0., .75],
            [.85, ymax + .01, .75],
            [.85, ymin - .01, .75],
            [.85, 0., 1.41],
            [.85, 0., .07],
            [1.20, .10, .85],
        ]
        depth = np.full((h, w), np.nan, dtype=np.float32)
        placed_pixels = []
        for point in external_points:
            cam = (inv_tf @ np.array([*point, 1.]))[:3]
            if cam[2] <= .25:
                continue
            u = int(round(k[0, 0] * cam[0] / cam[2] + k[0, 2]))
            v = int(round(k[1, 1] * cam[1] / cam[2] + k[1, 2]))
            if 0 <= u < w and 0 <= v < h:
                # Confirm the exact quantized pixel lies outside the body volume.
                back = project_pixels(np.array([u]), np.array([v]), np.array([cam[2]]), k, tf)[0]
                inside = (xmin <= back[0] <= xmax and ymin <= back[1] <= ymax and .08 <= back[2] <= 1.4)
                assert not inside, f'Quantized control pixel {back} unexpectedly inside body'
                depth[v, u] = float(cam[2])
                placed_pixels.append((v, u, float(cam[2])))
        assert len(placed_pixels) >= 4, f'Expected >=4 external controls in FOV, got {len(placed_pixels)}'
        out, count = mask_self_depth(depth, k, tf)
        assert count == 0
        for v, u, z in placed_pixels:
            assert out[v, u] == pytest.approx(z, rel=1e-5)

        # Positive control: a point 1 cm inside the body footprint IS masked.
        inside_pt = [xmax - .01, 0., .75]
        cam = (inv_tf @ np.array([*inside_pt, 1.]))[:3]
        u = int(round(k[0, 0] * cam[0] / cam[2] + k[0, 2]))
        v = int(round(k[1, 1] * cam[1] / cam[2] + k[1, 2]))
        assert 0 <= u < w and 0 <= v < h
        depth_in = np.full((h, w), np.nan, dtype=np.float32)
        depth_in[v, u] = float(cam[2])
        out_in, count_in = mask_self_depth(depth_in, k, tf)
        assert count_in == 1
        assert np.isnan(out_in[v, u])


def test_resolve_base_frame_and_qos_reliability_options():
    assert resolve_base_frame('/') == 'robot_footprint'
    assert resolve_base_frame('') == 'robot_footprint'
    assert resolve_base_frame('/noblenara/alfa') == 'noblenara/alfa/robot_footprint'
    assert resolve_base_frame('/', '/custom_base') == 'custom_base'

    rel_qos, rel_name = build_depth_qos('reliable')
    assert rel_qos.reliability == ReliabilityPolicy.RELIABLE and rel_name == 'reliable'
    be_qos, be_name = build_depth_qos('best_effort')
    assert be_qos.reliability == ReliabilityPolicy.BEST_EFFORT and be_name == 'best_effort'
    sd_qos, sd_name = build_depth_qos('sensor_data')
    assert sd_qos.reliability == ReliabilityPolicy.BEST_EFFORT and sd_name == 'best_effort'
    with patch.dict('os.environ', {'NARA_RGBD_RELIABLE': '0'}):
        env_qos, env_name = build_depth_qos('')
        assert env_qos.reliability == ReliabilityPolicy.BEST_EFFORT and env_name == 'best_effort'
    with pytest.raises(ValueError):
        build_depth_qos('invalid_mode')


def _make_tf(tx=0., ty=0., tz=.7, q=(0., 0., 0., 1.)):
    return SimpleNamespace(
        transform=SimpleNamespace(
            translation=SimpleNamespace(x=tx, y=ty, z=tz),
            rotation=SimpleNamespace(x=q[0], y=q[1], z=q[2], w=q[3]),
        )
    )


def _make_camera_info(height=2, width=3):
    info = CameraInfo()
    info.height = height
    info.width = width
    info.k = [100., 0., 1., 0., 100., 0., 0., 0., 1.]
    return info


def test_self_depth_filter_ros_node_root_namespace_qos_encodings_and_diagnostics():
    bridge = CvBridge()
    initialized_here = False
    if not rclpy.ok():
        rclpy.init()
        initialized_here = True
    node = None
    try:
        # Root namespace '/' must produce 'robot_footprint' without leading slash, and accept BEST_EFFORT.
        with patch.dict('os.environ', {'NARA_RGBD_RELIABLE': '0'}):
            node = SelfDepthFilter()
        assert node.base == 'robot_footprint'
        assert not node.base.startswith('/')
        assert node.qos_reliability == 'best_effort'
        assert node.qos.reliability == ReliabilityPolicy.BEST_EFFORT

        node.output = Mock()
        node.status = Mock()
        node.tf = Mock()
        node.receive_info(_make_camera_info(2, 3))

        # 1. Non-optical frame ('camera_link') applies link->optical rotation and masks body in 32FC1.
        node.tf.lookup_transform.return_value = _make_tf(tx=0., ty=0., tz=.7)
        raw_32f = np.array([[.5, 2., np.nan], [.5, 2., np.inf]], dtype=np.float32)
        msg_32f = bridge.cv2_to_imgmsg(raw_32f, encoding='32FC1')
        msg_32f.header.frame_id = 'camera_link'
        node.receive(msg_32f)
        node.process()
        assert node.output.publish.call_count == 1
        out_img = bridge.imgmsg_to_cv2(node.output.publish.call_args.args[0], 'passthrough')
        assert np.isnan(out_img[:, 0]).all() and np.allclose(out_img[:, 1], 2.) and np.isnan(out_img[:, 2]).all()
        status_ok = json.loads(node.status.publish.call_args.args[0].data)
        assert status_ok['status'] == 'ok' and status_ok['masked_pixels'] == 2 and status_ok['base_frame'] == 'robot_footprint'

        # 2. 16UC1 depth in millimetres scales by 0.001 and masks identically.
        raw_16u = np.array([[500, 2000, 0], [500, 2000, 9000]], dtype=np.uint16)
        msg_16u = bridge.cv2_to_imgmsg(raw_16u, encoding='16UC1')
        msg_16u.header.frame_id = 'camera_link'
        node.receive(msg_16u)
        node.process()
        assert node.output.publish.call_count == 2
        out_16u = bridge.imgmsg_to_cv2(node.output.publish.call_args.args[0], 'passthrough')
        assert np.isnan(out_16u[:, 0]).all() and np.allclose(out_16u[:, 1], 2.) and np.isnan(out_16u[:, 2]).all()

        # 3. Unsupported encoding drops immediately without publishing raw fallback.
        bad_enc = bridge.cv2_to_imgmsg(np.zeros((2, 3, 3), dtype=np.uint8), encoding='rgb8')
        bad_enc.header.frame_id = 'camera_link'
        node.receive(bad_enc)
        node.process()
        assert node.output.publish.call_count == 2
        assert node.pending is None
        assert node.last_diagnostic['reason'] == 'unsupported_encoding'

        # 4. CameraInfo dimension mismatch drops immediately with diagnostic status.
        wrong_shape = bridge.cv2_to_imgmsg(np.ones((4, 4), dtype=np.float32), encoding='32FC1')
        wrong_shape.header.frame_id = 'camera_link'
        node.receive(wrong_shape)
        node.process()
        assert node.output.publish.call_count == 2
        assert node.pending is None
        assert node.last_diagnostic['reason'] == 'calibration_mismatch'

        # 5. TF failure withholds depth, retries within TTL, and reports tf_timeout on 0.7 s expiry.
        node.tf.lookup_transform.side_effect = LookupException('frame not ready')
        node.receive(msg_32f)
        node.process()
        assert node.output.publish.call_count == 2
        assert node.pending is not None
        assert node.last_diagnostic['status'] == 'waiting_tf'
        assert node.last_diagnostic['reason'] == 'tf_unavailable'
        assert node.stats['tf_retries'] == 1

        # Expire TTL (> 0.7 s): drops pending frame cleanly without publishing unfiltered depth.
        node.pending = (msg_32f, time.monotonic() - 1.0)
        node.process()
        assert node.output.publish.call_count == 2
        assert node.pending is None
        assert node.last_diagnostic['status'] == 'dropped'
        assert node.last_diagnostic['reason'] == 'tf_timeout'
        assert node.stats['dropped_ttl'] == 1
    finally:
        if node is not None:
            node.destroy_node()
        if initialized_here and rclpy.ok():
            rclpy.shutdown()
