#!/usr/bin/env python3
"""Withhold invalid ranges and returns inside the robot body from RGB-D SLAM.

Never clears the occupancy map or a region in front of the robot. Missing TF
or invalid calibration withholds filtered depth instead of publishing raw data.
"""
from functools import lru_cache
import json
import os
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import time
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image, CameraInfo
from std_msgs.msg import String
from cv_bridge import CvBridge, CvBridgeError
from tf2_ros import Buffer, TransformException, TransformListener
from nara_mapping import transform_matrix
from nara_safety import FOOTPRINT


@lru_cache(maxsize=8)
def _cached_unit_rays(height, width, fx, fy, cx, cy):
    """Precompute normalized camera rays in float32 keyed by shape and intrinsics."""
    u = ((np.arange(width, dtype=np.float32) - np.float32(cx)) / np.float32(fx))[None, :]
    v = ((np.arange(height, dtype=np.float32) - np.float32(cy)) / np.float32(fy))[:, None]
    rx = np.broadcast_to(u, (height, width)).copy()
    ry = np.broadcast_to(v, (height, width)).copy()
    return rx, ry


def resolve_base_frame(namespace, override=''):
    """Build a valid TF2 frame ID without illegal leading slashes under root namespace."""
    if override and str(override).strip():
        return str(override).strip().lstrip('/')
    ns = (namespace or '').strip('/')
    return f'{ns}/robot_footprint' if ns else 'robot_footprint'


def build_depth_qos(reliability=None, *, depth=2):
    """Build ROS 2 depth QoS supporting both RELIABLE (Gazebo) and BEST_EFFORT (ZED)."""
    if reliability is None or not str(reliability).strip():
        mode = 'reliable' if os.getenv('NARA_RGBD_RELIABLE', '1') == '1' else 'best_effort'
    else:
        mode = str(reliability).strip().lower()
    if mode == 'reliable':
        return QoSProfile(depth=depth, reliability=ReliabilityPolicy.RELIABLE), 'reliable'
    if mode in {'best_effort', 'sensor_data'}:
        return QoSProfile(depth=depth, reliability=ReliabilityPolicy.BEST_EFFORT), 'best_effort'
    raise ValueError(f'Unsupported qos_reliability: {reliability!r}')


def mask_self_depth(
    depth,
    k,
    optical_to_base,
    *,
    footprint=FOOTPRINT,
    height=(.08, 1.4),
    max_range_m=8.,
    min_range_m=.1,
):
    depth_arr = np.asarray(depth)
    k_arr = np.asarray(k, dtype=float)
    tf_arr = np.asarray(optical_to_base, dtype=float)
    if depth_arr.ndim != 2 or k_arr.shape != (3, 3) or tf_arr.shape != (4, 4):
        raise ValueError('Invalid depth calibration')
    if not np.isfinite(k_arr).all() or min(k_arr[0, 0], k_arr[1, 1]) <= 0 or not np.isfinite(tf_arr).all():
        raise ValueError('Invalid transform')
    if len(footprint) != 4 or len(height) != 2:
        raise ValueError('Invalid body bounds')
    xmin, xmax, ymin, ymax = map(float, footprint)
    low, high = map(float, height)
    min_r, max_r = float(min_range_m), float(max_range_m)
    if (not np.isfinite([xmin, xmax, ymin, ymax, low, high, min_r, max_r]).all()
            or xmin > xmax or ymin > ymax or low > high or min_r <= 0. or max_r <= min_r):
        raise ValueError('Invalid filter bounds')

    # Use the configured mapping range. Infinity is a camera sentinel, not a
    # range measurement. RTAB-Map treats NaN as invalid when converting to depth16.
    valid = np.isfinite(depth_arr) & (depth_arr >= min_r) & (depth_arr <= max_r)
    output = depth_arr.copy()
    output[~valid] = np.nan
    if not np.any(valid):
        return output, 0

    rx, ry = _cached_unit_rays(
        depth_arr.shape[0], depth_arr.shape[1],
        float(k_arr[0, 0]), float(k_arr[1, 1]),
        float(k_arr[0, 2]), float(k_arr[1, 2]),
    )
    z = np.asarray(depth_arr[valid], dtype=np.float32)
    rot = np.asarray(tf_arr[:3, :3], dtype=np.float32)
    trans = np.asarray(tf_arr[:3, 3], dtype=np.float32)
    px = rx[valid] * z
    py = ry[valid] * z
    wx = px * rot[0, 0] + py * rot[0, 1] + z * rot[0, 2] + trans[0]
    wy = px * rot[1, 0] + py * rot[1, 1] + z * rot[1, 2] + trans[1]
    wz = px * rot[2, 0] + py * rot[2, 1] + z * rot[2, 2] + trans[2]
    inside = (
        (wx >= xmin) & (wx <= xmax)
        & (wy >= ymin) & (wy <= ymax)
        & (wz >= low) & (wz <= high)
    )
    removed = int(np.count_nonzero(inside))
    if removed:
        mask_2d = np.zeros(depth_arr.shape, dtype=bool)
        mask_2d[valid] = inside
        output[mask_2d] = np.nan
    return output, removed


class SelfDepthFilter(Node):
    def __init__(self):
        super().__init__('self_depth_filter')
        self.declare_parameter('base_frame', '')
        self.declare_parameter('footprint', list(FOOTPRINT))
        self.declare_parameter('height_min_m', 0.08)
        self.declare_parameter('height_max_m', 1.4)
        self.declare_parameter('min_range_m', 0.1)
        self.declare_parameter('max_range_m', 8.0)
        self.declare_parameter('packet_ttl_s', 0.7)
        self.declare_parameter('optical_frame_override', '')
        self.declare_parameter('qos_reliability', '')

        self.bridge = CvBridge()
        self.info = None
        self.pending = None
        self._pending_tf_error = None
        self._warn_stamps = {}
        self.last_diagnostic = None
        self.stats = {'published': 0, 'tf_retries': 0, 'dropped_ttl': 0, 'dropped_error': 0}

        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.base = resolve_base_frame(
            self.get_namespace(),
            self.get_parameter('base_frame').value,
        )
        self.footprint = tuple(float(v) for v in self.get_parameter('footprint').value)
        self.height = (
            float(self.get_parameter('height_min_m').value),
            float(self.get_parameter('height_max_m').value),
        )
        self.min_range_m = float(self.get_parameter('min_range_m').value)
        self.max_range_m = float(self.get_parameter('max_range_m').value)
        self.packet_ttl_s = float(self.get_parameter('packet_ttl_s').value)
        self.optical_frame_override = str(self.get_parameter('optical_frame_override').value or '').strip().lstrip('/')

        qos, self.qos_reliability = build_depth_qos(self.get_parameter('qos_reliability').value, depth=2)
        self.qos = qos
        self.output = self.create_publisher(Image, 'camera_link/slam_depth', qos)
        self.status = self.create_publisher(String, 'camera_link/slam_depth_status', 1)
        self.create_subscription(CameraInfo, 'camera_link/camera_info', self.receive_info, qos)
        self.create_subscription(Image, 'camera_link/depth_image', self.receive, qos)
        self.create_timer(.05, self.process)

    def receive_info(self, msg):
        self.info = msg

    def receive(self, msg):
        self.pending = (msg, time.monotonic())
        self._pending_tf_error = None

    def _warn_throttled(self, reason, detail, *, interval_s=2.0):
        now = time.monotonic()
        if now - self._warn_stamps.get(reason, -interval_s) >= interval_s:
            self._warn_stamps[reason] = now
            self.get_logger().warning(f'SelfDepthFilter [{reason}]: {detail}')

    def _publish_status(self, payload):
        self.last_diagnostic = payload
        self.status.publish(String(data=json.dumps(payload, sort_keys=True)))

    def process(self):
        if self.pending is None or self.info is None:
            return
        msg, at = self.pending
        source_frame = self.optical_frame_override or (msg.header.frame_id or '').lstrip('/')
        if time.monotonic() - at > self.packet_ttl_s:
            reason = 'tf_timeout' if self._pending_tf_error else 'packet_ttl_expired'
            detail = self._pending_tf_error or f'Depth packet exceeded {self.packet_ttl_s:.2f}s TTL'
            self.pending = None
            self._pending_tf_error = None
            self.stats['dropped_ttl'] += 1
            self._warn_throttled(reason, detail)
            self._publish_status({
                'status': 'dropped',
                'reason': reason,
                'detail': str(detail)[:160],
                'base_frame': self.base,
                'source_frame': source_frame,
            })
            return
        if not source_frame:
            self.pending = None
            self.stats['dropped_error'] += 1
            detail = 'Depth image header.frame_id is empty'
            self._warn_throttled('missing_frame_id', detail)
            self._publish_status({
                'status': 'error',
                'reason': 'missing_frame_id',
                'detail': detail,
                'base_frame': self.base,
                'source_frame': '',
            })
            return
        try:
            tf = self.tf.lookup_transform(self.base, source_frame, Time.from_msg(msg.header.stamp))
        except TransformException as exc:
            # TF can arrive slightly after depth; retry only within the packet TTL.
            self.stats['tf_retries'] += 1
            self._pending_tf_error = str(exc)
            self._warn_throttled('tf_unavailable', f'{self.base} <- {source_frame}: {exc}')
            self._publish_status({
                'status': 'waiting_tf',
                'reason': 'tf_unavailable',
                'detail': str(exc)[:160],
                'base_frame': self.base,
                'source_frame': source_frame,
            })
            return

        try:
            matrix = transform_matrix(tf)
            if 'optical' not in source_frame:
                optical = np.eye(4)
                optical[:3, :3] = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]
                matrix = matrix @ optical
            depth = self.bridge.imgmsg_to_cv2(msg, 'passthrough').astype(np.float32)
            if msg.encoding == '16UC1':
                depth *= .001
            elif msg.encoding != '32FC1':
                raise ValueError(f'Unsupported depth encoding: {msg.encoding}')
            if (self.info.height, self.info.width) != depth.shape:
                raise ValueError(
                    f'Mismatched camera calibration: info=({self.info.height},{self.info.width}) depth={depth.shape}'
                )
            output, removed = mask_self_depth(
                depth,
                np.array(self.info.k, dtype=float).reshape(3, 3),
                matrix,
                footprint=self.footprint,
                height=self.height,
                max_range_m=self.max_range_m,
                min_range_m=self.min_range_m,
            )
            result = self.bridge.cv2_to_imgmsg(output, encoding='32FC1')
            result.header = msg.header
            self.output.publish(result)
            self.pending = None
            self._pending_tf_error = None
            self.stats['published'] += 1
            self._publish_status({
                'status': 'ok',
                'masked_pixels': removed,
                'base_frame': self.base,
                'source_frame': source_frame,
                'qos_reliability': self.qos_reliability,
            })
        except (ValueError, TypeError, RuntimeError, CvBridgeError) as exc:
            self.pending = None
            self._pending_tf_error = None
            self.stats['dropped_error'] += 1
            message = str(exc)
            if 'encoding' in message.lower():
                reason = 'unsupported_encoding'
            elif 'mismatched camera calibration' in message.lower():
                reason = 'calibration_mismatch'
            elif isinstance(exc, CvBridgeError):
                reason = 'bridge_error'
            else:
                reason = 'invalid_calibration'
            self._warn_throttled(reason, message)
            self._publish_status({
                'status': 'error',
                'reason': reason,
                'detail': message[:160],
                'base_frame': self.base,
                'source_frame': source_frame,
            })


if __name__ == '__main__':
    rclpy.init()
    node = SelfDepthFilter()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
