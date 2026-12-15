"""Independent final writer. Stale lease, odom, safe command or scans => zero."""
from contextlib import nullcontext
from pathlib import Path
import json
import math
import os
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'nara-sim/src/smartwheelchair/scripts'))
import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.clock import Clock, ClockType
from rclpy.executors import MultiThreadedExecutor, SingleThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.time import Time
from sensor_msgs.msg import JointState, LaserScan
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener

from core import fast_kernels as _fast_kernels
from core.assisted_traction import AssistedTraction
from core.manual_pull import ArmEnvelopeInterlock
from nara_safety import FOOTPRINT, limit_velocity, swept_collision


_VETO_DESCRIPTIONS = {
    'estop': 'Parada de emergência ativa',
    'estop_handshake_required': 'Reinício da ponte exige nova liberação explícita de controle',
    'gateway_watchdog': 'Lease do gateway expirado; movimento pausado',
    'gateway_watchdog_latched': 'Falha prolongada do lease do gateway; parada travada',
    'recovering_link': 'Aguardando estabilização do link de segurança',
    'command_watchdog': 'Comando seguro (/cmd_vel/safe) expirado',
    'raw_command_watchdog': 'Comando bruto (/cmd_vel/raw) expirado',
    'sensor_watchdog': 'Leitura de LiDAR ausente ou vencida',
    'odom_watchdog': 'Leitura de odometria (/odom) ausente, inválida ou vencida',
    'odom_tf_watchdog': 'Transformação dinâmica odom->base ausente ou vencida',
    'velocity_limit': 'Velocidade excedeu os limites operacionais assimétricos',
    'arm_feedback_stale': 'Retorno das juntas do braço assistivo vencido',
    'arm_deployed': 'Braço assistivo estendido bloqueia condução normal',
    'collision': 'Filtro geométrico vetou colisão prevista',
    'single_lidar_reverse_blocked': 'Ré bloqueada: LiDAR único 360° tem o cone traseiro ocluído pelo encosto',
    'rogue_cmd_vel_publisher': 'Publicador concorrente não autorizado detectado em /cmd_vel',
    'assistance_waiting': 'Assistência de porta aguardando confirmação ou consentimento',
    'assistance_complete': 'Trecho assistido concluído; aguardando soltura medida',
    'assistance_interrupted': 'Assistência de porta interrompida; aguardando soltura medida',
    'assistance_feedback_invalid': 'Telemetria de assistência inválida ou vencida',
}


_EMPTY_POINTS = np.empty((0, 2), dtype=np.float64)
_EMPTY_POINTS.setflags(write=False)


def _finite_num(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _get_lock(node):
    lock = getattr(node, 'lock', None)
    return lock if lock is not None else nullcontext()


def _get_final_pub_lock(node):
    lock = getattr(node, '_final_pub_lock', None)
    return lock if lock is not None else nullcontext()


def _to_points_array(pts):
    if isinstance(pts, np.ndarray):
        if pts.size == 0 and (pts.ndim == 1 or (pts.ndim == 2 and pts.shape[1] == 2)):
            return _EMPTY_POINTS
        if pts.ndim == 2 and pts.shape[1] == 2:
            return pts
        return None
    if pts is None or len(pts) == 0:
        return _EMPTY_POINTS
    arr = np.asarray(pts, dtype=np.float64)
    if arr.size == 0 and (arr.ndim == 1 or (arr.ndim == 2 and arr.shape[1] == 2)):
        return _EMPTY_POINTS
    if arr.ndim == 2 and arr.shape[1] == 2:
        return arr
    return None


def _merge_points(front, rear):
    try:
        a = _to_points_array(front)
        b = _to_points_array(rear)
    except (TypeError, ValueError):
        return np.array([[float('nan'), float('nan')]], dtype=np.float64)
    if a is None or b is None:
        return np.array([[float('nan'), float('nan')]], dtype=np.float64)
    if len(a) == 0:
        return b
    if len(b) == 0:
        return a
    return np.vstack((a, b))


def _log(node, level, message):
    get_logger = getattr(node, 'get_logger', None)
    if not callable(get_logger):
        return
    try:
        logger = get_logger()
        fn = getattr(logger, level, None)
        if callable(fn):
            fn(message)
    except Exception:
        pass


def _sanitize_twist(linear_x, angular_z):
    out = Twist()
    out.linear.x = float(linear_x)
    out.angular.z = float(angular_z)
    return out


def _ros_now_ns(node):
    hook = getattr(node, 'ros_clock_ns', None)
    if callable(hook):
        value = hook()
        return int(value) if isinstance(value, int) and not isinstance(value, bool) else None
    if isinstance(hook, int) and not isinstance(hook, bool):
        return hook
    get_clock = getattr(node, 'get_clock', None)
    if callable(get_clock):
        try:
            return int(get_clock().now().nanoseconds)
        except Exception:
            return None
    return None


def _extract_stamp_ns(msg):
    header = getattr(msg, 'header', None)
    stamp = getattr(header, 'stamp', None)
    if stamp is None:
        return None
    sec = getattr(stamp, 'sec', None)
    nanosec = getattr(stamp, 'nanosec', None)
    if (isinstance(sec, bool) or isinstance(nanosec, bool)
            or not isinstance(sec, int) or not isinstance(nanosec, int)
            or sec < 0 or not 0 <= nanosec < 1_000_000_000):
        return -1
    return sec * 1_000_000_000 + nanosec


def _clock_unready(node, now_ns):
    """Fail closed when a ROS clock or use_sim_time is active but not yet initialized (<= 0)."""
    if now_ns is not None and now_ns <= 0:
        return True
    if bool(getattr(node, 'use_sim_time', False)) and (now_ns is None or now_ns <= 0):
        return True
    return False


def _tf_geometry_valid(tf):
    """Validate finite translation and unit quaternion norm on a TransformStamped."""
    try:
        p = tf.transform.translation
        q = tf.transform.rotation
        if not all(_finite_num(v) for v in (p.x, p.y, p.z, q.x, q.y, q.z, q.w)):
            return False
        q_norm = math.sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w)
        return math.isfinite(q_norm) and abs(q_norm - 1.0) <= 0.05
    except AttributeError:
        return False


def _check_stamp(node, msg, channel, max_age_s):
    """Validate optional ROS header stamp freshness and strict monotonicity without mutating state.

    Returns (ok, stamp_ns). Commit the stamp with _commit_stamp() ONLY after
    the full message payload has passed validation so malformed/NaN payloads
    cannot poison monotonicity state.
    """
    stamp_ns = _extract_stamp_ns(msg)
    if stamp_ns == -1:
        return False, None
    now_ns = _ros_now_ns(node)
    if _clock_unready(node, now_ns):
        return False, None
    if now_ns is not None and now_ns > 0:
        if stamp_ns is None or stamp_ns <= 0:
            return False, None
        age_s = (now_ns - stamp_ns) / 1e9
        if not (0.0 <= age_s <= max_age_s):
            return False, None
    if stamp_ns is not None and stamp_ns > 0:
        stamps = getattr(node, 'source_stamps', None) or {}
        prev_ns = stamps.get(channel)
        if prev_ns is not None and stamp_ns <= prev_ns:
            return False, None
    return True, stamp_ns


def _commit_stamp(node, channel, stamp_ns):
    if stamp_ns is not None and stamp_ns > 0:
        stamps = getattr(node, 'source_stamps', None)
        if stamps is None:
            stamps = {}
            node.source_stamps = stamps
        stamps[channel] = stamp_ns


def _snapshot_stamp_is_fresh(node, stamp_ns, max_age_s, now_ns, *, require_if_clock=False):
    if _clock_unready(node, now_ns):
        return False
    if now_ns is None:
        return True
    if stamp_ns is None or stamp_ns <= 0:
        return not require_if_clock
    age_s = (now_ns - stamp_ns) / 1e9
    return 0.0 <= age_s <= max_age_s


def _stamp_is_fresh(node, channel, max_age_s, now_ns, *, require_if_clock=False):
    stamps = getattr(node, 'source_stamps', None) or {}
    return _snapshot_stamp_is_fresh(
        node, stamps.get(channel), max_age_s, now_ns, require_if_clock=require_if_clock
    )


def _odom_tf_is_fresh(node, max_age_s, now_ns=None):
    tf_buffer = getattr(node, 'tf', None)
    odom_frame = getattr(node, 'odom_frame', None)
    base_frame = getattr(node, 'base', None)
    if tf_buffer is None or not odom_frame or not base_frame:
        return False
    try:
        tf = tf_buffer.lookup_transform(odom_frame, base_frame, Time())
    except Exception:
        return False
    if not _tf_geometry_valid(tf):
        return False
    stamp_ns = _extract_stamp_ns(tf)
    if stamp_ns == -1:
        return False
    # Sample ROS clock AFTER lookup_transform when unlocked so concurrent 50 Hz /tf
    # updates never produce a negative (now_ns - stamp_ns) age.
    eff_now_ns = _ros_now_ns(node) if now_ns is None else now_ns
    if _clock_unready(node, eff_now_ns):
        return False
    if eff_now_ns is not None and eff_now_ns > 0:
        if stamp_ns is None or stamp_ns <= 0:
            return False
        age_s = (eff_now_ns - stamp_ns) / 1e9
        return 0.0 <= age_s <= max_age_s
    return True


def _throttled_log(node, level, attr_name, now, interval_s, message):
    should_log = False
    with _get_lock(node):
        last_at = getattr(node, attr_name, 0.0)
        if not _finite_num(last_at) or last_at <= 0.0 or now - last_at >= interval_s or now < last_at:
            setattr(node, attr_name, now)
            should_log = True
    if should_log:
        _log(node, level, message)


def _check_rogue_cmd_vel_publisher(node, now):
    get_pubs = getattr(node, 'get_publishers_info_by_topic', None)
    if not callable(get_pubs):
        return False
    with _get_lock(node):
        last_check = getattr(node, '_last_pub_check', 0.0)
        if _finite_num(last_check) and last_check > 0.0 and 0.0 <= now - last_check < 0.5:
            return bool(getattr(node, '_rogue_cmd_vel', False))
        topic = str(getattr(node, 'ns', '')) + '/cmd_vel'
    err = None
    rogue = True
    try:
        pubs = get_pubs(topic)
        rogue = len(pubs) > 1
    except Exception as exc:
        err = exc
        rogue = True
    should_log = False
    with _get_lock(node):
        # Fail closed on query error: never clear a prior rogue latch or return False on exception.
        node._rogue_cmd_vel = True if err is not None else bool(rogue)
        node._last_pub_check = now
        if err is not None:
            last_err = getattr(node, '_last_rogue_err_at', 0.0)
            if not _finite_num(last_err) or last_err <= 0.0 or now - last_err >= 5.0 or now < last_err:
                node._last_rogue_err_at = now
                should_log = True
        result = bool(node._rogue_cmd_vel)
    if should_log:
        _log(node, 'error', f'SafetyBridge failed to query publishers on {topic}; failing closed: {err}')
    return result


def _age_or_none(now, stamp):
    if stamp is None or not _finite_num(stamp) or stamp <= 0.0:
        return None
    return round(max(0.0, now - float(stamp)), 4)


def _sensor_ages(node, now, now_ns):
    scans = getattr(node, 'scans', {})
    arm = getattr(node, 'arm_interlock', None)
    ages = {
        'lease': _age_or_none(now, getattr(node, 'lease', 0.0)),
        'front_scan': _age_or_none(now, scans.get('front', 0.0)),
        'rear_scan': _age_or_none(now, scans.get('rear', 0.0)),
        'odom': _age_or_none(now, getattr(node, 'odom_time', 0.0)),
        'safe_cmd': _age_or_none(now, getattr(node, 'safe_time', 0.0)),
        'raw_cmd': _age_or_none(now, getattr(node, 'raw_time', 0.0)),
        'arm_interlock': _age_or_none(now, getattr(arm, 'at', None)) if arm is not None else None,
    }
    stamp_ages = {}
    if now_ns is not None and now_ns > 0:
        stamps = getattr(node, 'source_stamps', None) or {}
        for channel, stamp_ns in stamps.items():
            if isinstance(stamp_ns, int) and stamp_ns > 0:
                stamp_ages[channel] = round((now_ns - stamp_ns) / 1e9, 4)
    return ages, stamp_ages


def _record_veto(node, code, now, now_ns, *, assisted=False, req_vx=0.0, req_wz=0.0, pub_vx=0.0, pub_wz=0.0):
    ages, stamp_ages = _sensor_ages(node, now, now_ns)
    entry = {
        'code': str(code),
        'reason': _VETO_DESCRIPTIONS.get(code, str(code)),
        'epoch': int(getattr(node, 'epoch', -1)),
        'estop': bool(getattr(node, 'estop', True)),
        'assisted': bool(assisted),
        'requested_linear_x': round(float(req_vx), 4) if _finite_num(req_vx) else None,
        'requested_angular_z': round(float(req_wz), 4) if _finite_num(req_wz) else None,
        'published_linear_x': round(float(pub_vx), 4),
        'published_angular_z': round(float(pub_wz), 4),
        'sensor_ages_s': ages,
        'stamp_ages_s': stamp_ages,
        'monotonic_s': round(float(now), 6),
        'timestamp_s': round(time.time(), 6),
    }
    node.last_veto = entry
    return entry


# Reverse requests below this linear.x (m/s) are vetoed in single-LiDAR mode.
_SINGLE_LIDAR_REVERSE_EPS = -0.01
# Planar mount gate: |R_zz| >= 0.95 (~18 deg max tilt); R_zz <= -0.95 is an
# upside-down planar mount (e.g. GIPAR/noblenara hokuyo_joint rpy="0 3.14 3.14").
_MIN_PLANAR_ABS_RZZ = 0.95
_SINGLE_LIDAR_WHOLE_MIN_USABLE = 0.50
_SINGLE_LIDAR_FORWARD_MIN_USABLE = 0.70


def _env_flag(name, default='0'):
    return os.getenv(name, default).strip().lower() in {'1', 'true', 'yes', 'on'}


def _required_scan_sides(node, *, assisted, finite_cmd, req_vx, req_wz):
    """Scan sides whose freshness gates this tick.

    Default dual-LiDAR mode keeps the historical contract (rear scan required
    for assisted pulls, reverse or turning). Single 360° LiDAR mode only has a
    primary 'front' scan, so requiring 'rear' would latch sensor_watchdog
    forever; reverse motion is vetoed separately instead.
    """
    if bool(getattr(node, 'single_lidar_360', False)):
        return ('front',)
    if assisted or (finite_cmd and (req_vx < 0 or req_wz)):
        return ('front', 'rear')
    return ('front',)


def _all_scan_sides(node):
    return ('front',) if bool(getattr(node, 'single_lidar_360', False)) else ('front', 'rear')


def _planar_scan_tf(tf):
    """Extract (cos_yaw, sin_yaw, tx, ty, inverted_z) from a base<-sensor TF.

    Returns None when the sensor Z-axis is tilted beyond a horizontal plane
    (|R_zz| < 0.95). When R_zz < 0 the LiDAR is mounted upside-down (sensor +Y
    points right in a +X-forward mount), so callers must negate sensor ray
    angles before applying the planar yaw rotation.
    """
    q = tf.transform.rotation
    p = tf.transform.translation
    q_norm = math.sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w)
    if not math.isfinite(q_norm) or q_norm <= 0.0:
        return None
    qx, qy, qz, qw = q.x / q_norm, q.y / q_norm, q.z / q_norm, q.w / q_norm
    r_zz = 1.0 - 2.0 * (qx * qx + qy * qy)
    if not math.isfinite(r_zz) or abs(r_zz) < _MIN_PLANAR_ABS_RZZ:
        return None
    yaw = math.atan2(2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qy * qy + qz * qz))
    if not math.isfinite(yaw):
        return None
    return math.cos(yaw), math.sin(yaw), float(p.x), float(p.y), (r_zz < 0.0)


def _forward_sector_usable_ok(
    ranges,
    range_min,
    range_max,
    eff_angle_min,
    eff_angle_inc,
    cos_y,
    sin_y,
    *,
    close_cluster_min=3,
    min_ratio=_SINGLE_LIDAR_FORWARD_MIN_USABLE,
):
    """Require >= min_ratio usable rays in the unoccluded forward [-pi/2, +pi/2] body sector."""
    try:
        arr = np.asarray(ranges, dtype=np.float64)
    except (TypeError, ValueError):
        return False
    n = int(arr.size)
    if arr.ndim != 1 or n <= 0 or eff_angle_inc == 0.0:
        return False
    with np.errstate(over='ignore', invalid='ignore'):
        angles = eff_angle_min + np.arange(n, dtype=np.float64) * eff_angle_inc
        if not np.isfinite(angles).all():
            return False
        body_dx = np.cos(angles) * cos_y - np.sin(angles) * sin_y
        fwd_mask = body_dx >= -1e-12
        fwd_total = int(np.count_nonzero(fwd_mask))
        if fwd_total <= 0:
            return False
        is_finite = np.isfinite(arr)
        is_pos_inf = np.isposinf(arr)
        close_mask = is_finite & (arr > 0.0) & (arr < range_min)
        close_cluster = np.zeros(n, dtype=bool)
        if np.any(close_mask):
            padded = np.empty(n + 2, dtype=np.int8)
            padded[0] = 0
            padded[1:-1] = close_mask
            padded[-1] = 0
            diff = np.diff(padded)
            for s_idx, e_idx in zip(np.flatnonzero(diff == 1), np.flatnonzero(diff == -1)):
                if int(e_idx - s_idx) >= close_cluster_min:
                    close_cluster[s_idx:e_idx] = True
        usable = (is_finite & (arr >= range_min) & (arr <= range_max)) | is_pos_inf | close_cluster
    fwd_usable = int(np.count_nonzero(usable & fwd_mask))
    return (fwd_usable / fwd_total) >= min_ratio


def transform_xy(tf, points):
    q = tf.transform.rotation
    p = tf.transform.translation
    r_zz = 1.0 - 2.0 * (q.x * q.x + q.y * q.y)
    yaw = math.atan2(2.0 * (q.x * q.y + q.z * q.w), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
    c, s = math.cos(yaw), math.sin(yaw)
    rot = np.array([[c, s], [s, -c]]) if r_zz < 0.0 else np.array([[c, s], [-s, c]])
    return points @ rot + np.array([p.x, p.y])


class SafetyNavigationBridge(Node):
    def __init__(self, robot='alfa', *, assisted_traction=None, require_odom=None,
                 require_odom_tf=None, max_sensor_age_s=0.5, max_odom_age_s=0.5,
                 lease_hard_latch_s=None, use_sim_time=None, single_lidar_360=None):
        overrides = []
        if use_sim_time is None and 'NARA_USE_SIM_TIME' in os.environ:
            use_sim_time = os.environ['NARA_USE_SIM_TIME'].strip().lower() in {'1', 'true', 'yes'}
        if use_sim_time is not None:
            overrides.append(Parameter('use_sim_time', value=bool(use_sim_time)))
        super().__init__('nara_safety_bridge', parameter_overrides=overrides or None)
        self.use_sim_time = bool(use_sim_time) if use_sim_time is not None else False
        if assisted_traction is not None and not isinstance(assisted_traction, AssistedTraction):
            raise ValueError('A measured local assistance adapter is required')
        self.lock = threading.RLock()
        self._final_pub_lock = threading.Lock()
        self.assisted_traction = assisted_traction
        self.ns = f'/noblenara/{robot}'
        self.base = self.ns[1:] + '/robot_footprint'
        self.odom_frame = self.ns[1:] + '/odom'
        self.max_sensor_age_s = float(max_sensor_age_s)
        self.max_odom_age_s = float(max_odom_age_s)
        if lease_hard_latch_s is None:
            env_latch = os.getenv('NARA_SAFETY_LEASE_HARD_LATCH_S', '').strip()
            resolved_latch = 1.5
            if self.use_sim_time and env_latch:
                try:
                    val = float(env_latch)
                    if math.isfinite(val):
                        resolved_latch = max(0.5, min(10.0, val))
                except ValueError:
                    pass
            self.lease_hard_latch_s = resolved_latch
        else:
            self.lease_hard_latch_s = float(lease_hard_latch_s)
        self.odom_required = (
            os.getenv('NARA_SAFETY_REQUIRE_ODOM', '1') == '1'
            if require_odom is None else bool(require_odom)
        )
        self.odom_tf_required = (
            os.getenv('NARA_SAFETY_REQUIRE_ODOM_TF', '1') == '1'
            if require_odom_tf is None else bool(require_odom_tf)
        )
        # Opt-in single 360° 2D LiDAR (real wheelchair): only the primary scan
        # gates freshness and any reverse request is vetoed (rear cone occluded).
        self.single_lidar_360 = (
            _env_flag('NARA_SINGLE_LIDAR_360') if single_lidar_360 is None else bool(single_lidar_360)
        )
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.estop = True
        self.latch_reason = 'estop'
        self.lease = 0.0
        self.safe_time = 0.0
        self.raw_time = 0.0
        self.raw_zero = True
        self.motion_requested_since = None
        self.command = Twist()
        self.epoch = -1
        self.revoked_epoch = -1
        self.watchdog_paused = False
        self.watchdog_since = None
        self.healthy_since = None
        self.scans = {'front': 0.0, 'rear': 0.0}
        self.points = {'front': _EMPTY_POINTS, 'rear': _EMPTY_POINTS}
        self.odom_time = 0.0
        self.odom_stamp_ns = None
        self.odom_pose = None
        self.odom_twist = None
        self.source_stamps = {}
        self.last_veto = None
        self.last_tick_telemetry = {}
        self._last_pub_check = 0.0
        self._rogue_cmd_vel = False
        self._last_rogue_err_at = 0.0
        self._last_scan_warn_front_at = 0.0
        self._last_scan_warn_rear_at = 0.0
        self._last_joint_warn_at = 0.0
        self._last_tick_at = None
        self._last_logged_status = None
        self._last_jitter_log_at = 0.0
        self.arm_interlock = ArmEnvelopeInterlock(
            required=assisted_traction is not None or os.getenv('NARA_ASSISTANCE_ARM', '0') == '1'
        )
        # Split callback groups so high-rate scans/odom/cmd topics never starve
        # lease processing, the 30 Hz safety tick, or /tf updates.
        self.safety_callbacks = MutuallyExclusiveCallbackGroup()
        self.lease_callbacks = MutuallyExclusiveCallbackGroup()
        self.cmd_callbacks = MutuallyExclusiveCallbackGroup()
        self.odom_callbacks = MutuallyExclusiveCallbackGroup()
        self.lidar_callbacks = MutuallyExclusiveCallbackGroup()
        self.sensor_callbacks = self.lidar_callbacks
        self.create_subscription(
            JointState, self.ns + '/joint_states', self.on_joint_states, 10,
            callback_group=self.odom_callbacks,
        )
        self.create_subscription(
            Odometry, self.ns + '/odom', self.on_odom, 10,
            callback_group=self.odom_callbacks,
        )
        self.final = self.create_publisher(Twist, self.ns + '/cmd_vel', 1)
        self.status = self.create_publisher(String, self.ns + '/safety/status', 1)
        self.ack = self.create_publisher(String, self.ns + '/safety/ack', 1)
        self.create_subscription(
            Twist, self.ns + '/cmd_vel/safe', self.on_safe, 1,
            callback_group=self.cmd_callbacks,
        )
        self.create_subscription(
            Twist, self.ns + '/cmd_vel/raw', self.on_raw, 1,
            callback_group=self.cmd_callbacks,
        )
        self.create_subscription(
            String, self.ns + '/safety/lease', self.on_lease, 1,
            callback_group=self.lease_callbacks,
        )
        scan_sides = [('front', 'scan')] if self.single_lidar_360 else [('front', 'scan'), ('rear', 'scan_rear')]
        for side, topic in scan_sides:
            self.create_subscription(
                LaserScan, self.ns + '/' + topic,
                lambda msg, s=side: self.on_scan(msg, s), 1,
                callback_group=self.lidar_callbacks,
            )
        self.create_timer(
            1 / 30, self.tick,
            clock=Clock(clock_type=ClockType.STEADY_TIME),
            callback_group=self.safety_callbacks,
        )
        _log(
            self,
            'info',
            f'SafetyNavigationBridge initialized for {self.ns} '
            f'(use_sim_time={self.use_sim_time}, odom_required={self.odom_required}, '
            f'odom_tf_required={self.odom_tf_required}, single_lidar_360={self.single_lidar_360}, '
            f'max_sensor_age_s={self.max_sensor_age_s}, '
            f'max_odom_age_s={self.max_odom_age_s}, lease_hard_latch_s={self.lease_hard_latch_s})',
        )

    def veto_snapshot(self):
        """Return a thread-safe copy of the most recent veto provenance."""
        with _get_lock(self):
            veto = getattr(self, 'last_veto', None)
            if veto is None:
                return None
            return {
                **veto,
                'sensor_ages_s': dict(veto.get('sensor_ages_s', {})),
                'stamp_ages_s': dict(veto.get('stamp_ages_s', {})),
            }

    def on_joint_states(self, msg):
        with _get_lock(self):
            arm = getattr(self, 'arm_interlock', None)
            if arm is None:
                return
            try:
                names = list(msg.name)
                positions = list(msg.position)
            except (AttributeError, TypeError):
                return
            if len(names) != len(positions):
                if any(n in names for n in arm.names):
                    with getattr(arm, 'lock', None) or nullcontext():
                        if hasattr(arm, 'required'):
                            arm.required = True
                        if hasattr(arm, 'retracted'):
                            arm.retracted = False
                return
            values = dict(zip(names, positions))
            if not any(n in values for n in arm.names):
                return
            max_age = getattr(self, 'max_sensor_age_s', 0.5)
            ok, stamp_ns = _check_stamp(self, msg, 'joint_states', max_age)
            if not ok:
                return
            if not all(n in values and _finite_num(values[n]) for n in arm.names):
                with getattr(arm, 'lock', None) or nullcontext():
                    if hasattr(arm, 'required'):
                        arm.required = True
                    if hasattr(arm, 'retracted'):
                        arm.retracted = False
                return
            eff_stamp_ns = stamp_ns if stamp_ns and stamp_ns > 0 else None
            try:
                obs_ok = arm.observe(names, positions, stamp_ns=eff_stamp_ns)
            except Exception as exc:
                with getattr(arm, 'lock', None) or nullcontext():
                    if hasattr(arm, 'required'):
                        arm.required = True
                    if hasattr(arm, 'retracted'):
                        arm.retracted = False
                _throttled_log(
                    self, 'warn', '_last_joint_warn_at', time.monotonic(), 2.0,
                    f'SafetyBridge on_joint_states failed in arm.observe: {exc}',
                )
                return
            if obs_ok is False:
                return
            if eff_stamp_ns is not None:
                arm_last_ns = getattr(arm, 'last_stamp_ns', None)
                if isinstance(arm_last_ns, int) and not isinstance(arm_last_ns, bool) and arm_last_ns != eff_stamp_ns:
                    return
            _commit_stamp(self, 'joint_states', stamp_ns)

    def on_odom(self, msg):
        with _get_lock(self):
            max_odom_age = getattr(self, 'max_odom_age_s', 0.5)
            ok, stamp_ns = _check_stamp(self, msg, 'odom', max_odom_age)
            if not ok:
                return
            try:
                p = msg.pose.pose.position
                q = msg.pose.pose.orientation
                lin = msg.twist.twist.linear
                ang = msg.twist.twist.angular
                vals = (p.x, p.y, p.z, q.x, q.y, q.z, q.w,
                        lin.x, lin.y, lin.z, ang.x, ang.y, ang.z)
                if not all(_finite_num(v) for v in vals):
                    return
                q_norm = math.sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w)
                if not math.isfinite(q_norm) or abs(q_norm - 1.0) > 0.05:
                    return
                yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
                if not math.isfinite(yaw):
                    return
            except AttributeError:
                return
            _commit_stamp(self, 'odom', stamp_ns)
            self.odom_time = time.monotonic()
            self.odom_stamp_ns = stamp_ns if stamp_ns and stamp_ns > 0 else None
            self.odom_pose = (float(p.x), float(p.y), float(yaw))
            self.odom_twist = (float(lin.x), float(ang.z))

    def on_raw(self, msg):
        # Observe source freshness without forwarding it. A smoother's timer
        # must not manufacture fresh authority after its input disappears.
        with _get_lock(self):
            if self.estop or (getattr(self, 'assisted_traction', None) and self.assisted_traction.active):
                return
            if all(_finite_num(x) for x in (msg.linear.x, msg.angular.z)):
                now = time.monotonic()
                was_raw_zero = bool(getattr(self, 'raw_zero', False))
                is_zero = (msg.linear.x == 0.0 and msg.angular.z == 0.0)
                self.raw_time = now
                self.raw_zero = is_zero
                if is_zero:
                    cmd_was_nonzero = bool(self.command.linear.x or self.command.angular.z)
                    self.command = Twist()
                    self.motion_requested_since = None
                    if cmd_was_nonzero:
                        self.safe_time = 0.0
                else:
                    if was_raw_zero or getattr(self, 'motion_requested_since', None) is None:
                        self.motion_requested_since = now

    def on_safe(self, msg):
        with _get_lock(self):
            if self.estop or (getattr(self, 'assisted_traction', None) and self.assisted_traction.active):
                self.command = Twist()
                self.safe_time = 0.0
                return
            if not all(_finite_num(x) for x in (msg.linear.x, msg.angular.z)):
                return
            if getattr(self, 'raw_zero', False) and (msg.linear.x or msg.angular.z):
                return
            self.command = _sanitize_twist(msg.linear.x, msg.angular.z)
            self.safe_time = time.monotonic()

    def on_lease(self, msg):
        try:
            data = json.loads(msg.data)
            epoch = int(data['epoch'])
            enabled = data['enabled'] is True
        except (ValueError, KeyError, TypeError):
            return
        with _get_lock(self):
            if epoch < self.epoch:
                return
            now = time.monotonic()
            now_ns = _ros_now_ns(self)
            self.epoch = epoch
            if not enabled:
                if getattr(self, 'assisted_traction', None):
                    self.assisted_traction.interrupt('estop')
                self.latch_reason = 'estop'
                self.watchdog_paused = False
                self.watchdog_since = None
                self.healthy_since = None
                self.estop = True
                self.revoked_epoch = max(self.revoked_epoch, epoch)
                self.command = Twist()
                self.safe_time = 0.0
                self.raw_time = 0.0
                self.raw_zero = True
                self.motion_requested_since = None
                _record_veto(self, 'estop', now, now_ns,
                             assisted=bool(getattr(self, 'assisted_traction', None) and self.assisted_traction.active))
                with _get_final_pub_lock(self):
                    self.final.publish(Twist())
            elif self.estop:
                if self.revoked_epoch < 0:
                    # Cold-started bridge observed enabled=True without a prior
                    # revocation/release handshake; require a strictly newer epoch.
                    self.revoked_epoch = epoch
                    self.latch_reason = 'estop_handshake_required'
                    _record_veto(self, self.latch_reason, now, now_ns)
                elif epoch > self.revoked_epoch:
                    self.estop = False
                    self.latch_reason = 'estop'
                    self.safe_time = 0.0
                    self.motion_requested_since = None
            if enabled and not self.estop and not getattr(self, 'watchdog_paused', False):
                # Clear stale watchdog window only when not mid-recovery; while
                # watchdog_paused is active, watchdog_since stays anchored until
                # 0.5 s of continuous healthy ticks completes recovering_link,
                # ensuring flapping lease outages >= 1.5 s still hard-latch.
                self.watchdog_since = None
            self.lease = now

    def on_scan(self, msg, side):
        if side not in ('front', 'rear'):
            return
        try:
            with _get_lock(self):
                max_age = getattr(self, 'max_sensor_age_s', 0.5)
                now_ns = _ros_now_ns(self)
                ok, stamp_ns = _check_stamp(self, msg, f'scan_{side}', max_age)
                if not ok:
                    return
            tf = self.tf.lookup_transform(self.base, msg.header.frame_id, Time())
            if not _tf_geometry_valid(tf):
                return
            tf_stamp_ns = _extract_stamp_ns(tf)
            tf_now_ns = _ros_now_ns(self)
            if tf_stamp_ns == -1 or _clock_unready(self, tf_now_ns):
                return
            if tf_stamp_ns is not None and tf_stamp_ns > 0 and tf_now_ns is not None and tf_now_ns > 0:
                tf_age_s = (tf_now_ns - tf_stamp_ns) / 1e9
                if not (0.0 <= tf_age_s <= max_age):
                    return
            planar_tf = _planar_scan_tf(tf)
            if planar_tf is None:
                return
            c, s, tx, ty, inverted_z = planar_tf
            if not all(_finite_num(v) for v in (msg.range_min, msg.range_max, msg.angle_min, msg.angle_increment)):
                return
            eff_angle_min = -float(msg.angle_min) if inverted_z else float(msg.angle_min)
            eff_angle_inc = -float(msg.angle_increment) if inverted_z else float(msg.angle_increment)
            single_lidar = bool(getattr(self, 'single_lidar_360', False))
            min_usable_ratio = _SINGLE_LIDAR_WHOLE_MIN_USABLE if single_lidar else 0.8
            res = _fast_kernels.filter_lidar_scan(
                msg.ranges,
                msg.range_min,
                msg.range_max,
                eff_angle_min,
                eff_angle_inc,
                cos_y=c,
                sin_y=s,
                tx=tx,
                ty=ty,
                max_keep_range=6.0,
                footprint=FOOTPRINT,
                min_usable_ratio=min_usable_ratio,
                close_cluster_min=3,
            )
            if not res.ok:
                return
            if single_lidar and not _forward_sector_usable_ok(
                msg.ranges,
                msg.range_min,
                msg.range_max,
                eff_angle_min,
                eff_angle_inc,
                c,
                s,
                close_cluster_min=3,
                min_ratio=_SINGLE_LIDAR_FORWARD_MIN_USABLE,
            ):
                return
            if res.points_xy.shape[0] > 0:
                filtered = np.ascontiguousarray(res.points_xy, dtype=np.float64)
                filtered.setflags(write=False)
            else:
                filtered = _EMPTY_POINTS
            with _get_lock(self):
                # Re-verify monotonicity under lock before committing.
                ok_commit, _ = _check_stamp(self, msg, f'scan_{side}', max_age)
                if not ok_commit:
                    return
                _commit_stamp(self, f'scan_{side}', stamp_ns)
                self.points[side] = filtered
                self.scans[side] = time.monotonic()
        except Exception as exc:
            # Preserve prior safe scan state without refreshing scan timestamps or source_stamps.
            _throttled_log(
                self,
                'warn',
                f'_last_scan_warn_{side}_at',
                time.monotonic(),
                2.0,
                f'SafetyBridge on_scan({side}) error; preserving prior state: {exc}',
            )

    def tick(self):
        need_collision_check = False
        pts_front = _EMPTY_POINTS
        pts_rear = _EMPTY_POINTS
        snap_epoch = -1

        with _get_lock(self):
            adapter = getattr(self, 'assisted_traction', None)
            assisted = bool(adapter and adapter.active)
            snap_epoch = self.epoch

        assistance_reason = 'ready'
        assisted_speed = 0.0
        if assisted:
            try:
                assisted_speed, assistance_reason = adapter.request(snap_epoch)
            except Exception:
                assisted_speed, assistance_reason = 0.0, 'assistance_feedback_invalid'

        # Check rogue publishers and odom TF AFTER unlocked adapter.request()
        # so slow measurement reads cannot mask stale TF/leases.
        rogue_pub = _check_rogue_cmd_vel_publisher(self, time.monotonic())
        odom_tf_required = bool(getattr(self, 'odom_tf_required', False))
        max_odom_age = getattr(self, 'max_odom_age_s', 0.5)
        odom_tf_stale = odom_tf_required and not _odom_tf_is_fresh(self, max_odom_age)

        with _get_lock(self):
            now = time.monotonic()
            now_ns = _ros_now_ns(self)
            max_sensor_age = getattr(self, 'max_sensor_age_s', 0.5)
            max_odom_age = getattr(self, 'max_odom_age_s', 0.5)
            cmd = self.command
            current_adapter = getattr(self, 'assisted_traction', None)
            if assisted:
                if (self.estop or self.epoch != snap_epoch
                        or current_adapter is not adapter
                        or not (adapter and adapter.active)):
                    assisted_speed = 0.0
                    if self.estop:
                        assistance_reason = getattr(self, 'latch_reason', 'estop')
                    else:
                        if self.epoch != snap_epoch and current_adapter is adapter and adapter.active:
                            adapter.interrupt('epoch_changed')
                        assistance_reason = 'assistance_interrupted'
                cmd = _sanitize_twist(assisted_speed, 0.0)
                # Never queue teleoperation/Nav2 commands behind a grasp. Release
                # needs measured confirmation and a NEW normal command afterwards.
                self.command = Twist()
                self.safe_time = 0.0
                self.raw_time = 0.0
                self.raw_zero = True
                self.motion_requested_since = None
            elif current_adapter is not None and current_adapter.active:
                assisted = True
                adapter = current_adapter
                assistance_reason = 'assistance_waiting'
                cmd = Twist()
                self.command = Twist()
                self.safe_time = 0.0
                self.raw_time = 0.0
                self.raw_zero = True
                self.motion_requested_since = None
            req_vx = cmd.linear.x
            req_wz = cmd.angular.z
            finite_cmd = _finite_num(req_vx) and _finite_num(req_wz)
            cmd_nonzero = finite_cmd and (req_vx != 0.0 or req_wz != 0.0)
            raw_zero = bool(getattr(self, 'raw_zero', False))
            single_lidar = bool(getattr(self, 'single_lidar_360', False))
            required = _required_scan_sides(
                self, assisted=assisted, finite_cmd=finite_cmd, req_vx=req_vx, req_wz=req_wz,
            )
            odom_required = bool(getattr(self, 'odom_required', False))
            odom_time = getattr(self, 'odom_time', 0.0)
            odom_stale = odom_required and (
                odom_time <= 0.0
                or not (0.0 <= now - odom_time <= max_odom_age)
                or not _stamp_is_fresh(self, 'odom', max_odom_age, now_ns, require_if_clock=True)
            )
            scans_stale = any(
                self.scans[k] <= 0.0
                or not (0.0 <= now - self.scans[k] <= max_sensor_age)
                or not _stamp_is_fresh(self, f'scan_{k}', max_sensor_age, now_ns, require_if_clock=True)
                for k in required
            )
            arm_interlock = getattr(self, 'arm_interlock', None)
            arm_reason = arm_interlock.reason() if arm_interlock is not None else None
            reason = 'ready'

            # Hardware, authorization, sensor, odometry, TF, and arm invariants FIRST.
            if rogue_pub:
                reason = 'rogue_cmd_vel_publisher'
            elif self.estop:
                reason = getattr(self, 'latch_reason', 'estop')
            elif now - self.lease > .3:
                # A brief transport outage pauses the authorized mission; a
                # sustained outage hard-latches e-stop and revokes the epoch.
                reason = 'gateway_watchdog'
                self.watchdog_paused = True
                self.healthy_since = None
                self.command = Twist()
                self.safe_time = 0.0
                self.motion_requested_since = None
                if getattr(self, 'watchdog_since', None) is None:
                    self.watchdog_since = now
                hard_latch_s = getattr(self, 'lease_hard_latch_s', 1.5)
                if hard_latch_s is not None and now - self.watchdog_since >= hard_latch_s:
                    self.estop = True
                    self.latch_reason = 'gateway_watchdog_latched'
                    self.revoked_epoch = max(self.revoked_epoch, self.epoch)
                    reason = self.latch_reason
            elif scans_stale:
                reason = 'sensor_watchdog'
            elif odom_stale:
                reason = 'odom_watchdog'
            elif odom_tf_stale:
                reason = 'odom_tf_watchdog'
            elif not finite_cmd:
                reason = 'velocity_limit'
            elif single_lidar and req_vx < _SINGLE_LIDAR_REVERSE_EPS:
                # Fail closed: the backrest occludes the rear cone of a single
                # 2D LiDAR, so reverse can never be collision-checked.
                reason = 'single_lidar_reverse_blocked'
            elif arm_reason and not (assisted and arm_reason == 'arm_deployed'):
                reason = arm_reason
            elif assisted:
                if req_vx < -.26 or req_vx > .36 or abs(req_wz) > .51:
                    reason = 'velocity_limit'
                elif cmd_nonzero:
                    need_collision_check = True
                    pts_front = self.points['front']
                    pts_rear = self.points['rear']
                    snap_epoch = self.epoch
            elif cmd_nonzero:
                if now - self.safe_time > .25:
                    reason = 'command_watchdog'
                    self.command = Twist()
                elif now - self.raw_time > .25:
                    reason = 'raw_command_watchdog'
                    self.command = Twist()
                    self.safe_time = 0.0
                elif req_vx < -.26 or req_vx > .36 or abs(req_wz) > .51:
                    reason = 'velocity_limit'
                else:
                    need_collision_check = True
                    pts_front = self.points['front']
                    pts_rear = self.points['rear']
                    snap_epoch = self.epoch
            elif not raw_zero:
                motion_req_since = getattr(self, 'motion_requested_since', None)
                in_transit_grace = (
                    motion_req_since is not None
                    and _finite_num(motion_req_since)
                    and 0.0 <= now - motion_req_since <= .25
                )
                if now - self.raw_time > .25:
                    reason = 'raw_command_watchdog'
                    self.command = Twist()
                    self.safe_time = 0.0
                elif now - self.safe_time <= .25:
                    reason = 'ready'
                elif in_transit_grace:
                    reason = 'idle'
                else:
                    reason = 'command_watchdog'
            else:
                reason = 'idle'

        if need_collision_check:
            linear, angular, decision = limit_velocity(
                _merge_points(pts_front, pts_rear), req_vx, req_wz
            )
            rogue_pub = _check_rogue_cmd_vel_publisher(self, time.monotonic())
            odom_tf_stale = odom_tf_required and not _odom_tf_is_fresh(self, max_odom_age)
        else:
            linear, angular, decision = req_vx, req_wz, 'clear'

        with _get_lock(self):
            if need_collision_check:
                now = time.monotonic()
                now_ns = _ros_now_ns(self)
                current_adapter = getattr(self, 'assisted_traction', None)
                odom_time = getattr(self, 'odom_time', 0.0)
                odom_stale = odom_required and (
                    odom_time <= 0.0
                    or not (0.0 <= now - odom_time <= max_odom_age)
                    or not _stamp_is_fresh(self, 'odom', max_odom_age, now_ns, require_if_clock=True)
                )
                scans_stale = any(
                    self.scans[k] <= 0.0
                    or not (0.0 <= now - self.scans[k] <= max_sensor_age)
                    or not _stamp_is_fresh(self, f'scan_{k}', max_sensor_age, now_ns, require_if_clock=True)
                    for k in required
                )
                arm_interlock = getattr(self, 'arm_interlock', None)
                arm_reason = arm_interlock.reason() if arm_interlock is not None else None
                if rogue_pub:
                    reason = 'rogue_cmd_vel_publisher'
                    cmd = Twist()
                elif self.estop:
                    reason = getattr(self, 'latch_reason', 'estop')
                    cmd = Twist()
                elif self.epoch != snap_epoch:
                    if assisted:
                        if current_adapter is adapter and adapter is not None and adapter.active:
                            adapter.interrupt('epoch_changed')
                        reason = 'assistance_interrupted'
                    else:
                        reason = 'idle'
                    cmd = Twist()
                elif assisted and (current_adapter is not adapter or not (adapter and adapter.active)):
                    reason = 'assistance_interrupted'
                    cmd = Twist()
                elif not assisted and current_adapter is not None and current_adapter.active:
                    reason = 'assistance_waiting'
                    cmd = Twist()
                elif not assisted and getattr(self, 'raw_zero', False):
                    reason = 'idle'
                    cmd = Twist()
                elif now - self.lease > .3:
                    reason = 'gateway_watchdog'
                    self.watchdog_paused = True
                    self.healthy_since = None
                    self.command = Twist()
                    self.safe_time = 0.0
                    self.motion_requested_since = None
                    if getattr(self, 'watchdog_since', None) is None:
                        self.watchdog_since = now
                    hard_latch_s = getattr(self, 'lease_hard_latch_s', 1.5)
                    if hard_latch_s is not None and now - self.watchdog_since >= hard_latch_s:
                        self.estop = True
                        self.latch_reason = 'gateway_watchdog_latched'
                        self.revoked_epoch = max(self.revoked_epoch, self.epoch)
                        reason = self.latch_reason
                    cmd = Twist()
                elif scans_stale:
                    reason = 'sensor_watchdog'
                    cmd = Twist()
                elif odom_stale:
                    reason = 'odom_watchdog'
                    cmd = Twist()
                elif odom_tf_stale:
                    reason = 'odom_tf_watchdog'
                    cmd = Twist()
                elif arm_reason and not (assisted and arm_reason == 'arm_deployed'):
                    reason = arm_reason
                    cmd = Twist()
                elif not assisted and now - self.safe_time > .25:
                    reason = 'command_watchdog'
                    self.command = Twist()
                    cmd = Twist()
                elif not assisted and now - self.raw_time > .25:
                    reason = 'raw_command_watchdog'
                    self.command = Twist()
                    self.safe_time = 0.0
                    cmd = Twist()
                elif single_lidar and _finite_num(req_vx) and req_vx < _SINGLE_LIDAR_REVERSE_EPS:
                    reason = 'single_lidar_reverse_blocked'
                    cmd = Twist()
                elif decision == 'blocked':
                    reason = 'collision'
                    cmd = Twist()
                elif decision in {'clear', 'slow_reverse', 'slow_motion'}:
                    cmd = _sanitize_twist(linear, angular)

            if reason == 'ready' and assistance_reason != 'ready':
                reason = assistance_reason

            if getattr(self, 'watchdog_paused', False) and reason not in {'gateway_watchdog', 'gateway_watchdog_latched'}:
                all_scans_stale = any(
                    self.scans[k] <= 0.0
                    or not (0.0 <= now - self.scans[k] <= max_sensor_age)
                    or not _stamp_is_fresh(self, f'scan_{k}', max_sensor_age, now_ns, require_if_clock=True)
                    for k in _all_scan_sides(self)
                )
                # gateway_watchdog itself clears safe_time=0 on entry; do not let
                # the resulting command_watchdog/raw_command_watchdog deadlock
                # recovering_link while lease, scans, odom, TF, and arm are healthy.
                if reason not in {'ready', 'idle', 'command_watchdog', 'raw_command_watchdog'} or all_scans_stale or odom_stale or odom_tf_stale:
                    self.healthy_since = None
                    if reason in {'ready', 'idle', 'command_watchdog', 'raw_command_watchdog'}:
                        reason = 'odom_watchdog' if odom_stale else ('odom_tf_watchdog' if odom_tf_stale else 'sensor_watchdog')
                else:
                    if self.healthy_since is None:
                        self.healthy_since = now
                    if now - self.healthy_since < .5:
                        reason = 'recovering_link'
                    else:
                        self.watchdog_paused = False
                        self.watchdog_since = None
                        self.healthy_since = None

            if (assisted and adapter is not None
                    and adapter is getattr(self, 'assisted_traction', None)
                    and reason not in {'ready', 'assistance_waiting', 'assistance_complete', 'assistance_interrupted'}):
                # A transient final-writer veto consumes this authorization. Fresh
                # scans/lease cannot silently resume a pull after the fault clears.
                adapter.interrupt(reason)

            published = _sanitize_twist(cmd.linear.x, cmd.angular.z) if reason == 'ready' else Twist()
            ages, stamp_ages = _sensor_ages(self, now, now_ns)
            prev_tick = getattr(self, '_last_tick_at', None)
            tick_dt_s = round(max(0.0, now - prev_tick), 4) if _finite_num(prev_tick) else None
            self._last_tick_at = now
            if reason not in {'ready', 'idle'}:
                _record_veto(
                    self, reason, now, now_ns, assisted=assisted,
                    req_vx=req_vx, req_wz=req_wz,
                    pub_vx=published.linear.x, pub_wz=published.angular.z,
                )
            pub_epoch = int(self.epoch)
            pub_enabled = not self.estop
            self.last_tick_telemetry = {
                'status': reason,
                'epoch': pub_epoch,
                'enabled': pub_enabled,
                'assisted': assisted,
                'sensor_ages_s': ages,
                'stamp_ages_s': stamp_ages,
                'monotonic_s': round(now, 6),
                'last_tick_dt_s': tick_dt_s,
            }
            last_veto = getattr(self, 'last_veto', None)
            last_veto_summary = (
                {
                    'code': last_veto['code'],
                    'reason': last_veto['reason'],
                    'timestamp_s': last_veto['timestamp_s'],
                }
                if last_veto is not None else None
            )
            prev_logged_status = getattr(self, '_last_logged_status', None)
            if reason != prev_logged_status:
                self._last_logged_status = reason
            log_jitter = (
                tick_dt_s is not None
                and tick_dt_s > 0.08
                and (now - getattr(self, '_last_jitter_log_at', 0.0) >= 2.0)
            )
            if log_jitter:
                self._last_jitter_log_at = now

        late_state_sync = False
        late_epoch_changed = False
        with _get_final_pub_lock(self):
            pub_adapter = getattr(self, 'assisted_traction', None)
            cur_epoch = int(self.epoch)
            assisted_invalidated = assisted and (pub_adapter is not adapter or not (adapter and adapter.active))
            assistance_emerged = (not assisted) and (pub_adapter is not None and pub_adapter.active)
            if (self.estop or cur_epoch != pub_epoch or assisted_invalidated
                    or assistance_emerged or (not assisted and getattr(self, 'raw_zero', False))):
                published = Twist()
                if self.estop:
                    new_reason = getattr(self, 'latch_reason', 'estop')
                    if reason != new_reason or pub_enabled or pub_epoch != cur_epoch:
                        late_state_sync = True
                    reason = new_reason
                    pub_enabled = False
                    pub_epoch = cur_epoch
                elif cur_epoch != pub_epoch:
                    late_epoch_changed = True
                    late_state_sync = True
                    pub_epoch = cur_epoch
                    pub_enabled = not self.estop
                    reason = 'assistance_interrupted' if assisted else 'idle'
                elif assisted_invalidated:
                    if reason != 'assistance_interrupted':
                        late_state_sync = True
                    reason = 'assistance_interrupted'
                elif assistance_emerged:
                    if reason != 'assistance_waiting':
                        late_state_sync = True
                    reason = 'assistance_waiting'
                elif not assisted and getattr(self, 'raw_zero', False) and reason == 'ready':
                    reason = 'idle'
                    late_state_sync = True
            elif reason == 'ready':
                # Snapshot monotonic & ROS stamps + TF FIRST (without self.lock), then sample
                # pub_now / pub_now_ns AFTER so concurrent 50 Hz odom / 20 Hz scan / TF callbacks
                # never produce a negative (pub_now - stamp) age.
                snap_lease = getattr(self, 'lease', 0.0)
                snap_safe_time = getattr(self, 'safe_time', 0.0)
                snap_raw_time = getattr(self, 'raw_time', 0.0)
                snap_odom_time = getattr(self, 'odom_time', 0.0)
                snap_scans = {k: self.scans[k] for k in required}
                stamps_dict = getattr(self, 'source_stamps', None) or {}
                snap_odom_stamp_ns = stamps_dict.get('odom')
                snap_scan_stamps_ns = {k: stamps_dict.get(f'scan_{k}') for k in required}
                pub_tf_stale = odom_tf_required and not _odom_tf_is_fresh(self, max_odom_age)
                pub_arm = getattr(self, 'arm_interlock', None)
                pub_arm_reason = pub_arm.reason() if pub_arm is not None else None
                pub_rogue = bool(getattr(self, '_rogue_cmd_vel', False))
                pub_now = time.monotonic()
                pub_now_ns = _ros_now_ns(self)
                pub_odom_stale = odom_required and (
                    snap_odom_time <= 0.0
                    or not (0.0 <= pub_now - snap_odom_time <= max_odom_age)
                    or not _snapshot_stamp_is_fresh(
                        self, snap_odom_stamp_ns, max_odom_age, pub_now_ns, require_if_clock=True
                    )
                )
                pub_scans_stale = any(
                    snap_scans[k] <= 0.0
                    or not (0.0 <= pub_now - snap_scans[k] <= max_sensor_age)
                    or not _snapshot_stamp_is_fresh(
                        self, snap_scan_stamps_ns[k], max_sensor_age, pub_now_ns, require_if_clock=True
                    )
                    for k in required
                )
                if pub_rogue:
                    reason = 'rogue_cmd_vel_publisher'
                elif pub_now - snap_lease > .3:
                    reason = 'gateway_watchdog'
                elif pub_scans_stale:
                    reason = 'sensor_watchdog'
                elif pub_odom_stale:
                    reason = 'odom_watchdog'
                elif pub_tf_stale:
                    reason = 'odom_tf_watchdog'
                elif pub_arm_reason and not (assisted and pub_arm_reason == 'arm_deployed'):
                    reason = pub_arm_reason
                elif not assisted and pub_now - snap_safe_time > .25:
                    reason = 'command_watchdog'
                elif not assisted and pub_now - snap_raw_time > .25:
                    reason = 'raw_command_watchdog'
                if reason != 'ready':
                    published = Twist()
                    late_state_sync = True
            self.final.publish(published)

        if late_state_sync:
            with _get_lock(self):
                now = time.monotonic()
                now_ns = _ros_now_ns(self)
                current_adapter = getattr(self, 'assisted_traction', None)
                if late_epoch_changed and assisted and current_adapter is adapter and adapter is not None and adapter.active:
                    adapter.interrupt('epoch_changed')
                if reason == 'gateway_watchdog':
                    self.watchdog_paused = True
                    self.healthy_since = None
                    self.command = Twist()
                    self.safe_time = 0.0
                    self.motion_requested_since = None
                    if getattr(self, 'watchdog_since', None) is None:
                        self.watchdog_since = now
                    hard_latch_s = getattr(self, 'lease_hard_latch_s', 1.5)
                    if hard_latch_s is not None and now - self.watchdog_since >= hard_latch_s:
                        self.estop = True
                        self.latch_reason = 'gateway_watchdog_latched'
                        self.revoked_epoch = max(self.revoked_epoch, self.epoch)
                        reason = self.latch_reason
                if (assisted and adapter is not None
                        and current_adapter is adapter and adapter.active
                        and reason not in {'ready', 'assistance_waiting', 'assistance_complete', 'assistance_interrupted'}):
                    adapter.interrupt(reason)
                ages, stamp_ages = _sensor_ages(self, now, now_ns)
                if reason not in {'ready', 'idle'}:
                    _record_veto(
                        self, reason, now, now_ns, assisted=assisted,
                        req_vx=req_vx, req_wz=req_wz, pub_vx=0.0, pub_wz=0.0,
                    )
                pub_epoch = int(self.epoch)
                pub_enabled = not self.estop
                self.last_tick_telemetry = {
                    'status': reason,
                    'epoch': pub_epoch,
                    'enabled': pub_enabled,
                    'assisted': assisted,
                    'sensor_ages_s': ages,
                    'stamp_ages_s': stamp_ages,
                    'monotonic_s': round(now, 6),
                    'last_tick_dt_s': tick_dt_s,
                }
                last_veto = getattr(self, 'last_veto', None)
                last_veto_summary = (
                    {
                        'code': last_veto['code'],
                        'reason': last_veto['reason'],
                        'timestamp_s': last_veto['timestamp_s'],
                    }
                    if last_veto is not None else None
                )
                self._last_logged_status = reason

        if reason != prev_logged_status:
            if reason in {'ready', 'idle'}:
                _log(self, 'info', f'SafetyBridge status -> {reason} (epoch={pub_epoch}, ages={ages})')
            else:
                _log(self, 'warn', f'SafetyBridge veto -> {reason} (epoch={pub_epoch}, ages={ages})')
        if log_jitter:
            _log(self, 'warn', f'SafetyBridge tick jitter: dt={tick_dt_s:.4f}s (status={reason})')

        self.status.publish(String(data=reason))
        if hasattr(self, 'ack'):
            ack_payload = {
                'epoch': pub_epoch,
                'enabled': pub_enabled,
                'status': reason,
                'sensor_ages_s': ages,
            }
            if tick_dt_s is not None:
                ack_payload['last_tick_dt_s'] = tick_dt_s
            if last_veto_summary is not None:
                ack_payload['last_veto'] = last_veto_summary
            self.ack.publish(String(data=json.dumps(ack_payload)))


if __name__ == '__main__':
    rclpy.init()
    node = SafetyNavigationBridge(sys.argv[1] if len(sys.argv) > 1 else 'alfa')
    # Every callback in SafetyNavigationBridge is non-blocking (< 1 ms).
    # SingleThreadedExecutor avoids ROS 2 Jazzy MultiThreadedExecutor's ~60%
    # CPU busy-spin under 300+ Hz /clock + /tf while keeping deterministic 30 Hz ticks.
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    finally:
        with _get_final_pub_lock(node):
            node.final.publish(Twist())
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()
