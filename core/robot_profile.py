"""Runtime deployment profile: simulation vs. real NobleNARA wheelchair.

Pure standard library on purpose. This module is imported by safety, gateway
and launcher code, so it must never pull in ROS, LLM, HTTP or agent packages.

Every value is resolved once from environment variables into an immutable
``RobotRuntimeProfile``. Unknown modes, owners, booleans or malformed topic
names raise ``ValueError`` so a typo can never silently select a permissive
configuration (fail closed).

Real-chair topic and frame defaults follow the upstream ``GIPAR/noblenara``
Jetson stack (micro-ROS base on ``/noblenara/cmd_vel``, EKF on
``/odometry/filtered``, single RPLiDAR on ``/noblenara/scan_filtered``, ZED 2i
under ``/zed/zed_node``, Nav2 on the global ``/navigate_to_pose`` action).
"""
from __future__ import annotations

import os
import re
from dataclasses import asdict, dataclass, fields
from typing import Any, Literal, Mapping, Optional

ProfileMode = Literal['sim', 'real_chair']
ActuationOwner = Literal['safety_bridge', 'base_nav2']

PROFILE_MODES: tuple[str, ...] = ('sim', 'real_chair')
ACTUATION_OWNERS: tuple[str, ...] = ('safety_bridge', 'base_nav2')

_TRUE_TOKENS = frozenset({'1', 'true', 'yes', 'on'})
_FALSE_TOKENS = frozenset({'0', 'false', 'no', 'off'})
_NONE_TOKENS = frozenset({'none', 'null', '-'})
_CODENAME_RE = re.compile(r'^[A-Za-z][A-Za-z0-9_]{0,63}$')
_TOPIC_RE = re.compile(r'^/[A-Za-z0-9_]+(?:/[A-Za-z0-9_]+)*$')
_FRAME_RE = re.compile(r'^[A-Za-z0-9_][A-Za-z0-9_./-]*$')
_MAX_ROS_DOMAIN_ID = 232

# Topic / action / frame fields that may be overridden as NARA_<FIELD_UPPER>,
# e.g. NARA_ODOM_TOPIC, NARA_NAV2_ACTION, NARA_MAP_FRAME.
_TOPIC_FIELDS: tuple[str, ...] = (
    'cmd_vel_raw_topic',
    'odom_topic',
    'odom_fallback_topic',
    'scan_topic',
    'scan_fallback_topic',
    'scan_rear_topic',
    'battery_topic',
    'camera_rgb_topic',
    'camera_depth_topic',
    'camera_info_topic',
    'user_cam_topic',
    'map_topic',
    'nav2_action',
)
_OPTIONAL_TOPIC_FIELDS = frozenset({
    'odom_fallback_topic',
    'scan_fallback_topic',
    'scan_rear_topic',
    'user_cam_topic',
})
_FRAME_FIELDS: tuple[str, ...] = ('map_frame', 'odom_frame', 'base_frame')


def _env_bool(env: Mapping[str, str], key: str, default: bool) -> bool:
    raw = env.get(key)
    if raw is None or not str(raw).strip():
        return default
    token = str(raw).strip().lower()
    if token in _TRUE_TOKENS:
        return True
    if token in _FALSE_TOKENS:
        return False
    raise ValueError(f'{key}={raw!r} is not a boolean (use 1/0, true/false, yes/no, on/off)')


def _env_choice(env: Mapping[str, str], key: str, default: str, choices: tuple[str, ...]) -> str:
    raw = env.get(key)
    if raw is None or not str(raw).strip():
        return default
    value = str(raw).strip().lower()
    if value not in choices:
        raise ValueError(f'{key}={raw!r} is invalid; expected one of {", ".join(choices)}')
    return value


def _env_domain_id(env: Mapping[str, str], default: int) -> int:
    raw = env.get('ROS_DOMAIN_ID')
    if raw is None or not str(raw).strip():
        return default
    text = str(raw).strip()
    if not text.isdigit():
        raise ValueError(f'ROS_DOMAIN_ID={raw!r} is not a non-negative integer')
    value = int(text)
    if not 0 <= value <= _MAX_ROS_DOMAIN_ID:
        raise ValueError(f'ROS_DOMAIN_ID={value} is outside 0..{_MAX_ROS_DOMAIN_ID}')
    return value


def _env_name(field_name: str) -> str:
    return 'NARA_' + field_name.upper()


def _resolve_topic(env: Mapping[str, str], field_name: str, default: Optional[str]) -> Optional[str]:
    key = _env_name(field_name)
    raw = env.get(key)
    if raw is None or not str(raw).strip():
        value = default
    else:
        text = str(raw).strip()
        if text.lower() in _NONE_TOKENS:
            if field_name not in _OPTIONAL_TOPIC_FIELDS:
                raise ValueError(f'{key} is mandatory and cannot be disabled')
            return None
        value = text
    if value is None:
        if field_name not in _OPTIONAL_TOPIC_FIELDS:
            raise ValueError(f'{key} is mandatory')
        return None
    if not _TOPIC_RE.match(value) or '//' in value:
        raise ValueError(f'{key}={value!r} is not an absolute ROS 2 topic/action name')
    return value


def _resolve_frame(env: Mapping[str, str], field_name: str, default: str) -> str:
    key = _env_name(field_name)
    raw = env.get(key)
    value = default if raw is None or not str(raw).strip() else str(raw).strip()
    if value.startswith('/') or not _FRAME_RE.match(value) or '//' in value:
        raise ValueError(f'{key}={value!r} is not a valid TF frame id')
    return value


def _sim_defaults(codename: str) -> dict[str, Optional[str]]:
    ns = f'/noblenara/{codename}'
    tf = f'noblenara/{codename}'
    return {
        'cmd_vel_raw_topic': f'{ns}/cmd_vel/raw',
        'odom_topic': f'{ns}/odom',
        'odom_fallback_topic': None,
        'scan_topic': f'{ns}/scan',
        'scan_fallback_topic': None,
        'scan_rear_topic': f'{ns}/scan_rear',
        'battery_topic': f'{ns}/battery_status',
        'camera_rgb_topic': f'{ns}/camera_link/image',
        'camera_depth_topic': f'{ns}/camera_link/depth_image',
        'camera_info_topic': f'{ns}/camera_link/camera_info',
        'user_cam_topic': None,
        'map_topic': f'{ns}/map',
        'nav2_action': f'{ns}/navigate_to_pose',
        'map_frame': f'{tf}/map',
        'odom_frame': f'{tf}/odom',
        'base_frame': f'{tf}/robot_footprint',
    }


def _real_chair_defaults() -> dict[str, Optional[str]]:
    return {
        'cmd_vel_raw_topic': '/noblenara/cmd_vel',
        'odom_topic': '/odometry/filtered',
        'odom_fallback_topic': '/noblenara/odom',
        'scan_topic': '/noblenara/scan_filtered',
        'scan_fallback_topic': '/noblenara/scan',
        'scan_rear_topic': None,
        'battery_topic': '/noblenara/battery_status',
        'camera_rgb_topic': '/zed/zed_node/rgb/image_rect_color',
        'camera_depth_topic': '/zed/zed_node/depth/depth_registered',
        'camera_info_topic': '/zed/zed_node/rgb/camera_info',
        'user_cam_topic': '/noblenara/camera_usuario/compressed',
        'map_topic': '/map',
        'nav2_action': '/navigate_to_pose',
        'map_frame': 'map',
        'odom_frame': 'odom',
        'base_frame': 'robot_footprint',
    }


@dataclass(frozen=True)
class RobotRuntimeProfile:
    """Immutable deployment profile resolved from the process environment."""

    mode: ProfileMode
    robot_codename: str
    shadow_mode: bool
    confirm_motion: bool
    use_sim_time: bool
    ros_domain_id: int
    single_lidar_360: bool
    actuation_owner: ActuationOwner
    rgbd_reliable: bool
    push_to_talk_default: bool
    cmd_vel_raw_topic: str
    odom_topic: str
    odom_fallback_topic: Optional[str]
    scan_topic: str
    scan_fallback_topic: Optional[str]
    scan_rear_topic: Optional[str]
    battery_topic: str
    camera_rgb_topic: str
    camera_depth_topic: str
    camera_info_topic: str
    user_cam_topic: Optional[str]
    map_topic: str
    nav2_action: str
    map_frame: str
    odom_frame: str
    base_frame: str

    @classmethod
    def from_env(
        cls,
        robot_codename: str = 'alfa',
        env: Mapping[str, str] | None = None,
    ) -> 'RobotRuntimeProfile':
        """Resolve the profile from ``env`` (defaults to ``os.environ``).

        Raises ``ValueError`` on any unknown or malformed setting.
        """
        source: Mapping[str, str] = os.environ if env is None else env
        codename = str(robot_codename).strip() if robot_codename is not None else ''
        if not _CODENAME_RE.match(codename):
            raise ValueError(f'robot_codename={robot_codename!r} is not a valid ROS name token')

        mode = _env_choice(source, 'NARA_ROBOT_PROFILE', 'sim', PROFILE_MODES)
        real = mode == 'real_chair'

        shadow_mode = _env_bool(source, 'NARA_SHADOW_MODE', False)
        confirm_motion = _env_bool(source, 'NARA_CONFIRM_MOTION', real)
        use_sim_time = _env_bool(source, 'NARA_USE_SIM_TIME', not real)
        ros_domain_id = _env_domain_id(source, 77 if real else 0)
        single_lidar_360 = _env_bool(source, 'NARA_SINGLE_LIDAR_360', real)
        actuation_owner = _env_choice(
            source, 'NARA_ACTUATION_OWNER',
            'base_nav2' if real else 'safety_bridge', ACTUATION_OWNERS,
        )
        rgbd_reliable = _env_bool(source, 'NARA_RGBD_RELIABLE', not real)

        defaults = _real_chair_defaults() if real else _sim_defaults(codename)
        resolved: dict[str, Any] = {}
        for name in _TOPIC_FIELDS:
            resolved[name] = _resolve_topic(source, name, defaults[name])
        for name in _FRAME_FIELDS:
            resolved[name] = _resolve_frame(source, name, str(defaults[name]))

        return cls(
            mode=mode,  # type: ignore[arg-type]
            robot_codename=codename,
            shadow_mode=shadow_mode,
            confirm_motion=confirm_motion,
            use_sim_time=use_sim_time,
            ros_domain_id=ros_domain_id,
            single_lidar_360=single_lidar_360,
            actuation_owner=actuation_owner,  # type: ignore[arg-type]
            rgbd_reliable=rgbd_reliable,
            push_to_talk_default=real,
            **resolved,
        )

    @property
    def is_real_chair(self) -> bool:
        return self.mode == 'real_chair'

    @property
    def may_publish_cmd_vel(self) -> bool:
        """True only when this HMI process owns final actuation and is not in shadow mode.

        In ``shadow_mode`` or when the base Nav2/micro-ROS stack owns actuation
        (``base_nav2``), ``cmd_vel_raw_topic`` must never be written.
        """
        return (not self.shadow_mode) and self.actuation_owner == 'safety_bridge'

    def topics(self) -> dict[str, Optional[str]]:
        """Return a copy of every topic/action/frame name in this profile."""
        return {name: getattr(self, name) for name in (*_TOPIC_FIELDS, *_FRAME_FIELDS)}

    def to_public_dict(self) -> dict[str, Any]:
        """JSON-serializable summary safe to expose through health/status APIs."""
        return {
            'mode': self.mode,
            'shadow_mode': bool(self.shadow_mode),
            'confirm_motion': bool(self.confirm_motion),
            'use_sim_time': bool(self.use_sim_time),
            'ros_domain_id': int(self.ros_domain_id),
            'single_lidar_360': bool(self.single_lidar_360),
            'actuation_owner': self.actuation_owner,
            'push_to_talk_default': bool(self.push_to_talk_default),
        }

    def to_dict(self) -> dict[str, Any]:
        """Full JSON-serializable dump (all fields)."""
        return asdict(self)


PROFILE_FIELD_NAMES: tuple[str, ...] = tuple(f.name for f in fields(RobotRuntimeProfile))

__all__ = [
    'ACTUATION_OWNERS',
    'ActuationOwner',
    'PROFILE_FIELD_NAMES',
    'PROFILE_MODES',
    'ProfileMode',
    'RobotRuntimeProfile',
]
