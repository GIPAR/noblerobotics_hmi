"""Gateway assíncrono Nav2: autorização por época, mapa observado e cancelamento."""
from contextlib import nullcontext
import math
import os
import threading
import time
import io
import json
import zipfile
import cv2
import numpy as np
import rclpy
from rclpy.action import ActionClient
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.clock import Clock, ClockType
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
from nav2_msgs.action import NavigateToPose, NavigateThroughPoses, ComputePathToPose, FollowPath
from nav2_msgs.msg import Costmap
from nav_msgs.msg import OccupancyGrid, Path
from geometry_msgs.msg import Twist,PoseStamped
from action_msgs.msg import GoalStatus
from lifecycle_msgs.srv import GetState

try:
    from core import fast_kernels as _fast_kernels
except ImportError:
    _fast_kernels = None


ACTIVE = {'sending', 'navigating', 'settling', 'canceling'}
LOCALIZATION_STALE = 'Localização map→robot_footprint desatualizada'
LOCALIZATION_MISSING = 'Localização no mapa ainda indisponível'
LIDAR_STALE = 'LiDAR sem dados recentes'
SHADOW_BLOCKED_STATUS = 'shadow_blocked'
SHADOW_BLOCKED_DETAIL = '[MODO SOMBRA] Meta não enviada ao Nav2: cadeira em modo somente leitura'


def _runtime_profile(node):
    """Real-looking runtime profile or None (legacy sim nodes, Mock/SimpleNamespace tests)."""
    profile = getattr(node, 'runtime_profile', None)
    if profile is None or not isinstance(getattr(profile, 'mode', None), str):
        return None
    return profile


def _profile_str(profile, name):
    value = getattr(profile, name, None)
    return value if isinstance(value, str) and value else None


def footprint_is_free(grid, origin, resolution, x, y, yaw, padding=.05):
    """Rejeita área desconhecida, bordas e células sob a projeção da cadeira."""
    return footprint_clearance(grid, origin, resolution, x, y, yaw, padding) == 'free'


def footprint_clearance(grid, origin, resolution, x, y, yaw, padding=.05):
    """Classifica a mesma projeção usada para autorizar movimento na grade."""
    gx, gy = _footprint_indices(origin, resolution, x, y, yaw, padding)
    if gx.min()<0 or gy.min()<0 or gx.max()>=grid.shape[1] or gy.max()>=grid.shape[0]:
        return 'outside_map'
    cells = grid[gy, gx]
    if np.any(cells >= 25):
        return 'occupied'
    if not np.all(cells >= 0):
        return 'unknown'
    return 'free'


def _footprint_indices(origin, resolution, x, y, yaw, padding):
    # Caixa conservadora: inclui os cantos e margem. Não substitui o costmap Nav2.
    from nara_safety import FOOTPRINT
    xmin,xmax,ymin,ymax=FOOTPRINT
    local_x = np.arange(xmin-padding,xmax+padding, resolution / 2)
    local_y = np.arange(ymin-padding,ymax+padding, resolution / 2)
    xx, yy = np.meshgrid(local_x, local_y)
    c, s = math.cos(yaw), math.sin(yaw)
    gx = np.floor((x + c*xx-s*yy-origin[0])/resolution).astype(int)
    gy = np.floor((y + s*xx+c*yy-origin[1])/resolution).astype(int)
    return gx, gy


def local_path_hits_obstacle(poses, grid, meta):
    """Check occupied cells inside the rolling window, including turns."""
    from nara_safety import FOOTPRINT, SAFETY_MARGIN

    resolution = meta['resolution']
    origin = meta['origin']
    xmin, xmax, ymin, ymax = FOOTPRINT
    radius = math.hypot(max(abs(xmin), abs(xmax)) + SAFETY_MARGIN,
                        max(abs(ymin), abs(ymax)) + SAFETY_MARGIN)
    samples = []
    for start, end in zip(poses, poses[1:]):
        turn = math.remainder(end[2] - start[2], math.tau)
        length = math.dist(start[:2], end[:2]) + radius * abs(turn)
        count = max(1, math.ceil(2 * length / resolution))
        for f in np.linspace(0., 1., count + 1):
            samples.append((
                start[0] + f * (end[0] - start[0]),
                start[1] + f * (end[1] - start[1]),
                start[2] + f * turn,
            ))
    if not samples:
        return False

    batch_free = None
    if _fast_kernels is not None:
        cx = 0.5 * (xmin + xmax)
        cy = 0.5 * (ymin + ymax)
        circumscribed_radius = (
            math.hypot(0.5 * (xmax - xmin) + SAFETY_MARGIN, 0.5 * (ymax - ymin) + SAFETY_MARGIN)
            + 1e-6
        )
        arr = np.asarray(samples, dtype=np.float64)
        cos_y = np.cos(arr[:, 2])
        sin_y = np.sin(arr[:, 2])
        centers_xy = np.column_stack((
            arr[:, 0] + cos_y * cx - sin_y * cy,
            arr[:, 1] + sin_y * cx + cos_y * cy,
        ))
        batch_free = _fast_kernels.footprint_batch_free(
            grid,
            origin[0],
            origin[1],
            resolution,
            circumscribed_radius,
            centers_xy,
            occ_threshold=25,
        )

    for idx, (x, y, yaw) in enumerate(samples):
        if batch_free is not None and batch_free[idx]:
            continue
        gx, gy = _footprint_indices(origin, resolution, x, y, yaw, SAFETY_MARGIN)
        inside = (gx >= 0) & (gy >= 0) & (gx < grid.shape[1]) & (gy < grid.shape[0])
        if np.any(grid[gy[inside], gx[inside]] >= 25):
            return True
    return False


class NavigationService:
    def __init__(self, node):
        self.node=node
        self.lock=threading.RLock()
        self.ns=f'/noblenara/{node.robot_codename}'
        profile = _runtime_profile(node)
        self.runtime_profile = profile
        self.shadow_mode = profile is not None and getattr(profile, 'shadow_mode', False) is True
        self.is_real_chair = profile is not None and getattr(profile, 'mode', None) == 'real_chair'
        legacy_tf = self.ns.lstrip('/')
        if profile is not None:
            self.frame = (_profile_str(profile, 'map_frame') or legacy_tf + '/map').lstrip('/')
            self.action_name = _profile_str(profile, 'nav2_action') or self.ns + '/navigate_to_pose'
            self.odom_frame = (_profile_str(profile, 'odom_frame') or legacy_tf + '/odom').lstrip('/')
            self.base_frame = (_profile_str(profile, 'base_frame') or legacy_tf + '/robot_footprint').lstrip('/')
            self.map_topic = _profile_str(profile, 'map_topic') or self.ns + '/map'
        else:
            self.frame=os.getenv('NARA_MAP_FRAME',self.ns.strip('/')+'/map').lstrip('/')
            self.action_name=os.getenv('NARA_NAV2_ACTION',self.ns+'/navigate_to_pose')
            self.odom_frame = legacy_tf + '/odom'
            self.base_frame = legacy_tf + '/robot_footprint'
            self.map_topic = self.ns + '/map'
        nav2_ns = self.action_name.rsplit('/', 1)[0]
        # Real Nav2 lives in the global namespace (/navigate_to_pose -> /plan,
        # /controller_server); the sim profile keeps /noblenara/<codename>/...
        topic_ns = nav2_ns if profile is not None else self.ns
        self.controller_server_default = topic_ns + '/controller_server'
        self.route_action_name=os.getenv('NARA_NAV2_ROUTE_ACTION',self.action_name.rsplit('/',1)[0]+'/navigate_through_poses')
        self.planner=ActionClient(node,ComputePathToPose,os.getenv('NARA_PATH_ACTION',
            self.action_name.rsplit('/',1)[0]+'/compute_path_to_pose'))
        self.route_client=ActionClient(node,NavigateThroughPoses,self.route_action_name)
        self.follow_client = ActionClient(node, FollowPath, self.action_name.rsplit('/', 1)[0] + '/follow_path')
        self.client=ActionClient(node,NavigateToPose,self.action_name)
        lifecycle_name=os.getenv('NARA_NAV2_LIFECYCLE_SERVICE',self.action_name.rsplit('/',1)[0]+'/bt_navigator/get_state')
        self.lifecycle=node.create_client(GetState,lifecycle_name)
        self.navigator_active=False;self.lifecycle_future=None;self.lifecycle_started=0.0
        self._door_precision_restore=None
        self.nav_lifecycle_callbacks = MutuallyExclusiveCallbackGroup()
        self.nav_timer_callbacks = MutuallyExclusiveCallbackGroup()
        self.nav_map_callbacks = MutuallyExclusiveCallbackGroup()
        self._state_rev = 0
        self._snapshot_cache = None
        self._snapshot_cache_lock = threading.Lock()
        node.create_timer(1.0, self._check_lifecycle, callback_group=self.nav_lifecycle_callbacks)
        self.status='idle'; self.detail='Aguardando SLAM e Nav2'
        self.goal=None; self.handle=None; self.token=0; self.feedback={}; self.plan=[]
        self.grid=None; self.meta=None; self.png=b''; self.version=0; self.map_time=0.0
        self._costmap_data=None
        self._local_costmap_data = None
        self.local_costmap_frame = self.odom_frame
        self.safe_command=Twist(); self.safe_time=0.0
        self.sent_time=0.0
        self.cancel_requested=False;self.cancel_time=0.0;self.cancel_reason='';self.events=[];self.requires_stop=False
        self.aligned_approach = None
        self.aligned_stage2_target = None
        self.settling_last_reason = None
        qos=QoSProfile(depth=1,reliability=ReliabilityPolicy.RELIABLE,durability=DurabilityPolicy.TRANSIENT_LOCAL)
        node.create_subscription(OccupancyGrid, self.map_topic, self._map, qos, callback_group=self.nav_map_callbacks)
        costmap_topic=os.getenv('NARA_GLOBAL_COSTMAP_TOPIC',self.action_name.rsplit('/',1)[0]+'/global_costmap/costmap_raw')
        node.create_subscription(Costmap, costmap_topic, self._global_costmap, 1, callback_group=self.nav_map_callbacks)
        local_topic = self.action_name.rsplit('/', 1)[0] + '/local_costmap/costmap_raw'
        node.create_subscription(Costmap, local_topic, self._local_costmap, 1, callback_group=self.nav_map_callbacks)
        node.create_subscription(Path,topic_ns+'/plan',self._path,10)
        node.create_subscription(Twist,topic_ns+'/cmd_vel/safe',self._velocity,10)
        # Dedicated 10 Hz steady-clock timer isolates timeout/settling checks from
        # the 30 Hz safety command publisher.
        node.create_timer(
            0.1, self.check_timeout,
            clock=Clock(clock_type=ClockType.STEADY_TIME),
            callback_group=self.nav_timer_callbacks,
        )

    def _bump_rev(self):
        self._state_rev = getattr(self, '_state_rev', 0) + 1

    def _shadow_mode(self):
        if getattr(self, 'shadow_mode', False) is True:
            return True
        profile = _runtime_profile(getattr(self, 'node', None))
        return profile is not None and getattr(profile, 'shadow_mode', False) is True

    def _real_chair(self):
        return getattr(self, 'is_real_chair', False) is True

    def _base_frame(self):
        frame = getattr(self, 'base_frame', None)
        return frame if isinstance(frame, str) and frame else self.ns.lstrip('/') + '/robot_footprint'

    def _odom_frame(self):
        frame = getattr(self, 'odom_frame', None)
        return frame if isinstance(frame, str) and frame else f'noblenara/{self.node.robot_codename}/odom'

    def _shadow_block(self, what):
        """Read-only shadow mode: record the refusal locally; nothing goes over DDS."""
        with self.lock:
            if self.status not in ACTIVE:
                self.status = SHADOW_BLOCKED_STATUS
                self.detail = SHADOW_BLOCKED_DETAIL
            self.events = [*(getattr(self, 'events', [])[-15:]), {
                'event': 'EVENT_NAVIGATION_SHADOW_BLOCKED', 'status': SHADOW_BLOCKED_STATUS,
                'request': what, 'detail': SHADOW_BLOCKED_DETAIL,
                'received_monotonic_s': time.monotonic(),
            }]
            self._bump_rev()
        try:
            self.node.get_logger().info(f'{SHADOW_BLOCKED_DETAIL} ({what})')
        except Exception:
            pass
        return False, SHADOW_BLOCKED_DETAIL

    def _follow_path_plugin_ids(self, handle):
        """(controller_id, goal_checker_id, progress_checker_id) for the final FollowPath.

        The real chair's Nav2 does not load the HandleApproach/handle_goal_checker
        plugins of the simulation profile; empty IDs select its default plugins.
        """
        if self._real_chair():
            return '', '', ''
        return ('HandleApproach' if handle else 'FollowPath',
                'handle_goal_checker' if handle else 'table_goal_checker',
                'handle_progress_checker')

    def _behavior_tree_for_goal(self, behavior_tree):
        """Custom BT XML paths are local to this host and reference sim-only plugins
        (HandleExact, door/handle goal checkers). On the real chair the base's
        bt_navigator uses its own default tree instead of rejecting the goal."""
        if behavior_tree and self._real_chair() and os.getenv('NARA_REAL_CHAIR_FORWARD_BT', '0') != '1':
            return ''
        return behavior_tree

    @property
    def active(self):
        with self.lock: return self.status in ACTIVE

    def _check_lifecycle(self):
        cancel_fut = None
        with self.lock:
            fut = self.lifecycle_future
            if fut is not None and not fut.done():
                if time.monotonic() - self.lifecycle_started < 2:
                    return
                cancel_fut = fut
                self.lifecycle_future = None
                self._door_precision_restore = None
                if self.navigator_active:
                    self.navigator_active = False
                    self._bump_rev()
        if cancel_fut is not None:
            try:
                cancel_fut.cancel()
            except Exception:
                pass
        if not self.lifecycle.service_is_ready():
            with self.lock:
                self._door_precision_restore = None
                if self.navigator_active:
                    self.navigator_active = False
                    self._bump_rev()
            return
        new_fut = self.lifecycle.call_async(GetState.Request())
        with self.lock:
            self.lifecycle_future = new_fut
            self.lifecycle_started = time.monotonic()
        new_fut.add_done_callback(self._lifecycle_result)

    def _lifecycle_result(self,future):
        try:
            active = future.result().current_state.id == 3
        except Exception:
            active = False
        with self.lock:
            if future is not self.lifecycle_future:
                return
            if not active:
                self._door_precision_restore = None
            if active != self.navigator_active:
                self.navigator_active = active
                self._bump_rev()

    def _map(self,msg):
        if getattr(getattr(self.node,'mapping',None),'suspended',False):return
        if msg.header.frame_id.lstrip('/')!=self.frame: return
        info = msg.info
        p = info.origin.position
        q = info.origin.orientation
        if (isinstance(info.width, bool) or isinstance(info.height, bool)
                or not isinstance(info.width, int) or not isinstance(info.height, int)
                or info.width <= 0 or info.height <= 0
                or len(msg.data) != info.width * info.height):
            return
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                   for v in (info.resolution, p.x, p.y, q.x, q.y, q.z, q.w)):
            return
        if info.resolution <= 0:
            return
        q_norm = math.sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w)
        if not math.isfinite(q_norm) or abs(q_norm - 1.0) > 0.05:
            return
        if abs(q.x) > 1e-5 or abs(q.y) > 1e-5 or abs(q.z) > 1e-5:
            return  # SLAM Toolbox produz grade alinhada; não interpretar grade rotacionada.
        grid=np.asarray(msg.data,dtype=np.int16).reshape(info.height,info.width)
        known_cells=int(np.count_nonzero(grid>=0))
        rgba=np.zeros((*grid.shape,4),dtype=np.uint8)
        rgba[grid==0]=[78,63,37,110]  # BGRA: livre em azul discreto
        rgba[grid>0]=[130,176,202,230]
        ok,png=cv2.imencode('.png',np.flipud(rgba))
        png_bytes=png.tobytes() if ok else None
        now=time.monotonic()
        with self.lock:
            self.grid=grid; self.map_time=now; self.version+=1
            self.meta={'frame_id':self.frame,'width':msg.info.width,'height':msg.info.height,
                       'resolution':msg.info.resolution,'origin':[msg.info.origin.position.x,msg.info.origin.position.y],
                       'version':self.version,'known_cells':known_cells}
            if png_bytes is not None:self.png=png_bytes
            self._bump_rev()

    def _path(self,msg):
        if msg.header.frame_id.lstrip('/')!=self.frame:return
        plan=[[p.pose.position.x,p.pose.position.y] for p in msg.poses[::max(1,len(msg.poses)//300)]]
        with self.lock:
            self.plan=plan
            self._bump_rev()

    def _global_costmap(self,msg):
        self._read_costmap(msg, self.frame, '_costmap_data')

    def _local_costmap(self, msg):
        self._read_costmap(msg, self.local_costmap_frame, '_local_costmap_data')

    def _read_costmap(self, msg, frame, field):
        if msg.header.frame_id.lstrip('/') != frame:
            return
        info=msg.metadata
        origin=info.origin.position
        rotation=info.origin.orientation
        if (info.size_x <= 0 or info.size_y <= 0 or len(msg.data) != info.size_x*info.size_y
                or info.resolution <= 0 or not all(math.isfinite(v) for v in (origin.x,origin.y,info.resolution))
                or not all(abs(v) <= 1e-5 for v in (rotation.x,rotation.y,rotation.z))
                or not math.isclose(abs(rotation.w),1.,abs_tol=1e-5)):
            return
        raw=np.asarray(msg.data,dtype=np.uint8).reshape(info.size_y,info.size_x)
        # Check the full footprint ourselves. The inflated soft costs still
        # guide Nav2's search, without being counted as additional obstacles.
        grid=np.select([raw == 255,raw == 254],[-1,100],default=0).astype(np.int8)
        meta={'origin':[origin.x,origin.y],'resolution':info.resolution}
        with self.lock:
            if not getattr(self.node,'reset_in_progress',False):
                setattr(self, field, (time.monotonic(),grid,meta))

    def costmap_snapshot(self):
        with self.lock:
            data=self._costmap_data
            if data is None or time.monotonic()-data[0] > 2.5:
                return None
            return data[1],data[2]

    def local_costmap_snapshot(self):
        with self.lock:
            data = self._local_costmap_data
            if data is None or time.monotonic() - data[0] > 1.5:
                return None
            return data[1], data[2]

    def _lookup_interpolated_tf(self, target_frame, source_frame, max_age_ns):
        """Look up TF and interpolate at `now` when RTAB-Map postdates within 250 ms.

        Returns `(tf, stamp, age_ns, interpolated)` where `tf` is `None` if the
        timestamp lies outside `[0, max_age_ns]` after any bounded interpolation.
        Lookup exceptions propagate so missing TF stays distinct from stale TF.
        """
        lookup = self.node.mapping.tf.lookup_transform
        tf = lookup(target_frame, source_frame, rclpy.time.Time())
        now = self.node.get_clock().now()
        stamp = rclpy.time.Time.from_msg(tf.header.stamp)
        age = (now - stamp).nanoseconds
        interpolated = False
        if -250_000_000 <= age < 0:
            # SLAM can postdate map-to-odom for TF interpolation. Ask
            # for the correction at the current time before using it.
            tf = lookup(target_frame, source_frame, now)
            stamp = rclpy.time.Time.from_msg(tf.header.stamp)
            age = (now - stamp).nanoseconds
            interpolated = True
        if not 0 <= age <= max_age_ns:
            return None, stamp, age, interpolated
        return tf, stamp, age, interpolated

    def _staging_path_clearance(self, path):
        local = self.local_costmap_snapshot()
        if local is None:
            return 'A grade local ainda não está disponível para conferir a rota até o alinhamento'
        try:
            tf, _, _, _ = self._lookup_interpolated_tf(
                self.local_costmap_frame, self.frame, 1_000_000_000)
            if tf is None:
                return LOCALIZATION_STALE
            shift = tf.transform.translation
            q = tf.transform.rotation
            angle = math.atan2(2*(q.w*q.z + q.x*q.y), 1 - 2*(q.y*q.y + q.z*q.z))
            if not all(math.isfinite(v) for v in (shift.x, shift.y, angle)):
                return LOCALIZATION_STALE
        except Exception:
            return LOCALIZATION_MISSING
        poses = []
        c, s = math.cos(angle), math.sin(angle)
        for item in path.poses:
            p, q = item.pose.position, item.pose.orientation
            norm = math.hypot(q.x, q.y, q.z, q.w)
            if not math.isfinite(norm) or abs(norm - 1.) > .01:
                return 'A rota contém uma orientação inválida'
            yaw = math.atan2(2*(q.w*q.z + q.x*q.y), norm*norm - 2*(q.y*q.y + q.z*q.z))
            poses.append((shift.x + c*p.x - s*p.y, shift.y + s*p.x + c*p.y, yaw + angle))
        if local_path_hits_obstacle(poses, *local):
            return 'A projeção da cadeira toca um obstáculo na grade local antes do alinhamento'
        return None

    def _velocity(self,msg):
        with self.lock:
            self.safe_command=msg; self.safe_time=time.monotonic()

    def command(self):
        with self.lock:
            if self.status=='navigating' and time.monotonic()-self.safe_time<.25:
                linear,angular=self.safe_command.linear.x,self.safe_command.angular.z
                if math.isfinite(linear) and math.isfinite(angular):
                    command=Twist()
                    command.linear.x=max(-.15,min(.25,linear))
                    command.angular.z=max(-.4,min(.4,angular))
                    return command
            return Twist()

    def check_timeout(self):
        continue_args = None
        with self.node.lock, self.lock:
            if self.status == 'settling':
                now = time.monotonic()
                wait_s = max(0., now - self.alignment_result_at)
                if self.node.stop_requested or self.node.motion_epoch != self.alignment_epoch:
                    self._finish('canceled', 'Aproximação cancelada enquanto aguardava a parada no alinhamento',
                                 telemetry={'handoff_stage': 'stage1_to_stage2', 'settling_wait_s': round(wait_s, 3)})
                elif wait_s > 2.0:
                    last_reason = getattr(self, 'settling_last_reason', None) or 'awaiting_fresh_odom'
                    self._finish('failed', 'Não confirmei localização e parada recentes após o alinhamento do puxador',
                                 telemetry={'handoff_stage': 'stage1_to_stage2', 'failure_reason': 'settling_timeout',
                                            'settling_last_reason': last_reason, 'settling_wait_s': round(wait_s, 3)})
                else:
                    odom_at = getattr(self.node, 'odom_received', None)
                    linear = getattr(self.node, 'current_linear_speed', float('nan'))
                    angular = getattr(self.node, 'current_angular_speed', float('nan'))
                    fresh_odom = (isinstance(odom_at, (int, float)) and not isinstance(odom_at, bool)
                                  and math.isfinite(odom_at) and self.alignment_result_at < odom_at <= now
                                  and now - odom_at <= .5)
                    stopped = (isinstance(linear, (int, float)) and isinstance(angular, (int, float))
                               and math.isfinite(linear) and math.isfinite(angular)
                               and abs(linear) <= .015 and abs(angular) <= .025)
                    if not fresh_odom:
                        self.settling_last_reason = 'awaiting_fresh_odom'
                    elif not stopped:
                        self.settling_last_reason = 'base_not_stopped'
                    else:
                        continue_args = (self.token, self.alignment_epoch)
            elif self.status=='sending' and time.monotonic()-self.sent_time>5.0:
                self._finish('failed','Nav2 não confirmou a meta em 5 s',block_motion=True)
            elif self.status=='canceling' and time.monotonic()-self.cancel_time>5.0:
                self._finish('failed','Cancelamento sem resultado do Nav2 em 5 s; parada solicitada',block_motion=True)
            elif self.status=='navigating' and time.monotonic()-self.progress_time>30.:
                blocked_event={'event':'EVENT_NAVIGATION_BLOCKED','token':self.token,
                               'reason':'no_distance_progress_30s','goal':dict(self.goal),
                               'distance_remaining_m':self.feedback.get('distance_remaining'),
                               'heading_error_rad':self.feedback.get('heading_error_rad'),
                               'safety_status':getattr(self.node,'safety_bridge_status','unknown')}
                self.events=[*(getattr(self,'events',[])[-15:]),blocked_event]
                self._bump_rev()
                self.cancel(reason='Sem progresso por 30 s; a navegação foi interrompida antes de alcançar a pose solicitada')
        if continue_args is not None:
            self._continue_aligned_approach(*continue_args)

    def send_nav2_goal(self,x,y,yaw,*,expected_epoch,behavior_tree=None):
        """Ferramenta não bloqueante; coordenadas já resolvidas no frame map."""
        return self.send(x,y,yaw,expected_epoch=expected_epoch,behavior_tree=behavior_tree)

    def send_table_approach(self, alignment, destination, *, expected_epoch):
        """Keep the alignment and parking actions in one cancelable mission."""
        return self._send_aligned_approach(alignment, destination, expected_epoch=expected_epoch, target='table')

    def send_handle_approach(self, alignment, destination, *, expected_epoch):
        """Reach the staging pose, then construct the fine path from measured TF."""
        return self._send_aligned_approach(alignment, destination, expected_epoch=expected_epoch, target='handle')

    def _send_aligned_approach(self, alignment, destination, *, expected_epoch, target):
        if self._shadow_mode():
            return self._shadow_block(f'{target}_approach')
        if not self.follow_client.server_is_ready():
            return False, 'Controlador do trecho final indisponível'
        if len(destination) != 3 or not all(math.isfinite(value) for value in destination):
            return False, 'Pose final de aproximação inválida'
        config = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'config')
        filename = 'handle_alignment.xml' if target == 'handle' else 'table_alignment.xml'
        tree = os.path.join(config, filename)
        if not os.path.isfile(tree):
            from ament_index_python.packages import get_package_share_directory
            tree = os.path.join(get_package_share_directory('smartwheelchair'), 'config', filename)
        return self.send(*alignment, expected_epoch=expected_epoch, behavior_tree=tree,
                         _aligned_approach=(target, destination))

    def ensure_door_precision(self,*,expected_epoch):
        """Tighten the existing checker without restarting SLAM/controller.

        No navigation is started here. Parameter RPCs run outside node/nav locks;
        stopping invalidates the command even if the stricter setting completes.
        Older running stacks need not already contain the handle-only plugin.
        """
        from rcl_interfaces.srv import GetParameters,SetParametersAtomically
        from rcl_interfaces.msg import Parameter,ParameterValue,ParameterType
        if self._shadow_mode():
            return self._shadow_block('door_precision')
        server=os.getenv('NARA_CONTROLLER_PARAMETER_SERVICE',
                         getattr(self,'controller_server_default',None) or self.ns+'/controller_server')
        names=['goal_checker.xy_goal_tolerance','goal_checker.yaw_goal_tolerance',
               'goal_checker.stateful','.position_checker.stateful']
        clients=[]
        def interrupted():
            return self.node.stop_requested or self.node.motion_epoch!=expected_epoch or self.active
        def response(client,request):
            if not client.wait_for_service(timeout_sec=1.):raise RuntimeError('Serviço de precisão Nav2 indisponível')
            future=client.call_async(request);deadline=time.monotonic()+2.
            while not future.done() and time.monotonic()<deadline and not interrupted():time.sleep(.01)
            if interrupted():raise RuntimeError('Comando interrompido pela parada ou troca de missão')
            if not future.done():raise RuntimeError('Nav2 não confirmou a precisão da travessia')
            return future.result()
        try:
            if interrupted():return False,'Parada ou navegação ativa; precisão não alterada'
            with self.lock:
                has_restore = bool(getattr(self,'_door_precision_restore',None))
            if has_restore:
                ok,reason=self.restore_door_precision()
                if not ok:return False,reason
            getter=self.node.create_client(GetParameters,server+'/get_parameters');clients.append(getter)
            request=GetParameters.Request();request.names=names
            values=response(getter,request).values
            if (len(values)!=len(names) or any(v.type!=ParameterType.PARAMETER_DOUBLE or
                    not math.isfinite(v.double_value) or v.double_value<=0 for v in values[:2]) or
                    values[2].type!=ParameterType.PARAMETER_BOOL):
                return False,'O perfil Nav2 não expõe as tolerâncias exigidas para atravessar'
            parameters=[]
            for name,value,limit in zip(names[:2],values[:2],(.02,.03)):
                if value.double_value>limit:
                    parameters.append(Parameter(name=name,value=ParameterValue(type=ParameterType.PARAMETER_DOUBLE,double_value=limit)))
            for name,value in zip(names[2:],values[2:]):
                if value.type==ParameterType.PARAMETER_BOOL and value.bool_value:
                    parameters.append(Parameter(name=name,value=ParameterValue(type=ParameterType.PARAMETER_BOOL,bool_value=False)))
            if parameters:
                with self.lock:
                    self._door_precision_restore=(server,names,values,expected_epoch)
                setter=self.node.create_client(SetParametersAtomically,server+'/set_parameters_atomically');clients.append(setter)
                request=SetParametersAtomically.Request();request.parameters=parameters
                result=response(setter,request).result
                if not result.successful:
                    with self.lock:
                        self._door_precision_restore=None
                    return False,'Nav2 recusou a precisão da travessia: '+result.reason
            check=GetParameters.Request();check.names=names
            actual=response(getter,check).values
            if (len(actual)!=len(names) or any(v.type!=ParameterType.PARAMETER_DOUBLE or
                    not math.isfinite(v.double_value) or not 0<v.double_value<=limit
                    for v,limit in zip(actual[:2],(.02,.03))) or
                    actual[2].type!=ParameterType.PARAMETER_BOOL or actual[2].bool_value or
                    (actual[3].type==ParameterType.PARAMETER_BOOL and actual[3].bool_value)):
                return False,'A leitura do Nav2 não confirmou a precisão exigida para atravessar'
            return True,'Precisão de saída confirmada pelo Nav2'
        except Exception as exc:return False,str(exc)[:200]
        finally:
            for client in clients:self.node.destroy_client(client)

    def restore_door_precision(self):
        """Restore the previous controller settings only after motion is terminal.

        Pending restoration prevents an unrelated goal from inheriting the door
        tolerance. A stopped command may still restore configuration; it never
        releases the stop or starts movement.
        """
        if self._shadow_mode():
            return False, SHADOW_BLOCKED_DETAIL
        with self.lock:
            saved=getattr(self,'_door_precision_restore',None)
            if saved is None:return True,'Sem configuração temporária'
            if self.status in ACTIVE:return False,'Aguardando término da navegação para restaurar o controlador'
        from rcl_interfaces.srv import GetParameters,SetParametersAtomically
        from rcl_interfaces.msg import Parameter
        server,names,values,_=saved;clients=[]
        def response(kind,suffix,request):
            client=self.node.create_client(kind,server+'/'+suffix);clients.append(client)
            if not client.wait_for_service(timeout_sec=1.):raise RuntimeError('Serviço Nav2 indisponível para restaurar configuração')
            future=client.call_async(request);deadline=time.monotonic()+2.
            while not future.done() and time.monotonic()<deadline:time.sleep(.01)
            if not future.done():raise RuntimeError('Nav2 não confirmou a restauração da configuração')
            return future.result()
        try:
            request=SetParametersAtomically.Request()
            request.parameters=[Parameter(name=n,value=v) for n,v in zip(names,values) if v.type!=0]
            result=response(SetParametersAtomically,'set_parameters_atomically',request).result
            if not result.successful:return False,'Nav2 recusou restaurar configuração: '+result.reason
            request=GetParameters.Request();request.names=names
            actual=response(GetParameters,'get_parameters',request).values
            if actual!=values:return False,'Leitura Nav2 não confirmou restauração; nova meta permanece bloqueada'
            with self.lock:
                if getattr(self,'_door_precision_restore',None) is saved:
                    self._door_precision_restore=None
            return True,'Configuração anterior restaurada'
        except Exception as exc:return False,str(exc)[:200]
        finally:
            for client in clients:self.node.destroy_client(client)

    def send_nav2_route(self,poses,*,expected_epoch,behavior_tree=None):
        """One Nav2 transaction through observed poses, with one cancellation.

        No inter-stage idle window, detached velocity worker or model-supplied
        coordinates. Callers resolve poses in this service's current map frame.
        """
        if not isinstance(poses,(list,tuple)) or not 2<=len(poses)<=16:
            return False,'A rota precisa de duas a dezesseis poses observadas'
        if any(not isinstance(p,(list,tuple)) or len(p)!=3 or any(
            isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) for v in p) for p in poses):
            return False,'Rota inválida'
        route=[tuple(map(float,p)) for p in poses]
        return self.send(*route[-1],expected_epoch=expected_epoch,behavior_tree=behavior_tree,_route=route)

    def path_cost(self,x,y,yaw,*,expected_epoch,timeout=2.5,arrival_tolerance=None,start_pose=None,
                  require_local_clearance=False,path_validator=None):
        """Read-only planner query from a worker thread; never starts navigation.

        No ROS/node locks are held while waiting. A late acceptance is canceled
        on its own handle, without touching an independently running mission.
        An explicit start checks a later leg of a staged approach. A calibrated
        arrival additionally validates the last pose of the returned path.
        """
        if self._shadow_mode():
            return None, SHADOW_BLOCKED_DETAIL
        if not all(math.isfinite(v) for v in (x,y,yaw)):
            return None,'Pose de aproximação inválida'
        if start_pose is not None and (len(start_pose) != 3 or not all(math.isfinite(v) for v in start_pose)):
            return None,'Pose inicial do trecho inválida'
        if arrival_tolerance is not None and (len(arrival_tolerance) != 2
                or not all(math.isfinite(v) and v > 0 for v in arrival_tolerance)):
            return None,'Tolerância de chegada inválida'
        if path_validator is not None and not callable(path_validator):
            return None,'Validador de rota inválido'
        def interrupted():
            return self.node.stop_requested or self.node.motion_epoch!=expected_epoch or getattr(self.node,'reset_in_progress',False)
        if interrupted():return None,'Consulta interrompida pela parada ou troca de missão'
        if not self.planner.server_is_ready():return None,'Planejador Nav2 indisponível'
        deadline=time.monotonic()+max(0.,min(float(timeout),3.))
        def wait(future):
            while not future.done() and time.monotonic()<deadline and not interrupted():time.sleep(.01)
            return future.done() and not interrupted()
        def cancel_late(future):
            try:
                handle=future.result()
                if handle.accepted:handle.cancel_goal_async()
            except Exception:pass
        try:
            goal=ComputePathToPose.Goal();goal.goal.header.frame_id=self.frame
            needs_exact_path = arrival_tolerance is not None or start_pose is not None
            # Nav2 accepts an empty ID only when a single plugin is loaded.
            # HandleExact is a simulation-profile planner; the real chair uses its default.
            default_planner = os.getenv('NARA_PATH_PLANNER_ID', 'GridBased')
            goal.planner_id = 'HandleExact' if needs_exact_path and not self._real_chair() else default_planner
            goal.goal.header.stamp=self.node.get_clock().now().to_msg()
            goal.goal.pose.position.x=float(x);goal.goal.pose.position.y=float(y)
            goal.goal.pose.orientation.z=math.sin(yaw/2);goal.goal.pose.orientation.w=math.cos(yaw/2)
            goal.use_start = start_pose is not None
            if start_pose is not None:
                sx, sy, heading = start_pose
                goal.start.header = goal.goal.header
                goal.start.pose.position.x = float(sx)
                goal.start.pose.position.y = float(sy)
                goal.start.pose.orientation.z = math.sin(heading / 2)
                goal.start.pose.orientation.w = math.cos(heading / 2)
            future=self.planner.send_goal_async(goal)
            if not wait(future):
                future.add_done_callback(cancel_late)
                return None,'Consulta de rota interrompida ou fora do prazo'
            handle=future.result()
            if not handle.accepted:return None,'Planejador rejeitou a consulta de rota'
            result=handle.get_result_async()
            if not wait(result):
                handle.cancel_goal_async()
                return None,'Consulta de rota interrompida ou fora do prazo'
            response=result.result();path=response.result.path
            if response.status!=GoalStatus.STATUS_SUCCEEDED or response.result.error_code!=0:
                return None,'Nav2 não encontrou uma rota para essa aproximação'
            if path.header.frame_id.lstrip('/')!=self.frame or not path.poses:
                return None,'A rota retornada não pertence ao mapa atual'
            points=[(p.pose.position.x,p.pose.position.y) for p in path.poses]
            if not all(math.isfinite(v) for p in points for v in p) or math.hypot(points[-1][0]-x,points[-1][1]-y)>.3:
                return None,'A rota não alcança a pose de aproximação'
            if path_validator is not None:
                verdict = path_validator(points)
                if verdict is False:
                    return None,'Rota rejeitada pelo validador'
                if isinstance(verdict, str) and verdict:
                    return None, verdict
                if verdict is not None and verdict is not True:
                    return None,'Rota rejeitada pelo validador'
            if arrival_tolerance is not None:
                max_xy, max_yaw = arrival_tolerance
                q = path.poses[-1].pose.orientation
                norm = math.hypot(q.x, q.y, q.z, q.w)
                if not math.isfinite(norm) or abs(norm - 1.) > .01:
                    return None,'O trecho final não tem orientação válida'
                end_yaw = math.atan2(2*(q.w*q.z + q.x*q.y), norm*norm - 2*(q.y*q.y + q.z*q.z))
                if math.dist(points[-1], (x, y)) > max_xy or abs(math.remainder(end_yaw - yaw, math.tau)) > max_yaw:
                    return None,'O ponto final da rota está fora do alcance calibrado para a aproximação'
            if require_local_clearance:
                reason = self._staging_path_clearance(path)
                if reason:
                    return None, reason
                if interrupted():
                    return None, 'Consulta interrompida pela parada ou troca de missão'
            return sum(math.dist(a,b) for a,b in zip(points,points[1:])),'Rota calculada; movimento ainda não iniciado'
        except Exception:
            return None,'Falha ao consultar a rota Nav2; nenhum movimento iniciado'

    def _check_send_preconditions_locked(self, expected_epoch, _route):
        if expected_epoch is not None and expected_epoch != self.node.motion_epoch:
            return False, 'Comando invalidado por parada ou troca de missão', None
        if getattr(self, 'requires_stop', False):
            return False, 'Falha de comunicação Nav2; aguarde a parada de segurança', None
        if getattr(self.node, 'reset_in_progress', False):
            return False, 'Reset em andamento', None
        if getattr(self.node, 'map_backup_in_progress', False):
            return False, 'Aguarde o backup SLAM', None
        if self.node.stop_requested:
            return False, 'Parada ativa; libere o controle', None
        if self.status in ACTIVE:
            return False, 'Já existe uma missão ativa', None
        if time.monotonic() - self.node.last_scan_time > .5:
            return False, LIDAR_STALE, None
        client = getattr(self, 'route_client', None) if _route else self.client
        if client is None or not self.navigator_active:
            return False, 'Nav2 ainda não está ativo', None
        return True, '', client

    def send(self,x,y,yaw,*,expected_epoch=None,behavior_tree=None,_route=None,_aligned_approach=None):
        if self._shadow_mode():
            # Shadow mode is read-only: no NavigateToPose/ThroughPoses goal is ever dispatched.
            return self._shadow_block('navigate_through_poses' if _route else 'navigate_to_pose')
        if not all(math.isfinite(v) for v in (x,y,yaw)):return False,'Meta inválida'
        with self.lock:
            temporary=getattr(self,'_door_precision_restore',None)
        if temporary and not (expected_epoch==temporary[3] and behavior_tree and
                os.path.basename(behavior_tree)=='door_crossing.xml'):
            restored,reason=self.restore_door_precision()
            if not restored:return False,reason
        # Fast O(1) state precheck under node -> navigation lock order.
        with self.node.lock, self.lock:
            ok, reason, client = self._check_send_preconditions_locked(expected_epoch, _route)
            if not ok:
                return False, reason
            grid = self.grid
            meta = dict(self.meta) if isinstance(self.meta, dict) else self.meta
            grid_version = getattr(self, 'version', 0)

        # Keep DDS server_is_ready(), TF lookup, footprint collision check, and
        # message construction outside node.lock so E-Stop/telemetry never stall.
        if not client.server_is_ready():
            return False, 'Nav2 ainda não está ativo'
        # RTAB-Map republishes only when geometry changes; a stationary map
        # remains valid. Sensor freshness and controller TF are checked online.
        if grid is None:
            return False, 'Mapa SLAM indisponível'
        try:
            tf, _, _, _ = self._lookup_interpolated_tf(
                self.frame, self._base_frame(), 1_000_000_000)
            if tf is None:
                return False, LOCALIZATION_STALE
        except Exception:
            return False, LOCALIZATION_MISSING
        checked_poses = _route or [(x, y, yaw)]
        if _aligned_approach is not None:
            checked_poses = [*checked_poses, _aligned_approach[1]]
        if any(not footprint_is_free(grid, meta['origin'], meta['resolution'], *pose)
               for pose in checked_poses):
            return False, 'A projeção da cadeira não cabe em área livre já observada'
        goal = NavigateThroughPoses.Goal() if _route else NavigateToPose.Goal()
        behavior_tree = self._behavior_tree_for_goal(behavior_tree)
        if behavior_tree:
            goal.behavior_tree = behavior_tree
        poses = [self._pose_message(pose) for pose in (_route or [(x, y, yaw)])]
        if _route:
            goal.poses = poses
        else:
            goal.pose = poses[0]

        # Re-verify invariants and commit state transition atomically.
        with self.node.lock, self.lock:
            ok, reason, current_client = self._check_send_preconditions_locked(expected_epoch, _route)
            if not ok or current_client is not client:
                return False, reason or 'Nav2 ainda não está ativo'
            if self.grid is None:
                return False, 'Mapa SLAM indisponível'
            if self.grid is not grid or getattr(self, 'version', 0) != grid_version:
                if any(not footprint_is_free(self.grid, self.meta['origin'], self.meta['resolution'], *pose)
                       for pose in checked_poses):
                    return False, 'A projeção da cadeira não cabe em área livre já observada'
            self.token += 1; token = self.token; epoch = self.node.motion_epoch
            self.status = 'sending'; self.detail = 'Enviando meta ao Nav2'; self.handle = None
            self.feedback = {}; self.plan = []
            self.sent_time = time.monotonic()
            self.progress_time = self.sent_time; self.best_remaining = float('inf'); self.best_heading_error = float('inf')
            self.cancel_requested = False; self.cancel_reason = ''
            self.goal = {'x': x, 'y': y, 'yaw': yaw, 'frame_id': self.frame}
            self.route_poses = list(_route or [])
            self.aligned_approach = _aligned_approach
            self.aligned_stage2_target = None
            self.settling_last_reason = None
            self.alignment_generation = getattr(self.node.mapping, 'generation', None)
            self.safe_time = 0.0
            self._bump_rev()

        # Dispatch DDS goal under self.lock (keeping node.lock free!) so a concurrent
        # stop/cancel/clear_session cannot race between state check and send_goal_async.
        with self.lock:
            if (self.token != token or self.status != 'sending' or self.cancel_requested
                    or self.node.stop_requested or self.node.motion_epoch != epoch):
                if self.token == token and self.status in ACTIVE:
                    self._finish('canceled', getattr(self, 'cancel_reason', '') or 'Parada ativa; libere o controle')
                return False, self.detail or 'Parada ativa; libere o controle'
            try:
                future = client.send_goal_async(goal, feedback_callback=lambda f: self._feedback(f, token))
            except Exception as exc:
                if self.token == token and self.status in ACTIVE:
                    self._finish('failed', str(exc), block_motion=True)
                return False, self.detail
        try:
            future.add_done_callback(lambda f: self._accepted(f, token, epoch))
        except Exception as exc:
            with self.lock:
                if self.token == token and self.status in ACTIVE:
                    self._finish('failed', str(exc), block_motion=True)
                return False, self.detail
        return True, 'Meta solicitada; aguarde a aceitação do Nav2'

    def _pose_message(self, coordinates):
        x, y, yaw = coordinates
        pose = PoseStamped()
        pose.header.frame_id = self.frame
        pose.header.stamp = self.node.get_clock().now().to_msg()
        pose.pose.position.x = x
        pose.pose.position.y = y
        pose.pose.orientation.z = math.sin(yaw / 2)
        pose.pose.orientation.w = math.cos(yaw / 2)
        return pose

    def _continue_aligned_approach(self, token, epoch):
        """Transition Stage-1 alignment into Stage-2 FollowPath without holding node.lock across TF/DDS."""
        from nara_safety import SAFETY_MARGIN

        def _fail_if_active(detail, telemetry):
            with self.node.lock, self.lock:
                if token != self.token or self.status not in ACTIVE:
                    return
                if self.node.stop_requested or (epoch is not None and epoch != self.node.motion_epoch) or getattr(self, 'cancel_requested', False):
                    self._finish('canceled', getattr(self, 'cancel_reason', '') or 'Missão cancelada antes do trecho final')
                    return
                self._finish('failed', detail, telemetry=telemetry)

        def _set_settling_reason(reason):
            with self.lock:
                if token == self.token and self.status == 'settling':
                    self.settling_last_reason = reason

        with self.node.lock, self.lock:
            if token != self.token or self.status not in ACTIVE:
                return
            if self.node.stop_requested or (epoch is not None and epoch != self.node.motion_epoch) or getattr(self, 'cancel_requested', False):
                self._finish('canceled', getattr(self, 'cancel_reason', '') or 'Missão cancelada antes do trecho final')
                return
            if self.aligned_approach is None:
                return
            target, destination = self.aligned_approach
            handle = target == 'handle'
            settling_wait_s = (round(max(0., time.monotonic() - self.alignment_result_at), 3)
                               if handle and hasattr(self, 'alignment_result_at') else 0.)
            if (self.node.mapping.generation != self.alignment_generation or self.grid is None
                    or getattr(self.node, 'reset_in_progress', False)
                    or getattr(self.node, 'map_backup_in_progress', False)
                    or time.monotonic() - self.node.last_scan_time > .5):
                self._finish('failed', 'O contexto de navegação mudou antes do trecho final',
                             telemetry={'handoff_stage': 'stage1_to_stage2', 'failure_reason': 'context_changed',
                                        'settling_wait_s': settling_wait_s})
                return
            alignment_result_stamp = getattr(self, 'alignment_result_stamp', None)
            goal_x, goal_y = self.goal['x'], self.goal['y']
            grid = self.grid
            meta = dict(self.meta) if isinstance(self.meta, dict) else self.meta
            grid_version = getattr(self, 'version', 0)

        # Perform DDS readiness, TF lookup, costmap snapshot, and footprint sweep outside node.lock.
        if not self.follow_client.server_is_ready():
            _fail_if_active('O contexto de navegação mudou antes do trecho final',
                            {'handoff_stage': 'stage1_to_stage2', 'failure_reason': 'context_changed',
                             'settling_wait_s': settling_wait_s})
            return
        try:
            tf, stamp, age, tf_interpolated = self._lookup_interpolated_tf(
                self.frame, self._base_frame(), 500_000_000)
        except Exception:
            if handle:
                _set_settling_reason('tf_missing')
                return
            _fail_if_active('Localização indisponível antes do trecho final',
                            {'handoff_stage': 'stage1_to_stage2', 'failure_reason': 'tf_missing'})
            return
        if tf is None:
            if handle:
                _set_settling_reason('tf_stale_or_postdated')
                return
            _fail_if_active('A cadeira não confirmou o alinhamento necessário para o trecho final',
                            {'handoff_stage': 'stage1_to_stage2', 'failure_reason': 'tf_stale_or_postdated',
                             'tf_age_ms': round(age / 1e6, 2), 'tf_interpolated': tf_interpolated})
            return
        if handle and alignment_result_stamp is not None and stamp < alignment_result_stamp:
            _set_settling_reason('tf_older_than_alignment')
            return
        try:
            q = tf.transform.rotation
            t = tf.transform.translation
            yaw = math.atan2(2 * (q.w*q.z + q.x*q.y), 1 - 2 * (q.y*q.y + q.z*q.z))
            heading_error = math.remainder(destination[2] - yaw, math.tau)
            alignment_error = math.hypot(t.x - goal_x, t.y - goal_y)
        except Exception:
            if handle:
                _set_settling_reason('tf_invalid')
                return
            _fail_if_active('Localização indisponível antes do trecho final',
                            {'handoff_stage': 'stage1_to_stage2', 'failure_reason': 'tf_invalid'})
            return
        tf_age_ms = round(age / 1e6, 2)
        if (not math.isfinite(heading_error) or abs(heading_error) > .10
                or not math.isfinite(alignment_error) or alignment_error > .07):
            _fail_if_active('A cadeira não confirmou o alinhamento necessário para o trecho final',
                            {'handoff_stage': 'stage1_to_stage2',
                             'failure_reason': 'alignment_out_of_tolerance',
                             'alignment_xy_err_m': round(alignment_error, 4) if math.isfinite(alignment_error) else None,
                             'alignment_yaw_err_rad': round(heading_error, 4) if math.isfinite(heading_error) else None,
                             'settling_wait_s': settling_wait_s,
                             'tf_age_ms': tf_age_ms, 'tf_interpolated': tf_interpolated})
            return

        costmap = self.costmap_snapshot()
        if costmap is None:
            _fail_if_active('O mapa de obstáculos não está atualizado para o trecho final',
                            {'handoff_stage': 'stage1_to_stage2', 'failure_reason': 'costmap_unavailable',
                             'settling_wait_s': settling_wait_s,
                             'tf_age_ms': tf_age_ms, 'tf_interpolated': tf_interpolated})
            return
        distance = math.hypot(destination[0] - t.x, destination[1] - t.y)
        travel_heading_err = None
        heading_to_travel_err = None
        if handle:
            travel_heading = math.atan2(destination[1] - t.y, destination[0] - t.x)
            heading_to_travel_err = math.remainder(travel_heading - yaw, math.tau)
            travel_heading_err = math.remainder(destination[2] - travel_heading, math.tau)
            # Couple Stage-2 entry gates to Stage-1 StoppedGoalChecker bounds:
            # keep corridor axis strictly within 0.10 rad of destination yaw,
            # while allowing opposite-sign Stage-1 lateral+yaw residuals up to
            # 0.18 rad (all orientations in the fan are collision-checked below).
            if (distance < .04
                    or abs(travel_heading_err) > .10
                    or abs(heading_to_travel_err) > .18):
                _fail_if_active('A cadeira não confirmou uma faixa alinhada e parada para se aproximar do puxador',
                                {'handoff_stage': 'stage1_to_stage2', 'failure_reason': 'corridor_off_axis',
                                 'alignment_xy_err_m': round(alignment_error, 4),
                                 'alignment_yaw_err_rad': round(heading_error, 4),
                                 'travel_heading_err_rad': round(travel_heading_err, 4),
                                 'heading_to_travel_err_rad': round(heading_to_travel_err, 4),
                                 'distance_remaining_m': round(distance, 4),
                                 'settling_wait_s': settling_wait_s,
                                 'tf_age_ms': tf_age_ms, 'tf_interpolated': tf_interpolated})
                return
        step = min(.05, meta['resolution'] / 2, costmap[1]['resolution'] / 2)
        segment = [(float(t.x + f*(destination[0] - t.x)), float(t.y + f*(destination[1] - t.y)),
                    float(destination[2] - (1 - f)*heading_error))
                   for f in np.linspace(0., 1., math.ceil(distance / step) + 1)]
        checked = segment
        if handle:
            # Bound the body footprint for the measured entry heading, the
            # line toward the destination, and the fine orientation at rest.
            lo_angle = min(0., heading_error, heading_to_travel_err)
            hi_angle = max(0., heading_error, heading_to_travel_err)
            heading_steps = max(7, math.ceil((hi_angle - lo_angle) / .025) + 1)
            headings = [yaw + angle for angle in np.linspace(lo_angle, hi_angle, heading_steps)]
            checked = [(x, y, a) for x, y, _ in segment for a in headings]
            segment[1:-1] = [(x, y, travel_heading) for x, y, _ in segment[1:-1]]
        if any(not footprint_is_free(g, m['origin'], m['resolution'], *pose, padding=SAFETY_MARGIN)
               for g, m in ((grid, meta), costmap) for pose in checked):
            _fail_if_active('A faixa do trecho final deixou de estar livre no mapa atualizado',
                            {'handoff_stage': 'stage1_to_stage2', 'failure_reason': 'corridor_blocked',
                             'alignment_xy_err_m': round(alignment_error, 4),
                             'alignment_yaw_err_rad': round(heading_error, 4),
                             'settling_wait_s': settling_wait_s,
                             'tf_age_ms': tf_age_ms, 'tf_interpolated': tf_interpolated})
            return

        follow = FollowPath.Goal()
        follow.path.poses = [self._pose_message(pose) for pose in segment]
        follow.path.header = follow.path.poses[0].header
        follow.controller_id, follow.goal_checker_id, follow.progress_checker_id = \
            self._follow_path_plugin_ids(handle)
        aligned_event = {
            'event': 'EVENT_HANDLE_ALIGNED' if handle else 'EVENT_TABLE_ALIGNED',
            'token': token,
            'x': t.x, 'y': t.y, 'yaw': yaw,
            'distance_remaining_m': distance,
            'alignment_xy_err_m': round(alignment_error, 4),
            'alignment_yaw_err_rad': round(heading_error, 4),
            'settling_wait_s': settling_wait_s,
            'tf_age_ms': tf_age_ms,
            'tf_interpolated': tf_interpolated,
        }
        if handle:
            aligned_event['travel_heading_err_rad'] = round(travel_heading_err, 4)
            aligned_event['heading_to_travel_err_rad'] = round(heading_to_travel_err, 4)

        with self.node.lock, self.lock:
            if token != self.token or self.status not in ACTIVE:
                return
            if self.node.stop_requested or (epoch is not None and epoch != self.node.motion_epoch) or getattr(self, 'cancel_requested', False):
                self._finish('canceled', getattr(self, 'cancel_reason', '') or 'Missão cancelada antes do trecho final')
                return
            if (self.node.mapping.generation != self.alignment_generation or self.grid is None
                    or getattr(self.node, 'reset_in_progress', False)
                    or getattr(self.node, 'map_backup_in_progress', False)
                    or time.monotonic() - self.node.last_scan_time > .5):
                self._finish('failed', 'O contexto de navegação mudou antes do trecho final',
                             telemetry={'handoff_stage': 'stage1_to_stage2', 'failure_reason': 'context_changed',
                                        'settling_wait_s': settling_wait_s})
                return
            if self.grid is not grid or getattr(self, 'version', 0) != grid_version:
                if any(not footprint_is_free(self.grid, self.meta['origin'], self.meta['resolution'], *pose, padding=SAFETY_MARGIN)
                       for pose in checked):
                    self._finish('failed', 'A faixa do trecho final deixou de estar livre no mapa atualizado',
                                 telemetry={'handoff_stage': 'stage1_to_stage2', 'failure_reason': 'corridor_blocked',
                                            'alignment_xy_err_m': round(alignment_error, 4),
                                            'alignment_yaw_err_rad': round(heading_error, 4),
                                            'settling_wait_s': settling_wait_s,
                                            'tf_age_ms': tf_age_ms, 'tf_interpolated': tf_interpolated})
                    return
            self.aligned_approach = None
            self.aligned_stage2_target = target
            self.settling_last_reason = None
            self.events = [*(getattr(self, 'events', [])[-15:]), aligned_event]
            self.goal = dict(zip(('x', 'y', 'yaw'), destination), frame_id=self.frame)
            self.status = 'sending'
            self.detail = 'Alinhamento confirmado; enviando trecho final ao Nav2'
            self.handle = None
            self.feedback = {}
            self.safe_time = 0.
            self.sent_time = self.progress_time = time.monotonic()
            self.best_remaining = self.best_heading_error = float('inf')
            self._bump_rev()

        with self.lock:
            if (token != self.token or self.status != 'sending' or self.cancel_requested
                    or self.node.stop_requested or (epoch is not None and epoch != self.node.motion_epoch)):
                if token == self.token and self.status in ACTIVE:
                    self._finish('canceled', getattr(self, 'cancel_reason', '') or 'Missão cancelada antes do trecho final')
                return
            if self._shadow_mode():
                self._finish(SHADOW_BLOCKED_STATUS, SHADOW_BLOCKED_DETAIL)
                return
            try:
                future = self.follow_client.send_goal_async(
                    follow, feedback_callback=lambda msg: self._aligned_feedback(msg, token))
            except Exception as exc:
                if token == self.token and self.status in ACTIVE:
                    self._finish('failed', str(exc), block_motion=True)
                return
        try:
            future.add_done_callback(lambda f: self._accepted(f, token, epoch))
        except Exception as exc:
            with self.lock:
                if token == self.token and self.status in ACTIVE:
                    self._finish('failed', str(exc), block_motion=True)

    def _aligned_feedback(self, msg, token):
        distance = float(msg.feedback.distance_to_goal)
        if not (math.isfinite(distance) and distance >= 0):
            return
        goal_yaw = None
        with self.lock:
            if token != self.token or self.status != 'navigating':
                return
            if isinstance(self.goal, dict):
                goal_yaw = self.goal.get('yaw')
        heading_error = None
        if distance < .08 and goal_yaw is not None and math.isfinite(goal_yaw):
            try:
                tf, _, _, _ = self._lookup_interpolated_tf(
                    self.frame, self._base_frame(), 500_000_000)
                if tf is not None:
                    q = tf.transform.rotation
                    yaw = math.atan2(2 * (q.w*q.z + q.x*q.y), 1 - 2 * (q.y*q.y + q.z*q.z))
                    err = abs(math.remainder(goal_yaw - yaw, math.tau))
                    if math.isfinite(err):
                        heading_error = err
            except Exception:
                pass
        with self.lock:
            if token != self.token or self.status != 'navigating':
                return
            if distance < self.best_remaining - .01:
                self.best_remaining = distance
                self.progress_time = time.monotonic()
            if heading_error is not None and heading_error < self.best_heading_error - .015:
                self.best_heading_error = heading_error
                self.progress_time = time.monotonic()
            self.feedback = {
                'distance_remaining': round(distance, 3),
                'recoveries': 0,
                'heading_error_rad': round(heading_error, 3) if heading_error is not None else None,
            }
            self._bump_rev()

    def _accepted(self,future,token,epoch):
        try: handle=future.result()
        except Exception as exc:
            with self.lock:
                if token==self.token and self.status in ACTIVE:self._finish('failed',str(exc),block_motion=True)
            return
        with self.node.lock, self.lock:
            stale=(token!=self.token or epoch!=self.node.motion_epoch or self.node.stop_requested or self.status!='sending')
            if not handle.accepted:
                if token==self.token and self.status in ACTIVE:
                    self._finish('canceled' if self.cancel_requested else 'rejected','Nav2 rejeitou a meta')
                return
            if stale:
                if token==self.token:
                    self.cancel_requested=True
                    if self.status in ACTIVE:
                        if self.node.stop_requested or epoch!=self.node.motion_epoch:
                            self._finish('canceled','Meta aceita após parada; cancelada sem liberar motores')
                        else:
                            self.status='canceling';self.cancel_time=time.monotonic();self.handle=handle
                            self._bump_rev()
                self._request_cancel(handle,token)
            else:
                self.handle=handle;self.status='navigating';self.detail='Navegando com Nav2'
                self._bump_rev()
            try:
                handle.get_result_async().add_done_callback(lambda f:self._result(f,token,epoch))
            except Exception:
                if token==self.token and self.status in ACTIVE:
                    self._finish('failed','Não foi possível acompanhar o resultado Nav2; parada solicitada',block_motion=True)

    def _feedback(self,msg,token):
        with self.lock:
            if token==self.token and self.status=='navigating':
                distance=float(msg.feedback.distance_remaining)
                pose=getattr(msg.feedback,'current_pose',None);error=None;geometric_distance=None
                if pose is not None and pose.header.frame_id.lstrip('/')==self.frame:
                    p=pose.pose.position
                    if math.isfinite(p.x) and math.isfinite(p.y):
                        geometric_distance=math.hypot(self.goal['x']-p.x,self.goal['y']-p.y)
                # NavigateToPose can emit its default zero distance before the
                # first path exists. It must not become an unbeatable minimum
                # and cancel a moving chair 30 s later. A path cannot be shorter
                # than the straight-line distance (allow feedback discretization).
                valid_distance=math.isfinite(distance) and distance>=0 and (
                    distance>.01 if geometric_distance is None else distance+.35>=geometric_distance)
                if valid_distance and distance<self.best_remaining-.15:
                    self.best_remaining=distance;self.progress_time=time.monotonic()
                if geometric_distance is not None and geometric_distance<.35:
                    q=pose.pose.orientation
                    yaw=math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))
                    error=abs(math.atan2(math.sin(self.goal['yaw']-yaw),math.cos(self.goal['yaw']-yaw)))
                    if math.isfinite(error) and error<self.best_heading_error-.03:
                        self.best_heading_error=error;self.progress_time=time.monotonic()
                self.feedback={'distance_remaining':round(distance,3) if valid_distance else None,
                               'recoveries':msg.feedback.number_of_recoveries,
                               'heading_error_rad':round(error,3) if error is not None and math.isfinite(error) else None}
                self._bump_rev()

    def _finish(self,status,detail,code=None,*,block_motion=False,telemetry=None):
        """Chamado sob lock; snapshot transmite resultados sem esperar a Action."""
        self.status=status;self.detail=detail;self.handle=None;self.safe_time=0.0
        self.aligned_approach = None
        self.aligned_stage2_target = None
        self.settling_last_reason = None
        if block_motion:self.requires_stop=True
        event = {'event':'EVENT_NAVIGATION_RESULT','token':self.token,
                 'status':status,'ros_status':code,'detail':detail,
                 'received_monotonic_s':time.monotonic(),
                 'goal':getattr(self,'goal',None)}
        if isinstance(telemetry, dict):
            event.update(telemetry)
        self.events=[*(getattr(self,'events',[])[-15:]),event]
        self._bump_rev()

    def _result(self,future,token,epoch=None):
        lost_result=False
        payload=None
        try:
            result=future.result();code=result.status
            payload=getattr(result,'result',None)
        except Exception:code=None;lost_result=True

        with self.lock:
            if token != self.token or self.status not in ACTIVE:
                return
            stage2_target_snapshot = getattr(self, 'aligned_stage2_target', None)
            goal_ref_snapshot = dict(self.goal) if isinstance(getattr(self, 'goal', None), dict) else None

        # Sample optional Stage-2 terminal TF error outside node.lock.
        precomputed_stage2_tf = None
        if (stage2_target_snapshot is not None
                and goal_ref_snapshot is not None
                and all(k in goal_ref_snapshot for k in ('x', 'y', 'yaw'))):
            try:
                tf, _, age, tf_interpolated = self._lookup_interpolated_tf(
                    self.frame, self._base_frame(), 500_000_000)
                if tf is not None:
                    t = tf.transform.translation
                    q = tf.transform.rotation
                    yaw = math.atan2(2 * (q.w*q.z + q.x*q.y), 1 - 2 * (q.y*q.y + q.z*q.z))
                    xy_err = math.hypot(t.x - goal_ref_snapshot['x'], t.y - goal_ref_snapshot['y'])
                    yaw_err = abs(math.remainder(goal_ref_snapshot['yaw'] - yaw, math.tau))
                    if math.isfinite(xy_err) and math.isfinite(yaw_err):
                        precomputed_stage2_tf = {
                            'stage2_terminal_xy_err_m': round(xy_err, 4),
                            'stage2_terminal_yaw_err_rad': round(yaw_err, 4),
                            'tf_age_ms': round(age / 1e6, 2),
                            'tf_interpolated': tf_interpolated,
                        }
            except Exception:
                pass

        continue_table = False
        with self.node.lock, self.lock:
            if token != self.token:
                return
            # Stop/cancel wins even if the server finishes at the same instant.
            if self.status not in ACTIVE:
                return
            canceled = (getattr(self, 'cancel_requested', False) or self.node.stop_requested or
                        (epoch is not None and epoch != self.node.motion_epoch))
            status = 'canceled' if canceled else {GoalStatus.STATUS_SUCCEEDED: 'succeeded', GoalStatus.STATUS_CANCELED: 'canceled'}.get(code, 'failed')
            if status == 'succeeded' and getattr(self, 'aligned_approach', None) is not None:
                if self.aligned_approach[0] == 'handle':
                    self.status = 'settling'
                    self.detail = 'Alinhamento concluído; aguardando localização atual e parada da cadeira'
                    self.alignment_result_at = time.monotonic()
                    self.alignment_result_stamp = self.node.get_clock().now()
                    self.alignment_epoch = epoch
                    self.settling_last_reason = 'awaiting_fresh_odom'
                    self.handle = None
                    self.safe_time = 0.
                    self._bump_rev()
                    return
                self.handle = None
                self.safe_time = 0.
                continue_table = True
            else:
                stage2_target = getattr(self, 'aligned_stage2_target', None)
                stage2_telemetry = None
                if stage2_target is not None:
                    stage2_telemetry = {'handoff_stage': f'stage2_{stage2_target}'}
                    if precomputed_stage2_tf is not None and stage2_target == stage2_target_snapshot:
                        stage2_telemetry.update(precomputed_stage2_tf)
                detail = 'Sem resposta de resultado Nav2; parada solicitada' if lost_result else {'succeeded': 'Destino alcançado', 'canceled': 'Missão cancelada'}.get(status, 'Nav2 encerrou com falha')
                if status == 'canceled' and getattr(self, 'cancel_reason', ''):
                    detail = self.cancel_reason
                error_code = getattr(payload, 'error_code', None)
                error_msg = str(getattr(payload, 'error_msg', '') or '')[:1000]
                no_valid_control = status == 'failed' and error_code == FollowPath.Result.NO_VALID_CONTROL
                if status == 'failed' and error_msg:
                    detail = f'Nav2: {error_msg}'
                elif no_valid_control:
                    detail = 'O controlador Nav2 não encontrou um comando de movimento válido'
                result_telemetry = dict(stage2_telemetry) if isinstance(stage2_telemetry, dict) else {}
                result_telemetry.update(error_code=error_code, error_msg=error_msg)
                if no_valid_control:
                    result_telemetry['failure_reason'] = 'no_valid_control'
                self._finish(status, detail, code, block_motion=lost_result, telemetry=result_telemetry)
        if continue_table:
            self._continue_aligned_approach(token, epoch)

    def _request_cancel(self,handle,token):
        if self._shadow_mode():
            return  # read-only: shadow mode never sends DDS cancel requests (and never owns a goal)
        try:
            handle.cancel_goal_async().add_done_callback(lambda f:self._cancel_ack(f,token))
        except Exception:
            with self.lock:
                if token == self.token and (self.status in ACTIVE or self.status == 'canceled'):
                    self._finish('failed','Falha ao solicitar cancelamento; parada solicitada',block_motion=True)

    def _cancel_ack(self,future,token):
        with self.lock:
            if token != self.token or self.status not in {'canceling', 'canceled'}:
                return
            try:
                accepted = bool(future.result().goals_canceling)
            except Exception:
                accepted = False
            if not accepted:
                self._finish('failed','Nav2 não confirmou o cancelamento; parada solicitada',block_motion=True)

    def cancel(self,*,reason=''):
        with self.lock:
            self.safe_time=0.0
            if self.status not in ACTIVE or self.status=='canceling':return
            if self.status == 'settling':
                self._finish('canceled', reason or 'Missão cancelada após o alinhamento')
                return
            self.cancel_requested=True;self.cancel_time=time.monotonic()
            self.cancel_reason=reason
            self.status='canceling';self.detail=reason or 'Cancelamento solicitado ao Nav2; aguardando resultado'
            self._bump_rev()
            if self.handle is not None:self._request_cancel(self.handle,self.token)
            # Um envio pendente é tratado em _accepted; nunca há espera bloqueante.

    def record_door_clearance(self, stage, portal_id, clearance, *, expected_epoch):
        """Registra o último veto geométrico sem alterar o estado da Action Nav2."""
        with self.node.lock, self.lock:
            if self.node.stop_requested or self.node.motion_epoch != expected_epoch:
                return
            event = {'event': 'EVENT_DOOR_CLEARANCE_BLOCKED', 'token': self.token,
                     'stage': stage, 'portal_id': portal_id, **clearance,
                     'received_monotonic_s': time.monotonic()}
            self.events = [*(getattr(self, 'events', [])[-15:]), event]
            self._bump_rev()

    def snapshot(self):
        stopped = bool(self.node.stop_requested)
        transform = None
        try:
            tf = self.node.mapping.tf.lookup_transform(
                self._odom_frame(), self.frame, rclpy.time.Time()
            )
            q = tf.transform.rotation
            t = tf.transform.translation
            transform = {
                'x': t.x,
                'y': t.y,
                'yaw': math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)),
            }
        except Exception:
            pass
        # Keep DDS graph readiness query outside self.lock so /api/navigation
        # never stalls map/action callbacks.
        client_ready = bool(self.client.server_is_ready())
        with self.lock:
            status = self.status
            detail = self.detail
            token = self.token
            requires_stop = getattr(self, 'requires_stop', False)
            ready = client_ready and bool(self.navigator_active)
            has_grid = self.grid is not None
            goal = self.goal
            feedback = self.feedback
            meta = self.meta
            plan = self.plan
            route_poses = getattr(self, 'route_poses', ())
            base_action = getattr(self, 'action_name', '')
            action_name = getattr(self, 'route_action_name', base_action) if route_poses else base_action
            events = self.events
        if status == 'idle' and has_grid and ready:
            detail = 'Mapa recebido; escolha um destino em área livre'
        if stopped:
            detail += ' · Parada ativa: use Liberar controle'
        return {
            'status': status,
            'detail': detail,
            'active': status in ACTIVE,
            'token': token,
            'stop_latched': stopped,
            'requires_stop': requires_stop,
            'server_ready': ready,
            'goal': dict(goal) if isinstance(goal, dict) else goal,
            'feedback': dict(feedback),
            'grid': dict(meta) if isinstance(meta, dict) else meta,
            'plan': list(plan),
            'map_to_odom': transform,
            'action_name': action_name,
            'waypoints': list(route_poses),
            'events': list(events),
        }

    def cached_snapshot(self, max_age_s: float = 0.1, *, include_json_bytes: bool = False):
        """Lightweight cached snapshot for high-frequency /api/navigation polling.

        Invalidates immediately on any navigation state, map version, safety
        stop, or lifecycle transition without holding self.lock or re-running
        TF/DDS queries and JSON serialization on unchanged polls.
        """
        now = time.monotonic()
        stopped = bool(self.node.stop_requested)
        cache_key = (
            getattr(self, '_state_rev', 0),
            getattr(self, 'version', 0),
            getattr(self, 'status', 'idle'),
            getattr(self, 'detail', ''),
            getattr(self, 'token', 0),
            stopped,
            bool(getattr(self, 'requires_stop', False)),
            bool(getattr(self, 'navigator_active', False)),
            getattr(self, 'grid', None) is not None,
        )
        cache_lock = getattr(self, '_snapshot_cache_lock', None) or nullcontext()
        if max_age_s > 0.0:
            with cache_lock:
                cached = getattr(self, '_snapshot_cache', None)
                if (cached is not None
                        and cached['key'] == cache_key
                        and 0.0 <= now - cached['at'] <= max_age_s):
                    if include_json_bytes:
                        raw = cached['json_bytes']
                        if raw is None:
                            raw = json.dumps(
                                cached['data'], ensure_ascii=False, separators=(',', ':')
                            ).encode('utf-8')
                            cached['json_bytes'] = raw
                        return dict(cached['data']), raw
                    return dict(cached['data'])
        data = self.snapshot()
        raw = (
            json.dumps(data, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
            if include_json_bytes else None
        )
        with cache_lock:
            self._snapshot_cache = {
                'key': cache_key,
                'at': now,
                'data': data,
                'json_bytes': raw,
            }
        return (dict(data), raw) if include_json_bytes else dict(data)

    def map_png_snapshot(self):
        """Return (version, png_bytes) with an O(1) lock read for /api/navigation/map.png."""
        with self.lock:
            return getattr(self, 'version', 0), getattr(self, 'png', b'')

    def clear_session(self):
        with self.lock:
            self.token += 1
            self.status='idle';self.detail='Novo mapa: aguardando SLAM'
            self.grid=None;self.meta=None;self.png=b'';self.version+=1
            self._costmap_data=None
            self._local_costmap_data = None
            self.goal=None;self.feedback={};self.plan=[];self.handle=None
            self.route_poses=[]
            self.aligned_approach = None
            self.aligned_stage2_target = None
            self.settling_last_reason = None
            self.cancel_requested=False;self.events=[];self.requires_stop=False
            self.safe_command=Twist();self.safe_time=0
            self._bump_rev()

    def export_map(self):
        """Mapa ROS reutilizável; preserva livre/ocupado/desconhecido sem inventar área."""
        with self.lock:
            if self.grid is None:raise ValueError('Aguardando mapa SLAM')
            grid=self.grid.copy();meta=dict(self.meta)
        pixels=np.full(grid.shape,205,dtype=np.uint8)
        pixels[(grid>=0)&(grid<25)]=254;pixels[grid>=65]=0
        pgm=f'P5\n{grid.shape[1]} {grid.shape[0]}\n255\n'.encode()+np.flipud(pixels).tobytes()
        yaml=(f'image: map.pgm\nmode: trinary\nresolution: {meta["resolution"]}\n'
              f'origin: [{meta["origin"][0]}, {meta["origin"][1]}, 0.0]\n'
              'negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n')
        stream=io.BytesIO()
        with zipfile.ZipFile(stream,'w',zipfile.ZIP_DEFLATED) as archive:
            archive.writestr('map.pgm',pgm);archive.writestr('map.yaml',yaml)
            archive.writestr('metadata.json',json.dumps(dict(meta,source='ros_slam_occupancy_grid',partial=True),indent=2))
        return stream.getvalue()
