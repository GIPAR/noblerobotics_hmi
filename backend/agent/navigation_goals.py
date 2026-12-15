"""Sensor-frame destinations, obstacle detour consent, and table edge fallback."""
import math
import copy
import threading
import time
import uuid
from backend.agent.door_dialogue import same_scene


_PENDING_NAV_LOCK = threading.Lock()
_PENDING_NAV_CAPACITY = 64


def free_pose(node,pose):
    from nara_navigation import footprint_is_free
    nav=node.navigation
    with nav.lock:
        return nav.grid is not None and nav.meta is not None and footprint_is_free(
            nav.grid,nav.meta['origin'],nav.meta['resolution'],*pose)


ZERO_DISPLACEMENT_MIN_M = 0.35
ZERO_DISPLACEMENT_MIN_YAW_DEG = 15.0


def _pose_delta(a, b) -> tuple[float, float]:
    dist = math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))
    dyaw_deg = abs(math.degrees(math.atan2(
        math.sin(float(a[2]) - float(b[2])),
        math.cos(float(a[2]) - float(b[2])),
    )))
    return dist, dyaw_deg


def _live_pose_with_stamp(node) -> tuple[tuple[float, float, float] | None, float]:
    mapping = getattr(node, 'mapping', None)
    memory = getattr(mapping, 'memory', None) if mapping is not None else None
    if memory is not None:
        raw = getattr(memory, 'latest_pose', None)
        stamp = float(getattr(memory, 'latest_pose_received_monotonic_s', 0.0) or 0.0)
        if (
            isinstance(raw, (list, tuple))
            and len(raw) >= 3
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in raw[:3])
        ):
            return (float(raw[0]), float(raw[1]), float(raw[2])), stamp
    if mapping is not None and callable(getattr(mapping, 'snapshot', None)):
        try:
            snap = mapping.snapshot(0)
            raw = (snap.get('semantic_memory') or {}).get('last_visit_pose') if isinstance(snap, dict) else None
            if (
                isinstance(raw, (list, tuple))
                and len(raw) >= 3
                and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in raw[:3])
            ):
                return (float(raw[0]), float(raw[1]), float(raw[2])), 0.0
        except Exception:
            pass
    rx = getattr(node, 'current_x', None)
    ry = getattr(node, 'current_y', None)
    ryaw = getattr(node, 'current_yaw', None)
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in (rx, ry, ryaw)):
        return (float(rx), float(ry), float(ryaw)), float(getattr(node, 'odom_received', 0.0) or 0.0)
    return None, 0.0


def places(snapshot):
    memory=snapshot.get('semantic_memory',{})
    return [r for r in memory.get('regions',[]) if not r.get('legacy') and
            r.get('name') and (r.get('user_named') or (r.get('room_type') not in (None,'desconhecido') and r.get('summary_evidence_sufficient')))]


def resolve_place_or_viewpoint_pose(
    node,
    region_id: str | None = None,
    *,
    current_pose=None,
    min_displacement_m: float = 1.0,
    min_visible_doors: int | None = None,
) -> tuple[tuple[float, float, float] | None, str]:
    """Resolve a free recorded robot pose for a mapped place or episodic multi-door viewpoint.

    Never returns a zero-displacement pose (< 0.35 m & < 15 deg) when already in the target
    region: selects a distinct prior breadcrumb/keyframe or returns an honest refusal reason.
    """
    snapshot = node.mapping.snapshot(1)
    if snapshot.get('persistence', {}).get('localization') == 'awaiting_slam_relocalization':
        return None, 'awaiting_relocalization'
    memory = snapshot.get('semantic_memory', {})
    frame = node.navigation.frame
    cur_pose = current_pose
    if cur_pose is None:
        raw_cur = memory.get('last_visit_pose')
        if (
            isinstance(raw_cur, (list, tuple))
            and len(raw_cur) >= 3
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in raw_cur[:3])
        ):
            cur_pose = (float(raw_cur[0]), float(raw_cur[1]), float(raw_cur[2]))

    breadcrumbs = [
        b for b in (memory.get('breadcrumbs') or [])
        if isinstance(b, dict)
        and b.get('frame_id') == frame
        and all(isinstance(b.get(k), (int, float)) and math.isfinite(b[k]) for k in ('x', 'y', 'yaw'))
    ]

    # Mode 1: Episodic multi-door viewpoint query (e.g. "quando conseguia ver as duas portas")
    if min_visible_doors is not None and min_visible_doors >= 1:
        scoped = [
            b for b in reversed(breadcrumbs)
            if int(b.get('visible_door_count', 0)) >= int(min_visible_doors)
            and (not region_id or region_id == '__episodic_viewpoint__' or b.get('region_id') == region_id)
        ]
        if not scoped and region_id and region_id != '__episodic_viewpoint__':
            scoped = [
                b for b in reversed(breadcrumbs)
                if int(b.get('visible_door_count', 0)) >= int(min_visible_doors)
            ]
        if not scoped:
            return None, 'no_matching_viewpoint'
        # If the robot is ALREADY at the latest matching multi-door viewpoint (< 0.35 m and < 15°),
        # refuse honestly (Zero-Displacement Ban) rather than oscillating in place or bouncing back.
        if cur_pose is not None:
            latest_bc = (float(scoped[0]['x']), float(scoped[0]['y']), float(scoped[0]['yaw']))
            d_latest_m, d_latest_deg = _pose_delta(latest_bc, cur_pose)
            if d_latest_m < ZERO_DISPLACEMENT_MIN_M and d_latest_deg < ZERO_DISPLACEMENT_MIN_YAW_DEG:
                return None, 'already_at_viewpoint'
        already_there = False
        # Pass 1: strictly prefer a spatially distinct prior viewpoint (>= 0.80 m, then >= 0.35 m)
        # so we physically return along the corridor instead of spinning in place at 0.0 m.
        for threshold_m in (max(0.80, float(min_displacement_m) * 0.8), ZERO_DISPLACEMENT_MIN_M):
            for bc in scoped:
                cand = (float(bc['x']), float(bc['y']), float(bc['yaw']))
                if cur_pose is not None:
                    d_m, d_deg = _pose_delta(cand, cur_pose)
                    if d_m < ZERO_DISPLACEMENT_MIN_M and d_deg < ZERO_DISPLACEMENT_MIN_YAW_DEG:
                        already_there = True
                        continue
                    if d_m < threshold_m:
                        continue
                if free_pose(node, cand):
                    return cand, 'episodic_viewpoint'
        # Pass 2: only if no spatially distant 2-door viewpoint exists at all, allow in-place heading
        # restoration when heading differs significantly (>= 35°) and robot isn't already facing it.
        if not already_there:
            for bc in scoped:
                cand = (float(bc['x']), float(bc['y']), float(bc['yaw']))
                if cur_pose is not None:
                    _, d_deg = _pose_delta(cand, cur_pose)
                    if d_deg < 35.0:
                        already_there = True
                        continue
                if free_pose(node, cand):
                    return cand, 'episodic_viewpoint'
        return None, ('already_at_viewpoint' if already_there else 'no_free_viewpoint')

    # Mode 2: Mapped place navigation (never returns a 0 m no-op in the current region!)
    valid_places = places(snapshot)
    active_region = memory.get('active_region')
    if not region_id or (not any(p['id'] == region_id for p in valid_places) and region_id != active_region):
        return None, 'unknown_place'

    bc_region = [b for b in reversed(breadcrumbs) if b.get('region_id') == region_id]
    kf_region = []
    for f in reversed(memory.get('keyframes', [])):
        p = f.get('pose', {})
        if f.get('region_id') != region_id or f.get('legacy') or p.get('frame_id') != frame:
            continue
        pose = (p.get('x'), p.get('y'), p.get('yaw'))
        if all(isinstance(v, (int, float)) and math.isfinite(v) for v in pose):
            kf_region.append({
                'x': float(pose[0]),
                'y': float(pose[1]),
                'yaw': float(pose[2]),
                'visible_door_count': 0,
                'context_role': f.get('context_role', 'interior'),
            })
    all_candidates = [*bc_region, *kf_region]
    if not all_candidates:
        return None, 'no_recorded_pose'

    already_in_region = bool(cur_pose is not None and active_region == region_id)
    if already_in_region:
        # Prefer a distinct open corridor / multi-door viewpoint >= 1.0 m away (within 12 m),
        # never the robot's current pose!
        distinct_near = []
        for cand_rec in all_candidates:
            cand = (float(cand_rec['x']), float(cand_rec['y']), float(cand_rec['yaw']))
            d_m, _ = _pose_delta(cand, cur_pose)
            if max(0.80, float(min_displacement_m)) <= d_m <= 12.0 and free_pose(node, cand):
                distinct_near.append((cand_rec, cand, d_m))
        if distinct_near:
            # Prefer most recent candidate with >= 2 visible doors or non-door-transition role
            preferred = next(
                (item for item in distinct_near[:8] if int(item[0].get('visible_door_count', 0)) >= 2),
                None,
            ) or next(
                (item for item in distinct_near[:8] if item[0].get('context_role') != 'door_transition'),
                distinct_near[0],
            )
            return preferred[1], 'distinct_region_pose'
        for threshold_m in (0.80, 0.45):
            for cand_rec in all_candidates:
                cand = (float(cand_rec['x']), float(cand_rec['y']), float(cand_rec['yaw']))
                d_m, _ = _pose_delta(cand, cur_pose)
                if d_m >= threshold_m and free_pose(node, cand):
                    return cand, 'distinct_region_pose'
        return None, 'already_at_place'

    # Navigating to a DIFFERENT mapped region: pick latest free interior/recorded pose
    for cand_rec in all_candidates:
        cand = (float(cand_rec['x']), float(cand_rec['y']), float(cand_rec['yaw']))
        if cur_pose is not None:
            d_m, d_deg = _pose_delta(cand, cur_pose)
            if d_m < ZERO_DISPLACEMENT_MIN_M and d_deg < ZERO_DISPLACEMENT_MIN_YAW_DEG:
                continue
        if free_pose(node, cand):
            return cand, 'mapped_place'
    return None, 'no_free_pose'


def place_pose(node,region_id,*,min_displacement_m=1.0,min_visible_doors=None):
    pose, _ = resolve_place_or_viewpoint_pose(
        node,
        region_id,
        min_displacement_m=min_displacement_m,
        min_visible_doors=min_visible_doors,
    )
    return pose


def navigate(node,pose,epoch,*,lang='pt-BR',check_displacement=True):
    from backend.agent.locale import tr
    start_pose, start_stamp = _live_pose_with_stamp(node)
    goal_dist = None
    if check_displacement and start_pose is not None:
        goal_dist, goal_dyaw = _pose_delta(pose, start_pose)
        if goal_dist < ZERO_DISPLACEMENT_MIN_M and goal_dyaw < ZERO_DISPLACEMENT_MIN_YAW_DEG:
            return tr(
                lang,
                'Você já está praticamente nesse ponto (deslocamento inferior a 0,35 m). Indique outro ponto de referência ou direção para eu me mover.',
                'You are already practically at that spot (under 0.35 m away). Please specify another reference point or direction to move.',
            )
    accepted,reason=node.navigation.send_nav2_goal(*pose,expected_epoch=epoch)
    if not accepted:return 'Navegação não iniciada: '+reason
    deadline=time.monotonic()+120
    while node.navigation.active and time.monotonic()<deadline:
        if node.stop_requested or node.motion_epoch!=epoch:
            node.navigation.cancel();return 'Navegação cancelada pela parada.'
        time.sleep(.1)
    result=node.navigation.snapshot()
    if result['status']=='succeeded':
        if check_displacement and start_pose is not None and goal_dist is not None and goal_dist >= 0.50:
            end_pose, end_stamp = _live_pose_with_stamp(node)
            if end_pose is not None and end_stamp > start_stamp:
                moved_m, moved_deg = _pose_delta(end_pose, start_pose)
                if moved_m < ZERO_DISPLACEMENT_MIN_M and moved_deg < ZERO_DISPLACEMENT_MIN_YAW_DEG:
                    return tr(
                        lang,
                        f'O Nav2 encerrou sem deslocar a cadeira até o destino pedido (deslocamento medido {moved_m:.2f} m). Verifique obstáculos ou informe outra direção.',
                        f'Nav2 finished without moving the wheelchair to the requested destination (measured displacement {moved_m:.2f} m). Check for obstacles or give another direction.',
                    )
        return tr(
            lang,
            'Destino alcançado; conclusão confirmada pelo Nav2.',
            'Destination reached; completion confirmed by Nav2.',
        )
    node.navigation.cancel()
    return 'Não consegui concluir o caminho: '+result.get('detail',result['status'])


def offer_detour(agent,state,result):
    goal=state.get('original_goal');key=state.get('conversation_id');node=agent.ros_node
    if not goal or not key or node.stop_requested or state['motion_epoch']!=node.motion_epoch:return result
    if not free_pose(node,goal):return result+' O ponto final não está livre no mapa; não vou propor um desvio até ele.'
    from backend.agent.context import scene_identity
    snapshot=node.mapping.snapshot(1)
    scene=scene_identity(node,snapshot)
    if not scene.get('pose'):return result
    lock = getattr(agent, '_pending_nav_lock', _PENDING_NAV_LOCK)
    with lock:
        if not hasattr(agent,'pending_navigation'):agent.pending_navigation={}
        if key not in agent.pending_navigation and len(agent.pending_navigation) >= _PENDING_NAV_CAPACITY:
            oldest = min(agent.pending_navigation, key=lambda k: agent.pending_navigation[k].get('time', 0.0))
            agent.pending_navigation.pop(oldest, None)
        agent.pending_navigation[key]={'id':uuid.uuid4().hex,'goal':list(goal),'scene':copy.deepcopy(scene),'time':time.monotonic()}
    # Object labels require spatial association; a generic camera label is not
    # asserted as the cause of a LiDAR stop.
    return result+' Deseja que eu tente contornar o obstáculo pelo Nav2 para chegar ao ponto final originalmente pedido?'


class TableApproachFallback:
    """Deterministic, LLM-independent alternate-edge coordinator for table approach.

    Strictly scoped to (owner, table_id, map_id, generation, frame_id, epoch).
    Never invents coordinates and halts permanently on e-stop, epoch, or map change.
    """

    def __init__(self, *, owner, table_id, map_id, generation, frame_id, epoch, max_edge_attempts=3):
        self.owner = owner
        self.table_id = table_id
        self.map_id = map_id
        self.generation = generation
        self.frame_id = frame_id
        self.epoch = epoch
        self.max_edge_attempts = max(1, int(max_edge_attempts))
        self.attempted_goals = []
        self.excluded_edges = set()
        self.excluded_spots = []  # [{'x', 'y', 'yaw', 'edge', 'radius_m'}]

    @staticmethod
    def edge_key(goal: dict) -> str:
        """Rotation/translation-invariant edge identifier derived strictly from candidate yaw."""
        explicit = goal.get('edge_id')
        if isinstance(explicit, str) and explicit:
            return explicit
        yaw = float(goal.get('yaw', 0.0))
        if not math.isfinite(yaw):
            return 'unknown'
        # Quantize inward facing direction into ~15-degree sectors.
        sector = round(math.atan2(math.sin(yaw), math.cos(yaw)) / (math.pi / 12.0)) % 24
        return f'edge-{sector}'

    @classmethod
    def stratified_survey(cls, options: list[dict], limit: int = 24) -> list[dict]:
        """Select up to `limit` candidates covering every distinct reachable table edge."""
        if not options or len(options) <= limit:
            return list(options[:limit])
        buckets = []
        index_by_edge = {}
        for opt in options:
            key = cls.edge_key(opt)
            if key not in index_by_edge:
                index_by_edge[key] = len(buckets)
                buckets.append([])
            buckets[index_by_edge[key]].append(opt)
        if len(buckets) == 1:
            return list(options[:limit])
        selected = []
        offset = 0
        while len(selected) < limit:
            progressed = False
            for bucket in buckets:
                if offset < len(bucket) and len(selected) < limit:
                    selected.append(bucket[offset])
                    progressed = True
            if not progressed:
                break
            offset += 1
        return selected

    @staticmethod
    def _is_lateral_leg_clip(clearance_result: dict | None) -> bool:
        """Return True iff measured surface hits sit strictly on one outer lateral leg band."""
        if not isinstance(clearance_result, dict):
            return False
        bounds = clearance_result.get('surface_local_bounds_m')
        if not (isinstance(bounds, (list, tuple)) and len(bounds) == 2):
            return False
        try:
            v_min = float(bounds[0][1])
            v_max = float(bounds[1][1])
        except (TypeError, ValueError, IndexError):
            return False
        if not (math.isfinite(v_min) and math.isfinite(v_max)):
            return False
        from nara_safety import FOOTPRINT
        # Strictly confined to either right edge band [ymin, ymin+0.08] or left edge band [ymax-0.08, ymax]
        return (v_max <= FOOTPRINT[2] + 0.08) or (v_min >= FOOTPRINT[3] - 0.08)

    def record_attempt(self, goal: dict, clearance_result: dict | None = None, *, failed: bool = False):
        """Record a dispatched or failed table bay; exclude narrow spot on leg clip or whole edge."""
        edge = self.edge_key(goal)
        entry = {
            'x': float(goal['x']),
            'y': float(goal['y']),
            'yaw': float(goal['yaw']),
            'edge': edge,
            'status': (clearance_result or {}).get('status'),
        }
        same_as_last = bool(
            self.attempted_goals
            and math.hypot(self.attempted_goals[-1]['x'] - entry['x'], self.attempted_goals[-1]['y'] - entry['y']) < 1e-4
            and abs(math.remainder(self.attempted_goals[-1]['yaw'] - entry['yaw'], math.tau)) < 1e-4
        )
        if same_as_last:
            self.attempted_goals[-1].update(entry)
        else:
            self.attempted_goals.append(entry)
        if not failed:
            return
        if self._is_lateral_leg_clip(clearance_result):
            # Allow one shifted slot on the same edge away from the clipped corner leg.
            self.excluded_spots.append({**entry, 'radius_m': 0.25})
        else:
            self.excluded_edges.add(edge)
            self.excluded_spots.append({**entry, 'radius_m': 0.75})

    def can_retry(self, scene: dict) -> bool:
        """Check continuity invariants before considering any alternate table edge."""
        if not isinstance(scene, dict):
            return False
        if len(self.attempted_goals) >= self.max_edge_attempts:
            return False
        if scene.get('stop_latched') is True:
            return False
        return (
            scene.get('map_id') == self.map_id
            and scene.get('generation') == self.generation
            and scene.get('frame_id') == self.frame_id
            and scene.get('epoch') == self.epoch
        )

    def filter_candidates(self, options: list[dict]) -> list[dict]:
        """Exclude failed edges and blocked bay spots while preserving alternate free edges."""
        remaining = []
        for opt in options:
            edge = self.edge_key(opt)
            if edge in self.excluded_edges:
                continue
            ox, oy, oyaw = float(opt['x']), float(opt['y']), float(opt['yaw'])
            blocked = False
            for spot in self.excluded_spots:
                same_facing = abs(math.remainder(oyaw - spot['yaw'], math.tau)) < 0.35
                if same_facing and math.hypot(ox - spot['x'], oy - spot['y']) < spot['radius_m']:
                    blocked = True
                    break
            if not blocked:
                remaining.append(opt)
        return remaining

    @staticmethod
    def rank_candidates(options: list[dict], clearances: list[str], *, allow_occupied: bool = False) -> list[tuple[dict, str]]:
        """Rank observed_free before unknown; enforce hard occupied veto by default."""
        priority = {'observed_free': 0, 'unknown': 1, 'occupied': 2}
        pairs = list(zip(options, clearances))
        if not allow_occupied:
            pairs = [(opt, status) for opt, status in pairs if status != 'occupied']
        return sorted(pairs, key=lambda pair: priority.get(pair[1], 1))
