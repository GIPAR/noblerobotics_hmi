"""Odometry-closed turn for non-holonomic relative instructions; no model calls."""
import math
import os
import time


def _env_flag(name: str) -> bool:
    raw = os.getenv(name)
    return bool(raw and raw.strip().lower() in {'1', 'true', 'yes', 'on'})


def _node_profile(node):
    profile = getattr(node, 'runtime_profile', None)
    if profile is None or not isinstance(getattr(profile, 'mode', None), str):
        return None
    return profile


def _may_publish_cmd(node) -> bool:
    profile = _node_profile(node)
    if profile is not None:
        raw = getattr(profile, 'may_publish_cmd_vel', None)
        if isinstance(raw, bool):
            return raw
        if getattr(profile, 'shadow_mode', True) is not False:
            return False
        return getattr(profile, 'actuation_owner', None) == 'safety_bridge'
    if _env_flag('NARA_SHADOW_MODE'):
        return False
    if os.getenv('NARA_ACTUATION_OWNER', '').strip() == 'base_nav2':
        return False
    return True


def _direct_turn_block_reason(node) -> str:
    profile = _node_profile(node)
    shadow = (
        getattr(profile, 'shadow_mode', False) is not False
        if profile is not None
        else _env_flag('NARA_SHADOW_MODE')
    )
    if shadow:
        return '[MODO SOMBRA] Nenhum comando de velocidade é enviado: cadeira em modo somente leitura'
    return 'Comando de velocidade direto desabilitado: a base Nav2/micro-ROS da cadeira controla a tração'


def _bridge_required(node) -> bool:
    return _may_publish_cmd(node)


def _single_lidar(node) -> bool:
    profile = _node_profile(node)
    if profile is not None:
        return getattr(profile, 'single_lidar_360', False) is True
    if getattr(node, 'single_lidar_360', False) is True:
        return True
    return _env_flag('NARA_SINGLE_LIDAR_360')


def turn_by_angle(node, angle_rad: float, expected_epoch: int, *, deadline=math.inf, abort=None):
    if not math.isfinite(angle_rad) or not 0 < abs(angle_rad) <= math.pi:
        return False, 'Ângulo de giro inválido.'
    if not _may_publish_cmd(node):
        return False, _direct_turn_block_reason(node)
    sign = 1 if angle_rad > 0 else -1
    scan_keys = ('front',) if _single_lidar(node) else ('front', 'rear')
    require_bridge = _bridge_required(node)
    started = last_progress = time.monotonic()
    with node.lock:
        previous_yaw = node.current_yaw
    turned = best = 0.
    waiting_since = None

    def finish(ok, message):
        node.publish_twist(0., 0., expected_epoch=expected_epoch)
        node.last_decision['turned_angle_deg'] = round(math.degrees(turned), 2)
        return ok, message

    until = min(started + 30., deadline)
    while time.monotonic() < until:
        if abort is not None and abort():
            return finish(False, 'Giro de observação interrompido; avanço não iniciado.')
        now = time.monotonic()
        with node.lock:
            interrupted = node.stop_requested or node.motion_epoch != expected_epoch
            yaw = node.current_yaw
            scan_times = getattr(node, 'scan_times', None) or {}
            stale = now - node.odom_received > .5 or any(
                now - scan_times.get(k, 0.0) > .5 for k in scan_keys)
            bridge_stale = (now - node.safety_bridge_time > .5) if require_bridge else False
        if interrupted:
            return finish(False, 'Giro cancelado pela parada; avanço não iniciado.')
        if stale or bridge_stale:
            node.publish_twist(0., 0., expected_epoch=expected_epoch)
            waiting_since = waiting_since or now
            if now - waiting_since > 5:
                return finish(False, 'Sensores ou comunicação indisponíveis durante o giro; avanço não iniciado.')
            time.sleep(.1)
            continue
        waiting_since = None
        turned += sign * math.atan2(math.sin(yaw - previous_yaw), math.cos(yaw - previous_yaw))
        previous_yaw = yaw
        remaining = abs(angle_rad) - turned
        if remaining <= math.radians(2):
            return finish(True, f'Giro medido: {math.degrees(turned):.1f}°.')
        if turned - best > .015:
            best = turned; last_progress = now
        if now - last_progress > 8:
            return finish(False, 'Sem progresso no giro; avanço não iniciado. Verifique o espaço ao redor da cadeira.')
        if not node.publish_twist(0., sign * min(.35, max(.08, remaining)), expected_epoch=expected_epoch):
            return finish(False, f'Giro bloqueado: {node.safety_reason}. Avanço não iniciado.')
        time.sleep(.1)
    return finish(False, 'Tempo limite do giro; avanço não iniciado.')
