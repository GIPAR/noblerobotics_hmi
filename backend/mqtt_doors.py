"""Optional MQTT smart-door adapter (IoT-PedroPSS ``nara/porta/<sala>/...`` protocol).

Activated ONLY when ``NARA_MQTT_DOORS_BROKER`` is configured. ``paho-mqtt`` is imported
lazily; when it is not installed the adapter degrades to ``available=False`` without
raising. Protocol (mirrors ``smartworld/door_infra.py`` + ``door_requester.py``):

* infra -> robot (subscribed, validated strictly):
  ``nara/porta/<sala>/anuncio``  retained geometry/state announcement
  ``nara/porta/<sala>/status``   retained measured state (ABERTA/FECHADA/...)
  ``nara/porta/<sala>/resposta`` answer to a PERGUNTA (``pode``, ``motivo``, ``pedido_t``)
* robot -> infra (published only when NOT in shadow mode, rate-limited per door):
  ``nara/porta/<sala>/request``  ``{"acao": "ABRIR"|"FECHAR", "sala", "t"}``
  ``nara/porta/<sala>/pedido``   ``{"acao": "PERGUNTA", "sala", "t"}``

The adapter never moves the wheelchair and never treats an MQTT state as a clearance
verdict: it only reports infrastructure claims. Crossing still requires the robot's own
perception (portal geometry + aperture) as before.
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
import threading
import time
from collections import deque
from typing import Any, Callable, Deque, Dict, List, Mapping, Optional

LOGGER = logging.getLogger('nara.mqtt_doors')

ROOM_ID_RE = re.compile(r'^[a-z0-9_-]{1,40}\Z')
TOPIC_RE = re.compile(r'^nara/porta/([^/]{1,64})/(anuncio|status|resposta)\Z')
SUBSCRIPTIONS = ('nara/porta/+/anuncio', 'nara/porta/+/status', 'nara/porta/+/resposta')
MAX_PAYLOAD_BYTES = 4096
VALID_STATES = frozenset({'ABERTA', 'FECHADA', 'ABRINDO', 'FECHANDO', 'DESCONHECIDA'})
VALID_CAPABILITIES = frozenset({'PERGUNTA', 'ABRIR', 'FECHAR'})
_FRAME_RE = re.compile(r'^[A-Za-z0-9_./-]{1,64}\Z')
_REQUESTER_RE = re.compile(r'^[A-Za-z0-9_.-]{1,40}\Z')
_HOST_RE = re.compile(r'^[A-Za-z0-9_.:-]{1,253}\Z')


def _env_flag(env: Mapping[str, str], name: str, default: bool = False) -> bool:
    raw = env.get(name)
    if raw is None or not str(raw).strip():
        return default
    return str(raw).strip().lower() in {'1', 'true', 'yes', 'on'}


def _finite(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    num = float(value)
    return num if math.isfinite(num) else None


def valid_room_id(room_id: Any) -> bool:
    return isinstance(room_id, str) and bool(ROOM_ID_RE.fullmatch(room_id))


def _parse_broker(raw: str, default_port: int = 1883) -> tuple[str, int]:
    text = raw.strip()
    for prefix in ('mqtt://', 'tcp://'):
        if text.startswith(prefix):
            text = text[len(prefix):]
    text = text.split('/', 1)[0]
    if '@' in text:  # never keep credentials embedded in the URL
        text = text.rsplit('@', 1)[1]
    host, port = text, default_port
    if text.count(':') == 1:
        host, port_txt = text.split(':', 1)
        if not port_txt.isdigit():
            raise ValueError('Porta MQTT inválida')
        port = int(port_txt)
    if not host or not _HOST_RE.fullmatch(host):
        raise ValueError('Broker MQTT inválido')
    if not 0 < port < 65536:
        raise ValueError('Porta MQTT fora do intervalo')
    return host, port


class MqttDoorAdapter:
    """Thread-safe, bounded, fail-closed MQTT smart-door client."""

    def __init__(
        self,
        broker: str,
        port: int = 1883,
        *,
        shadow_mode: bool = False,
        shadow_check: Optional[Callable[[], bool]] = None,
        client_factory: Optional[Callable[[], Any]] = None,
        clock: Callable[[], float] = time.monotonic,
        rate_limit: int = 5,
        rate_window_s: float = 60.0,
        stale_after_s: float = 6.0,
        max_doors: int = 64,
        keepalive: int = 60,
        username: Optional[str] = None,
        password: Optional[str] = None,
    ) -> None:
        self.broker = broker
        self.port = int(port)
        self.shadow_mode = bool(shadow_mode)
        self._shadow_check = shadow_check
        self.clock = clock
        self.rate_limit = max(1, int(rate_limit))
        self.rate_window_s = float(rate_window_s)
        self.stale_after_s = float(stale_after_s)
        self.max_doors = max(1, int(max_doors))
        self.keepalive = int(keepalive)
        self.lock = threading.RLock()
        self.doors: Dict[str, Dict[str, Any]] = {}
        self.requests: Dict[str, Deque[float]] = {}
        self.rejected_messages = 0
        self.last_rejection: Optional[str] = None
        self.shadow_blocked_requests = 0
        self.last_request: Optional[Dict[str, Any]] = None
        self.connected = False
        self.started = False
        self.available = False
        self.error: Optional[str] = None
        self.client: Any = None
        self._mqtt_module: Any = None
        if client_factory is None:
            try:
                import paho.mqtt.client as mqtt_module  # lazy, optional dependency
            except ImportError:
                self.error = 'paho-mqtt não instalado; portas MQTT desativadas'
                LOGGER.warning(self.error)
                return
            self._mqtt_module = mqtt_module
            client_factory = self._default_client_factory
        try:
            self.client = client_factory()
        except Exception as exc:  # pragma: no cover - defensive
            self.error = f'Falha ao criar cliente MQTT: {type(exc).__name__}'
            LOGGER.warning(self.error)
            self.client = None
            return
        if username:
            setter = getattr(self.client, 'username_pw_set', None)
            if callable(setter):
                setter(username, password)
        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect
        self.client.on_message = self._on_message
        self.available = True

    def _is_shadow(self) -> bool:
        if self.shadow_mode:
            return True
        if callable(self._shadow_check):
            try:
                return bool(self._shadow_check())
            except Exception:
                return True
        return _env_flag(os.environ, 'NARA_SHADOW_MODE')

    # ------------------------------------------------------------------ factory
    def _default_client_factory(self):
        mqtt = self._mqtt_module
        api = getattr(mqtt, 'CallbackAPIVersion', None)
        if api is not None and hasattr(api, 'VERSION2'):
            return mqtt.Client(api.VERSION2)
        return mqtt.Client()

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None, *, shadow_mode: Optional[bool] = None,
                 **kwargs: Any) -> Optional['MqttDoorAdapter']:
        env = os.environ if env is None else env
        raw = str(env.get('NARA_MQTT_DOORS_BROKER', '') or '').strip()
        if not raw:
            return None
        default_port = 1883
        port_raw = str(env.get('NARA_MQTT_DOORS_PORT', '') or '').strip()
        if port_raw.isdigit():
            default_port = int(port_raw)
        try:
            host, port = _parse_broker(raw, default_port)
        except ValueError as exc:
            LOGGER.warning('NARA_MQTT_DOORS_BROKER inválido: %s', exc)
            return None
        if shadow_mode is None:
            shadow_mode = _env_flag(env, 'NARA_SHADOW_MODE')
        username = str(env.get('NARA_MQTT_DOORS_USERNAME', '') or '') or None
        password = str(env.get('NARA_MQTT_DOORS_PASSWORD', '') or '') or None
        return cls(host, port, shadow_mode=shadow_mode, username=username, password=password, **kwargs)

    # ---------------------------------------------------------------- lifecycle
    def start(self) -> bool:
        if not self.available or self.client is None:
            return False
        with self.lock:
            if self.started:
                return True
            self.started = True
        try:
            reconnect = getattr(self.client, 'reconnect_delay_set', None)
            if callable(reconnect):
                reconnect(min_delay=1, max_delay=10)
            self.client.connect_async(self.broker, self.port, self.keepalive)
            self.client.loop_start()
            return True
        except Exception as exc:
            with self.lock:
                self.error = f'Falha ao conectar ao broker MQTT: {type(exc).__name__}'
                self.started = False
            LOGGER.warning(self.error)
            return False

    def close(self) -> None:
        client = self.client
        with self.lock:
            was_started = self.started
            self.started = False
            self.connected = False
        if client is None or not was_started:
            return
        for method in ('loop_stop', 'disconnect'):
            fn = getattr(client, method, None)
            if callable(fn):
                try:
                    fn()
                except Exception:
                    pass

    # ---------------------------------------------------------------- callbacks
    def _on_connect(self, client, userdata, flags, *rest) -> None:
        rc = rest[0] if rest else 0
        ok = (getattr(rc, 'is_failure', None) is False) or rc == 0
        with self.lock:
            self.connected = bool(ok)
        if not ok:
            LOGGER.warning('Broker MQTT recusou a conexão: %s', rc)
            return
        for topic in SUBSCRIPTIONS:
            client.subscribe(topic, qos=1)

    def _on_disconnect(self, client, userdata, *rest) -> None:
        with self.lock:
            self.connected = False

    def _on_message(self, client, userdata, msg) -> None:
        try:
            self.handle_message(getattr(msg, 'topic', ''), getattr(msg, 'payload', b''))
        except Exception:  # never let a malformed message kill the network thread
            self._reject('exception')

    # ----------------------------------------------------------------- parsing
    def _reject(self, reason: str) -> bool:
        with self.lock:
            self.rejected_messages += 1
            self.last_rejection = reason
        return False

    def handle_message(self, topic: Any, payload: Any) -> bool:
        """Validate one MQTT message strictly; returns True when it updated the door registry."""
        if not isinstance(topic, str):
            return self._reject('topic')
        match = TOPIC_RE.fullmatch(topic)
        if not match:
            return self._reject('topic')
        room, kind = match.group(1), match.group(2)
        if not valid_room_id(room):
            return self._reject('room_id')
        if isinstance(payload, str):
            payload = payload.encode('utf-8', 'replace')
        if not isinstance(payload, (bytes, bytearray)):
            return self._reject('payload_type')
        if len(payload) > MAX_PAYLOAD_BYTES:
            return self._reject('payload_size')
        if len(payload) == 0:
            # Retained clear published by door_infra on shutdown: forget the anchor.
            if kind == 'anuncio':
                with self.lock:
                    self.doors.pop(room, None)
                    self.requests.pop(room, None)
                return True
            return self._reject('empty')
        try:
            data = json.loads(bytes(payload).decode('utf-8'))
        except (UnicodeDecodeError, ValueError, RecursionError):
            return self._reject('json')
        if not isinstance(data, dict) or data.get('sala') != room:
            return self._reject('sala')
        now = self.clock()
        if kind == 'anuncio':
            return self._handle_announcement(room, data, now)
        with self.lock:
            door = self.doors.get(room)
            if door is None:
                return self._reject('unknown_door')
            if kind == 'status':
                estado = data.get('estado')
                if estado not in VALID_STATES:
                    return self._reject('estado')
                fresh = data.get('feedback_fresh')
                door['estado'] = estado
                door['feedback_fresh'] = fresh is True
                door['last_status_at'] = now
                door['seen_at'] = now
                return True
            # resposta
            pode = data.get('pode')
            if not isinstance(pode, bool):
                return self._reject('pode')
            motivo = data.get('motivo')
            estado = data.get('estado')
            door['permission'] = pode
            door['motivo'] = motivo[:120] if isinstance(motivo, str) else None
            if estado in VALID_STATES:
                door['estado'] = estado
            pedido_t = _finite(data.get('pedido_t'))
            door['pedido_t'] = pedido_t
            door['last_response_at'] = now
            door['seen_at'] = now
            return True

    def _handle_announcement(self, room: str, data: Dict[str, Any], now: float) -> bool:
        geom: Dict[str, float] = {}
        for key in ('x', 'y', 'width', 'thickness'):
            val = _finite(data.get(key))
            if val is None:
                return self._reject('geometry')
            geom[key] = val
        yaw = data.get('yaw', 0.0)
        yaw_val = _finite(yaw)
        if yaw_val is None:
            return self._reject('geometry')
        if geom['width'] <= 0 or geom['thickness'] <= 0 or geom['width'] > 20 or geom['thickness'] > 5:
            return self._reject('geometry')
        if abs(geom['x']) > 1e5 or abs(geom['y']) > 1e5:
            return self._reject('geometry')
        frame = data.get('frame_id', 'map')
        frame_id = frame.lstrip('/') if isinstance(frame, str) and _FRAME_RE.fullmatch(frame.lstrip('/') or '-') else 'map'
        estado = data.get('estado', 'DESCONHECIDA')
        if estado not in VALID_STATES:
            estado = 'DESCONHECIDA'
        caps_raw = data.get('capabilities', [])
        caps = sorted({c for c in caps_raw if isinstance(c, str) and c in VALID_CAPABILITIES}) if isinstance(caps_raw, list) and len(caps_raw) <= 16 else []
        with self.lock:
            if room not in self.doors and len(self.doors) >= self.max_doors:
                return self._reject('too_many_doors')
            door = self.doors.setdefault(room, {'room_id': room, 'permission': None, 'motivo': None,
                                                'pedido_t': None, 'last_status_at': None,
                                                'last_response_at': None})
            door.update({
                'x': geom['x'], 'y': geom['y'], 'yaw': yaw_val,
                'width': geom['width'], 'thickness': geom['thickness'],
                'frame_id': frame_id, 'estado': estado,
                'feedback_fresh': data.get('feedback_fresh') is True,
                'capabilities': caps,
                'mapping_mode': data.get('mapping_mode') is True,
                'seen_at': now,
            })
        return True

    # ------------------------------------------------------------------ queries
    def _public_door(self, door: Dict[str, Any], now: float) -> Dict[str, Any]:
        age = max(0.0, now - float(door.get('seen_at', now)))
        out = {k: door.get(k) for k in ('room_id', 'x', 'y', 'yaw', 'width', 'thickness', 'frame_id',
                                         'estado', 'feedback_fresh', 'capabilities', 'mapping_mode',
                                         'permission', 'motivo')}
        out['capabilities'] = list(door.get('capabilities') or [])
        out['age_s'] = round(age, 2)
        out['stale'] = age > self.stale_after_s
        out['source'] = 'mqtt_infrastructure_claim'
        return out

    def discover_doors(self) -> List[Dict[str, Any]]:
        """Fresh (non-stale) announced doors, sorted by room id."""
        now = self.clock()
        with self.lock:
            doors = [self._public_door(d, now) for d in self.doors.values()]
        return sorted((d for d in doors if not d['stale']), key=lambda d: d['room_id'])

    def snapshot(self) -> Dict[str, Any]:
        now = self.clock()
        shadow_now = self._is_shadow()
        with self.lock:
            doors = sorted((self._public_door(d, now) for d in self.doors.values()), key=lambda d: d['room_id'])
            return {
                'configured': True,
                'available': self.available,
                'connected': self.connected,
                'shadow_mode': shadow_now,
                'read_only': shadow_now,
                'broker': f'{self.broker}:{self.port}',
                'error': self.error,
                'doors': doors,
                'rejected_messages': self.rejected_messages,
                'last_rejection': self.last_rejection,
                'shadow_blocked_requests': self.shadow_blocked_requests,
                'rate_limit': {'max_requests': self.rate_limit, 'window_s': self.rate_window_s},
                'last_request': dict(self.last_request) if self.last_request else None,
            }

    # ---------------------------------------------------------------- commands
    def _publish(self, room_id: str, action: str, *, requester: str) -> Dict[str, Any]:
        kind = 'pedido' if action == 'PERGUNTA' else 'request'
        topic = f'nara/porta/{room_id}/{kind}'
        base = {'room_id': room_id, 'action': action, 'topic': topic, 'published': False}
        if not valid_room_id(room_id):
            return {**base, 'accepted': False, 'reason': 'invalid_room_id', 'topic': None}
        if not isinstance(requester, str) or not _REQUESTER_RE.fullmatch(requester):
            return {**base, 'accepted': False, 'reason': 'invalid_requester'}
        now = self.clock()
        shadow_now = self._is_shadow()
        with self.lock:
            if shadow_now:
                self.shadow_blocked_requests += 1
                self.last_request = {'room_id': room_id, 'action': action, 'result': 'shadow_mode', 'at': now}
                LOGGER.info('[MODO SOMBRA] Pedido MQTT %s para %s registrado e NÃO publicado', action, room_id)
                return {**base, 'accepted': False, 'reason': 'shadow_mode'}
            if not self.available or self.client is None:
                return {**base, 'accepted': False, 'reason': 'unavailable'}
            door = self.doors.get(room_id)
            if door is None or now - float(door.get('seen_at', -math.inf)) > self.stale_after_s:
                return {**base, 'accepted': False, 'reason': 'unknown_or_stale_door'}
            window = self.requests.setdefault(room_id, deque())
            while window and now - window[0] >= self.rate_window_s:
                window.popleft()
            if len(window) >= self.rate_limit:
                self.last_request = {'room_id': room_id, 'action': action, 'result': 'rate_limited', 'at': now}
                return {**base, 'accepted': False, 'reason': 'rate_limited'}
            window.append(now)
            t_value = round(float(now), 6)
            prev_perm = door.get('permission')
            prev_query_t = door.get('query_t')
            if action == 'PERGUNTA':
                door['permission'] = None
                door['query_t'] = t_value
            payload = json.dumps({'acao': action, 'sala': room_id, 't': t_value, 'requester': requester},
                                 separators=(',', ':'))
            client = self.client
        try:
            info = client.publish(topic, payload, qos=1)
        except Exception as exc:
            with self.lock:
                if action == 'PERGUNTA':
                    door_cur = self.doors.get(room_id)
                    if door_cur is not None and door_cur.get('query_t') == t_value and door_cur.get('permission') is None:
                        door_cur['permission'] = prev_perm
                        door_cur['query_t'] = prev_query_t
                self.last_request = {'room_id': room_id, 'action': action, 'result': 'publish_failed', 'at': now}
            return {**base, 'accepted': False, 'reason': f'publish_failed:{type(exc).__name__}'}
        rc = getattr(info, 'rc', 0)
        ok = rc == 0
        with self.lock:
            if action == 'PERGUNTA' and not ok:
                door_cur = self.doors.get(room_id)
                if door_cur is not None and door_cur.get('query_t') == t_value and door_cur.get('permission') is None:
                    door_cur['permission'] = prev_perm
                    door_cur['query_t'] = prev_query_t
            self.last_request = {'room_id': room_id, 'action': action,
                                 'result': 'published' if ok else 'publish_failed', 'at': now}
        if not ok:
            return {**base, 'accepted': False, 'reason': f'publish_failed:{rc}'}
        LOGGER.info('Pedido MQTT %s publicado para %s por %s', action, room_id, requester)
        return {**base, 'accepted': True, 'reason': 'published', 'published': True, 't': t_value}

    def request_open(self, room_id: str, *, requester: str = 'nara_hmi') -> Dict[str, Any]:
        """Publish ``ABRIR`` on ``nara/porta/<sala>/request`` (blocked in shadow mode, 5 req / 60 s / door)."""
        return self._publish(room_id, 'ABRIR', requester=requester)

    def query_permission(self, room_id: str, *, requester: str = 'nara_hmi') -> Dict[str, Any]:
        """Publish ``PERGUNTA`` on ``nara/porta/<sala>/pedido`` (same shadow/rate-limit policy)."""
        return self._publish(room_id, 'PERGUNTA', requester=requester)
