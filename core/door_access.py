"""Explicit access to registered door actuators. No wheelchair/motor interface.

Device metadata describes an installed actuator, never a room's location. An
observed-door binding is checked by the caller-supplied resolver on every use.
Passwords are verified here; neither plaintext nor hashes enter public state.
"""
import hashlib
import hmac
import math
import re
import secrets
import threading
import time
import uuid
from pydantic import BaseModel, ConfigDict, Field, model_validator

_SCRYPT_HASH_RE = re.compile(r'^scrypt\$[0-9a-f]{32}\$[0-9a-f]{128}$')


def _valid_password_hash(value: str) -> bool:
    return value == 'unconfigured' or bool(_SCRYPT_HASH_RE.fullmatch(value))


def hash_password(password):
    if not isinstance(password, str) or not 4 <= len(password) <= 128:
        raise ValueError('Use entre 4 e 128 caracteres')
    salt = secrets.token_hex(16)
    value = hashlib.scrypt(
        password.encode(), salt=bytes.fromhex(salt), n=16384, r=8, p=1, maxmem=64 * 1024 * 1024
    ).hex()
    return 'scrypt$' + salt + '$' + value


def check_password(password, encoded):
    if not isinstance(password, str) or not 4 <= len(password) <= 128:
        return False
    try:
        name, salt, expected = encoded.split('$')
        if name != 'scrypt' or len(salt) != 32 or len(expected) != 128:
            return False
        actual = hashlib.scrypt(
            password.encode(), salt=bytes.fromhex(salt), n=16384, r=8, p=1, maxmem=64 * 1024 * 1024
        ).hex()
        return hmac.compare_digest(actual, expected)
    except (ValueError, TypeError, AttributeError):
        return False


class DoorDevice(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    id: str = Field(pattern=r'^[a-z][a-z0-9_-]{0,47}$')
    name: str = Field(min_length=1, max_length=80)
    target_topic: str = Field(pattern=r'^/[A-Za-z_][A-Za-z0-9_/]*$')
    feedback_topic: str = Field(pattern=r'^/[A-Za-z_][A-Za-z0-9_/]*$')
    joint_name: str = Field(min_length=1, max_length=80)
    joint_names: tuple[str, ...] = Field(min_length=1, max_length=8)
    open_position: float = Field(ge=-5, le=5, allow_inf_nan=False)
    closed_position: float = Field(default=0.0, ge=-5, le=5, allow_inf_nan=False)
    requires_password: bool = True
    password_hash: str | None = Field(default=None, repr=False, max_length=200)

    @model_validator(mode='before')
    @classmethod
    def _normalize_joints(cls, data):
        if not isinstance(data, dict):
            return data
        normalized = dict(data)
        has_single = normalized.get('joint_name') is not None
        has_multi = normalized.get('joint_names') is not None
        if not has_single and not has_multi:
            raise ValueError('Informe joint_name ou joint_names')
        if has_multi:
            raw_joints = normalized['joint_names']
            if not isinstance(raw_joints, (list, tuple)) or isinstance(raw_joints, (str, bytes)):
                raise ValueError('joint_names deve ser uma lista ou tupla de juntas')
            joints = tuple(raw_joints)
            if not joints:
                raise ValueError('joint_names não pode ser vazio')
            normalized['joint_names'] = joints
            if not has_single:
                if not isinstance(joints[0], str):
                    raise ValueError('joint_names deve conter textos válidos')
                normalized['joint_name'] = joints[0]
        else:
            single = normalized['joint_name']
            if not isinstance(single, str):
                raise ValueError('joint_name deve ser texto')
            normalized['joint_names'] = (single,)
        return normalized

    @model_validator(mode='after')
    def _validate_invariants(self):
        for jn in self.joint_names:
            if not (1 <= len(jn) <= 80) or jn.strip() != jn:
                raise ValueError('Nome de junta inválido em joint_names')
        if len(set(self.joint_names)) != len(self.joint_names):
            raise ValueError('joint_names não pode repetir juntas')
        if self.joint_name != self.joint_names[0]:
            raise ValueError('joint_name deve coincidir com joint_names[0]')
        if self.requires_password:
            if not isinstance(self.password_hash, str) or not _valid_password_hash(self.password_hash):
                raise ValueError('password_hash scrypt obrigatório quando requires_password=True')
        else:
            if self.password_hash is not None:
                raise ValueError('password_hash deve ser None quando requires_password=False')
        return self

    def positions_open(self, positions, *, tol: float = .04) -> bool:
        if not isinstance(positions, dict):
            return False
        if not (isinstance(tol, (int, float)) and not isinstance(tol, bool) and math.isfinite(tol) and tol > 0.):
            return False
        for jn in self.joint_names:
            val = positions.get(jn)
            if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(val):
                return False
            if abs(float(val) - self.open_position) >= tol:
                return False
        return True

    def positions_closed(self, positions, *, tol: float = .04) -> bool:
        if not isinstance(positions, dict):
            return False
        if not (isinstance(tol, (int, float)) and not isinstance(tol, bool) and math.isfinite(tol) and tol > 0.):
            return False
        for jn in self.joint_names:
            val = positions.get(jn)
            if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(val):
                return False
            if abs(float(val) - self.closed_position) >= tol:
                return False
        return True


class DoorAccess:
    def __init__(self, devices, command, resolve, *, continuity=None, clock=time.monotonic,
                 timeout=25., feedback_valid=None):
        self.devices = {d.id: d for d in devices}
        self.command = command
        self.resolve = resolve
        self.continuity = continuity or resolve
        self.feedback_valid = feedback_valid or (lambda device_id, feedback: True)
        self.clock = clock
        self.timeout = timeout
        # Lock ordering invariant (deadlock-free):
        # _config_lock / _cmd_locks[device_id] may acquire self.lock, NEVER vice versa.
        # self.lock is NEVER held across scrypt, resolve(), continuity(), command(), or disk I/O
        # so dedicated JointState feedback callbacks never stall.
        self.lock = threading.RLock()
        self._config_lock = threading.RLock()
        self._cmd_locks = {d.id: threading.RLock() for d in devices}
        self._auth_inflight = {}
        self._recent_starts = {}
        self.feedback = {}
        self.operations = {}
        self.failures = {}

    def _cmd_lock(self, device_id):
        with self.lock:
            lock = self._cmd_locks.get(device_id)
            if lock is None:
                lock = threading.RLock()
                self._cmd_locks[device_id] = lock
            return lock

    def set_password(self, device_id, password, *, persist=None):
        """Update a device password without holding self.lock during scrypt or I/O."""
        with self.lock:
            device = self.devices.get(device_id)
            if device is None:
                raise ValueError('Dispositivo de porta não cadastrado')
            if not device.requires_password:
                raise ValueError('Este dispositivo de porta não utiliza senha')
        encoded = hash_password(password)
        with self._config_lock:
            with self.lock:
                device = self.devices.get(device_id)
                if device is None:
                    raise ValueError('Dispositivo de porta não cadastrado')
                if not device.requires_password:
                    raise ValueError('Este dispositivo de porta não utiliza senha')
                updated = device.model_copy(update={'password_hash': encoded})
                snapshot_devices = {**self.devices, device_id: updated}
            if persist is not None:
                persist(list(snapshot_devices.values()))
            with self.lock:
                if device_id not in self.devices:
                    raise ValueError('Dispositivo de porta não cadastrado')
                self.devices[device_id] = updated
                self.failures.pop(device_id, None)

    password = set_password

    def _record_failure_locked(self, device_id, now):
        attempts = [t for t in self.failures.get(device_id, []) if now - t < 60.]
        self.failures[device_id] = [*attempts, now]

    def start(self, device_id, owner, password, observation_id):
        with self.lock:
            device = self.devices.get(device_id)
            if device is None:
                raise ValueError('Dispositivo de porta não cadastrado')
            requires_password = device.requires_password
            password_hash = device.password_hash
            now = self.clock()
            attempts = [t for t in self.failures.get(device_id, []) if now - t < 60.]
            self.failures[device_id] = attempts
            inflight = self._auth_inflight.get(device_id, 0)
            if inflight >= 4 or len(attempts) + inflight >= 5:
                raise ValueError('Aguarde antes de tentar a senha novamente' if requires_password
                                 else 'Aguarde antes de solicitar novamente a abertura')
            if not requires_password:
                recent = [t for t in self._recent_starts.get(device_id, []) if now - t < 60.]
                self._recent_starts[device_id] = recent
                if len(recent) + inflight >= 5:
                    raise ValueError('Aguarde antes de solicitar novamente a abertura')
            self._auth_inflight[device_id] = inflight + 1

        try:
            if requires_password:
                verified = check_password(password, password_hash)
                with self.lock:
                    device = self.devices.get(device_id)
                    if device is None:
                        raise ValueError('Dispositivo de porta não cadastrado')
                    now = self.clock()
                    attempts = [t for t in self.failures.get(device_id, []) if now - t < 60.]
                    if len(attempts) >= 5:
                        self.failures[device_id] = attempts
                        raise ValueError('Aguarde antes de tentar a senha novamente')
                    if not device.requires_password or device.password_hash != password_hash or not verified:
                        if device.requires_password and device.password_hash == password_hash:
                            self.failures[device_id] = [*attempts, now]
                        raise ValueError('Não foi possível autorizar a abertura')
                    self.failures.pop(device_id, None)

            # Resolve observed door / portal binding outside self.lock while still
            # holding the per-device _auth_inflight slot so concurrent calls are capped (<5).
            scene = self.resolve(device_id, observation_id)
        finally:
            with self.lock:
                remaining = self._auth_inflight.get(device_id, 1) - 1
                if remaining <= 0:
                    self._auth_inflight.pop(device_id, None)
                else:
                    self._auth_inflight[device_id] = remaining

        if scene is None:
            if not requires_password:
                with self.lock:
                    self._record_failure_locked(device_id, self.clock())
            raise ValueError('A porta observada não está vinculada a esse dispositivo ou precisa ser reobservada')

        with self._cmd_lock(device_id):
            with self.lock:
                device = self.devices.get(device_id)
                if device is None:
                    raise ValueError('Dispositivo de porta não cadastrado')
                if device.requires_password != requires_password or device.password_hash != password_hash:
                    if not requires_password:
                        self._record_failure_locked(device_id, self.clock())
                    raise ValueError('Não foi possível autorizar a abertura')
                now = self.clock()
                if not requires_password:
                    attempts = [t for t in self.failures.get(device_id, []) if now - t < 60.]
                    self.failures[device_id] = attempts
                    recent = [t for t in self._recent_starts.get(device_id, []) if now - t < 60.]
                    self._recent_starts[device_id] = recent
                    if len(attempts) >= 5 or len(recent) >= 5:
                        raise ValueError('Aguarde antes de solicitar novamente a abertura')
                feedback = self.feedback.get(device_id)
                if not self._fresh(device_id, feedback, now):
                    if not requires_password:
                        self._record_failure_locked(device_id, now)
                    raise ValueError('Sem retorno recente do mecanismo da porta')
                if any(o['device_id'] == device_id and o['state'] == 'opening' for o in self.operations.values()):
                    if not requires_password:
                        self._record_failure_locked(device_id, now)
                    raise ValueError('Essa porta já tem uma abertura em andamento')
                if not requires_password:
                    self._recent_starts[device_id] = [*self._recent_starts.get(device_id, []), now]
                open_position = device.open_position
                operation = {
                    'id': uuid.uuid4().hex,
                    'device_id': device_id,
                    'owner': owner,
                    'observation_id': observation_id,
                    'scene': scene,
                    'state': 'opening',
                    'at': now,
                    'detail': 'Abertura solicitada; aguardando retorno do mecanismo',
                }
                self.operations[operation['id']] = operation
                # Bounded operational history, unrelated to dialogue or passwords.
                if len(self.operations) > 64:
                    terminal = next((key for key, o in self.operations.items() if o['state'] != 'opening'), None)
                    if terminal:
                        self.operations.pop(terminal)
                public = self._public(operation)
            try:
                self.command(device_id, open_position)
            except Exception:
                with self.lock:
                    self.operations.pop(operation['id'], None)
                    if not requires_password and self._recent_starts.get(device_id):
                        self._recent_starts[device_id].pop()
                raise
            return public

    def observe(self, device_id, position, *, source_stamp_ns=None, received_at=None):
        with self.lock:
            device = self.devices.get(device_id)
            if device is None:
                return
            if isinstance(position, dict):
                positions = {}
                for jn in device.joint_names:
                    val = position.get(jn)
                    if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(val):
                        return
                    positions[jn] = float(val)
            else:
                if len(device.joint_names) != 1:
                    return
                if not isinstance(position, (int, float)) or isinstance(position, bool) or not math.isfinite(position):
                    return
                positions = {device.joint_names[0]: float(position)}
            if len(device.joint_names) == 1:
                scalar_pos = positions[device.joint_names[0]]
            else:
                scalar_pos = max(positions.values(), key=lambda v: abs(v - device.open_position))
            self.feedback[device_id] = {
                'position': float(scalar_pos),
                'positions': positions,
                'at': self.clock() if received_at is None else received_at,
                'source_stamp_ns': source_stamp_ns,
            }

    def _fresh(self, device_id, feedback, now):
        if feedback is None or not 0 <= now - feedback['at'] <= .5:
            return False
        device = self.devices.get(device_id)
        if device is None:
            return False
        positions = feedback.get('positions')
        if not isinstance(positions, dict):
            return False
        if any(
            jn not in positions
            or not isinstance(positions[jn], (int, float))
            or isinstance(positions[jn], bool)
            or not math.isfinite(positions[jn])
            for jn in device.joint_names
        ):
            return False
        try:
            return bool(self.feedback_valid(device_id, feedback))
        except (AttributeError, TypeError, ValueError, OverflowError):
            return False

    def tick(self):
        with self.lock:
            pending = [operation for operation in self.operations.values() if operation['state'] == 'opening']
        for operation in pending:
            device_id = operation['device_id']
            # The map/control check can wait on other callbacks. Allow feedback
            # to arrive and cancellation to proceed during that wait.
            valid = self.continuity(device_id, operation['observation_id']) == operation['scene']
            with self._cmd_lock(device_id):
                hold_position = None
                with self.lock:
                    if operation['state'] != 'opening':
                        continue
                    now = self.clock()
                    feedback = self.feedback.get(device_id)
                    fresh = self._fresh(device_id, feedback, now)
                    if not valid or not fresh or now - operation['at'] > self.timeout:
                        if fresh:
                            hold_position = feedback['position']
                            detail = 'Abertura interrompida: contexto, retorno do mecanismo ou prazo mudou'
                        else:
                            # The interface controls position only. An old position
                            # is not a valid stop command and could cause movement.
                            detail = 'Retorno vencido; interrupção física não confirmada pelo dispositivo'
                        operation.update(state='interrupted', detail=detail)
                    elif self.devices[device_id].positions_open(feedback.get('positions')):
                        operation.update(
                            state='open',
                            detail='Mecanismo confirmou abertura. A passagem ainda precisa ser medida pela câmera e verificada no mapa.',
                        )
                if hold_position is not None:
                    self.command(device_id, hold_position)

    def cancel(self, operation_id, owner):
        with self.lock:
            operation = self.operations.get(operation_id)
            if operation is None or operation['owner'] != owner:
                raise ValueError('Operação não encontrada')
            device_id = operation['device_id']
        with self._cmd_lock(device_id):
            hold_position = None
            with self.lock:
                operation = self.operations.get(operation_id)
                if operation is None or operation['owner'] != owner:
                    raise ValueError('Operação não encontrada')
                if operation['state'] == 'opening':
                    feedback = self.feedback.get(device_id)
                    if self._fresh(device_id, feedback, self.clock()):
                        hold_position = feedback['position']
                        detail = 'Abertura cancelada; nenhum fechamento automático solicitado'
                    else:
                        detail = 'Cancelamento solicitado; interrupção física não confirmada pelo dispositivo'
                    operation.update(state='canceled', detail=detail)
                public = self._public(operation)
            if hold_position is not None:
                self.command(device_id, hold_position)
            return public

    def snapshot(self, owner):
        with self.lock:
            return {
                'devices': [
                    {'id': d.id, 'name': d.name, 'requires_password': d.requires_password}
                    for d in self.devices.values()
                ],
                'operations': [self._public(o) for o in self.operations.values() if o['owner'] == owner],
            }

    @staticmethod
    def _public(operation):
        return {k: operation[k] for k in ('id', 'device_id', 'observation_id', 'state', 'detail')}
