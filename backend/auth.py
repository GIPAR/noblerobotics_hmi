"""Signed local HMI sessions shared by login and robot administration."""
import base64
import binascii
import hashlib
import hmac
import json
import math
import os
import secrets
import tempfile
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

from fastapi import HTTPException, Request, Response, WebSocket

DATA_ROOT = Path(os.getenv('NARA_HMI_DATA', str(Path(__file__).resolve().parents[1] / 'data/hmi')))
COOKIE = 'nara_hmi'
_VALID_ROLES = frozenset({'admin', 'usuario'})
_MUTATING_METHODS = frozenset({'POST', 'PUT', 'PATCH', 'DELETE'})

_KEY_LOCK = threading.RLock()
_REVOKED_LOCK = threading.RLock()
_REVOKED_JTIS: dict[str, float] = {}
_REVOKED_LOADED_META: tuple[str, int, int, int] | None = None


def auth_enforced() -> bool:
    """Return True when deployment credentials (NARA_HMI_PASSWORD or NARA_HMI_ADMIN_PASSWORD) are configured."""
    return bool(
        os.getenv('NARA_HMI_PASSWORD', '').strip()
        or os.getenv('NARA_HMI_ADMIN_PASSWORD', '').strip()
    )


def signing_key() -> bytes:
    configured = os.getenv('NARA_HMI_SESSION_KEY', '').strip()
    if configured:
        raw = configured.encode('utf-8')
        if len(raw) < 32:
            if auth_enforced():
                raise RuntimeError('NARA_HMI_SESSION_KEY must be at least 32 bytes')
            # Preserve local dev / legacy unauthenticated test fixtures (e.g. test_robot_registry.py)
            # while deriving full 256-bit HMAC key material.
            return hashlib.sha256(b'nara-hmi-dev-session-key:' + raw).digest()
        return raw
    with _KEY_LOCK:
        DATA_ROOT.mkdir(parents=True, exist_ok=True)
        path = DATA_ROOT / '.session-key'
        if path.exists():
            existing = path.read_bytes().strip()
            if len(existing) >= 32:
                return existing
        fd, tmp_name = tempfile.mkstemp(prefix='.session-key.', dir=str(DATA_ROOT))
        tmp_path = Path(tmp_name)
        try:
            os.chmod(tmp_path, 0o600)
            token_bytes = secrets.token_hex(32).encode('ascii')
            with os.fdopen(fd, 'wb') as out:
                out.write(token_bytes)
                out.flush()
                os.fsync(out.fileno())
            try:
                os.link(tmp_path, path)
            except FileExistsError:
                existing = path.read_bytes().strip()
                if len(existing) < 32:
                    tmp_path.replace(path)
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
        key = path.read_bytes().strip()
        if len(key) < 32:
            raise RuntimeError('Session signing key must be at least 32 bytes')
        return key


def _revoked_path() -> Path:
    return DATA_ROOT / '.revoked-jtis.json'


def _prune_revoked_locked(now: float) -> None:
    expired = [jti for jti, exp in _REVOKED_JTIS.items() if exp <= now]
    for jti in expired:
        _REVOKED_JTIS.pop(jti, None)


def _load_revoked_locked(now: float) -> None:
    global _REVOKED_LOADED_META
    path = _revoked_path()
    try:
        st = path.stat()
    except OSError:
        _REVOKED_LOADED_META = None
        return
    meta = (str(path), st.st_ino, st.st_mtime_ns, st.st_size)
    if meta == _REVOKED_LOADED_META:
        return
    try:
        raw = json.loads(path.read_text(encoding='utf-8'))
    except OSError:
        return
    except (ValueError, TypeError):
        _REVOKED_LOADED_META = meta
        return
    if isinstance(raw, dict):
        for jti, exp in raw.items():
            if (isinstance(jti, str) and jti
                    and isinstance(exp, (int, float)) and not isinstance(exp, bool)
                    and math.isfinite(exp) and exp > now):
                prev = _REVOKED_JTIS.get(jti, 0.0)
                if float(exp) > prev:
                    _REVOKED_JTIS[jti] = float(exp)
    _REVOKED_LOADED_META = meta


def _save_revoked_locked() -> None:
    global _REVOKED_LOADED_META
    path = _revoked_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix='.revoked-jtis.', dir=str(path.parent))
    except OSError:
        return
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as out:
            os.fchmod(out.fileno(), 0o600)
            json.dump(_REVOKED_JTIS, out, separators=(',', ':'))
            out.flush()
            os.fsync(out.fileno())
        tmp_path.replace(path)
        st = path.stat()
        _REVOKED_LOADED_META = (str(path), st.st_ino, st.st_mtime_ns, st.st_size)
    except OSError:
        return
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _decode_token(raw_cookie: str) -> dict:
    payload, signature = raw_cookie.rsplit('.', 1)
    expected = hmac.new(signing_key(), payload.encode(), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(
        signature.encode('utf-8', errors='surrogatepass'),
        expected.encode('ascii'),
    ):
        raise ValueError('Invalid signature')
    user = json.loads(base64.urlsafe_b64decode(payload))
    if not isinstance(user, dict):
        raise ValueError('Invalid payload')
    username = user.get('username')
    role = user.get('role')
    expires = user.get('expires')
    if (not isinstance(username, str) or not username.strip()
            or role not in _VALID_ROLES
            or isinstance(expires, bool) or not isinstance(expires, (int, float))
            or not math.isfinite(expires)):
        raise ValueError('Malformed claims')
    now = time.time()
    if expires <= now:
        raise ValueError('Session expired')
    jti = user.get('jti')
    if not isinstance(jti, str) or not jti.strip():
        raise ValueError('Invalid jti')
    with _REVOKED_LOCK:
        _load_revoked_locked(now)
        _prune_revoked_locked(now)
        if jti in _REVOKED_JTIS:
            raise ValueError('Session revoked')
    return user


def issue_session(response: Response, username: str, role: str, secure: bool = False):
    claims = {
        'username': username,
        'role': role,
        'expires': time.time() + 43200,
        'jti': secrets.token_hex(16),
    }
    payload = base64.urlsafe_b64encode(json.dumps(claims).encode()).decode()
    signature = hmac.new(signing_key(), payload.encode(), hashlib.sha256).hexdigest()
    response.set_cookie(COOKIE, payload + '.' + signature, httponly=True, samesite='strict', secure=secure, max_age=43200)


def revoke_session(request: Request) -> None:
    raw = request.cookies.get(COOKIE)
    if not raw:
        return
    try:
        user = _decode_token(raw)
    except (KeyError, ValueError, TypeError, binascii.Error, UnicodeDecodeError):
        return
    jti = user.get('jti')
    if isinstance(jti, str) and jti:
        now = time.time()
        with _REVOKED_LOCK:
            _load_revoked_locked(now)
            _prune_revoked_locked(now)
            _REVOKED_JTIS[jti] = float(user['expires'])
            _save_revoked_locked()


def reset_revocation_cache() -> None:
    """Clear in-memory revocation cache without deleting the persisted file."""
    global _REVOKED_LOADED_META
    with _REVOKED_LOCK:
        _REVOKED_JTIS.clear()
        _REVOKED_LOADED_META = None


def clear_revocations() -> None:
    global _REVOKED_LOADED_META
    with _REVOKED_LOCK:
        _REVOKED_JTIS.clear()
        _REVOKED_LOADED_META = None
        try:
            _revoked_path().unlink()
        except OSError:
            pass


def _check_origin(headers) -> bool:
    origin = headers.get('origin')
    if not origin:
        return True
    host = headers.get('host')
    if not host:
        return False
    parsed = urlparse(origin)
    return parsed.scheme in {'http', 'https'} and bool(parsed.netloc) and parsed.netloc.casefold() == host.casefold()


def session(request: Request):
    if auth_enforced() and request.method.upper() in _MUTATING_METHODS and not _check_origin(request.headers):
        raise HTTPException(403, 'Origem cruzada bloqueada nesta operação')
    try:
        return _decode_token(request.cookies[COOKIE])
    except (KeyError, ValueError, TypeError, binascii.Error, UnicodeDecodeError):
        raise HTTPException(401, 'Faça login para continuar')


def admin(request: Request):
    user = session(request)
    if user['role'] != 'admin':
        raise HTTPException(403, 'Somente administradores podem alterar os robôs')
    return user


def require_session_if_configured(request: Request):
    """Enforce signed session (+ same-origin on mutations) when NARA_HMI_PASSWORD is set."""
    if not auth_enforced():
        try:
            return session(request)
        except HTTPException:
            return None
    if request.method.upper() in _MUTATING_METHODS and not _check_origin(request.headers):
        raise HTTPException(403, 'Origem cruzada bloqueada nesta operação')
    return session(request)


def require_admin_if_configured(request: Request):
    """Enforce admin session (+ same-origin on mutations) when NARA_HMI_PASSWORD is set."""
    if not auth_enforced():
        try:
            return admin(request)
        except HTTPException:
            return None
    if request.method.upper() in _MUTATING_METHODS and not _check_origin(request.headers):
        raise HTTPException(403, 'Origem cruzada bloqueada nesta operação')
    return admin(request)


def websocket_authorized(websocket: WebSocket) -> bool:
    """Validate WebSocket session & origin when NARA_HMI_PASSWORD is configured."""
    if not auth_enforced():
        return True
    if not _check_origin(websocket.headers):
        return False
    raw = websocket.cookies.get(COOKIE)
    if not raw:
        return False
    try:
        _decode_token(raw)
        return True
    except (KeyError, ValueError, TypeError, binascii.Error, UnicodeDecodeError):
        return False
