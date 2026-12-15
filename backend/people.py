"""Optional local face profiles; recognition is a hypothesis, not authorization."""
import asyncio
import hmac
import io
import os
import threading
import time
import warnings
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, Response, UploadFile
from .auth import COOKIE, auth_enforced, issue_session, require_session_if_configured, revoke_session, session
import cv2
import numpy as np
from PIL import Image as PILImage, UnidentifiedImageError
from .lbp_utils import detectar_e_recortar_rosto, calcular_histograma_lbp, distancia_qui_quadrado

router = APIRouter()

_ALLOWED_FACE_FORMATS = ('JPEG', 'PNG', 'WEBP', 'BMP', 'TIFF')
_PIL_PROBE_LOCK = threading.Lock()

_LOGIN_LOCK = threading.Lock()
_LOGIN_FAILURES: dict[tuple[str, str], list[float]] = {}
_LOGIN_IP_FAILURES: dict[str, list[float]] = {}
_FACE_LOGIN_REQUESTS: dict[str, list[float]] = {}
_LOGIN_WINDOW_S = 60.0
_LOGIN_MAX_FAILURES = 5
_LOGIN_IP_MAX_FAILURES = 20
_LOGIN_MAX_BUCKETS = 2048
_FACE_LOGIN_WINDOW_S = 60.0
_FACE_LOGIN_MAX_REQUESTS = 15
_FACE_MAX_DIMENSION = 4096


def reset_login_rate_limits() -> None:
    with _LOGIN_LOCK:
        _LOGIN_FAILURES.clear()
        _LOGIN_IP_FAILURES.clear()
        _FACE_LOGIN_REQUESTS.clear()


def _client_host(request: Request) -> str:
    host = request.client.host if request.client and request.client.host else 'local'
    return str(host)[:64]


def _client_key(request: Request, username: str) -> tuple[str, str]:
    return (str(username)[:64], _client_host(request))


def _evict_buckets_locked(buckets: dict, window_s: float, now: float, max_buckets: int) -> None:
    for k in list(buckets.keys()):
        recent = [ts for ts in buckets[k] if now - ts < window_s]
        if recent:
            buckets[k] = recent
        else:
            buckets.pop(k, None)
    while len(buckets) >= max_buckets:
        oldest_key = min(buckets.items(), key=lambda item: item[1][-1])[0]
        buckets.pop(oldest_key, None)


def _check_login_rate_limit(key: tuple[str, str], now: float) -> bool:
    host = key[1]
    with _LOGIN_LOCK:
        recent_key = [ts for ts in _LOGIN_FAILURES.get(key, ()) if now - ts < _LOGIN_WINDOW_S]
        if recent_key:
            _LOGIN_FAILURES[key] = recent_key
        else:
            _LOGIN_FAILURES.pop(key, None)
        recent_ip = [ts for ts in _LOGIN_IP_FAILURES.get(host, ()) if now - ts < _LOGIN_WINDOW_S]
        if recent_ip:
            _LOGIN_IP_FAILURES[host] = recent_ip
        else:
            _LOGIN_IP_FAILURES.pop(host, None)
        return len(recent_key) >= _LOGIN_MAX_FAILURES or len(recent_ip) >= _LOGIN_IP_MAX_FAILURES


def _record_login_failure(key: tuple[str, str], now: float) -> None:
    host = key[1]
    with _LOGIN_LOCK:
        if key not in _LOGIN_FAILURES and len(_LOGIN_FAILURES) >= _LOGIN_MAX_BUCKETS:
            _evict_buckets_locked(_LOGIN_FAILURES, _LOGIN_WINDOW_S, now, _LOGIN_MAX_BUCKETS)
        recent_key = [ts for ts in _LOGIN_FAILURES.get(key, ()) if now - ts < _LOGIN_WINDOW_S]
        recent_key.append(now)
        _LOGIN_FAILURES[key] = recent_key

        if host not in _LOGIN_IP_FAILURES and len(_LOGIN_IP_FAILURES) >= _LOGIN_MAX_BUCKETS:
            _evict_buckets_locked(_LOGIN_IP_FAILURES, _LOGIN_WINDOW_S, now, _LOGIN_MAX_BUCKETS)
        recent_ip = [ts for ts in _LOGIN_IP_FAILURES.get(host, ()) if now - ts < _LOGIN_WINDOW_S]
        recent_ip.append(now)
        _LOGIN_IP_FAILURES[host] = recent_ip


def _clear_login_failures(key: tuple[str, str]) -> None:
    with _LOGIN_LOCK:
        _LOGIN_FAILURES.pop(key, None)


def _consume_face_rate_limit(host: str, now: float) -> bool:
    with _LOGIN_LOCK:
        recent = [ts for ts in _FACE_LOGIN_REQUESTS.get(host, ()) if now - ts < _FACE_LOGIN_WINDOW_S]
        if len(recent) >= _FACE_LOGIN_MAX_REQUESTS:
            _FACE_LOGIN_REQUESTS[host] = recent
            return True
        if host not in _FACE_LOGIN_REQUESTS and len(_FACE_LOGIN_REQUESTS) >= _LOGIN_MAX_BUCKETS:
            _evict_buckets_locked(_FACE_LOGIN_REQUESTS, _FACE_LOGIN_WINDOW_S, now, _LOGIN_MAX_BUCKETS)
        recent.append(now)
        _FACE_LOGIN_REQUESTS[host] = recent
        return False


class PersonRecognizer:
    def __init__(self):
        self.collection = None
        self.state = {'status': 'not_configured', 'person': None}
        self.lock = threading.Lock()
        uri = os.getenv('MONGO_URI_LOCAL') or os.getenv('MONGODB_URI')
        if uri:
            try:
                from pymongo import MongoClient
                self.collection = MongoClient(
                    uri, serverSelectionTimeoutMS=1000, connectTimeoutMS=1000, socketTimeoutMS=1000
                )['reconhecimento_db']['vetores_faciais']
                self.state['status'] = 'ready'
            except ImportError:
                self.state['status'] = 'dependency_missing'

    def match(self, frame):
        if self.collection is None:
            return {'status': self.state['status'], 'person': None}
        face = detectar_e_recortar_rosto(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        if face is None:
            return {'status': 'no_face', 'person': None}
        vector = calcular_histograma_lbp(face)
        matches = []
        try:
            for doc in self.collection.find({}, {'username': 1, 'name': 1, 'nome': 1, 'vetores': 1, 'preferences': 1}).limit(200):
                distances = [distancia_qui_quadrado(vector, v) for v in doc.get('vetores', []) if len(v) == 256]
                if distances:
                    matches.append((min(distances), doc))
        except Exception:
            return {'status': 'database_unavailable', 'person': None}
        matches.sort(key=lambda item: item[0])
        if not matches or matches[0][0] > .22:
            return {'status': 'unknown', 'person': None}
        if len(matches) > 1 and matches[1][0] - matches[0][0] < .03:
            return {'status': 'ambiguous', 'person': None}
        distance, doc = matches[0]
        name = doc.get('name') or doc.get('nome') or doc.get('username')
        if not name:
            return {'status': 'profile_without_name', 'person': None}
        return {'status': 'candidate', 'person': {'id': str(doc['_id']), 'name': str(name)[:80],
                'preferences': doc.get('preferences', {}), 'distance': round(distance, 4)}}

    def start(self, node):
        if self.collection is None:
            return

        def worker():
            recent = []
            while True:
                time.sleep(3)
                with node.lock:
                    frame = node.latest_cv_frame.copy() if node.latest_cv_frame is not None else None
                if frame is None:
                    continue
                result = self.match(frame)
                person = result.get('person')
                recent.append(person['id'] if person else None)
                recent = recent[-3:]
                if person and len(recent) == 3 and len(set(recent)) == 1:
                    result['status'] = 'multi_frame_hypothesis'
                with self.lock:
                    self.state = {**result, 'observed_at': time.time()}

        threading.Thread(target=worker, name='nara-person-recognition', daemon=True).start()

    def snapshot(self):
        with self.lock:
            return dict(self.state)


PEOPLE = PersonRecognizer()


@router.get('/api/people', dependencies=[Depends(require_session_if_configured)])
def people_status():
    return PEOPLE.snapshot()


@router.post('/api/login-form')
def login_form(request: Request, response: Response, username: str = Form(...), password: str = Form(...)):
    now = time.monotonic()
    key = _client_key(request, username)
    if _check_login_rate_limit(key, now):
        raise HTTPException(429, 'Muitas tentativas inválidas; aguarde antes de tentar novamente')
    # Retain incumbent local development accounts only when auth_enforced() is False.
    # When admin-only credentials are configured without NARA_HMI_PASSWORD, fail closed on non-admin login.
    raw_user_pw = os.getenv('NARA_HMI_PASSWORD', '')
    raw_admin_pw = os.getenv('NARA_HMI_ADMIN_PASSWORD', '')
    has_user_pw = bool(raw_user_pw.strip())
    has_admin_pw = bool(raw_admin_pw.strip())
    if not auth_enforced():
        expected: str | None = 'usergipar' if username in {'gipar', 'user'} else None
    elif username == 'gipar':
        expected = raw_admin_pw if has_admin_pw else (raw_user_pw if has_user_pw else None)
    elif username == 'user':
        expected = raw_user_pw if has_user_pw else None
    else:
        expected = None
    matched = hmac.compare_digest(
        password.encode('utf-8', errors='surrogatepass'),
        (expected if expected is not None else 'invalid-placeholder').encode('utf-8', errors='surrogatepass'),
    )
    if expected is None or not matched:
        _record_login_failure(key, now)
        return {'sucesso': False, 'mensagem': 'Credenciais inválidas'}
    _clear_login_failures(key)
    role = 'admin' if username == 'gipar' else 'usuario'
    issue_session(response, username, role, request.url.scheme == 'https')
    return {'sucesso': True, 'username': username, 'tipo_usuario': role}


@router.get('/api/session')
def current_session(request: Request):
    user = session(request)
    return {'username': user['username'], 'role': user['role']}


@router.post('/api/logout')
def logout(request: Request, response: Response):
    revoke_session(request)
    response.delete_cookie(COOKIE, httponly=True, samesite='strict', secure=request.url.scheme == 'https')
    return {'success': True}


def _decode_and_match_face(raw: bytes) -> tuple[dict | None, str | None]:
    # Lazy header-only dimension validation across JPEG/PNG/WebP/BMP/TIFF before cv2.imdecode
    # allocates uncompressed pixel buffers (stops decompression bombs without leaking warnings).
    try:
        with _PIL_PROBE_LOCK, warnings.catch_warnings():
            warnings.simplefilter('error', PILImage.DecompressionBombWarning)
            with PILImage.open(io.BytesIO(raw), formats=_ALLOWED_FACE_FORMATS) as probe:
                width, height = probe.size
    except (PILImage.DecompressionBombError, PILImage.DecompressionBombWarning):
        return None, 'Dimensões da imagem excedem o limite permitido'
    except (UnidentifiedImageError, OSError, ValueError):
        return None, 'Imagem inválida'
    if width <= 0 or height <= 0 or width > _FACE_MAX_DIMENSION or height > _FACE_MAX_DIMENSION:
        return None, 'Dimensões da imagem excedem o limite permitido'
    frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        return None, 'Imagem inválida'
    height, width = frame.shape[:2]
    if height > _FACE_MAX_DIMENSION or width > _FACE_MAX_DIMENSION:
        return None, 'Dimensões da imagem excedem o limite permitido'
    return PEOPLE.match(frame), None


@router.post('/api/login-face')
async def login_face(request: Request, file: UploadFile = File(...)):
    now = time.monotonic()
    if _consume_face_rate_limit(_client_host(request), now):
        raise HTTPException(429, 'Muitas tentativas de reconhecimento visual; aguarde antes de tentar novamente')
    data = await file.read(5_000_001)
    if len(data) > 5_000_000:
        return {'sucesso': False, 'mensagem': 'Imagem muito grande'}
    if PEOPLE.collection is None:
        status = PEOPLE.snapshot().get('status', 'not_configured')
        return {'sucesso': False, 'mensagem': 'Use o login para autorizar a sessão. Reconhecimento visual: ' + status}
    result, error = await asyncio.to_thread(_decode_and_match_face, data)
    if error is not None:
        return {'sucesso': False, 'mensagem': error}
    # No privilege escalation through texture similarity. Explicit login remains available.
    return {'sucesso': False, 'mensagem': 'Use o login para autorizar a sessão. Reconhecimento visual: ' + result['status']}
