"""Offline security, concurrency, and gateway hardening tests (Plan 002)."""
from __future__ import annotations

import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor
import errno
import hashlib
import hmac
import io
import json
import os
import re
import struct
import sys
import tempfile
import threading
import time
import unittest
import zlib
from http.cookies import SimpleCookie
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import httpx
import numpy as np
from PIL import Image as PILImage
from fastapi import FastAPI, Response
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / 'nara-sim/src/smartwheelchair/scripts'
for _path in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import backend.auth as auth
import backend.doors as doors
import backend.people as people
import backend.robots as robots
import nara_web_server as web


def _probe_lock_free(lock: threading.RLock) -> bool:
    """Return True iff `lock` can be acquired immediately from another thread."""
    acquired: list[bool] = []

    def _worker():
        ok = lock.acquire(blocking=False)
        acquired.append(ok)
        if ok:
            lock.release()

    t = threading.Thread(target=_worker)
    t.start()
    t.join(timeout=2.0)
    return bool(acquired and acquired[0])


def _issue_cookie(username: str = 'gipar', role: str = 'admin') -> str:
    resp = Response()
    auth.issue_session(resp, username, role)
    cookie = SimpleCookie()
    cookie.load(resp.headers['set-cookie'])
    return cookie[auth.COOKIE].value


class AuthHardeningTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.tmp_path = Path(self.tmp.name)
        self.data_patch = patch.object(auth, 'DATA_ROOT', self.tmp_path)
        self.data_patch.start()
        self.addCleanup(self.data_patch.stop)
        auth.clear_revocations()
        self.addCleanup(auth.clear_revocations)

    def test_signing_key_rejects_short_key_when_auth_enforced_and_accepts_32_plus_bytes(self):
        with patch.dict(
            os.environ,
            {'NARA_HMI_PASSWORD': 'test-only-deploy-pass', 'NARA_HMI_SESSION_KEY': 'short-key'},
            clear=False,
        ):
            with self.assertRaises(RuntimeError):
                auth.signing_key()

        strong_key = 's' * 32
        with patch.dict(
            os.environ,
            {'NARA_HMI_PASSWORD': 'test-only-deploy-pass', 'NARA_HMI_SESSION_KEY': strong_key},
            clear=False,
        ):
            self.assertEqual(auth.signing_key(), strong_key.encode('utf-8'))

        # Admin-only password ALSO enforces auth_enforced() and rejects short signing keys.
        with patch.dict(
            os.environ,
            {'NARA_HMI_ADMIN_PASSWORD': 'test-only-admin-pass', 'NARA_HMI_SESSION_KEY': 'short-key'},
            clear=False,
        ):
            os.environ.pop('NARA_HMI_PASSWORD', None)
            self.assertTrue(auth.auth_enforced())
            with self.assertRaises(RuntimeError):
                auth.signing_key()

        # Dev/test compatibility when neither password is set still produces 32-byte key material.
        with patch.dict(os.environ, {'NARA_HMI_SESSION_KEY': 'short-dev-key'}, clear=False):
            os.environ.pop('NARA_HMI_PASSWORD', None)
            os.environ.pop('NARA_HMI_ADMIN_PASSWORD', None)
            self.assertFalse(auth.auth_enforced())
            derived = auth.signing_key()
            self.assertEqual(len(derived), 32)

    def test_revocations_persist_across_memory_clear_and_reload_with_0600_mode(self):
        strong_key = 'r' * 48
        with patch.dict(
            os.environ,
            {'NARA_HMI_PASSWORD': 'test-only-deploy-pass', 'NARA_HMI_SESSION_KEY': strong_key},
            clear=False,
        ):
            token = _issue_cookie('user', 'usuario')
            self.assertEqual(auth._decode_token(token)['username'], 'user')

            req = SimpleNamespace(cookies={auth.COOKIE: token})
            auth.revoke_session(req)

            revoked_file = self.tmp_path / '.revoked-jtis.json'
            self.assertTrue(revoked_file.is_file())
            self.assertEqual(os.stat(revoked_file).st_mode & 0o777, 0o600)

            # Simulate process restart: clear in-memory revocation cache only.
            auth.reset_revocation_cache()
            with self.assertRaises(ValueError):
                auth._decode_token(token)

            # clear_revocations() removes both memory and disk file.
            auth.clear_revocations()
            self.assertFalse(revoked_file.exists())
            self.assertEqual(auth._decode_token(token)['username'], 'user')

    def test_revocations_fail_gracefully_when_data_root_is_read_only(self):
        strong_key = 'q' * 48
        revoked_file = self.tmp_path / '.revoked-jtis.json'
        with patch.dict(
                 os.environ,
                 {'NARA_HMI_PASSWORD': 'test-only-deploy-pass', 'NARA_HMI_SESSION_KEY': strong_key},
                 clear=False,
             ), \
             patch.object(
                 auth.tempfile,
                 'mkstemp',
                 side_effect=OSError(errno.EROFS, 'Read-only file system'),
             ):
            token = _issue_cookie('user', 'usuario')
            # Must not raise even when disk persistence fails with EROFS (even under uid=0).
            auth.revoke_session(SimpleNamespace(cookies={auth.COOKIE: token}))
            self.assertFalse(revoked_file.exists())
            with self.assertRaises(ValueError):
                auth._decode_token(token)

    def test_revocation_cache_avoids_rereads_after_expiry_and_recovers_from_corrupt_json(self):
        strong_key = 'c' * 48
        revoked_file = self.tmp_path / '.revoked-jtis.json'
        with patch.dict(
            os.environ,
            {'NARA_HMI_PASSWORD': 'test-only-deploy-pass', 'NARA_HMI_SESSION_KEY': strong_key},
            clear=False,
        ):
            token = _issue_cookie('user', 'usuario')

            # 1. Expired persisted entries (> 2 bytes on disk) must be loaded ONCE, not on every request.
            revoked_file.write_text(json.dumps({'expired-jti-1': time.time() - 60.0}), encoding='utf-8')
            auth.reset_revocation_cache()
            read_calls = 0
            real_read_text = Path.read_text

            def spy_read_text(path_obj, *args, **kwargs):
                nonlocal read_calls
                if path_obj == revoked_file:
                    read_calls += 1
                return real_read_text(path_obj, *args, **kwargs)

            with patch.object(Path, 'read_text', spy_read_text):
                for _ in range(6):
                    self.assertEqual(auth._decode_token(token)['username'], 'user')
            self.assertEqual(read_calls, 1)

            # 2. Corrupt JSON on disk must not crash authentication and must not re-parse repeatedly.
            revoked_file.write_text('{corrupt-json-not-valid', encoding='utf-8')
            auth.reset_revocation_cache()
            read_calls = 0
            with patch.object(Path, 'read_text', spy_read_text):
                for _ in range(4):
                    self.assertEqual(auth._decode_token(token)['username'], 'user')
            self.assertEqual(read_calls, 1)

    def test_decode_token_rejects_missing_jti(self):
        strong_key = b'j' * 48
        claims = {'username': 'gipar', 'role': 'admin', 'expires': time.time() + 3600}
        payload = base64.urlsafe_b64encode(json.dumps(claims).encode()).decode()
        sig = hmac.new(strong_key, payload.encode(), hashlib.sha256).hexdigest()
        raw = payload + '.' + sig
        with patch('backend.auth.signing_key', return_value=strong_key):
            with self.assertRaises(ValueError):
                auth._decode_token(raw)

    def test_session_and_admin_reject_cross_origin_on_mutations_when_auth_enforced(self):
        strong_key = 'o' * 48
        app = FastAPI()
        app.include_router(robots.router)
        app.include_router(doors.router)

        with patch.object(robots, 'DATA_ROOT', self.tmp_path), \
             patch.dict(
                 os.environ,
                 {'NARA_HMI_PASSWORD': 'test-only-deploy-pass', 'NARA_HMI_SESSION_KEY': strong_key},
                 clear=False,
             ), \
             TestClient(app) as client:
            token = _issue_cookie('gipar', 'admin')
            client.cookies.set(auth.COOKIE, token)

            # Mutating admin() route rejects cross-origin Origin header.
            profile = robots.default_robot()
            profile.update(id='xorigin', name='X', transport='rosbridge', namespace='xorigin')
            r_admin = client.post(
                '/api/robots',
                json=profile,
                headers={'Origin': 'https://evil.example'},
            )
            self.assertEqual(r_admin.status_code, 403)

            # Mutating session() route rejects cross-origin Origin header.
            r_session = client.post(
                '/api/door-access/open',
                json={'device_id': 'device-a', 'observation_id': 'obs-1', 'password': 'test-only-value'},
                headers={'Origin': 'https://evil.example'},
            )
            self.assertEqual(r_session.status_code, 403)

            # Same-origin mutation passes the origin guard (reaches handler validation/201).
            r_same = client.post(
                '/api/robots',
                json=profile,
                headers={'Origin': 'http://testserver'},
            )
            self.assertEqual(r_same.status_code, 201)

            # Read-only GET with Origin header is unaffected.
            self.assertEqual(client.get('/api/robots', headers={'Origin': 'https://evil.example'}).status_code, 200)


class PeopleHardeningTests(unittest.TestCase):
    def setUp(self):
        people.reset_login_rate_limits()
        self.addCleanup(people.reset_login_rate_limits)
        app = FastAPI()
        app.include_router(people.router)
        self.client = TestClient(app)

    def test_login_failures_bounded_and_ip_aggregate_blocks_username_rotation(self):
        # Verify per-IP aggregate rate limit triggers HTTP 429 even when rotating usernames.
        for i in range(people._LOGIN_IP_MAX_FAILURES):
            res = self.client.post('/api/login-form', data={'username': f'rot_{i}', 'password': 'wrong'})
            self.assertEqual(res.status_code, 200)
            self.assertFalse(res.json()['sucesso'])
        blocked = self.client.post('/api/login-form', data={'username': 'fresh_user', 'password': 'wrong'})
        self.assertEqual(blocked.status_code, 429)

        # Verify total bucket cardinality is strictly bounded to _LOGIN_MAX_BUCKETS.
        people.reset_login_rate_limits()
        now = time.monotonic()
        for i in range(people._LOGIN_MAX_BUCKETS + 250):
            people._record_login_failure((f'u{i}', f'10.0.{i // 256}.{i % 256}'), now + i * 1e-4)
        self.assertLessEqual(len(people._LOGIN_FAILURES), people._LOGIN_MAX_BUCKETS)
        self.assertLessEqual(len(people._LOGIN_IP_FAILURES), people._LOGIN_MAX_BUCKETS)

    def test_login_face_short_circuits_without_imdecode_rate_limits_and_guards_oversize(self):
        # 1. Missing collection short-circuits before cv2.imdecode and preserves status message.
        with patch.object(people.PEOPLE, 'collection', None), \
             patch.object(people.cv2, 'imdecode', side_effect=AssertionError('must not decode when collection is None')):
            resp = self.client.post('/api/login-face', files={'file': ('face.jpg', b'not-even-decoded', 'image/jpeg')})
            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self.assertFalse(body['sucesso'])
            self.assertIn('Reconhecimento visual: not_configured', body['mensagem'])

        # 2. > 5 MB upload rejected cleanly.
        oversized = b'x' * (5_000_001)
        resp_big = self.client.post('/api/login-face', files={'file': ('huge.jpg', oversized, 'image/jpeg')})
        self.assertEqual(resp_big.status_code, 200)
        self.assertEqual(resp_big.json()['mensagem'], 'Imagem muito grande')

        # 3. Universal header-only bomb check rejects 5000x5000 JPEG & 12000x12000 PNG BEFORE cv2.imdecode!
        jpeg_buf = io.BytesIO()
        PILImage.new('RGB', (5000, 5000), (0, 0, 0)).save(jpeg_buf, format='JPEG', quality=10)
        jpeg_bomb = jpeg_buf.getvalue()
        self.assertLess(len(jpeg_bomb), 5_000_000)

        ihdr = b'IHDR' + struct.pack('>IIBBBBB', 12000, 12000, 8, 2, 0, 0, 0)
        iend = b'IEND'
        png_bomb = (
            b'\x89PNG\r\n\x1a\n'
            + struct.pack('>I', 13) + ihdr + struct.pack('>I', zlib.crc32(ihdr) & 0xFFFFFFFF)
            + struct.pack('>I', 0) + iend + struct.pack('>I', zlib.crc32(iend) & 0xFFFFFFFF)
        )
        with patch.object(people.PEOPLE, 'collection', object()), \
             patch.object(people.cv2, 'imdecode', side_effect=AssertionError('bomb must be rejected before imdecode')):
            for fname, payload, ctype in (
                ('bomb.jpg', jpeg_bomb, 'image/jpeg'),
                ('bomb.png', png_bomb, 'image/png'),
            ):
                resp_bomb = self.client.post('/api/login-face', files={'file': (fname, payload, ctype)})
                self.assertEqual(resp_bomb.status_code, 200)
                self.assertFalse(resp_bomb.json()['sucesso'])
                self.assertIn('Dimensões', resp_bomb.json()['mensagem'])

        # 4. Valid small image decodes in a worker thread distinct from the FastAPI event-loop thread.
        people.reset_login_rate_limits()
        img = np.zeros((32, 32, 3), dtype=np.uint8)
        ok, enc = cv2.imencode('.jpg', img)
        self.assertTrue(ok)
        small_jpeg = enc.tobytes()
        decode_threads: list[int] = []
        real_imdecode = people.cv2.imdecode

        def spy_imdecode(*args, **kwargs):
            decode_threads.append(threading.get_ident())
            return real_imdecode(*args, **kwargs)

        async def _post_on_known_event_loop():
            loop_tid = threading.get_ident()
            transport = httpx.ASGITransport(app=self.client.app)
            async with httpx.AsyncClient(transport=transport, base_url='http://testserver') as aclient:
                resp_ok = await aclient.post(
                    '/api/login-face',
                    files={'file': ('small.jpg', small_jpeg, 'image/jpeg')},
                )
            return loop_tid, resp_ok

        with patch.object(people.PEOPLE, 'collection', object()), \
             patch.object(people.PEOPLE, 'match', return_value={'status': 'no_face', 'person': None}), \
             patch.object(people.cv2, 'imdecode', side_effect=spy_imdecode):
            loop_tid, resp_ok = asyncio.run(_post_on_known_event_loop())
            self.assertEqual(resp_ok.status_code, 200)
            self.assertIn('Reconhecimento visual: no_face', resp_ok.json()['mensagem'])
            self.assertEqual(len(decode_threads), 1)
            self.assertNotEqual(decode_threads[0], loop_tid)

        # 5. Post-decode defense-in-depth guard still rejects oversized decoded frames.
        huge_frame = SimpleNamespace(shape=(5000, 100, 3))
        with patch.object(people.PEOPLE, 'collection', object()), \
             patch.object(people.cv2, 'imdecode', return_value=huge_frame):
            resp_dim = self.client.post('/api/login-face', files={'file': ('tall.jpg', small_jpeg, 'image/jpeg')})
            self.assertEqual(resp_dim.status_code, 200)
            self.assertFalse(resp_dim.json()['sucesso'])
            self.assertIn('Dimensões', resp_dim.json()['mensagem'])

        # 6. Per-IP rate limit triggers HTTP 429 after 15 requests / 60 s.
        people.reset_login_rate_limits()
        with patch.object(people.PEOPLE, 'collection', None):
            for _ in range(people._FACE_LOGIN_MAX_REQUESTS):
                r = self.client.post('/api/login-face', files={'file': ('f.jpg', b'abc', 'image/jpeg')})
                self.assertEqual(r.status_code, 200)
            r_429 = self.client.post('/api/login-face', files={'file': ('f.jpg', b'abc', 'image/jpeg')})
            self.assertEqual(r_429.status_code, 429)

    def test_admin_only_password_enforces_auth_and_rejects_default_usergipar_fail_closed(self):
        strong_key = 'm' * 48
        # 1. Admin-only deployment: auth_enforced() is True and 'user' NEVER accepts 'usergipar' or empty/admin pass.
        with patch.dict(
            os.environ,
            {'NARA_HMI_ADMIN_PASSWORD': 'only-admin-configured-secret', 'NARA_HMI_SESSION_KEY': strong_key},
            clear=False,
        ):
            os.environ.pop('NARA_HMI_PASSWORD', None)
            self.assertTrue(auth.auth_enforced())
            self.assertEqual(self.client.get('/api/people').status_code, 401)
            for candidate_pw in ('usergipar', ' ', 'only-admin-configured-secret'):
                people.reset_login_rate_limits()
                res_user = self.client.post('/api/login-form', data={'username': 'user', 'password': candidate_pw})
                self.assertEqual(res_user.status_code, 200)
                self.assertFalse(res_user.json()['sucesso'])
                self.assertNotIn(auth.COOKIE, res_user.cookies)
            # Empty form password rejected by FastAPI Form(...) validation (422) with zero cookies issued.
            res_empty = self.client.post('/api/login-form', data={'username': 'user', 'password': ''})
            self.assertEqual(res_empty.status_code, 422)
            self.assertNotIn(auth.COOKIE, res_empty.cookies)

            res_bad_admin = self.client.post('/api/login-form', data={'username': 'gipar', 'password': 'usergipar'})
            self.assertFalse(res_bad_admin.json()['sucesso'])

            res_ok_admin = self.client.post(
                '/api/login-form',
                data={'username': 'gipar', 'password': 'only-admin-configured-secret'},
            )
            self.assertEqual(res_ok_admin.status_code, 200)
            self.assertTrue(res_ok_admin.json()['sucesso'])
            self.assertEqual(res_ok_admin.json()['tipo_usuario'], 'admin')

        # 2. Local dev mode (neither password configured): incumbent 'usergipar' works for both accounts.
        people.reset_login_rate_limits()
        with patch.dict(os.environ, {'NARA_HMI_SESSION_KEY': strong_key}, clear=False):
            os.environ.pop('NARA_HMI_PASSWORD', None)
            os.environ.pop('NARA_HMI_ADMIN_PASSWORD', None)
            self.assertFalse(auth.auth_enforced())
            for acct, expected_role in (('user', 'usuario'), ('gipar', 'admin')):
                res_dev = self.client.post('/api/login-form', data={'username': acct, 'password': 'usergipar'})
                self.assertTrue(res_dev.json()['sucesso'])
                self.assertEqual(res_dev.json()['tipo_usuario'], expected_role)

    def test_login_form_utf8_non_ascii_passwords_rate_limit_and_authenticate_without_500(self):
        strong_key = 'u' * 48
        people.reset_login_rate_limits()
        # 1. Non-ASCII wrong guesses against ASCII secret return 200 (never TypeError 500) and record failures.
        with patch.dict(
            os.environ,
            {'NARA_HMI_PASSWORD': 'ascii-deploy-password', 'NARA_HMI_SESSION_KEY': strong_key},
            clear=False,
        ):
            os.environ.pop('NARA_HMI_ADMIN_PASSWORD', None)
            res_wrong_utf8 = self.client.post(
                '/api/login-form',
                data={'username': 'user', 'password': 'senha-inválida-çãé'},
            )
            self.assertEqual(res_wrong_utf8.status_code, 200)
            self.assertFalse(res_wrong_utf8.json()['sucesso'])
            self.assertEqual(sum(len(v) for v in people._LOGIN_FAILURES.values()), 1)
            self.assertEqual(sum(len(v) for v in people._LOGIN_IP_FAILURES.values()), 1)

        # 2. Configured non-ASCII UTF-8 PT-BR passwords reject ASCII/UTF-8 wrong guesses cleanly (200)
        #    and authenticate exact UTF-8 credentials (200 {'sucesso': True}).
        people.reset_login_rate_limits()
        with patch.dict(
            os.environ,
            {
                'NARA_HMI_PASSWORD': 'usuário-robô-çãé-2026',
                'NARA_HMI_ADMIN_PASSWORD': 'operação-admin-çãõ-2026',
                'NARA_HMI_SESSION_KEY': strong_key,
            },
            clear=False,
        ):
            res_ascii_guess = self.client.post(
                '/api/login-form',
                data={'username': 'gipar', 'password': 'wrong-ascii-guess'},
            )
            self.assertEqual(res_ascii_guess.status_code, 200)
            self.assertFalse(res_ascii_guess.json()['sucesso'])
            self.assertEqual(sum(len(v) for v in people._LOGIN_FAILURES.values()), 1)

            res_admin_ok = self.client.post(
                '/api/login-form',
                data={'username': 'gipar', 'password': 'operação-admin-çãõ-2026'},
            )
            self.assertEqual(res_admin_ok.status_code, 200)
            self.assertTrue(res_admin_ok.json()['sucesso'])
            self.assertEqual(res_admin_ok.json()['tipo_usuario'], 'admin')

            res_user_ok = self.client.post(
                '/api/login-form',
                data={'username': 'user', 'password': 'usuário-robô-çãé-2026'},
            )
            self.assertEqual(res_user_ok.status_code, 200)
            self.assertTrue(res_user_ok.json()['sucesso'])
            self.assertEqual(res_user_ok.json()['tipo_usuario'], 'usuario')


class RobotsHardeningTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.tmp_path = Path(self.tmp.name)
        self.store = patch.object(robots, 'DATA_ROOT', self.tmp_path)
        self.store.start()
        self.addCleanup(self.store.stop)
        self.key = patch('backend.auth.signing_key', return_value=b'k' * 48)
        self.key.start()
        self.addCleanup(self.key.stop)
        robots.STREAMS.clear()
        self.addCleanup(robots.STREAMS.clear)
        robots.configure(lambda: None)
        self.addCleanup(lambda: robots.configure(lambda: None))
        app = FastAPI()
        app.include_router(robots.router)
        self.client = TestClient(app)
        self.client.cookies.set(auth.COOKIE, _issue_cookie('gipar', 'admin'))

    def test_model_download_headers_and_directory_quota(self):
        obj_bytes = b'v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n'
        upload = self.client.post('/api/robot-models', files={'file': ('tri.obj', obj_bytes)})
        self.assertEqual(upload.status_code, 201)
        model_url = upload.json()['model_url']
        filename = model_url.rsplit('/', 1)[-1]

        download = self.client.get(model_url)
        self.assertEqual(download.status_code, 200)
        self.assertEqual(download.headers.get('x-content-type-options'), 'nosniff')
        self.assertEqual(download.headers.get('content-disposition'), f'attachment; filename="{filename}"')

        # Enforce total directory quota in DATA_ROOT / 'models'.
        second_obj = b'v 0 0 0\nv 2 0 0\nv 0 2 0\nf 1 2 3\n'
        with patch.object(robots, 'MAX_MODELS_DIR_BYTES', len(obj_bytes) + 4):
            over_quota = self.client.post('/api/robot-models', files={'file': ('big.obj', second_obj)})
            self.assertEqual(over_quota.status_code, 507)

        # Failed atomic write cleans up its .tmp file so quota is never leaked.
        third_obj = b'v 0 0 0\nv 3 0 0\nv 0 3 0\nf 1 2 3\n'
        real_replace = Path.replace

        def fail_replace(path_obj, target):
            if path_obj.name.endswith('.tmp'):
                raise OSError('simulated replace failure')
            return real_replace(path_obj, target)

        with patch.object(Path, 'replace', fail_replace):
            with self.assertRaises(OSError):
                self.client.post('/api/robot-models', files={'file': ('fail.obj', third_obj)})
        leftover_tmps = [p for p in (self.tmp_path / 'models').iterdir() if p.name.endswith('.tmp')]
        self.assertEqual(leftover_tmps, [])

        # GET /api/robot-models/{filename} requires session when auth_enforced() is True.
        with patch.dict(os.environ, {'NARA_HMI_ADMIN_PASSWORD': 'admin-model-guard'}, clear=False):
            os.environ.pop('NARA_HMI_PASSWORD', None)
            anon_app = FastAPI()
            anon_app.include_router(robots.router)
            with TestClient(anon_app) as anon_client:
                self.assertEqual(anon_client.get(model_url).status_code, 401)
                anon_client.cookies.set(auth.COOKIE, _issue_cookie('user', 'usuario'))
                self.assertEqual(anon_client.get(model_url).status_code, 200)

        # write_profiles uses mkstemp + fsync + os.replace and cleans up .tmp on failure.
        profile = robots.default_robot()
        fsync_calls: list[int] = []
        real_fsync = os.fsync
        with patch.object(os, 'fsync', side_effect=lambda fd: (fsync_calls.append(fd), real_fsync(fd))[1]):
            robots.write_profiles([profile])
        self.assertGreaterEqual(len(fsync_calls), 1)
        with patch.object(os, 'replace', side_effect=OSError('simulated profile replace error')):
            with self.assertRaises(OSError):
                robots.write_profiles([profile])
        leftover_profile_tmps = [p for p in self.tmp_path.iterdir() if p.name.endswith('.tmp')]
        self.assertEqual(leftover_profile_tmps, [])

    def test_robot_camera_viewer1_cancel_mid_subscribe_neither_leaks_sub_nor_kills_viewer2(self):
        profile = robots.default_robot()
        profile.update(id='race-bot', name='Race Bot', transport='rosbridge', namespace='race_bot')
        profile['topics'] = {
            **profile['topics'],
            'cmd_vel': '/race_bot/cmd_vel',
            'camera_main': '/race_bot/image_a',
            'camera_secondary': '/race_bot/image_b',
            'map': '/race_bot/map',
            'pose': '/race_bot/odom',
            'goal': '/race_bot/goal_pose',
        }
        self.assertEqual(self.client.post('/api/robots', json=profile).status_code, 201)

        # Case A: Single viewer cancels while create_subscription is blocked -> subscription is destroyed, not leaked.
        entered_a = threading.Event()
        release_a = threading.Event()
        destroyed_a = threading.Event()
        created_a: list[str] = []
        destroyed_list_a: list[str] = []
        callbacks_a = []
        bridge_calls_a = []

        class BlockingNodeA:
            robot_codename = 'alfa'

            class bridge:
                @staticmethod
                def imgmsg_to_cv2(_msg, desired_encoding='bgr8'):
                    bridge_calls_a.append(True)
                    return np.zeros((8, 8, 3), dtype=np.uint8)

            def get_topic_names_and_types(self):
                return [('/race_bot/image_a', ['sensor_msgs/msg/Image'])]

            def create_subscription(self, _msg_type, _topic, cb, _qos):
                callbacks_a.append(cb)
                entered_a.set()
                release_a.wait(timeout=3.0)
                sub = 'sub-a-1'
                created_a.append(sub)
                return sub

            def destroy_subscription(self, sub):
                destroyed_list_a.append(sub)
                destroyed_a.set()

        robots.configure(BlockingNodeA)

        async def _run_case_a():
            task1 = asyncio.create_task(robots.robot_camera('race-bot', 'main'))
            self.assertTrue(await asyncio.to_thread(entered_a.wait, 2.0))
            task1.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task1
            release_a.set()
            self.assertTrue(await asyncio.to_thread(destroyed_a.wait, 2.0))

        asyncio.run(_run_case_a())
        self.assertEqual(created_a, ['sub-a-1'])
        self.assertEqual(destroyed_list_a, ['sub-a-1'])
        self.assertNotIn('/race_bot/image_a', robots.STREAMS)
        # Early-return in receive() when closing skips bridge/imencode completely.
        callbacks_a[0](object())
        self.assertEqual(bridge_calls_a, [])

        # Case B: Viewer 1 cancels mid-create_subscription while Viewer 2 is already attached.
        entered_b = threading.Event()
        release_b = threading.Event()
        created_b: list[str] = []
        destroyed_list_b: list[str] = []
        callbacks_b = []

        class BlockingNodeB:
            robot_codename = 'alfa'

            class bridge:
                @staticmethod
                def imgmsg_to_cv2(_msg, desired_encoding='bgr8'):
                    return np.zeros((16, 16, 3), dtype=np.uint8)

            def get_topic_names_and_types(self):
                return [('/race_bot/image_b', ['sensor_msgs/msg/Image'])]

            def create_subscription(self, _msg_type, _topic, cb, _qos):
                callbacks_b.append(cb)
                entered_b.set()
                release_b.wait(timeout=3.0)
                sub = 'sub-b-1'
                created_b.append(sub)
                return sub

            def destroy_subscription(self, sub):
                destroyed_list_b.append(sub)

        robots.configure(BlockingNodeB)

        async def _run_case_b():
            task1 = asyncio.create_task(robots.robot_camera('race-bot', 'secondary'))
            self.assertTrue(await asyncio.to_thread(entered_b.wait, 2.0))
            # Viewer 2 joins while Viewer 1 is still blocked in create_subscription.
            resp2 = await robots.robot_camera('race-bot', 'secondary')
            gen2 = resp2.body_iterator
            # Cancel Viewer 1 before create_subscription finishes.
            task1.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task1
            # Let create_subscription finish -> must attach for Viewer 2, NOT destroy!
            release_b.set()
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                with robots._STREAM_LOCK:
                    entry = robots.STREAMS.get('/race_bot/image_b')
                    if entry is not None and entry['subscription'] == 'sub-b-1':
                        break
                await asyncio.sleep(0.01)
            self.assertEqual(destroyed_list_b, [])
            callbacks_b[0](object())
            chunk = await asyncio.wait_for(gen2.__anext__(), timeout=2.0)
            self.assertIn(b'Content-Type: image/jpeg', chunk)
            await gen2.aclose()

        asyncio.run(_run_case_b())
        self.assertEqual(created_b, ['sub-b-1'])
        self.assertEqual(destroyed_list_b, ['sub-b-1'])
        self.assertNotIn('/race_bot/image_b', robots.STREAMS)

    def test_robot_camera_validates_type_caps_viewers_and_avoids_stream_lock_deadlock(self):
        profile = robots.default_robot()
        profile.update(id='cam-bot', name='Cam Bot', transport='rosbridge', namespace='cam_bot')
        profile['topics'] = {
            **profile['topics'],
            'cmd_vel': '/cam_bot/cmd_vel',
            'camera_main': '/cam_bot/not_an_image',
            'camera_secondary': '/cam_bot/image_raw',
            'map': '/cam_bot/map',
            'pose': '/cam_bot/odom',
            'goal': '/cam_bot/goal_pose',
        }
        self.assertEqual(self.client.post('/api/robots', json=profile).status_code, 201)

        create_lock_free: list[bool] = []
        destroy_lock_free: list[bool] = []
        callbacks = []

        class FakeNode:
            robot_codename = 'alfa'

            class bridge:
                @staticmethod
                def imgmsg_to_cv2(_msg, desired_encoding='bgr8'):
                    return np.zeros((16, 16, 3), dtype=np.uint8)

            def get_topic_names_and_types(self):
                return [
                    ('/cam_bot/not_an_image', ['std_msgs/msg/String']),
                    ('/cam_bot/image_raw', ['sensor_msgs/msg/Image']),
                ]

            def create_subscription(self, _msg_type, _topic, cb, _qos):
                create_lock_free.append(_probe_lock_free(robots._STREAM_LOCK))
                callbacks.append(cb)
                return 'sub-token-1'

            def destroy_subscription(self, sub):
                destroy_lock_free.append(_probe_lock_free(robots._STREAM_LOCK))
                self.destroyed = sub

        node = FakeNode()
        robots.configure(lambda: node)

        # 1. Wrong ROS topic type rejected with HTTP 422.
        wrong_type = self.client.get('/api/robots/cam-bot/camera/main')
        self.assertEqual(wrong_type.status_code, 422)

        # 2. Viewer cap enforced with HTTP 429.
        robots.STREAMS['/cam_bot/image_raw'] = {
            'jpeg': None,
            'sequence': 0,
            'users': robots.MAX_CAMERA_VIEWERS_PER_TOPIC,
            'subscription': 'existing',
            'closing': False,
        }
        capped = self.client.get('/api/robots/cam-bot/camera/secondary')
        self.assertEqual(capped.status_code, 429)
        robots.STREAMS.clear()

        # 3. create_subscription & destroy_subscription both run with _STREAM_LOCK free.
        async def _stream_one_frame_and_close():
            resp = await robots.robot_camera('cam-bot', 'secondary')
            gen = resp.body_iterator
            self.assertEqual(len(callbacks), 1)
            callbacks[0](object())
            chunk = await asyncio.wait_for(gen.__anext__(), timeout=2.0)
            self.assertIn(b'Content-Type: image/jpeg', chunk)
            await gen.aclose()

        asyncio.run(_stream_one_frame_and_close())
        self.assertEqual(create_lock_free, [True])
        self.assertEqual(destroy_lock_free, [True])
        self.assertEqual(getattr(node, 'destroyed', None), 'sub-token-1')
        self.assertNotIn('/cam_bot/image_raw', robots.STREAMS)


class DoorRuntimeLockPersistenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'devices.json'
        self.path.write_text(
            json.dumps({
                'devices': [{
                    'id': 'device-a',
                    'name': 'Door actuator',
                    'target_topic': '/test_door/target',
                    'feedback_topic': '/test_door/state',
                    'joint_name': 'opening',
                    'open_position': 1.75,
                    'password_hash': 'unconfigured',
                }]
            }),
            encoding='utf-8',
        )
        self.closed = SimpleNamespace(
            snapshot=lambda _poses: [{
                'id': 'closed-obs',
                'age_s': 0.2,
                'capture_pose': {'x': 0.0, 'y': 0.0, 'yaw': 0.0},
                'kind': 'unknown',
                'keyframe_id': 'view-1',
            }]
        )
        self.mapping = SimpleNamespace(
            lock=threading.RLock(),
            suspended=False,
            persistence_status={'localization': 'current_session'},
            slam_poses={},
            store=SimpleNamespace(manifest={'map_id': 'map-a'}),
            generation=1,
            closed_doors=self.closed,
            memory=SimpleNamespace(lock=threading.RLock(), latest_pose=(0.0, 0.0, 0.0)),
        )
        self.node = SimpleNamespace(
            mapping=self.mapping,
            lock=threading.RLock(),
            stop_requested=True,
            motion_epoch=1,
            navigation=SimpleNamespace(active=False),
            current_linear_speed=0.0,
            current_angular_speed=0.0,
            create_publisher=Mock(return_value=Mock()),
            create_subscription=Mock(),
            create_timer=Mock(),
            get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=10_000_000_000)),
        )
        self.runtime = doors.DoorRuntime(self.node, self.path)

    def test_password_clears_lockouts_does_not_hold_access_lock_during_disk_io_and_is_atomic_on_failure(self):
        # Seed prior lockout failures on device-a.
        now = self.runtime.access.clock()
        self.runtime.access.failures['device-a'] = [now] * 5

        access_lock_free: list[bool] = []
        runtime_lock_free: list[bool] = []
        real_private_json = doors.private_json

        def spy_private_json(path, data):
            access_lock_free.append(_probe_lock_free(self.runtime.access.lock))
            runtime_lock_free.append(_probe_lock_free(self.runtime.lock))
            return real_private_json(path, data)

        with patch.object(doors, 'private_json', side_effect=spy_private_json):
            self.runtime.password('device-a', 'test-new-secret-1')

        self.assertEqual(access_lock_free, [True])
        self.assertEqual(runtime_lock_free, [True])
        self.assertNotIn('device-a', self.runtime.access.failures)
        saved_hash = self.runtime.access.devices['device-a'].password_hash
        self.assertTrue(saved_hash.startswith('scrypt$'))

        # If disk persistence fails, in-memory password_hash and failures must stay untouched.
        self.runtime.access.failures['device-a'] = [now]
        with patch.object(doors, 'private_json', side_effect=OSError('disk full')):
            with self.assertRaises(OSError):
                self.runtime.password('device-a', 'test-new-secret-2')
        self.assertEqual(self.runtime.access.devices['device-a'].password_hash, saved_hash)
        self.assertEqual(self.runtime.access.failures.get('device-a'), [now])

    def test_bind_does_not_hold_access_lock_during_disk_io_and_mutates_only_after_persist(self):
        access_lock_free: list[bool] = []
        runtime_lock_free: list[bool] = []
        real_private_json = doors.private_json

        def spy_private_json(path, data):
            access_lock_free.append(_probe_lock_free(self.runtime.access.lock))
            runtime_lock_free.append(_probe_lock_free(self.runtime.lock))
            return real_private_json(path, data)

        with patch.object(doors, 'private_json', side_effect=spy_private_json):
            self.runtime.bind('device-a', 'closed-obs')

        self.assertEqual(access_lock_free, [True])
        self.assertEqual(runtime_lock_free, [True])
        self.assertEqual(self.runtime.bindings.get('map-a:closed-obs'), 'device-a')

        # If persistence fails on a new observation, in-memory bindings must not change.
        self.closed.snapshot = lambda _poses: [{
            'id': 'closed-obs-2',
            'age_s': 0.2,
            'capture_pose': {'x': 0.0, 'y': 0.0, 'yaw': 0.0},
            'kind': 'unknown',
            'keyframe_id': 'view-2',
        }]
        with patch.object(doors, 'private_json', side_effect=OSError('disk full')):
            with self.assertRaises(OSError):
                self.runtime.bind('device-a', 'closed-obs-2')
        self.assertNotIn('map-a:closed-obs-2', self.runtime.bindings)


class GatewaySecurityHardeningTests(unittest.TestCase):
    def setUp(self):
        auth.clear_revocations()
        people.reset_login_rate_limits()
        web.connected_clients.clear()
        self.addCleanup(auth.clear_revocations)
        self.addCleanup(people.reset_login_rate_limits)
        self.addCleanup(web.connected_clients.clear)

    def test_dead_research_legacy_route_and_unused_is_exploring_state_removed(self):
        self.assertFalse(hasattr(web, 'HTML_CONTENT'))
        self.assertNotIn('is_exploring', web.SHARED_STATE)
        with patch.dict(os.environ, {}, clear=False), TestClient(web.app) as client:
            os.environ.pop('NARA_HMI_PASSWORD', None)
            os.environ.pop('NARA_HMI_ADMIN_PASSWORD', None)
            self.assertEqual(client.get('/research-legacy').status_code, 404)
            self.assertEqual(client.post('/api/explore/stop').status_code, 200)
            self.assertNotIn('is_exploring', web.SHARED_STATE)

    def test_chat_and_surface_ply_input_bounds_and_full_clamp(self):
        captured_budgets: list[int] = []
        fake_surface = SimpleNamespace(
            lock=threading.RLock(),
            archive=[{'triangles': 5_000_000}],
            patches=[],
            export_ascii_ply=lambda poses=None, max_triangles=None, color_mode='rgb': (
                captured_budgets.append(max_triangles) or 'ply\nformat ascii 1.0\nelement vertex 0\nelement face 0\nend_header\n'
            ),
        )
        fake_mapping = SimpleNamespace(
            lock=threading.RLock(),
            surface=fake_surface,
            slam_poses={},
            generation=1,
            persistence_status={'map_id': 'map-ply-cap'},
        )
        fake_node = SimpleNamespace(mapping=fake_mapping)

        with patch.dict(os.environ, {'NARA_AI_ENABLED': '1'}, clear=False), \
             patch.dict(web.SHARED_STATE, {'ros_node': fake_node, 'agent_system': None}), \
             TestClient(web.app) as client:
            os.environ.pop('NARA_HMI_PASSWORD', None)
            os.environ.pop('NARA_HMI_ADMIN_PASSWORD', None)
            # ChatRequest rejects > 2000 chars and empty messages with 422.
            self.assertEqual(client.post('/api/chat', json={'message': 'a' * 2001}).status_code, 422)
            self.assertEqual(client.post('/api/chat', json={'message': ''}).status_code, 422)

            # export_surface_ply rejects max_triangles > 500_000 (422) and < 1 (422).
            self.assertEqual(client.get('/api/mapping/surface.ply?max_triangles=500001').status_code, 422)
            self.assertEqual(client.get('/api/mapping/surface.ply?max_triangles=0').status_code, 422)

            # full=true is clamped to <= 500_000 even if archive reports 5M triangles.
            r_full = client.get('/api/mapping/surface.ply?full=true')
            self.assertEqual(r_full.status_code, 200)
            self.assertEqual(captured_budgets[-1], web.MAX_PLY_TRIANGLES)

    def test_health_probe_unauthenticated_and_security_headers_attached(self):
        with patch.dict(
            os.environ,
            {'NARA_HMI_PASSWORD': 'test-only-deploy-pass', 'NARA_HMI_SESSION_KEY': 'h' * 48},
            clear=False,
        ), TestClient(web.app) as client, TestClient(web.app, client=('127.0.0.1', 50000)) as loopback_client:
            resp = client.get('/api/health')
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.json(), {'status': 'ok'})
            self.assertEqual(resp.headers.get('x-content-type-options'), 'nosniff')
            self.assertEqual(resp.headers.get('x-frame-options'), 'SAMEORIGIN')
            self.assertEqual(resp.headers.get('referrer-policy'), 'same-origin')
            # Remote unauthenticated stop rejected; loopback non-browser CLI stop allowed.
            self.assertEqual(client.post('/api/explore/stop').status_code, 401)
            self.assertEqual(loopback_client.post('/api/explore/stop').status_code, 200)

    def test_websocket_auth_origin_cap_and_parallel_timeout_close(self):
        strong_key = 'w' * 48
        with patch.dict(
            os.environ,
            {'NARA_HMI_PASSWORD': 'test-only-deploy-pass', 'NARA_HMI_SESSION_KEY': strong_key},
            clear=False,
        ), TestClient(web.app) as client:
            # 1. Unauthenticated /ws rejected with 4401.
            with self.assertRaises(WebSocketDisconnect) as ctx_unauth:
                with client.websocket_connect('/ws'):
                    pass
            self.assertEqual(ctx_unauth.exception.code, 4401)

            # 2. Cross-origin /ws rejected even with valid cookie.
            token = _issue_cookie('user', 'usuario')
            with self.assertRaises(WebSocketDisconnect) as ctx_xorigin:
                with client.websocket_connect(
                    '/ws',
                    headers={'Origin': 'https://evil.example', 'Cookie': f'{auth.COOKIE}={token}'},
                ):
                    pass
            self.assertEqual(ctx_xorigin.exception.code, 4401)

            # 3. Same-origin authenticated /ws succeeds and answers ping.
            with client.websocket_connect(
                '/ws',
                headers={'Origin': 'http://testserver', 'Cookie': f'{auth.COOKIE}={token}'},
            ) as ws:
                ws.send_text(json.dumps({'action': 'ping'}))
                self.assertEqual(json.loads(ws.receive_text()), {'type': 'pong'})

            # 4. Excess /ws connections over MAX_WS_CLIENTS rejected with code 1008.
            web.connected_clients.extend([object() for _ in range(web.MAX_WS_CLIENTS)])
            try:
                with self.assertRaises(WebSocketDisconnect) as ctx_cap:
                    with client.websocket_connect(
                        '/ws',
                        headers={'Origin': 'http://testserver', 'Cookie': f'{auth.COOKIE}={token}'},
                    ):
                        pass
                self.assertEqual(ctx_cap.exception.code, 1008)
            finally:
                web.connected_clients.clear()

        # 5. Broadcast runs in parallel, delivers to healthy clients, and closes/drops timed-out clients with 1008.
        received_fast: list[str] = []

        class FastWS:
            async def send_text(self, msg: str):
                received_fast.append(msg)

            async def close(self, code: int = 1000):
                raise AssertionError('healthy client should not be closed')

        class SlowWS:
            def __init__(self):
                self.closed_codes: list[int] = []

            async def send_text(self, _msg: str):
                await asyncio.sleep(5.0)

            async def close(self, code: int = 1000):
                self.closed_codes.append(code)

        fast_ws = FastWS()
        slow_ws = SlowWS()
        web.connected_clients[:] = [slow_ws, fast_ws]
        t0 = time.monotonic()
        asyncio.run(web._broadcast_text('{"type":"PING"}', timeout=0.05))
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 0.5)
        self.assertEqual(received_fast, ['{"type":"PING"}'])
        self.assertEqual(slow_ws.closed_codes, [1008])
        self.assertEqual(web.connected_clients, [fast_ws])

    def test_offline_endpoints_return_clean_409_or_503_without_http_500(self):
        # 1. /api/mapping/observe handles missing 'reason' key cleanly (409, no KeyError 500).
        fake_mapping = SimpleNamespace(
            observe=lambda _model: {'accepted': False, 'detail': 'IA desativada'},
        )
        with patch.dict(os.environ, {}, clear=False), \
             patch.dict(web.SHARED_STATE, {'ros_node': SimpleNamespace(mapping=fake_mapping), 'agent_system': None}), \
             TestClient(web.app) as client:
            os.environ.pop('NARA_HMI_PASSWORD', None)
            os.environ.pop('NARA_HMI_ADMIN_PASSWORD', None)
            r_obs = client.post('/api/mapping/observe', json={'model': 'qwen3.5:2b'})
            self.assertEqual(r_obs.status_code, 409)
            self.assertEqual(r_obs.json()['detail'], 'IA desativada')

            fake_mapping.observe = lambda _model: {'accepted': False}
            r_obs_fallback = client.post('/api/mapping/observe', json={'model': 'qwen3.5:2b'})
            self.assertEqual(r_obs_fallback.status_code, 409)
            self.assertEqual(r_obs_fallback.json()['detail'], 'Observação recusada')

        # 2. Offline approve_semantic_goal, configure_vision, and annotated.jpg return HTTP 503 cleanly.
        with patch.dict(os.environ, {}, clear=False), \
             patch.dict(web.SHARED_STATE, {'ros_node': None, 'agent_system': None}), \
             TestClient(web.app) as client:
            os.environ.pop('NARA_HMI_PASSWORD', None)
            os.environ.pop('NARA_HMI_ADMIN_PASSWORD', None)
            self.assertEqual(client.post('/api/navigation/proposals/prop-1/approve').status_code, 503)
            self.assertEqual(client.post('/api/vision/model', json={'model': 'qwen3.5:2b'}).status_code, 503)
            self.assertEqual(client.get('/api/perception/annotated.jpg?stamp=1.0').status_code, 503)

        # Node present but node.mapping is None -> 503 cleanly.
        with patch.dict(os.environ, {}, clear=False), \
             patch.dict(web.SHARED_STATE, {'ros_node': SimpleNamespace(mapping=None, navigation=None), 'agent_system': object()}), \
             TestClient(web.app) as client:
            os.environ.pop('NARA_HMI_PASSWORD', None)
            os.environ.pop('NARA_HMI_ADMIN_PASSWORD', None)
            self.assertEqual(client.post('/api/navigation/proposals/prop-1/approve').status_code, 503)
            self.assertEqual(client.get('/api/perception/annotated.jpg?stamp=1.0').status_code, 503)
            self.assertIsNone(web._read_annotated_detection_jpeg(SimpleNamespace(mapping=None), 1.0))

    def test_bind_host_guard_and_run_unified_env_allowlist_and_health_probe(self):
        # Unauthenticated default falls back to loopback; explicit non-loopback without auth raises.
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop('NARA_HMI_PASSWORD', None)
            os.environ.pop('NARA_HMI_ADMIN_PASSWORD', None)
            os.environ.pop('NARA_BIND_HOST', None)
            self.assertEqual(web._resolve_bind_host('0.0.0.0'), '127.0.0.1')
            self.assertEqual(web._resolve_bind_host('127.0.0.1'), '127.0.0.1')

        with patch.dict(os.environ, {'NARA_BIND_HOST': '0.0.0.0'}, clear=False):
            os.environ.pop('NARA_HMI_PASSWORD', None)
            os.environ.pop('NARA_HMI_ADMIN_PASSWORD', None)
            with self.assertRaises(RuntimeError):
                web._resolve_bind_host('0.0.0.0')

        with patch.dict(os.environ, {'NARA_BIND_HOST': '0.0.0.0', 'NARA_HMI_PASSWORD': 'test-only-deploy-pass'}, clear=False):
            self.assertEqual(web._resolve_bind_host('0.0.0.0'), '0.0.0.0')

        with patch.dict(os.environ, {'NARA_BIND_HOST': '0.0.0.0', 'NARA_HMI_ADMIN_PASSWORD': 'test-only-admin-pass'}, clear=False):
            os.environ.pop('NARA_HMI_PASSWORD', None)
            self.assertEqual(web._resolve_bind_host('0.0.0.0'), '0.0.0.0')

        # Verify nara_agent_node.main defaults bind_host to 127.0.0.1 unless NARA_BIND_HOST is explicitly set.
        agent_node_src = (SCRIPTS_DIR / 'nara_agent_node.py').read_text(encoding='utf-8')
        self.assertIn('os.getenv("NARA_BIND_HOST", "127.0.0.1")', agent_node_src)
        self.assertNotIn('os.getenv("NARA_BIND_HOST", "0.0.0.0")', agent_node_src)

        # Verify run_unified.sh forwards required vars, bounds /api/explore/stop curl, uses $NARA_HMI_IMAGE, and probes /api/health.
        script = (REPO_ROOT / 'run_unified.sh').read_text(encoding='utf-8')
        for var_name in (
            'NARA_HMI_ADMIN_PASSWORD',
            'NARA_HMI_SESSION_KEY',
            'NARA_BIND_HOST',
            'NARA_PROMPT_CONTRACT',
            'NARA_OLLAMA_KEEP_ALIVE',
            'NARA_FAST_KERNELS_BACKEND',
            'NARA_MJPEG_FPS',
            'NARA_MJPEG_QUALITY',
            'NARA_ASSISTANCE_ADAPTER',
        ):
            self.assertIn(var_name, script)
        self.assertIn('curl --max-time 5 -fsS -X POST http://127.0.0.1:8000/api/explore/stop', script)
        self.assertIn('--name nara_safety_bridge "$NARA_HMI_IMAGE"', script)
        self.assertIn('NARA_HEALTH_HOST="${NARA_BIND_HOST:-127.0.0.1}"', script)
        self.assertIn('http://${NARA_HEALTH_HOST}:8000/api/health', script)
        self.assertNotIn('/api/state', script)

    def test_reset_service_lazy_init_and_state_history_are_thread_safe(self):
        created = []
        barrier = threading.Barrier(8)

        class FakeSimulationReset:
            def __init__(self, node, exploration):
                time.sleep(0.01)
                created.append((node, exploration))

        fake_node = SimpleNamespace(lock=threading.RLock())
        fake_agent = SimpleNamespace(exploration=object())
        results = []

        def _worker():
            barrier.wait()
            results.append(web.simulation_reset())

        prev_reset = web.RESET_SERVICE
        web.RESET_SERVICE = None
        try:
            with patch.dict(web.SHARED_STATE, {'ros_node': fake_node, 'agent_system': fake_agent}), \
                 patch('nara_simulation.SimulationReset', FakeSimulationReset):
                threads = [threading.Thread(target=_worker) for _ in range(8)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(timeout=5.0)
            self.assertEqual(len(created), 1)
            self.assertEqual(len(results), 8)
            self.assertEqual(len({id(r) for r in results}), 1)
        finally:
            web.RESET_SERVICE = prev_reset

        # Concurrent notify_state_transition keeps bounded state_history without races.
        with web._STATE_LOCK:
            web.SHARED_STATE['state_history'].clear()
        with patch.object(web, 'SERVER_LOOP', None):
            def _emit(idx):
                for j in range(25):
                    web.notify_state_transition(f'S_{idx}_{j}', f'desc_{j}')

            threads = [threading.Thread(target=_emit, args=(i,)) for i in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=5.0)
        with web._STATE_LOCK:
            self.assertEqual(len(web.SHARED_STATE['state_history']), 50)
            web.SHARED_STATE['state_history'].clear()

    def test_urgent_estop_uses_bounded_executor_without_thread_spawn_dos(self):
        self.assertIsInstance(web._ESTOP_EXECUTOR, ThreadPoolExecutor)
        self.assertEqual(web._ESTOP_EXECUTOR._max_workers, 2)
        self.assertEqual(web._ESTOP_EXECUTOR._thread_name_prefix, 'nara-estop')

        state_lock = threading.Lock()
        active = 0
        peak_active = 0
        thread_names: set[str] = set()

        def _stop_work():
            nonlocal active, peak_active
            with state_lock:
                active += 1
                peak_active = max(peak_active, active)
                thread_names.add(threading.current_thread().name)
            try:
                time.sleep(0.01)
                return 'stopped'
            finally:
                with state_lock:
                    active -= 1

        async def _burst():
            return await asyncio.gather(*(web._run_urgent_estop(_stop_work) for _ in range(20)))

        # Warm up up to max_workers=2, then verify a second 20-request burst spawns ZERO new OS threads.
        with patch.object(threading, 'Thread', wraps=threading.Thread) as thread_spy:
            out1 = asyncio.run(_burst())
            self.assertLessEqual(thread_spy.call_count, 2)
            thread_spy.reset_mock()
            out = asyncio.run(_burst())
            self.assertEqual(thread_spy.call_count, 0)
        self.assertEqual(out, ['stopped'] * 20)
        self.assertLessEqual(peak_active, 2)
        self.assertLessEqual(len(thread_names), 2)
        self.assertTrue(all(name.startswith('nara-estop') for name in thread_names))

        def _boom():
            raise RuntimeError('estop-failure')

        with self.assertRaisesRegex(RuntimeError, 'estop-failure'):
            asyncio.run(web._run_urgent_estop(_boom))

    def test_explore_stop_protects_remote_and_csrf_while_allowing_loopback_cli(self):
        strong_key = 'e' * 48
        stop_calls: list[bool] = []
        fake_node = SimpleNamespace(
            stop_requested=False,
            stop_robot=lambda: stop_calls.append(True),
        )
        fake_agent = SimpleNamespace(stop_continuous_exploration=Mock())

        with patch.dict(
            os.environ,
            {'NARA_HMI_ADMIN_PASSWORD': 'estop-admin-secret', 'NARA_HMI_SESSION_KEY': strong_key},
            clear=False,
        ), patch.dict(
            web.SHARED_STATE,
            {'ros_node': fake_node, 'agent_system': fake_agent},
        ), TestClient(web.app, client=('198.51.100.42', 50000)) as remote_client, \
             TestClient(web.app, client=('127.0.0.1', 50000)) as lo4_client, \
             TestClient(web.app, client=('::1', 50000)) as lo6_client:
            os.environ.pop('NARA_HMI_PASSWORD', None)
            token = _issue_cookie('gipar', 'admin')

            # 1. Remote unauthenticated stop blocked (401); stop_requested untouched.
            self.assertEqual(remote_client.post('/api/explore/stop').status_code, 401)
            self.assertFalse(fake_node.stop_requested)
            self.assertEqual(stop_calls, [])

            # 2. Loopback cross-site CSRF blocked (403) even with or without session cookie, or Origin: null.
            self.assertEqual(
                lo4_client.post('/api/explore/stop', headers={'Origin': 'https://evil.example'}).status_code,
                403,
            )
            self.assertEqual(
                lo4_client.post(
                    '/api/explore/stop',
                    headers={'Origin': 'https://evil.example', 'Cookie': f'{auth.COOKIE}={token}'},
                ).status_code,
                403,
            )
            self.assertEqual(
                lo4_client.post('/api/explore/stop', headers={'Origin': 'null'}).status_code,
                403,
            )
            self.assertEqual(
                lo4_client.post('/api/explore/stop', headers={'Sec-Fetch-Site': 'cross-site'}).status_code,
                401,
            )
            self.assertFalse(fake_node.stop_requested)

            # 3. Loopback non-browser CLI (127.0.0.1 and ::1, no Origin) allowed (200).
            self.assertEqual(lo4_client.post('/api/explore/stop').status_code, 200)
            self.assertTrue(fake_node.stop_requested)
            self.assertEqual(len(stop_calls), 1)
            fake_node.stop_requested = False
            self.assertEqual(lo6_client.post('/api/explore/stop').status_code, 200)
            self.assertTrue(fake_node.stop_requested)
            self.assertEqual(len(stop_calls), 2)

            # 4. Authenticated same-origin browser stop from remote host allowed (200); cross-origin rejected (403).
            fake_node.stop_requested = False
            remote_client.cookies.set(auth.COOKIE, token)
            self.assertEqual(
                remote_client.post('/api/explore/stop', headers={'Origin': 'https://evil.example'}).status_code,
                403,
            )
            self.assertFalse(fake_node.stop_requested)
            self.assertEqual(
                remote_client.post('/api/explore/stop', headers={'Origin': 'http://testserver'}).status_code,
                200,
            )
            self.assertTrue(fake_node.stop_requested)

    def test_websocket_per_client_send_serialization_and_cleanup(self):
        class SerialProbeWS:
            def __init__(self, delay: float = 0.025):
                self.delay = delay
                self.in_flight = 0
                self.max_in_flight = 0
                self.messages: list[str] = []

            async def send_text(self, msg: str):
                self.in_flight += 1
                self.max_in_flight = max(self.max_in_flight, self.in_flight)
                if self.in_flight > 1:
                    self.in_flight -= 1
                    raise AssertionError('concurrent ws.send_text interleaving detected on same client')
                try:
                    await asyncio.sleep(self.delay)
                    self.messages.append(msg)
                finally:
                    self.in_flight -= 1

            async def close(self, code: int = 1000):
                pass

        slow_serial = SerialProbeWS(delay=0.025)
        fast_peer = SerialProbeWS(delay=0.0)
        fast_done_at: list[float] = []
        orig_fast_send = fast_peer.send_text

        async def _timed_fast_send(msg: str):
            await orig_fast_send(msg)
            fast_done_at.append(time.monotonic())

        fast_peer.send_text = _timed_fast_send
        web.connected_clients[:] = [slow_serial, fast_peer]

        async def _concurrent_sends():
            t0 = time.monotonic()
            await asyncio.gather(
                *(web._broadcast_text(f'{{"seq":{i}}}', timeout=1.5) for i in range(5)),
                web.broadcast_event('STATE_TRANSITION', {'state': 'NAV'}),
            )
            return t0

        t_start = asyncio.run(_concurrent_sends())
        self.assertEqual(slow_serial.max_in_flight, 1)
        self.assertEqual(len(slow_serial.messages), 6)
        self.assertEqual(len(fast_peer.messages), 6)
        # Fast peer is not serialized behind slow_serial's per-client lock.
        self.assertLess(max(fast_done_at) - t_start, 0.05)

        web._cleanup_ws_send_lock(slow_serial)
        web._cleanup_ws_send_lock(fast_peer)
        self.assertNotIn(slow_serial, web._WS_SEND_LOCKS)
        self.assertNotIn(fast_peer, web._WS_SEND_LOCKS)

    def test_surface_etag_numpy_json_consistency_and_door_help_lock_scope(self):
        # 1. _surface_etag and _prepare_surface_json_response handle NumPy scalars/arrays & Paths uniformly.
        web._SURFACE_JSON_CACHE.clear()
        surface_payload = {
            'map_id': 'map-np-1',
            'version': 'v3',
            'frame_id': 'map',
            'patches': np.int64(2),
            'vertices': np.array([[0.0, 1.0, 0.5], [1.0, 2.0, 0.25]], dtype=np.float32),
            'triangles': np.array([[0, 1, 0]], dtype=np.int32),
            'total_triangles': np.int64(1),
            'storage_bytes': np.int64(128),
            'storage_full': np.bool_(False),
            'archive_error': None,
            'unavailable_patches': np.int64(0),
            'elevation_bounds': [np.float32(0.1), np.float32(1.8)],
            'patch_ranges': [{'id': 'p1', 'path': Path('/tmp/p1.gz')}],
            'annotations': [{'id': 'obj-1', 'score': np.float32(0.95), 'tags': {'chair'}}],
        }
        fake_mapping = SimpleNamespace(
            lock=threading.RLock(),
            generation=np.int64(4),
            surface_snapshot=lambda annotations=False: surface_payload,
        )
        status_code, body, etag = web._prepare_surface_json_response(
            fake_mapping, annotations=True, if_none_match=None
        )
        self.assertEqual(status_code, 200)
        self.assertTrue(etag.startswith('"'))
        decoded = json.loads(body.decode('utf-8'))
        self.assertEqual(decoded['patches'], 2)
        self.assertEqual(decoded['annotations'][0]['tags'], ['chair'])
        status_304, body_304, _ = web._prepare_surface_json_response(
            fake_mapping, annotations=True, if_none_match=etag
        )
        self.assertEqual(status_304, 304)
        self.assertIsNone(body_304)

        # 2. door_help calls node.navigation.snapshot() OUTSIDE node.lock.
        node_lock = threading.RLock()
        nav_lock_free_checks: list[bool] = []

        def _nav_snapshot():
            nav_lock_free_checks.append(_probe_lock_free(node_lock))
            return {'active': False, 'token': 7}

        dialogues = SimpleNamespace(
            lock=threading.RLock(),
            operator_help={'id': 'a' * 32},
            current_operator_help=lambda _scene, _nav: {'id': 'a' * 32, 'robot': 'alfa', 'door_kind': 'glass_sliding'},
            acknowledge_operator_help=lambda _id, _scene, _nav: True,
        )
        fake_node = SimpleNamespace(
            lock=node_lock,
            odom_received=time.monotonic(),
            current_linear_speed=0.0,
            current_angular_speed=0.0,
            motion_epoch=1,
            stop_requested=False,
            last_control_release=0.0,
            mapping=SimpleNamespace(generation=1, snapshot=lambda _limit=0: {'frame_id': 'map', 'persistence': {'map_id': 'm1'}}),
            navigation=SimpleNamespace(snapshot=_nav_snapshot),
        )
        fake_agent = SimpleNamespace(ros_node=fake_node, manual_door_dialogues=dialogues)
        strong_key = 'd' * 48
        with patch.dict(
            os.environ,
            {'NARA_HMI_ADMIN_PASSWORD': 'door-help-admin-secret', 'NARA_HMI_SESSION_KEY': strong_key},
            clear=False,
        ), patch.dict(
            web.SHARED_STATE,
            {'ros_node': fake_node, 'agent_system': fake_agent},
        ), TestClient(web.app) as client:
            os.environ.pop('NARA_HMI_PASSWORD', None)
            client.cookies.set(auth.COOKIE, _issue_cookie('gipar', 'admin'))
            r_get = client.get('/api/assistance/door-help')
            self.assertEqual(r_get.status_code, 200)
            r_post = client.post(
                '/api/assistance/door-help',
                json={'id': 'a' * 32},
                headers={'Origin': 'http://testserver'},
            )
            self.assertEqual(r_post.status_code, 200)
        self.assertEqual(nav_lock_free_checks, [True, True])


if __name__ == '__main__':
    unittest.main()
