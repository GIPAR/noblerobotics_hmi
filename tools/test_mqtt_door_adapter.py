"""Optional MQTT smart-door adapter (IoT-PedroPSS nara/porta/<sala>/... protocol)."""
from __future__ import annotations

import builtins
import json
import os
import sys
import threading
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import backend.mqtt_doors as mqtt_doors  # noqa: E402
from backend.mqtt_doors import MAX_PAYLOAD_BYTES, MqttDoorAdapter  # noqa: E402


class FakeClient:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.published = []
        self.subscribed = []
        self.connected_to = None
        self.loop_started = False
        self.on_connect = self.on_message = self.on_disconnect = None

    def publish(self, topic, payload, qos=0, retain=False):
        self.published.append((topic, json.loads(payload), qos, retain))
        return SimpleNamespace(rc=0)

    def subscribe(self, topic, qos=0):
        self.subscribed.append((topic, qos))

    def reconnect_delay_set(self, **kw):
        pass

    def connect_async(self, host, port, keepalive):
        self.connected_to = (host, port, keepalive)

    def loop_start(self):
        self.loop_started = True

    def loop_stop(self):
        self.loop_started = False

    def disconnect(self):
        pass


class Clock:
    def __init__(self, t=100.0):
        self.t = t

    def __call__(self):
        return self.t


ANNOUNCE = {'sala': 'lab_101', 'tipo': 'porta', 'x': 2.0, 'y': -1.5, 'yaw': 1.57, 'width': 0.9, 'thickness': 0.05,
            'frame_id': 'map', 'capabilities': ['PERGUNTA', 'ABRIR', 'FECHAR'], 'estado': 'FECHADA',
            'feedback_fresh': True, 'mapping_mode': False, 't': 12.0}


def _adapter(shadow=False, clock=None):
    clock = clock or Clock()
    client = FakeClient()
    adapter = MqttDoorAdapter('broker.local', 1883, shadow_mode=shadow, client_factory=lambda: client, clock=clock)
    return adapter, client, clock


def _msg(adapter, topic, data):
    payload = data if isinstance(data, (bytes, str)) else json.dumps(data).encode()
    return adapter.handle_message(topic, payload)


class MqttParsingTests(unittest.TestCase):
    def test_subscribes_exact_topics_on_connect(self):
        adapter, client, _ = _adapter()
        self.assertTrue(adapter.start())
        self.assertEqual(client.connected_to, ('broker.local', 1883, 60))
        client.on_connect(client, None, {}, 0)
        self.assertEqual([t for t, _ in client.subscribed],
                         ['nara/porta/+/anuncio', 'nara/porta/+/status', 'nara/porta/+/resposta'])
        self.assertTrue(adapter.snapshot()['connected'])

    def test_announcement_status_and_response_parsing(self):
        adapter, client, clock = _adapter()
        self.assertTrue(_msg(adapter, 'nara/porta/lab_101/anuncio', ANNOUNCE))
        doors = adapter.discover_doors()
        self.assertEqual(len(doors), 1)
        d = doors[0]
        self.assertEqual((d['room_id'], d['x'], d['y'], d['width'], d['estado']), ('lab_101', 2.0, -1.5, 0.9, 'FECHADA'))
        self.assertEqual(d['capabilities'], ['ABRIR', 'FECHAR', 'PERGUNTA'])
        self.assertEqual(d['source'], 'mqtt_infrastructure_claim')
        self.assertTrue(_msg(adapter, 'nara/porta/lab_101/status', {'sala': 'lab_101', 'estado': 'ABERTA', 'feedback_fresh': True, 't': 13.}))
        self.assertEqual(adapter.discover_doors()[0]['estado'], 'ABERTA')
        self.assertTrue(_msg(adapter, 'nara/porta/lab_101/resposta', {'sala': 'lab_101', 'pode': True, 'motivo': 'livre',
                                                                      'estado': 'ABERTA', 't': 14., 'pedido_t': 99.5}))
        self.assertTrue(adapter.discover_doors()[0]['permission'])
        # Paho message object path (network thread callback)
        client.on_message(client, None, SimpleNamespace(topic='nara/porta/lab_101/status',
                                                        payload=json.dumps({'sala': 'lab_101', 'estado': 'FECHANDO'}).encode()))
        self.assertEqual(adapter.discover_doors()[0]['estado'], 'FECHANDO')
        # Stale announcement disappears from discovery but stays visible (flagged) in snapshot.
        clock.t += 30.0
        self.assertEqual(adapter.discover_doors(), [])
        self.assertTrue(adapter.snapshot()['doors'][0]['stale'])
        # Retained clear removes the anchor.
        self.assertTrue(adapter.handle_message('nara/porta/lab_101/anuncio', b''))
        self.assertEqual(adapter.snapshot()['doors'], [])

    def test_invalid_room_ids_payloads_and_geometry_are_rejected(self):
        adapter, _, _ = _adapter()
        bad_cases = [
            ('nara/porta/Lab-101/anuncio', {**ANNOUNCE, 'sala': 'Lab-101'}),       # uppercase
            ('nara/porta/a..b/anuncio', {**ANNOUNCE, 'sala': 'a..b'}),              # dots
            ('nara/porta/' + 'x' * 41 + '/anuncio', {**ANNOUNCE, 'sala': 'x' * 41}),  # too long
            ('nara/porta/lab_101/anuncio', {**ANNOUNCE, 'sala': 'lab_102'}),        # sala/topic mismatch
            ('nara/porta/lab_101/anuncio', {**ANNOUNCE, 'width': -1}),
            ('nara/porta/lab_101/anuncio', {**ANNOUNCE, 'x': 'NaN'}),
            ('nara/porta/lab_101/anuncio', {**ANNOUNCE, 'thickness': True}),
            ('nara/porta/lab_101/request', ANNOUNCE),                               # not subscribed kind
            ('other/porta/lab_101/anuncio', ANNOUNCE),
            ('nara/porta/lab_101/anuncio', b'{not json'),
            ('nara/porta/lab_101/anuncio', b'[1,2,3]'),
            ('nara/porta/lab_101/anuncio', b'\xff\xfe'),
        ]
        for topic, data in bad_cases:
            with self.subTest(topic=topic, data=str(data)[:40]):
                self.assertFalse(_msg(adapter, topic, data))
        oversized = json.dumps({**ANNOUNCE, 'pad': 'x' * (MAX_PAYLOAD_BYTES + 10)}).encode()
        self.assertFalse(adapter.handle_message('nara/porta/lab_101/anuncio', oversized))
        self.assertEqual(adapter.snapshot()['last_rejection'], 'payload_size')
        self.assertFalse(adapter.handle_message('nara/porta/lab_101/anuncio', float('nan')))
        self.assertEqual(adapter.snapshot()['doors'], [])
        self.assertEqual(adapter.snapshot()['rejected_messages'], len(bad_cases) + 2)
        # Status for an unannounced door is ignored; invalid estado rejected.
        self.assertFalse(_msg(adapter, 'nara/porta/lab_101/status', {'sala': 'lab_101', 'estado': 'ABERTA'}))
        _msg(adapter, 'nara/porta/lab_101/anuncio', ANNOUNCE)
        self.assertFalse(_msg(adapter, 'nara/porta/lab_101/status', {'sala': 'lab_101', 'estado': 'ESCANCARADA'}))
        self.assertFalse(_msg(adapter, 'nara/porta/lab_101/resposta', {'sala': 'lab_101', 'pode': 'sim'}))
        # Trailing newline in room_id, topic, or requester must be strictly rejected (\Z fullmatch).
        self.assertFalse(mqtt_doors.valid_room_id('lab_101\n'))
        self.assertFalse(_msg(adapter, 'nara/porta/lab_101\n/anuncio', {**ANNOUNCE, 'sala': 'lab_101\n'}))
        self.assertFalse(_msg(adapter, 'nara/porta/lab_101/anuncio\n', ANNOUNCE))
        self.assertEqual(adapter.request_open('lab_101\n')['reason'], 'invalid_room_id')
        self.assertEqual(adapter.request_open('lab_101', requester='nara_hmi\n')['reason'], 'invalid_requester')
        # Retained empty anuncio clears per-door rate-limit history too.
        self.assertTrue(adapter.request_open('lab_101')['accepted'])
        self.assertIn('lab_101', adapter.requests)
        self.assertTrue(adapter.handle_message('nara/porta/lab_101/anuncio', b''))
        self.assertNotIn('lab_101', adapter.requests)


class MqttCommandTests(unittest.TestCase):
    def test_request_open_publishes_exact_iot_pedropss_topic(self):
        adapter, client, clock = _adapter()
        _msg(adapter, 'nara/porta/lab_101/anuncio', ANNOUNCE)
        result = adapter.request_open('lab_101')
        self.assertTrue(result['accepted'], result)
        topic, payload, qos, retain = client.published[-1]
        self.assertEqual(topic, 'nara/porta/lab_101/request')
        self.assertEqual(payload['acao'], 'ABRIR')
        self.assertEqual(payload['sala'], 'lab_101')
        self.assertEqual(payload['t'], clock.t)
        self.assertEqual(payload['requester'], 'nara_hmi')
        self.assertEqual(qos, 1)
        self.assertFalse(retain)
        query = adapter.query_permission('lab_101', requester='operator_1')
        self.assertTrue(query['accepted'])
        self.assertEqual(client.published[-1][0], 'nara/porta/lab_101/pedido')
        self.assertEqual(client.published[-1][1]['acao'], 'PERGUNTA')

    def test_unknown_stale_or_invalid_doors_are_never_requested(self):
        adapter, client, clock = _adapter()
        self.assertEqual(adapter.request_open('lab_101')['reason'], 'unknown_or_stale_door')
        self.assertEqual(adapter.request_open('../etc')['reason'], 'invalid_room_id')
        self.assertEqual(adapter.request_open('lab_101', requester='x y')['reason'], 'invalid_requester')
        _msg(adapter, 'nara/porta/lab_101/anuncio', ANNOUNCE)
        clock.t += 60.0
        self.assertEqual(adapter.request_open('lab_101')['reason'], 'unknown_or_stale_door')
        self.assertEqual(client.published, [])

    def test_shadow_mode_is_read_only(self):
        adapter, client, _ = _adapter(shadow=True)
        _msg(adapter, 'nara/porta/lab_101/anuncio', ANNOUNCE)
        self.assertEqual(len(adapter.discover_doors()), 1)  # still discovers & logs doors
        for _ in range(3):
            result = adapter.request_open('lab_101')
            self.assertFalse(result['accepted'])
            self.assertEqual(result['reason'], 'shadow_mode')
        self.assertFalse(adapter.query_permission('lab_101')['accepted'])
        self.assertEqual(client.published, [])
        snap = adapter.snapshot()
        self.assertTrue(snap['shadow_mode'])
        self.assertTrue(snap['read_only'])
        self.assertEqual(snap['shadow_blocked_requests'], 4)

    def test_pergunta_lock_order_preserves_synchronous_resposta_callback(self):
        clock = Clock(200.0)
        holder = {}

        class ImmediateReplyClient(FakeClient):
            def publish(self, topic, payload, qos=0, retain=False):
                res = super().publish(topic, payload, qos=qos, retain=retain)
                sent = json.loads(payload)
                if sent.get('acao') == 'PERGUNTA':
                    _msg(holder['adapter'], 'nara/porta/lab_101/resposta', {
                        'sala': 'lab_101', 'pode': True, 'motivo': 'livre',
                        'estado': 'FECHADA', 't': 200.1, 'pedido_t': sent['t'],
                    })
                return res

        client = ImmediateReplyClient()
        adapter = MqttDoorAdapter('broker.local', 1883, client_factory=lambda: client, clock=clock)
        holder['adapter'] = adapter
        _msg(adapter, 'nara/porta/lab_101/anuncio', ANNOUNCE)
        out = adapter.query_permission('lab_101')
        self.assertTrue(out['accepted'])
        self.assertIs(adapter.discover_doors()[0]['permission'], True)

    def test_per_door_rate_limit_5_per_60s(self):
        adapter, client, clock = _adapter()
        _msg(adapter, 'nara/porta/lab_101/anuncio', ANNOUNCE)
        _msg(adapter, 'nara/porta/sala-2/anuncio', {**ANNOUNCE, 'sala': 'sala-2'})
        for i in range(5):
            clock.t += 1.0
            _msg(adapter, 'nara/porta/lab_101/status', {'sala': 'lab_101', 'estado': 'FECHADA'})
            self.assertTrue(adapter.request_open('lab_101')['accepted'], i)
        self.assertEqual(adapter.request_open('lab_101')['reason'], 'rate_limited')
        _msg(adapter, 'nara/porta/sala-2/status', {'sala': 'sala-2', 'estado': 'FECHADA'})
        self.assertTrue(adapter.request_open('sala-2')['accepted'])  # independent per door
        clock.t += 57.0
        _msg(adapter, 'nara/porta/lab_101/status', {'sala': 'lab_101', 'estado': 'FECHADA'})
        self.assertTrue(adapter.request_open('lab_101')['accepted'])  # oldest slot left the window
        self.assertEqual(len([p for p in client.published if p[0] == 'nara/porta/lab_101/request']), 6)


class MqttDegradationTests(unittest.TestCase):
    def test_graceful_degradation_when_paho_is_absent(self):
        real_import = builtins.__import__

        def no_paho(name, *args, **kwargs):
            if name == 'paho' or name.startswith('paho.'):
                raise ImportError('No module named paho')
            return real_import(name, *args, **kwargs)

        with patch.dict(sys.modules, {k: None for k in list(sys.modules) if k.startswith('paho')}), \
                patch('builtins.__import__', side_effect=no_paho):
            adapter = MqttDoorAdapter.from_env({'NARA_MQTT_DOORS_BROKER': 'mqtt://10.0.0.5:1884'})
        self.assertIsNotNone(adapter)
        self.assertFalse(adapter.available)
        self.assertIn('paho-mqtt', adapter.error)
        self.assertFalse(adapter.start())
        self.assertEqual(adapter.request_open('lab_101')['reason'], 'unavailable')
        snap = adapter.snapshot()
        self.assertFalse(snap['available'])
        self.assertEqual(snap['broker'], '10.0.0.5:1884')
        adapter.close()

    def test_from_env_requires_broker_and_strips_credentials(self):
        self.assertIsNone(MqttDoorAdapter.from_env({}))
        self.assertIsNone(MqttDoorAdapter.from_env({'NARA_MQTT_DOORS_BROKER': '   '}))
        self.assertIsNone(MqttDoorAdapter.from_env({'NARA_MQTT_DOORS_BROKER': 'host:notaport'}))
        client = FakeClient()
        adapter = MqttDoorAdapter.from_env({'NARA_MQTT_DOORS_BROKER': 'mqtt://user:secret@broker.lab:1883',
                                            'NARA_SHADOW_MODE': '1'}, client_factory=lambda: client)
        self.assertTrue(adapter.shadow_mode)
        self.assertNotIn('secret', json.dumps(adapter.snapshot()))

    def test_fake_paho_module_is_used_lazily(self):
        fake_client_mod = types.ModuleType('paho.mqtt.client')
        created = []

        class Client(FakeClient):
            def __init__(self, *a, **kw):
                super().__init__(*a, **kw)
                created.append(self)

        fake_client_mod.Client = Client
        fake_client_mod.CallbackAPIVersion = SimpleNamespace(VERSION2='v2')
        paho = types.ModuleType('paho')
        paho_mqtt = types.ModuleType('paho.mqtt')
        paho.mqtt = paho_mqtt
        paho_mqtt.client = fake_client_mod
        with patch.dict(sys.modules, {'paho': paho, 'paho.mqtt': paho_mqtt, 'paho.mqtt.client': fake_client_mod}):
            adapter = MqttDoorAdapter.from_env({'NARA_MQTT_DOORS_BROKER': 'broker.lab'})
        self.assertTrue(adapter.available)
        self.assertEqual(created[0].args, ('v2',))
        self.assertTrue(adapter.start())
        self.assertEqual(created[0].connected_to, ('broker.lab', 1883, 60))
        adapter.close()
        self.assertFalse(created[0].loop_started)


class DoorRuntimeWiringTests(unittest.TestCase):
    def _node(self, **extra):
        return SimpleNamespace(lock=threading.RLock(), mapping=None, stop_requested=True, motion_epoch=1,
                               navigation=SimpleNamespace(active=False), **extra)

    def test_runtime_has_no_mqtt_without_broker(self):
        import backend.doors as doors
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop('NARA_MQTT_DOORS_BROKER', None)
            runtime = doors.DoorRuntime(self._node(), '')
        self.assertIsNone(runtime.mqtt_doors)
        self.assertNotIn('mqtt_doors', runtime.snapshot('operator'))

    def test_runtime_exposes_mqtt_snapshot_and_inherits_shadow_mode(self):
        import backend.doors as doors
        client = FakeClient()
        real_from_env = MqttDoorAdapter.from_env.__func__

        def from_env(cls, env=None, **kw):
            return real_from_env(cls, env, client_factory=lambda: client, **kw)

        node = self._node(runtime_profile=SimpleNamespace(shadow_mode=True))
        with patch.dict(os.environ, {'NARA_MQTT_DOORS_BROKER': 'broker.lab:1883'}), \
                patch.object(mqtt_doors.MqttDoorAdapter, 'from_env', classmethod(from_env)):
            runtime = doors.DoorRuntime(node, '')
        self.assertIsNotNone(runtime.mqtt_doors)
        self.assertTrue(client.loop_started)
        runtime.mqtt_doors.handle_message('nara/porta/lab_101/anuncio', json.dumps(ANNOUNCE).encode())
        snap = runtime.snapshot('operator')
        self.assertTrue(snap['mqtt_doors']['shadow_mode'])
        self.assertEqual(snap['mqtt_doors']['doors'][0]['room_id'], 'lab_101')
        self.assertEqual(snap['devices'], [])
        self.assertFalse(runtime.mqtt_doors.request_open('lab_101')['accepted'])
        self.assertEqual(client.published, [])
        runtime.close()
        self.assertFalse(client.loop_started)

    def test_runtime_survives_missing_paho(self):
        import backend.doors as doors
        with patch.dict(os.environ, {'NARA_MQTT_DOORS_BROKER': 'broker.lab'}), \
                patch.dict(sys.modules, {'paho': None, 'paho.mqtt': None, 'paho.mqtt.client': None}):
            runtime = doors.DoorRuntime(self._node(), '')
        self.assertIsNotNone(runtime.mqtt_doors)
        self.assertFalse(runtime.snapshot('operator')['mqtt_doors']['available'])
        runtime.close()

    def test_runtime_shadow_skips_dds_publishers_blocks_command_and_open_api_and_tracks_live_toggle(self):
        import tempfile
        from http.cookies import SimpleCookie
        from fastapi import FastAPI, Response
        from fastapi.testclient import TestClient
        import backend.auth as auth
        import backend.doors as doors

        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / 'devices.json'
            cfg.write_text(json.dumps({'devices': [{
                'id': 'dev-1', 'name': 'Porta Lab', 'target_topic': '/door/target',
                'feedback_topic': '/door/state', 'joint_name': 'j1',
                'open_position': 1.5, 'password_hash': 'unconfigured',
            }]}))
            profile = SimpleNamespace(shadow_mode=True)
            pub_mock = Mock()
            node = self._node(
                runtime_profile=profile,
                create_publisher=Mock(return_value=pub_mock),
                create_subscription=Mock(),
                create_timer=Mock(),
            )
            rt = doors.DoorRuntime(node, cfg)
            # No Float64 publisher created in shadow mode!
            node.create_publisher.assert_not_called()
            with self.assertRaises(ValueError):
                rt.command('dev-1', 1.5)
            pub_mock.publish.assert_not_called()

            # HTTP POST /api/door-access/open returns 409 in shadow mode.
            app = FastAPI()
            app.include_router(doors.router)
            with patch('backend.doors.runtime', return_value=rt), \
                    patch('backend.auth.signing_key', return_value=b'test-key'):
                client = TestClient(app)
                resp_cookie = Response()
                auth.issue_session(resp_cookie, 'operator', 'admin')
                ck = SimpleCookie()
                ck.load(resp_cookie.headers['set-cookie'])
                client.cookies.set(auth.COOKIE, ck[auth.COOKIE].value)
                denied = client.post('/api/door-access/open', json={'device_id': 'dev-1', 'observation_id': 'obs-1'})
                self.assertEqual(denied.status_code, 409)
                self.assertIn('MODO SOMBRA', denied.json()['detail'])
            rt.close()

            # Live shadow_check toggle on MqttDoorAdapter blocks publish dynamically.
            mqtt_client = FakeClient()
            live_profile = SimpleNamespace(shadow_mode=False)
            live_node = self._node(runtime_profile=live_profile)
            real_from_env = MqttDoorAdapter.from_env.__func__
            with patch.dict(os.environ, {'NARA_MQTT_DOORS_BROKER': 'broker.lab:1883'}), \
                    patch.object(mqtt_doors.MqttDoorAdapter, 'from_env',
                                 classmethod(lambda cls, env=None, **kw: real_from_env(cls, env, client_factory=lambda: mqtt_client, **kw))):
                rt_live = doors.DoorRuntime(live_node, '')
            rt_live.mqtt_doors.handle_message('nara/porta/lab_101/anuncio', json.dumps(ANNOUNCE).encode())
            self.assertTrue(rt_live.mqtt_doors.request_open('lab_101')['accepted'])
            live_profile.shadow_mode = True
            self.assertEqual(rt_live.mqtt_doors.request_open('lab_101')['reason'], 'shadow_mode')
            self.assertTrue(rt_live.mqtt_doors.snapshot()['shadow_mode'])
            rt_live.close()


if __name__ == '__main__':
    unittest.main()
