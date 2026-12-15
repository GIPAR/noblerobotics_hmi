"""API contract tests, isolated from user profiles and physical actuation."""
import os
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

TEMP = tempfile.TemporaryDirectory()
os.environ['NARA_HMI_DATA'] = TEMP.name
os.environ['NARA_HMI_SESSION_KEY'] = 'test-only-key'
os.environ.pop('MONGO_URI_LOCAL', None)
os.environ.pop('MONGODB_URI', None)
from fastapi import FastAPI
from fastapi.testclient import TestClient
from backend.people import router as people_router
from backend import robots


class RegistryTests(unittest.TestCase):
    def setUp(self):
        # pytest may import the gateway/auth before this module. Bind the test
        # store explicitly instead of relying on import order and env caching.
        store=patch.object(robots,'DATA_ROOT',Path(TEMP.name));store.start();self.addCleanup(store.stop)
        path = Path(TEMP.name) / 'robots.json'
        if path.exists(): path.unlink()
        app = FastAPI()
        app.include_router(people_router)
        app.include_router(robots.router)
        self.client = TestClient(app)
        robots.configure(lambda: None)

    def login(self, username='gipar'):
        self.assertTrue(self.client.post('/api/login-form', data={'username': username, 'password': os.getenv('NARA_HMI_PASSWORD', 'usergipar')}).json()['sucesso'])

    def profile(self):
        p = robots.default_robot()
        p.update(id='other', name='Outro robô', transport='rosbridge', namespace='other')
        p['topics'] = {k: v.replace('/noblenara/alfa/', '/other/') if isinstance(v, str) else v for k, v in p['topics'].items()}
        return p

    def test_signed_session_and_role_are_required(self):
        self.assertEqual(self.client.get('/api/robots').status_code, 401)
        self.client.cookies.set('nara_hmi', 'forged.admin')
        self.assertEqual(self.client.get('/api/robots').status_code, 401)
        self.login('user')
        self.assertEqual(self.client.get('/api/robots').status_code, 200)
        self.assertEqual(self.client.post('/api/robots', json=self.profile()).status_code, 403)
        self.assertEqual(self.client.post('/api/robot-models', files={'file': ('model.obj', b'v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3')}).status_code, 403)

    def test_create_update_and_reload_preserve_topics(self):
        self.login()
        p = self.profile()
        self.assertEqual(self.client.post('/api/robots', json=p).status_code, 201)
        self.assertEqual(self.client.post('/api/robots', json=p).status_code, 409)
        persisted = robots.read_profiles()
        self.assertEqual(persisted[-1]['topics']['cmd_vel'], '/other/cmd_vel')
        p['topics']['camera_secondary'] = '/other/tablet/image'
        self.assertEqual(self.client.put('/api/robots/other', json=p).status_code, 200)
        self.assertEqual(robots.read_profiles()[-1]['topics']['camera_secondary'], '/other/tablet/image')
        # The simulated NARA exposes two distinct, bridged sensors.
        self.assertEqual(persisted[0]['topics']['camera_main'], '/noblenara/alfa/camera_link/image')
        self.assertEqual(persisted[0]['topics']['camera_secondary'], '/noblenara/alfa/camera_user')
        # A robot that genuinely has no second sensor keeps the missing state.
        p['topics']['camera_secondary'] = ''
        self.assertEqual(self.client.put('/api/robots/other', json=p).status_code, 200)
        self.assertEqual(self.client.get('/api/robots/other/camera/secondary').status_code, 404)

    def test_wrong_gateway_and_invalid_topics_rejected(self):
        self.login()
        p = self.profile()
        p['transport'] = 'gateway'
        self.assertEqual(self.client.post('/api/robots', json=p).status_code, 422)
        p['transport'] = 'rosbridge'
        p['topics']['cmd_vel'] = 'relative command'
        self.assertEqual(self.client.post('/api/robots', json=p).status_code, 422)

    def test_live_graph_and_model_validation(self):
        self.login()
        class Graph:
            robot_codename = 'alfa'
            def get_topic_names_and_types(self): return [('/actual/camera', ['sensor_msgs/msg/Image'])]
        robots.configure(Graph)
        self.assertEqual(self.client.get('/api/ros/topics').json()['topics'][0]['name'], '/actual/camera')
        self.assertEqual(self.client.post('/api/robot-models', files={'file': ('bad.glb', b'not a model')}).status_code, 422)
        response = self.client.post('/api/robot-models', files={'file': ('triangle.obj', b'v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n')})
        self.assertEqual(response.status_code, 201)
        self.assertEqual(self.client.get(response.json()['model_url']).status_code, 200)
        self.assertEqual(self.client.post('/api/logout').status_code, 200)
        self.assertEqual(self.client.get('/api/session').status_code, 401)


if __name__ == '__main__': unittest.main()
