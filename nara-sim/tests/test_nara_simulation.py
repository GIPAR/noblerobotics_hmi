"""Reset não pode liberar movimento nem anexar inferência antiga ao mapa novo."""
import json
import sys
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/smartwheelchair/scripts'))
from nara_simulation import SimulationReset
from nara_rgbd_mapping import MappingService


class _FreshScanTimes(dict):
    """Simulate live 20 Hz LiDAR scans arriving during mocked reset runs."""
    def values(self):
        now = time.monotonic()
        return [now for _ in self]


class SimulationResetTest(unittest.TestCase):
    def service(self):
        node=SimpleNamespace(lock=threading.RLock(),robot_codename='alfa',reset_in_progress=False,
            stop_robot=Mock(),navigation=SimpleNamespace(active=False,clear_session=Mock()),
            mapping=SimpleNamespace(begin_reset=Mock(),end_reset=Mock()),
            trajectory_points=[1],semantic_landmarks=[2],current_x=0,current_y=0,current_yaw=0,
            scan_times=_FreshScanTimes({'front':time.monotonic(),'rear':time.monotonic()}))
        explorer=SimpleNamespace(cancel_event=threading.Event(),thread=None,clear_session=Mock())
        service=SimulationReset(node,explorer)
        service._verify_gazebo_origin=Mock()
        return service

    def test_gazebo_ack_is_insufficient_when_actual_pose_is_wrong(self):
        service=self.service()
        with patch('nara_simulation.subprocess.run',return_value=SimpleNamespace(returncode=0,stdout='[4.0 2.0 0.01]\n[0 0 0]')):
            with self.assertRaisesRegex(RuntimeError,'fora da origem'):
                SimulationReset._verify_gazebo_origin(service)

    def test_failed_map_session_creation_does_not_change_manifest(self):
        from nara_map_store import MapStore
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            store=MapStore(directory,'map','/missing-world');before=dict(store.manifest)
            with patch('nara_map_store.atomic_json',side_effect=PermissionError('read only')):
                with self.assertRaises(PermissionError):store.new_session()
            self.assertEqual(store.manifest,before)

    def test_failed_gazebo_reset_keeps_robot_stopped_and_does_not_report_success(self):
        service=self.service();service._archive=Mock(return_value='/archive')
        service._call=Mock();service._gazebo=Mock(side_effect=RuntimeError('sem resposta'))
        service._spawn=Mock();service._run()
        self.assertEqual(service.snapshot()['status'],'failed')
        self.assertFalse(service.snapshot()['active'])
        self.assertEqual(service.snapshot()['generation'],0)
        service._spawn.assert_not_called();service.node.stop_robot.assert_called()
        service.exploration.clear_session.assert_not_called()

    def test_success_clears_live_session_preserves_archive_and_does_not_resume_motion(self):
        service=self.service();service._archive=Mock(return_value='/archive')
        service._call=Mock();service._gazebo=Mock();service._spawn=Mock()
        service._run()
        self.assertEqual(service.snapshot()['status'],'done')
        self.assertEqual(service.snapshot()['archive'],'/archive')
        self.assertEqual(service.snapshot()['generation'],1)
        self.assertEqual(service.node.trajectory_points,[])
        service.node.navigation.clear_session.assert_called_once()
        service.exploration.clear_session.assert_called_once()
        service.node.stop_robot.assert_called()

    def test_start_latches_stop_before_worker_and_rejects_duplicate_reset(self):
        service=self.service();done=threading.Event()
        with patch.object(service,'_run',side_effect=lambda:done.wait(1)):
            self.assertTrue(service.start()[0]);self.assertFalse(service.start()[0])
            self.assertTrue(service.node.reset_in_progress)
            self.assertTrue(service.exploration.cancel_event.is_set())
            service.node.stop_robot.assert_called_once()
            done.set()

    def test_late_vlm_response_cannot_write_to_new_map_or_memory(self):
        mapping=MappingService.__new__(MappingService)
        mapping.lock=threading.RLock();mapping.generation=2
        target=Mock();memory=Mock()
        response=Mock();response.json.return_value={'message':{'content':json.dumps({
            'room_type':'sala_de_aula','description':'Mesas visíveis','objects':[]})}}
        rgb=np.zeros((40,40,3),dtype=np.uint8)
        with patch('nara_rgbd_mapping.requests.post',return_value=response):
            mapping._infer((rgb,np.ones((40,40)),np.eye(3),np.eye(4),1,1),
                           'qwen3.5:2b',{'x':10},1,target,memory)
        target.add_proposals.assert_not_called();memory.add.assert_not_called()

    def test_reposition_preserves_sensors_and_rebases_odometry(self):
        service=self.service();service._archive=Mock(return_value='/archive')
        service._call=Mock();service._gazebo=Mock()
        service._run()
        self.assertEqual(service._gazebo.call_args.args[0],'set_pose')
        self.assertTrue(any('reset_session_odometry' in call.args[0] for call in service._call.call_args_list))
        self.assertEqual(service.snapshot()['status'],'done')

    def test_odometry_origin_applies_translation_and_rotation_consistently(self):
        import math
        from nara_session_odometry import relative_pose
        origin=(10.,-3.,math.pi/2)
        x,y,yaw=relative_pose(10.,-2.,math.pi/2,origin)
        self.assertAlmostEqual(x,1.);self.assertAlmostEqual(y,0.)
        self.assertAlmostEqual(yaw,0.)
        self.assertEqual(relative_pose(*origin,origin),(0.,0.,0.))

    def test_infers_active_world_name_from_runtime_sdf_when_env_unset(self):
        service = self.service()
        door_lab = str(Path(__file__).resolve().parents[1] / 'src/smartwheelchair/worlds/nara_door_lab.world')
        with patch.dict('os.environ', {'NARA_RUNTIME_WORLD_FILE': door_lab}, clear=False) as env:
            env.pop('NARA_GZ_WORLD', None)
            self.assertEqual(service._world_name(), 'nara_door_lab')
            with patch('nara_simulation.subprocess.run',
                       return_value=SimpleNamespace(returncode=0, stdout='data: true', stderr='')) as run:
                service._gazebo('set_pose', 'name: "x"', 'gz.msgs.Pose')
                self.assertIn('/world/nara_door_lab/set_pose', run.call_args.args[0])
                self.assertEqual(run.call_args.kwargs['env']['GZ_PARTITION'], 'nara')
            env['NARA_GZ_WORLD'] = 'explicit_world'
            self.assertEqual(service._world_name(), 'explicit_world')
            env['NARA_GZ_WORLD'] = 'bad world!'
            with self.assertRaises(ValueError):
                service._world_name()

    def test_verify_gazebo_origin_propagates_gz_partition_env(self):
        service = self.service()
        ok = SimpleNamespace(returncode=0, stdout='[0.01 -0.02 0.1]\n[0 0 0.01]')
        with patch.dict('os.environ', {}, clear=False) as env:
            env.pop('GZ_PARTITION', None)
            with patch('nara_simulation.subprocess.run', return_value=ok) as run:
                SimulationReset._verify_gazebo_origin(service)
                self.assertEqual(run.call_args.kwargs['env']['GZ_PARTITION'], 'nara')
            env['GZ_PARTITION'] = 'custom_partition'
            with patch('nara_simulation.subprocess.run', return_value=ok) as run:
                SimulationReset._verify_gazebo_origin(service)
                self.assertEqual(run.call_args.kwargs['env']['GZ_PARTITION'], 'custom_partition')

    def test_reset_resets_dynamic_doors_and_occupant_arm_with_world_agnostic_messages(self):
        service = self.service()
        service._archive = Mock(return_value='/archive')
        service._call = Mock()
        service._gazebo = Mock()
        service._gazebo_topic = Mock()
        door_lab = str(Path(__file__).resolve().parents[1] / 'src/smartwheelchair/worlds/nara_door_lab.world')
        with patch.dict('os.environ', {'NARA_RUNTIME_WORLD_FILE': door_lab, 'NARA_ASSISTANCE_ARM': '1',
                                       'NARA_ASSISTANCE_GRIPPER': '1'}, clear=False) as env:
            env.pop('NARA_GZ_WORLD', None)
            service._run()
        self.assertEqual(service.snapshot()['status'], 'done')
        self.assertNotIn('corredor', service.snapshot()['detail'].lower())
        topic_calls = {call.args[0]: call.args[1] for call in service._gazebo_topic.call_args_list}
        self.assertEqual(topic_calls.get('/nara_door_lab/laboratory_access/target'), 'data: 0.0')
        for joint, expected in (
            ('occupant_shoulder_yaw', 'data: 0.0'),
            ('occupant_shoulder_pitch', 'data: -0.105'),
            ('occupant_elbow', 'data: -1.75'),
            ('occupant_wrist_pitch', 'data: 0.1'),
            ('occupant_front_clamp', 'data: 0.0'),
            ('occupant_back_clamp', 'data: 0.0'),
        ):
            self.assertEqual(topic_calls.get(f'/noblenara/alfa/occupant_arm/{joint}/target'), expected)
        gz_ops = [(call.args[0], call.args[1]) for call in service._gazebo.call_args_list]
        for passive in ('gallery_glass', 'classroom_swing'):
            self.assertTrue(any(op == 'remove' and f'name: "{passive}"' in req for op, req in gz_ops))
            self.assertTrue(any(op == 'create' and passive in req for op, req in gz_ops))

    def test_reset_supports_slam_toolbox_backend_via_detection_and_fallback(self):
        # Case A: service graph advertises slam_toolbox instead of rtabmap.
        service = self.service()
        service.node.get_service_names_and_types = Mock(return_value=[
            ('/noblenara/alfa/slam_toolbox/reset', ['slam_toolbox/srv/Reset']),
            ('/noblenara/alfa/slam_toolbox/pause_new_measurements', ['slam_toolbox/srv/Pause']),
        ])
        service._archive = Mock(return_value='/archive')
        service._gazebo = Mock()
        pause_states = iter([SimpleNamespace(status=False), SimpleNamespace(status=True), SimpleNamespace(status=False)])
        calls = []

        def fake_call(name, srv_type, request=None):
            calls.append((name, request))
            if name.endswith('/slam_toolbox/pause_new_measurements'):
                return next(pause_states)
            if name.endswith('/slam_toolbox/reset'):
                return SimpleNamespace(result=0)
            return SimpleNamespace(success=True, message='ok')

        service._call = fake_call
        with patch.dict('os.environ', {}, clear=False) as env:
            env.pop('NARA_SLAM_BACKEND', None)
            service._run()
        self.assertEqual(service.snapshot()['status'], 'done')
        self.assertEqual(service.snapshot()['slam_backend'], 'slam_toolbox')
        reset_reqs = [req for name, req in calls if name.endswith('/slam_toolbox/reset')]
        self.assertEqual(len(reset_reqs), 1)
        self.assertTrue(reset_reqs[0].pause_new_measurements)
        # First pause returned status=False (unpaused), so pause toggled twice before reset, plus once to resume.
        pause_calls = [name for name, _ in calls if name.endswith('/slam_toolbox/pause_new_measurements')]
        self.assertEqual(len(pause_calls), 3)

        # Case B: rtabmap unavailable falls back cleanly to slam_toolbox.
        fallback_service = self.service()
        fallback_service._archive = Mock(return_value='/archive')
        fallback_service._gazebo = Mock()
        fb_calls = []

        def fallback_call(name, srv_type, request=None):
            fb_calls.append(name)
            if 'rtabmap' in name:
                raise RuntimeError('Serviço indisponível: ' + name)
            if name.endswith('/slam_toolbox/pause_new_measurements'):
                return SimpleNamespace(status=len([n for n in fb_calls if 'pause_new' in n]) == 1)
            if name.endswith('/slam_toolbox/reset'):
                return SimpleNamespace(result=0)
            return SimpleNamespace(success=True, message='ok')

        fallback_service._call = fallback_call
        with patch.dict('os.environ', {}, clear=False) as env:
            env.pop('NARA_SLAM_BACKEND', None)
            fallback_service._run()
        self.assertEqual(fallback_service.snapshot()['status'], 'done')
        self.assertEqual(fallback_service.snapshot()['slam_backend'], 'slam_toolbox')
