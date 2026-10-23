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


class SimulationResetTest(unittest.TestCase):
    def service(self):
        node=SimpleNamespace(lock=threading.RLock(),robot_codename='alfa',reset_in_progress=False,
            stop_robot=Mock(),navigation=SimpleNamespace(active=False,clear_session=Mock()),
            mapping=SimpleNamespace(begin_reset=Mock(),end_reset=Mock()),
            trajectory_points=[1],semantic_landmarks=[2],current_x=0,current_y=0,current_yaw=0,
            scan_times={'front':time.monotonic(),'rear':time.monotonic()})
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
