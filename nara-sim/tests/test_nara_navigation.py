"""Executar no ROS: fonte /opt/ros/jazzy/setup.bash antes do unittest."""
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock
import threading
import time
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/smartwheelchair/scripts'))
try:
    from nara_navigation import footprint_is_free, NavigationService
except ImportError:
    footprint_is_free=None


@unittest.skipIf(footprint_is_free is None,'Requer módulos ROS 2; executar também no contêiner')
class NavigationSafetyTest(unittest.TestCase):
    def test_velocity_is_bounded_and_stale_or_nan_commands_stop(self):
        from geometry_msgs.msg import Twist
        service=NavigationService.__new__(NavigationService)
        service.lock=threading.RLock();service.status='navigating'
        service.safe_command=Twist();service.safe_command.linear.x=3.0
        service.safe_time=time.monotonic()
        self.assertEqual(service.command().linear.x,.25)
        service.safe_command.linear.x=float('nan')
        self.assertEqual(service.command().linear.x,0.0)
        service.safe_command.linear.x=.2;service.safe_time-=1
        self.assertEqual(service.command().linear.x,0.0)

    def test_rejects_unknown_obstacle_and_edge_under_footprint(self):
        grid=np.zeros((80,80),dtype=np.int16)
        self.assertTrue(footprint_is_free(grid,(0,0),.05,2,2,0))
        grid[40,55]=-1
        self.assertFalse(footprint_is_free(grid,(0,0),.05,2,2,0))
        grid[40,55]=100
        self.assertFalse(footprint_is_free(grid,(0,0),.05,2,2,0))
        self.assertFalse(footprint_is_free(grid,(0,0),.05,3.6,2,0))

    def test_footprint_rotates_with_target_yaw(self):
        grid=np.zeros((80,80),dtype=np.int16);grid[40,55]=100
        self.assertTrue(footprint_is_free(grid,(0,0),.05,2,2,np.pi/2))

    def test_late_goal_acceptance_is_canceled_after_emergency_stop(self):
        service=NavigationService.__new__(NavigationService)
        service.lock=threading.RLock();service.node=Mock()
        service.node.lock=threading.RLock();service.node.stop_requested=True
        service.node.motion_epoch=2;service.token=1;service.status='canceling'
        handle=Mock();handle.accepted=True;future=Mock();future.result.return_value=handle
        service._accepted(future,token=1,epoch=1)
        handle.cancel_goal_async.assert_called_once()
        self.assertEqual(service.status,'canceled')
        self.assertEqual(service.command().linear.x,0.0)
