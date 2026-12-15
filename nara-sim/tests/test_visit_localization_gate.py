from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import sys,threading

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/smartwheelchair/scripts'))
from nara_rgbd_mapping import MappingService


def test_saved_visit_and_capture_wait_for_actual_slam_localization():
    service=MappingService.__new__(MappingService)
    service.lock=threading.RLock();service.suspended=False
    service.persistence_status={'localization':'awaiting_slam_relocalization'}
    service.memory=SimpleNamespace(track_pose=Mock(),resume_pending=True)
    service.tf=SimpleNamespace(lookup_transform=Mock(side_effect=AssertionError('TF must not resolve saved identity before SLAM')))
    service._track_visits()
    assert service._prepare_capture() is None
    service.memory.track_pose.assert_not_called();service.tf.lookup_transform.assert_not_called()
    service.persistence_status['localization']='slam_match_observed'
    # Even a localized map does not disambiguate a room at an unknown pose.
    assert service._prepare_capture() is None
    service.tf.lookup_transform.assert_not_called()
