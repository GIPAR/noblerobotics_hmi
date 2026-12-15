from unittest.mock import Mock

import pytest
from geometry_msgs.msg import TransformStamped
from rclpy.time import Time

from verify_sensor_handle_grip_gazebo import measured_base_pose


def transform(stamp_ns, x):
    message = TransformStamped()
    message.header.stamp = Time(nanoseconds=stamp_ns).to_msg()
    message.transform.rotation.w = 1.
    message.transform.translation.x = x
    return message


def test_queries_current_sim_time_when_latest_pose_is_six_milliseconds_ahead():
    now = Time(seconds=3.)
    buffer = Mock()
    buffer.lookup_transform.side_effect = [transform(3_006_000_000, .8),
                                           transform(3_000_000_000, .7)]

    pose = measured_base_pose(buffer, 'map', 'base', now)

    assert pose[0, 3] == pytest.approx(.7)
    buffer.lookup_transform.assert_called_with('map', 'base', now)


@pytest.mark.parametrize('stamp_ns', [2_499_000_000, 3_030_000_000])
def test_rejects_stale_pose_and_large_clock_mismatch(stamp_ns):
    buffer = Mock()
    buffer.lookup_transform.return_value = transform(stamp_ns, .7)

    with pytest.raises(RuntimeError, match='map/base TF'):
        measured_base_pose(buffer, 'map', 'base', Time(seconds=3.))

    buffer.lookup_transform.assert_called_once()
