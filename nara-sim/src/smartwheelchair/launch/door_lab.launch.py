"""Door-study scene with optional seated occupant. Use a separate map session."""
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription,DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch.launch_description_sources import PythonLaunchDescriptionSource
from ament_index_python.packages import get_package_share_directory
from pathlib import Path
import json
import os
import re
import xml.etree.ElementTree as ET
from launch_ros.actions import Node


def _world_name(world_file, default='nara_door_lab'):
    try:
        world = ET.parse(world_file).getroot().find('world')
        name = world.get('name') if world is not None else None
        if name and re.fullmatch(r'[\w-]+', name):
            return name
    except Exception:
        pass
    return default


def generate_launch_description():
    package=Path(get_package_share_directory('smartwheelchair'))
    manifest=json.loads((package/'worlds/nara_door_lab.json').read_text())
    fixtures=manifest['fixtures']
    world_file=os.getenv('NARA_RUNTIME_WORLD_FILE',str(package/'worlds/nara_door_lab.world'))
    world_name=_world_name(world_file, manifest.get('id', 'nara_door_lab'))
    bridges=[]
    for fixture in fixtures:
        # Only bridge Float64 target topics for motorized fixtures that actually
        # instantiate a JointPositionController; passive doors expose joint_state only.
        is_motorized = fixture.get('motorized')
        if is_motorized is None:
            is_motorized = not fixture.get('requires_user_assistance', False)
        if is_motorized and fixture.get('target_topic'):
            bridges.append(fixture['target_topic']+'@std_msgs/msg/Float64]gz.msgs.Double')
        bridges.append(
            f"/world/{world_name}/model/{fixture['id']}/joint_state@sensor_msgs/msg/JointState[gz.msgs.Model")
    arm_enabled = 'true' if os.getenv('NARA_ASSISTANCE_ARM') == '1' else 'false'
    depth_enabled = 'true' if (os.getenv('NARA_ASSISTANCE_DEPTH_CAMERA') == '1' or arm_enabled == 'true') else 'false'
    return LaunchDescription([
        DeclareLaunchArgument('occupant',default_value='true'),
        DeclareLaunchArgument('camera_height',default_value='1.60'),
        DeclareLaunchArgument('assistance_arm',default_value=arm_enabled),
        DeclareLaunchArgument('assistance_gripper',default_value=arm_enabled),
        DeclareLaunchArgument('assistance_depth_camera',default_value=depth_enabled),
        DeclareLaunchArgument('camera_pitch',default_value='0.10'),
        IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(package/'launch/sim_all.launch.py')),
        launch_arguments={'world_file':world_file,'occupant':LaunchConfiguration('occupant'),
                          'camera_height':LaunchConfiguration('camera_height'),'camera_pitch':LaunchConfiguration('camera_pitch'),
                          'assistance_arm':LaunchConfiguration('assistance_arm'),
                          'assistance_depth_camera':LaunchConfiguration('assistance_depth_camera'),
                          'assistance_gripper':LaunchConfiguration('assistance_gripper')}.items()),
        Node(package='ros_gz_bridge',executable='parameter_bridge',name='door_fixture_bridge',arguments=bridges,output='screen')])
