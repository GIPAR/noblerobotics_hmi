#!/usr/bin/env python3

from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, TimerAction, DeclareLaunchArgument, SetEnvironmentVariable
import os
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.substitutions import FindPackageShare
from launch.substitutions import PathJoinSubstitution

def generate_launch_description():
    pkg_share = FindPackageShare('smartwheelchair').find('smartwheelchair')
    
    robot_codename_arg = DeclareLaunchArgument(
        'robot_codename',
        default_value='alfa',
        description='Codename for the robot'
    )
    
    world_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([pkg_share, '/launch/worldmuseum.launch.py']),
        launch_arguments={'world_file': LaunchConfiguration('world_file')}.items()
    )
    
    # Aguarda o Gazebo iniciar antes de instanciar a NARA
    spawn_robot = TimerAction(
        period=3.5,
        actions=[
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource([pkg_share, '/launch/noblenara.launch.py']),
                launch_arguments={'robot_codename': LaunchConfiguration('robot_codename'),
                                  'camera_type': LaunchConfiguration('camera_type'),
                                  'camera_rate': LaunchConfiguration('camera_rate'),
                                  'occupant':LaunchConfiguration('occupant'),
                                  'assistance_arm':LaunchConfiguration('assistance_arm'),
                                  'assistance_gripper':LaunchConfiguration('assistance_gripper'),
                                  'assistance_depth_camera':LaunchConfiguration('assistance_depth_camera'),
                                  'camera_height':LaunchConfiguration('camera_height'),
                                  'camera_pitch':LaunchConfiguration('camera_pitch')}.items()
            )
        ]
    )
    
    return LaunchDescription([
        SetEnvironmentVariable('GZ_IP', os.getenv('GZ_IP', '127.0.0.1')),
        robot_codename_arg,
        DeclareLaunchArgument('world_file', default_value=os.getenv('NARA_RUNTIME_WORLD_FILE',os.path.join(pkg_share,'worlds','nara_research.world'))),
        DeclareLaunchArgument('camera_type', default_value='rgbd_camera'),
        DeclareLaunchArgument('camera_rate', default_value='15'),
        DeclareLaunchArgument('occupant', default_value='false'),
        DeclareLaunchArgument('assistance_arm',default_value='false'),
        DeclareLaunchArgument('assistance_gripper',default_value='false'),
        DeclareLaunchArgument('assistance_depth_camera',default_value='false'),
        DeclareLaunchArgument('camera_height',default_value='1.34'),
        DeclareLaunchArgument('camera_pitch',default_value='0.0'),
        world_launch,
        spawn_robot
    ])
