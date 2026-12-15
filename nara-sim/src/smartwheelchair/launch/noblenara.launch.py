import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, SetEnvironmentVariable
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution, Command
from launch.conditions import IfCondition
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare
from ament_index_python.packages import get_package_share_directory

def generate_launch_description():
    # Pega o diretório compartilhado do pacote
    pkg_share = get_package_share_directory('smartwheelchair')
    
    # Namespace do Robo
    robot_codename = LaunchConfiguration("robot_codename")
    
    # Setta o resource path do Gazebo
    gazebo_resource_path = SetEnvironmentVariable(
        name='GZ_SIM_RESOURCE_PATH',
        value=pkg_share
    )
    
    # Setup do arquivo XACRO
    xacro_file = os.path.join(pkg_share, 'urdf', 'narawheelchair.xacro')
    robot_description_command = Command([
        'xacro ', xacro_file,
        ' robot_name:=', robot_codename,
        ' camera_type:=', LaunchConfiguration('camera_type'),
        ' camera_rate:=', LaunchConfiguration('camera_rate'),
        ' occupant:=', LaunchConfiguration('occupant'),
        ' assistance_arm:=',LaunchConfiguration('assistance_arm'),
        ' assistance_gripper:=',LaunchConfiguration('assistance_gripper'),
        ' assistance_depth_camera:=',LaunchConfiguration('assistance_depth_camera'),
        ' under_table_depth_camera:=',LaunchConfiguration('under_table_depth_camera'),
        ' camera_height:=',LaunchConfiguration('camera_height'),
        ' camera_pitch:=',LaunchConfiguration('camera_pitch'),
        ' user_camera_rate:=',LaunchConfiguration('user_camera_rate'),
        ' user_camera_width:=',LaunchConfiguration('user_camera_width'),
        ' user_camera_height:=',LaunchConfiguration('user_camera_height')
    ])
    
    # Setup do Filtro de Laser
    filter_config = os.path.join(pkg_share, 'config', 'laser_filter.yaml')
    
    laser_filter_node = Node(
        package='laser_filters',
        executable='scan_to_scan_filter_chain',
        namespace=['noblenara/', robot_codename],
        parameters=[
            filter_config,
            {'use_sim_time':True, 'filter1.params.box_frame': ['noblenara/', robot_codename, '/robot_footprint']}
        ],
        output='screen'
    )
    

    # Robot state publisher
    robot_state_publisher_node = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        parameters=[
            {'robot_description': ParameterValue(robot_description_command, value_type=str)},
            {'use_sim_time': True},
            {'frame_prefix': ['noblenara/', robot_codename, '/']}],
        namespace=['noblenara/', robot_codename],
        output='screen'
    )
    
    
    # Criar o robô no gazebo
    spawn_entity = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=['-topic', 'robot_description', 
                  '-name', ['noblenara/' , robot_codename],
                  '-x', '0.0', 
                  '-y', '0.0', 
                  '-z', '0.1'],
        remappings=[ ('/robot_description', ['/noblenara/', robot_codename, '/robot_description']) ],
        output='screen'
    )
    
    
    # ROS_GZ_BRIDGE NODE : Faz a ponte entre os tópicos do gazebo e do ROS2
    # O Gazebo que lida com os tópicos, diferentemente do ROS1, a ponte é necessária
    bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        arguments=[
            # Pontes Globais
            '/tf@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V',
            
            # Pontes do Joint States
            ['/noblenara/', robot_codename,'/joint_states@sensor_msgs/msg/JointState@gz.msgs.Model'],
            
            # Ponte do cmd_vel
            ['/noblenara/', robot_codename,'/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist'],

            # Ponte dos Sensores
            ['/noblenara/', robot_codename,'/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry'],
            ['/noblenara/', robot_codename,'/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan'],
            ['/noblenara/', robot_codename,'/scan_rear@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan'],
            
            # Ponte das Câmeras
            ['/noblenara/', robot_codename,'/camera_link/image@sensor_msgs/msg/Image[gz.msgs.Image'],
            ['/noblenara/', robot_codename,'/camera_link/depth_image@sensor_msgs/msg/Image[gz.msgs.Image'],
            ['/noblenara/', robot_codename,'/camera_user@sensor_msgs/msg/Image[gz.msgs.Image'], 
            ['/noblenara/', robot_codename,'/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo'],
            ['/noblenara/', robot_codename,'/camera_link/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo'],
          ],
        name=['noblenara_', robot_codename, '_ros_gz_bridge'],
        remappings=[('/tf', ['/noblenara/', robot_codename, '/tf_raw']),
                    (['/noblenara/', robot_codename, '/odom'], ['/noblenara/', robot_codename, '/odom_raw'])],
        output='screen'
    )
    
    return LaunchDescription([
        gazebo_resource_path,
        DeclareLaunchArgument('robot_codename', default_value='alfa'),
        DeclareLaunchArgument('camera_type', default_value='rgbd_camera', choices=['camera', 'rgbd_camera']),
        DeclareLaunchArgument('camera_rate', default_value='15'),
        DeclareLaunchArgument('occupant', default_value='false'),
        DeclareLaunchArgument('assistance_arm',default_value='false'),
        DeclareLaunchArgument('assistance_gripper',default_value='false'),
        DeclareLaunchArgument('assistance_depth_camera',default_value='false'),
        DeclareLaunchArgument('under_table_depth_camera',default_value='false'),
        DeclareLaunchArgument('camera_height',default_value='1.34'),
        DeclareLaunchArgument('camera_pitch',default_value='0.0'),
        DeclareLaunchArgument('user_camera_rate',default_value='10'),
        DeclareLaunchArgument('user_camera_width',default_value='480'),
        DeclareLaunchArgument('user_camera_height',default_value='360'),
        robot_state_publisher_node,
        spawn_entity,
        bridge,
        Node(package='ros_gz_bridge',executable='parameter_bridge',
             condition=IfCondition(LaunchConfiguration('assistance_depth_camera')),
             name='assistance_depth_bridge',arguments=[
                ['/noblenara/',robot_codename,'/assistance_depth/image@sensor_msgs/msg/Image[gz.msgs.Image'],
                ['/noblenara/',robot_codename,'/assistance_depth/depth_image@sensor_msgs/msg/Image[gz.msgs.Image'],
                ['/noblenara/',robot_codename,'/assistance_depth/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo']],
             output='screen'),
        Node(package='ros_gz_bridge',executable='parameter_bridge',
             condition=IfCondition(LaunchConfiguration('under_table_depth_camera')),
             name='knee_depth_bridge',arguments=[
                ['/noblenara/',robot_codename,'/knee_depth/image@sensor_msgs/msg/Image[gz.msgs.Image'],
                ['/noblenara/',robot_codename,'/knee_depth/depth_image@sensor_msgs/msg/Image[gz.msgs.Image'],
                ['/noblenara/',robot_codename,'/knee_depth/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo']],
             output='screen'),
        Node(package='ros_gz_bridge',executable='parameter_bridge',
             condition=IfCondition(LaunchConfiguration('assistance_arm')),
             name='occupant_arm_bridge',arguments=[
                ['/noblenara/',robot_codename,'/occupant_arm/wrench@geometry_msgs/msg/WrenchStamped[gz.msgs.Wrench'],
                *[['/noblenara/',robot_codename,'/occupant_arm/'+name+'/target@std_msgs/msg/Float64]gz.msgs.Double']
                  for name in ('occupant_shoulder_yaw','occupant_shoulder_pitch','occupant_elbow','occupant_wrist_pitch','occupant_front_clamp','occupant_back_clamp')],
                *[['/noblenara/',robot_codename,'/occupant_arm/'+name+'_finger/contact@ros_gz_interfaces/msg/Contacts[gz.msgs.Contacts']
                  for name in ('front','back')]],output='screen'),
        Node(package='smartwheelchair', executable='nara_session_odometry.py',
             namespace=['noblenara/', robot_codename],parameters=[{'use_sim_time':True}],output='screen'),
        laser_filter_node
    ])
