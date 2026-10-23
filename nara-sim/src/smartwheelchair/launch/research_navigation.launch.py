"""SLAM + Nav2 para o laboratório NARA. A saída final pertence ao gateway."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, TimerAction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def stack(context):
    robot = LaunchConfiguration('robot_codename').perform(context)
    ns = f'noblenara/{robot}'
    base, odom, map_frame = f'{ns}/robot_footprint', f'{ns}/odom', f'{ns}/map'
    scan = f'/{ns}/scan_filtered'
    common = {'use_sim_time': True, 'enable_stamped_cmd_vel': False}
    nodes = []
    def node(package, executable, name, params, remappings=()):
        nodes.append(Node(package=package, executable=executable, name=name, namespace=ns,
                          parameters=[common, params], remappings=list(remappings), output='screen',
                          respawn=(name=='rtabmap'), respawn_delay=10.0))
    from pathlib import Path
    import hashlib
    database=LaunchConfiguration('database_path').perform(context)
    if not database:
        from ament_index_python.packages import get_package_share_directory
        world=Path(get_package_share_directory('smartwheelchair'))/'worlds/nara_research.world'
        identity=hashlib.sha256(world.read_bytes()).hexdigest()[:12]
        database=f'/workspace/nara-sim/evidence/maps/rtabmap-{identity}.db'
    Path(database).parent.mkdir(parents=True,exist_ok=True)
    backend=LaunchConfiguration('slam_backend').perform(context)
    if backend == 'rgbd':
        # RTAB-Map is the only map->odom authority in this mode. Wheel odometry
        # seeds the graph; metric depth and RGB features provide SLAM observations.
        node('rtabmap_slam','rtabmap','rtabmap', {
            'frame_id':base,'odom_frame_id':odom,'map_frame_id':map_frame,
            'publish_tf':True,'subscribe_depth':True,'subscribe_rgb':True,
            'subscribe_odom_info':False,'subscribe_scan':True,
            'approx_sync':True,'approx_sync_max_interval':.08,
            'qos':1,'qos_image':1,'qos_camera_info':1,'qos_odom':1,
            'topic_queue_size':10,'sync_queue_size':10,
            'database_path':database,'Mem/NotLinkedNodesKept':'false',
            # Bound working memory during long exploration; older nodes remain
            # in the database and can be retrieved for loop closures.
            'Rtabmap/MemoryThr':'200','Mem/ImageKept':'false','Mem/SaveDepth16Format':'true',
            'map_filter_radius':.3,'map_filter_angle':30.,'map_cleanup':True,
            'Rtabmap/DetectionRate':'1.0','RGBD/LinearUpdate':'0.25','RGBD/AngularUpdate':'0.2',
            'Grid/Sensor':'2','Grid/3D':'true','Grid/CellSize':'0.05',
            'Grid/RangeMax':'8.0','Grid/MinGroundHeight':'-0.05','Grid/MaxGroundHeight':'0.08',
            'Grid/MaxObstacleHeight':'2.0','Grid/NormalsSegmentation':'false',
            'Grid/RayTracing':'true','GridGlobal/MinSize':'10.0'},
            [('rgb/image',f'/{ns}/camera_link/image'),
             ('depth/image',f'/{ns}/camera_link/depth_image'),
             ('rgb/camera_info',f'/{ns}/camera_link/camera_info'),
             ('odom',f'/{ns}/odom'),('scan',scan),('grid_map',f'/{ns}/map')])
    elif backend == 'lidar':
        node('slam_toolbox', 'async_slam_toolbox_node', 'slam_toolbox', {
            'mode':'mapping', 'odom_frame':odom, 'map_frame':map_frame, 'base_frame':base,
            'scan_topic':scan, 'resolution':.05, 'max_laser_range':30.0,
            'minimum_travel_distance':.15, 'minimum_travel_heading':.10,
            'minimum_time_interval':.3, 'map_update_interval':1.0,
            'transform_publish_period':.05, 'transform_timeout':.3,
            'use_scan_matching':True, 'do_loop_closing':True,
            'scan_buffer_size':20, 'scan_buffer_maximum_scan_distance':10.0},
            [('/map', f'/{ns}/map'), ('/map_metadata', f'/{ns}/map_metadata')])
        node('nav2_lifecycle_manager','lifecycle_manager','lifecycle_manager_slam',
             {'autostart':True,'node_names':['slam_toolbox'],'bond_timeout':0.0})
    else:
        raise ValueError('slam_backend deve ser lidar ou rgbd')
    footprint='[[-0.21, -0.33], [0.97, -0.33], [0.97, 0.42], [-0.21, 0.42]]'
    obstacle = {'plugin':'nav2_costmap_2d::ObstacleLayer','observation_sources':'scan',
                'footprint_clearing_enabled':True,
                'scan':{'topic':scan,'data_type':'LaserScan','clearing':True,'marking':True,
                        'raytrace_max_range':25.0,'obstacle_max_range':24.0,
                        'max_obstacle_height':2.0}}
    inflation={'plugin':'nav2_costmap_2d::InflationLayer','inflation_radius':1.20,'cost_scaling_factor':3.0}
    def costmap(global_map):
        config = dict(common, global_frame=map_frame if global_map else odom,
                      robot_base_frame=base, footprint=footprint, footprint_padding=.04,
                      resolution=.05, update_frequency=2.0 if global_map else 10.0,
                      publish_frequency=1.0 if global_map else 2.0,
                      always_send_full_costmap=True, transform_tolerance=.5,
                      initial_transform_timeout=120.0,
                      plugins=['static_layer','obstacle_layer','inflation_layer'] if global_map else ['obstacle_layer','inflation_layer'],
                      obstacle_layer=obstacle, inflation_layer=inflation)
        if global_map:
            config.update(track_unknown_space=True, static_layer={
                'plugin':'nav2_costmap_2d::StaticLayer','map_topic':f'/{ns}/map',
                'map_subscribe_transient_local':True,'subscribe_to_updates':True})
        else: config.update(rolling_window=True,width=6,height=6)
        return config
    # Os costmaps recebem parâmetros nos seus próprios nós filhos.
    from tempfile import NamedTemporaryFile
    import yaml
    config = {
      f'/{ns}/local_costmap/local_costmap': {'ros__parameters':costmap(False)},
      f'/{ns}/global_costmap/global_costmap': {'ros__parameters':costmap(True)}}
    handle=NamedTemporaryFile(mode='w',suffix='.yaml',prefix='nara_nav_',delete=False)
    import json
    yaml.safe_dump(json.loads(json.dumps(config)),handle); handle.close()  # ROS não aceita aliases YAML.
    controller = dict(common, controller_frequency=20.0, odom_topic=f'/{ns}/odom',
        controller_plugins=['FollowPath'], progress_checker_plugins=['progress_checker'],
        goal_checker_plugins=['goal_checker'], min_x_velocity_threshold=.001,
        min_y_velocity_threshold=.001, min_theta_velocity_threshold=.001,
        progress_checker={'plugin':'nav2_controller::SimpleProgressChecker','required_movement_radius':.15,'movement_time_allowance':20.0},
        goal_checker={'plugin':'nav2_controller::SimpleGoalChecker','xy_goal_tolerance':.25,'yaw_goal_tolerance':.20,'stateful':True},
        FollowPath={'plugin':'dwb_core::DWBLocalPlanner','min_vel_x':-.15,'max_vel_x':.25,
           'min_vel_y':0.0,'max_vel_y':0.0,'max_vel_theta':.4,'min_speed_xy':0.0,
           'max_speed_xy':.25,'min_speed_theta':0.0,'acc_lim_x':.4,'acc_lim_y':0.0,
           'xy_goal_tolerance':.25,'trans_stopped_velocity':.03,
           'acc_lim_theta':.6,'decel_lim_x':-.6,'decel_lim_y':0.0,'decel_lim_theta':-.6,
           'vx_samples':12,'vy_samples':1,'vtheta_samples':16,'sim_time':2.0,
           'linear_granularity':.05,'angular_granularity':.025,'transform_tolerance':.5,
           'short_circuit_trajectory_evaluation':True,'stateful':True,
           'critics':['RotateToGoal','Oscillation','ObstacleFootprint','GoalAlign','PathAlign','PathDist','GoalDist'],
           'PathAlign.scale':16.0,'GoalAlign.scale':12.0,'PathDist.scale':24.0,
           'GoalDist.scale':24.0,'RotateToGoal.scale':32.0,
           'RotateToGoal.slowing_factor':5.0,'RotateToGoal.lookahead_time':-1.0})
    nodes.append(Node(package='nav2_controller',executable='controller_server',name='controller_server',
        namespace=ns,parameters=[handle.name,controller],remappings=[('cmd_vel','cmd_vel/raw')],output='screen'))
    nodes.append(Node(package='nav2_planner',executable='planner_server',name='planner_server',namespace=ns,
       parameters=[handle.name,common,{'planner_plugins':['GridBased'],'expected_planner_frequency':2.0,
         'GridBased':{'plugin':'nav2_smac_planner::SmacPlannerHybrid','tolerance':.25,
             'allow_unknown':False,'downsample_costmap':False,'max_iterations':100000,
             'max_planning_time':2.0,'motion_model_for_search':'REEDS_SHEPP',
             'angle_quantization_bins':72,'minimum_turning_radius':.8,
             'reverse_penalty':2.5,'change_penalty':0.0,'non_straight_penalty':1.2,
             'cost_penalty':2.5,'analytic_expansion_max_length':4.0,
             'smooth_path':True,'cache_obstacle_heuristic':False}}],output='screen'))
    node('nav2_behaviors','behavior_server','behavior_server',{
       'local_frame':odom,'global_frame':map_frame,'robot_base_frame':base,
       'local_costmap_topic':'local_costmap/costmap_raw','global_costmap_topic':'global_costmap/costmap_raw',
       'local_footprint_topic':'local_costmap/published_footprint','global_footprint_topic':'global_costmap/published_footprint',
       'behavior_plugins':['spin','backup','wait'],
       'spin':{'plugin':'nav2_behaviors::Spin'},'backup':{'plugin':'nav2_behaviors::BackUp'},
       'wait':{'plugin':'nav2_behaviors::Wait'},'max_rotational_vel':.4,'min_rotational_vel':.1,'rotational_acc_lim':.6},
       [('cmd_vel','cmd_vel/raw')])
    node('nav2_bt_navigator','bt_navigator','bt_navigator',{
       'global_frame':map_frame,'robot_base_frame':base,'odom_topic':f'/{ns}/odom',
       'navigators':['navigate_to_pose'],
       'navigate_to_pose':{'plugin':'nav2_bt_navigator::NavigateToPoseNavigator'}})
    node('nav2_collision_monitor','collision_monitor','collision_monitor',{
       'base_frame_id':base,'odom_frame_id':odom,'cmd_vel_in_topic':'cmd_vel/raw',
       'cmd_vel_out_topic':'cmd_vel/safe','state_topic':'collision_monitor_state',
       'transform_tolerance':.3,'source_timeout':.5,'stop_pub_timeout':2.0,
       'polygons':['FootprintApproach'],'FootprintApproach':{
           'type':'polygon','action_type':'approach','points':footprint,
           'time_before_collision':1.5,'simulation_time_step':.05,'min_points':3,'visualize':True},
       'observation_sources':['scan'],'scan':{'type':'scan','topic':scan,'min_height':0.0,'max_height':2.0}})
    node('nav2_lifecycle_manager','lifecycle_manager','lifecycle_manager_navigation',{
       'autostart':True,'bond_timeout':4.0,
       'node_names':['controller_server','planner_server','behavior_server','bt_navigator','collision_monitor']})
    # Deixa os nós receberem /clock antes de iniciarem timeouts no tempo simulado.
    nodes[-1] = TimerAction(period=5.0, actions=[nodes[-1]])
    return nodes


def generate_launch_description():
    return LaunchDescription([DeclareLaunchArgument('robot_codename',default_value='alfa'),
        DeclareLaunchArgument('database_path',default_value=''),
        DeclareLaunchArgument('slam_backend',default_value='rgbd',choices=['rgbd','lidar']),OpaqueFunction(function=stack)])
