"""SLAM + Nav2 para o laboratório NARA. A saída final pertence ao gateway."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, TimerAction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node



def regulated_controller_parameters():
    """Reverse-capable tracking with an independent collision-checked final turn.

    RPP with allow_reversing cannot enable its own rotate-to-heading mode.
    RotationShim supplies goal alignment so SimpleGoalChecker can actually finish.
    """
    return {
        'plugin':'nav2_rotation_shim_controller::RotationShimController',
        'primary_controller':'nav2_regulated_pure_pursuit_controller::RegulatedPurePursuitController',
        'rotate_to_goal_heading':True,'use_path_orientations':True,
        'angular_dist_threshold':.785,'angular_disengage_threshold':.35,
        'forward_sampling_distance':.5,'rotate_to_heading_angular_vel':.25,
        'max_angular_accel':.6,'simulate_ahead_time':1.2,
        'desired_linear_vel':.2,'lookahead_dist':.5,
        'min_lookahead_dist':.3,'max_lookahead_dist':.8,'lookahead_time':1.5,
        'use_velocity_scaled_lookahead_dist':True,'transform_tolerance':.5,
        'use_rotate_to_heading':False,'allow_reversing':True,
        'use_collision_detection':True,'max_allowed_time_to_collision_up_to_carrot':1.,
        'use_regulated_linear_velocity_scaling':True,
        'regulated_linear_scaling_min_radius':.8,'regulated_linear_scaling_min_speed':.05,
        'min_approach_linear_velocity':.04,'approach_velocity_scaling_dist':.6}


def handle_goal_checker_parameters():
    # Give the final in-place alignment room to start inside the 20 mm
    # calibrated arrival envelope. The stopped-pose and grasp checks still
    # verify the achieved pose independently.
    return {'plugin': 'nav2_controller::StoppedGoalChecker', 'xy_goal_tolerance': .018,
            'yaw_goal_tolerance': .01, 'stateful': False,
            'trans_stopped_velocity': .003, 'rot_stopped_velocity': .005}


def regulated_handle_controller_parameters():
    return dict(regulated_controller_parameters(), desired_linear_vel=.08,
                lookahead_dist=.25, min_lookahead_dist=.15, max_lookahead_dist=.40,
                min_approach_linear_velocity=.01, approach_velocity_scaling_dist=.4,
                rotate_to_heading_angular_vel=.10)


def slam_toolbox_parameters(odom, map_frame, base, scan, *, lifelong=True):
    """SLAM Toolbox mapping params tuned to clear opened doors without weakening walls.

    Raises Karto's occupancy_threshold from its sticky 0.10 default to 0.55 and
    enables lifelong node depreciation by default so post-opening free rays can
    overwrite stale closed-door scans while static walls remain solid.
    """
    params = {
        'mode': 'mapping', 'odom_frame': odom, 'map_frame': map_frame, 'base_frame': base,
        'scan_topic': scan, 'resolution': .05, 'min_laser_range': .10, 'max_laser_range': 30.0,
        'minimum_travel_distance': .05, 'minimum_travel_heading': .05,
        'minimum_time_interval': .25, 'map_update_interval': .5,
        'transform_publish_period': .05, 'transform_timeout': .3,
        'use_scan_matching': True, 'do_loop_closing': True,
        'scan_buffer_size': 20, 'scan_buffer_maximum_scan_distance': 10.0,
        'min_pass_through': 2, 'occupancy_threshold': .55,
    }
    if lifelong:
        params.update({
            'lifelong_search_use_tree': False,
            'lifelong_minimum_score': .1,
            'lifelong_iou_match': .85,
            'lifelong_node_removal_score': .04,
            'lifelong_overlap_score_scale': .06,
            'lifelong_constraint_multiplier': .08,
            'lifelong_nearby_penalty': .001,
            'lifelong_candidates_scale': .03,
        })
    return params


def costmap_parameters(ns, map_frame, odom, base, scan, common, global_map):
    """Build global/local Nav2 costmap parameters with full raytrace clearing and intact margins."""
    footprint = '[[-0.21, -0.33], [0.97, -0.33], [0.97, 0.42], [-0.21, 0.42]]'
    obstacle = {
        'plugin': 'nav2_costmap_2d::ObstacleLayer',
        'observation_sources': 'scan',
        'footprint_clearing_enabled': True,
        # Keep MAX combination (1) so 2D LiDAR at z=0.065 m never erases 3D RGB-D
        # static-layer obstacles (tabletops, overhanging furniture), while inf_is_valid
        # allows max-range open-doorway/corridor rays to clear transient hits.
        'combination_method': 1,
        'scan': {
            'topic': scan, 'data_type': 'LaserScan',
            'clearing': True, 'marking': True, 'inf_is_valid': True,
            'raytrace_min_range': .10, 'raytrace_max_range': 25.0,
            'obstacle_min_range': .10, 'obstacle_max_range': 24.0,
            'min_obstacle_height': 0.0, 'max_obstacle_height': 2.0,
        },
    }
    # Padded far corner is hypot(.97+.12, .42+.12) = 1.2164m.
    # Keep inflation beyond it so Nav2 can use its SE2 collision prefilter.
    inflation = {'plugin': 'nav2_costmap_2d::InflationLayer', 'inflation_radius': 1.30, 'cost_scaling_factor': 3.0}
    config = dict(
        common,
        global_frame=map_frame if global_map else odom,
        # Match nara_safety.swept_collision's 12cm margin. A
        # 4cm planner margin produced routes the final writer
        # must reject, particularly when turning near a handle.
        robot_base_frame=base, footprint=footprint, footprint_padding=.12,
        resolution=.05, update_frequency=2.0 if global_map else 10.0,
        publish_frequency=1.0 if global_map else 2.0,
        always_send_full_costmap=True, transform_tolerance=.5,
        initial_transform_timeout=120.0,
        plugins=['static_layer', 'obstacle_layer', 'inflation_layer'] if global_map else ['obstacle_layer', 'inflation_layer'],
        obstacle_layer=obstacle, inflation_layer=inflation,
    )
    if global_map:
        config.update(track_unknown_space=True, static_layer={
            'plugin': 'nav2_costmap_2d::StaticLayer', 'map_topic': f'/{ns}/map',
            'map_subscribe_transient_local': True, 'subscribe_to_updates': True,
            'footprint_clearing_enabled': True,
        })
    else:
        config.update(rolling_window=True, width=6, height=6)
    return config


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
    import hashlib,os
    database=LaunchConfiguration('database_path').perform(context)
    if not database:
        from ament_index_python.packages import get_package_share_directory
        runtime=Path(os.getenv('NARA_RUNTIME_WORLD_FILE','/workspace/nara-sim/evidence/maps/runtime-world.sdf'))
        world=runtime if runtime.is_file() else Path(os.getenv('NARA_WORLD_FILE',str(Path(get_package_share_directory('smartwheelchair'))/'worlds/nara_research.world')))
        identity=hashlib.sha256(world.read_bytes()).hexdigest()[:12]
        database=f'/workspace/nara-sim/evidence/maps/rtabmap-{identity}.db'
    Path(database).parent.mkdir(parents=True,exist_ok=True)
    backend=LaunchConfiguration('slam_backend').perform(context)
    if backend == 'rgbd':
        registration=LaunchConfiguration('rgbd_registration').perform(context)
        if registration not in {'visual','visual_icp'}:raise ValueError('Registro RGB-D desconhecido')
        node('smartwheelchair','nara_depth_filter.py','self_depth_filter',{})
        # RTAB-Map is the only map->odom authority in this mode. Wheel odometry
        # seeds the graph; metric depth and RGB features provide SLAM observations.
        node('rtabmap_slam','rtabmap','rtabmap', {
            'frame_id':base,'odom_frame_id':odom,'map_frame_id':map_frame,
            'publish_tf':True,'subscribe_depth':True,'subscribe_rgb':True,
            'subscribe_odom_info':False,'subscribe_scan':True,
            # Use the registered scan to validate visual loop constraints when
            # configured. Keep vendor ICP/inlier/error limits unchanged.
            'Reg/Strategy':'2' if registration=='visual_icp' else '0',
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
             ('depth/image',f'/{ns}/camera_link/slam_depth'),
             ('rgb/camera_info',f'/{ns}/camera_link/camera_info'),
             ('odom',f'/{ns}/odom'),('scan',scan),('grid_map',f'/{ns}/map')])
    elif backend == 'lidar':
        slam_mode = LaunchConfiguration('slam_toolbox_mode').perform(context)
        if slam_mode not in {'lifelong', 'mapping'}:
            raise ValueError('slam_toolbox_mode deve ser lifelong ou mapping')
        executable = 'lifelong_slam_toolbox_node' if slam_mode == 'lifelong' else 'async_slam_toolbox_node'
        node('slam_toolbox', executable, 'slam_toolbox',
             slam_toolbox_parameters(odom, map_frame, base, scan, lifelong=(slam_mode == 'lifelong')),
             [('/map', f'/{ns}/map'), ('/map_metadata', f'/{ns}/map_metadata')])
        node('nav2_lifecycle_manager','lifecycle_manager','lifecycle_manager_slam',
             {'autostart':True,'node_names':['slam_toolbox'],'bond_timeout':0.0})
    else:
        raise ValueError('slam_backend deve ser lidar ou rgbd')
    footprint='[[-0.21, -0.33], [0.97, -0.33], [0.97, 0.42], [-0.21, 0.42]]'
    # Os costmaps recebem parâmetros nos seus próprios nós filhos.
    from tempfile import NamedTemporaryFile
    import yaml
    config = {
      f'/{ns}/local_costmap/local_costmap': {'ros__parameters':costmap_parameters(ns, map_frame, odom, base, scan, common, False)},
      f'/{ns}/global_costmap/global_costmap': {'ros__parameters':costmap_parameters(ns, map_frame, odom, base, scan, common, True)}}
    handle=NamedTemporaryFile(mode='w',suffix='.yaml',prefix='nara_nav_',delete=False)
    import json
    yaml.safe_dump(json.loads(json.dumps(config)),handle); handle.close()  # ROS não aceita aliases YAML.
    controller = dict(common, controller_frequency=20.0, odom_topic=f'/{ns}/odom',
        controller_plugins=['FollowPath'], progress_checker_plugins=['progress_checker','handle_progress_checker'],
        goal_checker_plugins=['goal_checker','handle_goal_checker','door_goal_checker','table_goal_checker'],
        min_x_velocity_threshold=.001,
        min_y_velocity_threshold=.001, min_theta_velocity_threshold=.001,
        progress_checker={'plugin':'nav2_controller::SimpleProgressChecker','required_movement_radius':.15,'movement_time_allowance':20.0},
        handle_progress_checker={'plugin':'nav2_controller::PoseProgressChecker','required_movement_radius':.05,
            'required_movement_angle':.15,'movement_time_allowance':20.0},
        goal_checker={'plugin':'nav2_controller::SimpleGoalChecker','xy_goal_tolerance':.25,'yaw_goal_tolerance':.20,'stateful':True},
        door_goal_checker={'plugin':'nav2_controller::SimpleGoalChecker','xy_goal_tolerance':.02,
            'yaw_goal_tolerance':.03,'stateful':False},
        table_goal_checker={'plugin':'nav2_controller::StoppedGoalChecker','xy_goal_tolerance':.06,
            'yaw_goal_tolerance':.08,'stateful':False,'trans_stopped_velocity':.015,'rot_stopped_velocity':.025},
        handle_goal_checker=handle_goal_checker_parameters(),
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
    # Match the Reeds-Shepp path's forward/reverse segments without DWB's
    # competing path/heading critics. Both modes keep polygon collision checks.
    controller_mode=LaunchConfiguration('controller_mode').perform(context)
    if controller_mode=='regulated':
        controller['FollowPath']=regulated_controller_parameters()
        # Nav2 1.3.13 RotationShim initializes its PositionGoalChecker before
        # assigning the plugin name; the actual parameter starts with a dot.
        # Do not retain an XY success after SLAM moves the localized pose.
        # Both shim instances must recheck position while aligning heading.
        controller['.position_checker.stateful']=False
    import copy
    if controller_mode=='regulated':
        precise=regulated_handle_controller_parameters()
    else:
        precise=copy.deepcopy(controller['FollowPath'])
        precise.update(min_vel_x=-.08,max_vel_x=.08,max_speed_xy=.08,max_vel_theta=.25,
            xy_goal_tolerance=controller['handle_goal_checker']['xy_goal_tolerance'],trans_stopped_velocity=.003)
    controller['HandleApproach']=precise
    controller['controller_plugins']=['FollowPath','HandleApproach']
    nodes.append(Node(package='nav2_controller',executable='controller_server',name='controller_server',
        namespace=ns,parameters=[handle.name,controller],remappings=[('cmd_vel','cmd_vel/raw')],output='screen'))
    grid_planner = {'plugin':'nav2_smac_planner::SmacPlannerHybrid','tolerance':.25,
             'allow_unknown':False,'downsample_costmap':False,'max_iterations':100000,
             'max_planning_time':2.0,'motion_model_for_search':'REEDS_SHEPP',
             'angle_quantization_bins':72,'minimum_turning_radius':.8,
             'reverse_penalty':2.5,'change_penalty':0.0,'non_straight_penalty':1.2,
             'cost_penalty':2.5,'analytic_expansion_max_length':4.0,
             'smooth_path':True,'cache_obstacle_heuristic':False}
    # Disable approximate endpoints and keep each angular bin below the
    # fine controller's .01 rad tolerance. Limit the lookup table to the
    # neighbourhood of the handle so the extra bins stay inexpensive.
    exact_planner = {**grid_planner, 'tolerance': 0., 'lookup_table_size': 3.,
                     'angle_quantization_bins': 720}
    nodes.append(Node(package='nav2_planner',executable='planner_server',name='planner_server',namespace=ns,
       parameters=[handle.name,common,{'planner_plugins':['GridBased', 'HandleExact'],
         'expected_planner_frequency':2.0, 'GridBased':grid_planner,'HandleExact':exact_planner}],output='screen'))
    node('nav2_behaviors','behavior_server','behavior_server',{
       'local_frame':odom,'global_frame':map_frame,'robot_base_frame':base,
       'local_costmap_topic':'local_costmap/costmap_raw','global_costmap_topic':'global_costmap/costmap_raw',
       'local_footprint_topic':'local_costmap/published_footprint','global_footprint_topic':'global_costmap/published_footprint',
       'behavior_plugins':['spin','backup','wait'],
       'spin':{'plugin':'nav2_behaviors::Spin'},'backup':{'plugin':'nav2_behaviors::BackUp'},
       'wait':{'plugin':'nav2_behaviors::Wait'},'max_rotational_vel':.4,'min_rotational_vel':.1,'rotational_acc_lim':.6},
       [('cmd_vel','cmd_vel/raw')])
    # Keep the standard mission on its standard checker even after registering
    # the precise one. Generate from the installed Jazzy BT, not a remote copy.
    from ament_index_python.packages import get_package_share_directory
    import xml.etree.ElementTree as ET
    standard_bt=ET.parse(Path(get_package_share_directory('nav2_bt_navigator'))/'behavior_trees/navigate_to_pose_w_replanning_and_recovery.xml')
    for follow in standard_bt.findall('.//FollowPath'):
        follow.set('goal_checker_id','goal_checker');follow.set('progress_checker_id','progress_checker')
    standard_file=NamedTemporaryFile(mode='w',suffix='.xml',prefix='nara_standard_bt_',delete=False)
    standard_file.write(ET.tostring(standard_bt.getroot(),encoding='unicode'));standard_file.close()
    route_bt=ET.parse(Path(get_package_share_directory('nav2_bt_navigator'))/'behavior_trees/navigate_through_poses_w_replanning_and_recovery.xml')
    for follow in route_bt.findall('.//FollowPath'):
        follow.set('goal_checker_id','goal_checker');follow.set('progress_checker_id','progress_checker')
    route_file=NamedTemporaryFile(mode='w',suffix='.xml',prefix='nara_route_bt_',delete=False)
    route_file.write(ET.tostring(route_bt.getroot(),encoding='unicode'));route_file.close()
    node('nav2_bt_navigator','bt_navigator','bt_navigator',{
       'global_frame':map_frame,'robot_base_frame':base,'odom_topic':f'/{ns}/odom',
       # Jazzy defaults to a 20 ms action acknowledgement/cancel deadline.
       # RGB-D processing can delay DDS dispatch beyond that while the action
       # server remains healthy. These are RPC deadlines, not sensor watchdogs
       # or permission to keep moving after the independent safety veto.
       'default_server_timeout':500,'default_cancel_timeout':500,
       'goal_reached_tol':.35, # Replanning gate in handle BT, never arrival permission.
       'default_nav_to_pose_bt_xml':standard_file.name,
       'default_nav_through_poses_bt_xml':route_file.name,
       'navigators':['navigate_to_pose','navigate_through_poses'],
       'navigate_to_pose':{'plugin':'nav2_bt_navigator::NavigateToPoseNavigator'},
       'navigate_through_poses':{'plugin':'nav2_bt_navigator::NavigateThroughPosesNavigator'}})
    # RPP's curvature command can exceed the final writer's physical limits.
    # Scale/smooth upstream, then collision-check THAT actual bounded command.
    # The final writer retains its independent velocity veto and lease/estop.
    node('nav2_velocity_smoother','velocity_smoother','velocity_smoother',{
       'smoothing_frequency':30.,'scale_velocities':True,'feedback':'OPEN_LOOP',
       'max_velocity':[.35,0.,.5],'min_velocity':[-.25,0.,-.5],
       'max_accel':[.4,0.,.6],'max_decel':[-.6,0.,-.6],
       'deadband_velocity':[0.,0.,0.],'velocity_timeout':.2},
       [('cmd_vel','cmd_vel/raw'),('cmd_vel_smoothed','cmd_vel/bounded')])
    node('nav2_collision_monitor','collision_monitor','collision_monitor',{
       'base_frame_id':base,'odom_frame_id':odom,'cmd_vel_in_topic':'cmd_vel/bounded',
       'cmd_vel_out_topic':'cmd_vel/safe','state_topic':'collision_monitor_state',
       'transform_tolerance':.3,'source_timeout':.5,'stop_pub_timeout':2.0,
       'polygons':['FootprintApproach'],'FootprintApproach':{
           'type':'polygon','action_type':'approach','points':footprint,
           'time_before_collision':1.5,'simulation_time_step':.05,'min_points':3,'visualize':True},
       'observation_sources':['scan'],'scan':{'type':'scan','topic':scan,'min_height':0.0,'max_height':2.0}})
    node('nav2_lifecycle_manager','lifecycle_manager','lifecycle_manager_navigation',{
       'autostart':True,'bond_timeout':12.0,
       'node_names':['controller_server','planner_server','behavior_server','bt_navigator','velocity_smoother','collision_monitor']})
    # Deixa os nós receberem /clock antes de iniciarem timeouts no tempo simulado.
    nodes[-1] = TimerAction(period=5.0, actions=[nodes[-1]])
    return nodes


def generate_launch_description():
    return LaunchDescription([DeclareLaunchArgument('robot_codename',default_value='alfa'),
        DeclareLaunchArgument('database_path',default_value=''),
        DeclareLaunchArgument('controller_mode',default_value='regulated',choices=['dwb','regulated']),
        DeclareLaunchArgument('rgbd_registration',default_value='visual',choices=['visual','visual_icp']),
        DeclareLaunchArgument('slam_backend',default_value='rgbd',choices=['rgbd','lidar']),
        DeclareLaunchArgument('slam_toolbox_mode',default_value='lifelong',choices=['lifelong','mapping']),OpaqueFunction(function=stack)])
