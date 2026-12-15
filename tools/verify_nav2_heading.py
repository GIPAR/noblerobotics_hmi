"""Real Nav2 controller regression in an isolated ROS domain, no Gazebo/robot.

Run only in an isolated container/domain. A synthetic odometry/TF plant integrates
controller output for the ordinary and precise handle approaches.
"""
import json,math,os,runpy,subprocess,tempfile,time,threading,signal
from pathlib import Path
import yaml,rclpy
from rclpy.executors import MultiThreadedExecutor
from geometry_msgs.msg import TransformStamped,Twist,PoseStamped
from nav_msgs.msg import Path as NavPath,Odometry
from lifecycle_msgs.srv import ChangeState
from lifecycle_msgs.msg import Transition
from nav2_msgs.action import FollowPath
from rclpy.action import ActionClient
from tf2_ros import TransformBroadcaster

ROOT=Path(__file__).resolve().parents[1]
LAUNCH=runpy.run_path(str(ROOT/'nara-sim/src/smartwheelchair/launch/research_navigation.launch.py'))

def wait(future,seconds=8):
    end=time.monotonic()+seconds
    while not future.done() and time.monotonic()<end:time.sleep(.01)
    if not future.done():raise TimeoutError('ROS operation did not finish')
    return future.result()

def run(shim, *, precise=False):
    goal_checker={'plugin':'nav2_controller::SimpleGoalChecker','xy_goal_tolerance':.25,
                  'yaw_goal_tolerance':.2,'stateful':True}
    progress_checker={'plugin':'nav2_controller::SimpleProgressChecker',
                      'required_movement_radius':.15,'movement_time_allowance':20.}
    params=LAUNCH['regulated_controller_parameters']()
    initial_pose=(0., 0., .4)
    path_positions=(0., 0.)
    if precise:
        # Terminal segment and halted pose from the failed Gazebo run, expressed
        # in the measured goal frame. The fixture contains no world coordinates.
        initial_pose=(-.004304, .012599, .272587)
        path_positions=(-.07762, 0.)
        params=LAUNCH['regulated_handle_controller_parameters']()
        goal_checker=LAUNCH['handle_goal_checker_parameters']()
        progress_checker={'plugin':'nav2_controller::PoseProgressChecker','required_movement_radius':.05,
                          'required_movement_angle':.15,'movement_time_allowance':5.}
    if not shim:
        params['plugin']=params.pop('primary_controller')
        for k in ('rotate_to_goal_heading','use_path_orientations','angular_dist_threshold','angular_disengage_threshold','forward_sampling_distance','rotate_to_heading_angular_vel','max_angular_accel','simulate_ahead_time'):params.pop(k)
    config={'controller_server':{'ros__parameters':{
        'use_sim_time':False,'enable_stamped_cmd_vel':False,'controller_frequency':20.,'odom_topic':'odom',
        'controller_plugins':['FollowPath'],'goal_checker_plugins':['goal_checker'],'progress_checker_plugins':['progress_checker'],
        'goal_checker':goal_checker, 'progress_checker':progress_checker,
        '.position_checker.stateful':False,
        'FollowPath':params}},
        'local_costmap':{'local_costmap':{'ros__parameters':{
            'use_sim_time':False,'global_frame':'odom','robot_base_frame':'base_link','rolling_window':True,
            'width':6,'height':6,'resolution':.05,'robot_radius':.55,'track_unknown_space':False,
            'plugins':['inflation_layer'],'inflation_layer':{'plugin':'nav2_costmap_2d::InflationLayer','inflation_radius':.2}}}}}
    with tempfile.TemporaryDirectory(prefix='nara-heading-') as tmp:
        filename=Path(tmp)/'params.yaml';filename.write_text(yaml.safe_dump(config))
        log=open(Path(tmp)/'controller.log','w+')
        process=subprocess.Popen(['ros2','run','nav2_controller','controller_server','--ros-args','--params-file',str(filename)],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        node=rclpy.create_node('heading_plant');tf=TransformBroadcaster(node);odom=node.create_publisher(Odometry,'odom',10)
        x,y,yaw=initial_pose
        plant={'x':x,'y':y,'yaw':yaw,'v':0.,'w':0.,'max_v':0.,'max_w':0.,'commands':0}
        def command(m):
            plant['v']=m.linear.x;plant['w']=m.angular.z;plant['max_w']=max(plant['max_w'],abs(m.angular.z));plant['commands']+=1
            plant['max_v']=max(plant['max_v'],abs(m.linear.x))
        node.create_subscription(Twist,'cmd_vel',command,10)
        def tick():
            p=plant;p['yaw']+=p['w']*.02;p['x']+=p['v']*math.cos(p['yaw'])*.02;p['y']+=p['v']*math.sin(p['yaw'])*.02
            t=TransformStamped();t.header.stamp=node.get_clock().now().to_msg();t.header.frame_id='odom';t.child_frame_id='base_link'
            t.transform.translation.x=p['x'];t.transform.translation.y=p['y'];t.transform.rotation.z=math.sin(p['yaw']/2);t.transform.rotation.w=math.cos(p['yaw']/2);tf.sendTransform(t)
            o=Odometry();o.header=t.header;o.child_frame_id='base_link';o.pose.pose.position.x=p['x'];o.pose.pose.position.y=p['y'];o.pose.pose.orientation=t.transform.rotation;o.twist.twist.linear.x=p['v'];o.twist.twist.angular.z=p['w'];odom.publish(o)
        node.create_timer(.02,tick);executor=MultiThreadedExecutor(2);executor.add_node(node);thread=threading.Thread(target=executor.spin,daemon=True);thread.start()
        try:
            lifecycle=node.create_client(ChangeState,'/controller_server/change_state')
            if not lifecycle.wait_for_service(timeout_sec=10):raise RuntimeError('controller lifecycle absent')
            for transition in (Transition.TRANSITION_CONFIGURE,Transition.TRANSITION_ACTIVATE):
                request=ChangeState.Request();request.transition.id=transition
                if not wait(lifecycle.call_async(request),15).success:raise RuntimeError('controller lifecycle refused')
            client=ActionClient(node,FollowPath,'/follow_path')
            if not client.wait_for_server(timeout_sec=5):raise RuntimeError('FollowPath absent')
            goal=FollowPath.Goal();goal.controller_id='FollowPath';goal.goal_checker_id='goal_checker';goal.path=NavPath();goal.path.header.frame_id='odom'
            for path_x in path_positions:
                pose=PoseStamped();pose.header.frame_id='odom';pose.pose.orientation.w=1.
                pose.pose.position.x=path_x;goal.path.poses.append(pose)
            handle=wait(client.send_goal_async(goal));result=handle.get_result_async();start=time.monotonic()
            while not result.done() and time.monotonic()-start<(6 if precise else 4):time.sleep(.02)
            status=result.result().status if result.done() else None
            if not result.done():wait(handle.cancel_goal_async());wait(result)
            report={'shim':shim,'status':status,'yaw_error_rad':abs(plant['yaw']),'max_angular_speed':plant['max_w'],'commands':plant['commands']}
            if precise:
                report.update(pose_error_m=math.hypot(plant['x'],plant['y']), max_linear_speed=plant['max_v'])
            if not plant['commands']:raise RuntimeError('no controller output')
            client.destroy();print(json.dumps(report),flush=True);return report
        except Exception:
            log.flush();log.seek(0);print(log.read()[-6000:]);raise
        finally:
            os.killpg(process.pid,signal.SIGTERM)
            try:process.wait(timeout=5)
            except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()
            executor.shutdown();thread.join(timeout=2);node.destroy_node();log.close()

if __name__=='__main__':
    if os.environ.get('ROS_DOMAIN_ID')!='216':
        raise SystemExit('Use an isolated container with --network none and ROS_DOMAIN_ID=216; this publishes synthetic TF/odom/cmd_vel.')
    rclpy.init()
    try:
        results=[run(False)];time.sleep(1);results.append(run(True));time.sleep(1)
        results.append(run(True, precise=True));print(json.dumps(results,indent=2))
        assert results[0]['status']!=4 and results[0]['max_angular_speed']<.01,results
        assert results[1]['status']==4 and results[1]['yaw_error_rad']<=.21,results
        precise=results[2]
        assert precise['status']==4 and precise['pose_error_m']<.02 and precise['yaw_error_rad']<=.01,results
        assert precise['max_linear_speed']==0. and 0.<precise['max_angular_speed']<=.1,results
        if len(os.sys.argv)>1:Path(os.sys.argv[1]).write_text(json.dumps(results,indent=2))
    finally:rclpy.shutdown()
