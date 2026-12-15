"""Controlled async futures: exercise the production adapter without moving NARA."""
import sys
import threading
import time
import unittest
import xml.etree.ElementTree as ET
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch

import numpy as np
import rclpy.time
from action_msgs.msg import GoalStatus

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/smartwheelchair/scripts'))
from nara_navigation import NavigationService


def completed(result):
    future=Future();future.set_result(result);return future


def service():
    nav=NavigationService.__new__(NavigationService)
    now=rclpy.time.Time.from_msg(rclpy.time.Time(seconds=20).to_msg())
    tf=SimpleNamespace(header=SimpleNamespace(stamp=now.to_msg()))
    nav.node=SimpleNamespace(lock=threading.RLock(),motion_epoch=3,stop_requested=False,
                             last_scan_time=time.monotonic(),mapping=SimpleNamespace(tf=Mock()),
                             get_clock=lambda:SimpleNamespace(now=lambda:now))
    nav.node.mapping.tf.lookup_transform.return_value=tf
    nav.lock=threading.RLock();nav.ns='/noblenara/alfa';nav.frame='noblenara/alfa/map'
    nav.client=Mock();nav.client.server_is_ready.return_value=True
    nav.navigator_active=True;nav.status='idle';nav.detail='';nav.token=0
    nav.handle=None;nav.goal=None;nav.feedback={};nav.plan=[];nav.events=[]
    nav.cancel_requested=False;nav.cancel_time=0.;nav.safe_time=0.;nav.sent_time=0.
    nav.grid=np.zeros((100,100),np.int8);nav.meta={'origin':[-5.,-5.],'resolution':.1}
    nav.acceptance=Future();nav.client.send_goal_async.return_value=nav.acceptance
    return nav


def handle():
    result=Future();cancel=Future()
    return SimpleNamespace(accepted=True,get_result_async=Mock(return_value=result),
                           cancel_goal_async=Mock(return_value=cancel)),result,cancel


class NavigationAsyncTests(unittest.TestCase):
    def test_handle_final_segment_uses_the_measured_alignment_and_keeps_precise_checker(self):
        for mode in ('aligned', 'moving', 'off_axis', 'blocked', 'cancel', 'expired_epoch', 'stale_localization'):
            with self.subTest(mode=mode):
                nav = service()
                nav.follow_client = Mock()
                follow_acceptance = Future()
                nav.follow_client.send_goal_async.return_value = follow_acceptance
                nav.costmap_snapshot = Mock(return_value=(nav.grid, nav.meta))
                nav.node.mapping.generation = 1
                nav.node.odom_received = time.monotonic()
                nav.node.current_linear_speed = .02 if mode == 'moving' else 0.
                nav.node.current_angular_speed = 0.
                y = .065 if mode == 'off_axis' else .03
                nav.node.mapping.tf.lookup_transform.return_value.transform = SimpleNamespace(
                    translation=SimpleNamespace(x=.02, y=y),
                    rotation=SimpleNamespace(x=0., y=0., z=0., w=1.))
                self.assertTrue(nav.send_handle_approach((0.,0.,0.),(.6,0.,0.), expected_epoch=3)[0])
                tree = nav.client.send_goal_async.call_args.args[0].behavior_tree
                parsed = ET.parse(tree)
                recovery = parsed.find('./BehaviorTree/RecoveryNode')
                self.assertIsNotNone(recovery)
                self.assertEqual(recovery.get('number_of_retries'), '1')
                self.assertIsNotNone(recovery.find('./Sequence/WouldAControllerRecoveryHelp'))
                self.assertIsNotNone(recovery.find('./Sequence/Wait'))
                for forbidden in ('Spin', 'BackUp', 'ClearEntireCostmap'):
                    self.assertIsNone(parsed.find(f'.//{forbidden}'))
                init_planner = recovery.find('./Sequence/ComputePathToPose')
                self.assertIsNotNone(init_planner)
                self.assertEqual(init_planner.get('planner_id'), 'HandleExact')
                pipeline = parsed.find('.//PipelineSequence')
                self.assertIsNotNone(pipeline)
                replan_fallback = pipeline.find('./RateController/Fallback')
                self.assertIsNotNone(replan_fallback)
                self.assertIsNotNone(replan_fallback.find('GoalReached'))
                planner = replan_fallback.find('ComputePathToPose')
                self.assertIsNotNone(planner)
                self.assertEqual(planner.get('planner_id'), 'HandleExact')
                self.assertEqual(pipeline.find('FollowPath').get('path'), planner.get('path'))
                alignment, result, _ = handle()
                nav.acceptance.set_result(alignment)
                if mode == 'blocked':
                    nav.grid[50, 64] = 100
                result.set_result(SimpleNamespace(status=GoalStatus.STATUS_SUCCEEDED))
                self.assertEqual(nav.status, 'settling')
                self.assertTrue(nav.active)
                nav.follow_client.send_goal_async.assert_not_called()
                nav.check_timeout()
                nav.follow_client.send_goal_async.assert_not_called()
                if mode in ('cancel', 'expired_epoch'):
                    if mode == 'cancel':
                        nav.cancel(reason='Operador cancelou entre etapas')
                    else:
                        nav.node.motion_epoch += 1
                    nav.check_timeout()
                    nav.follow_client.send_goal_async.assert_not_called()
                    self.assertEqual(nav.status, 'canceled')
                    continue
                nav.node.odom_received = time.monotonic()
                with patch('nara_navigation.time.monotonic', return_value=nav.node.odom_received + .01):
                    if mode == 'stale_localization':
                        nav.node.mapping.tf.lookup_transform.side_effect = LookupError
                    nav.check_timeout()
                if mode in ('moving', 'stale_localization'):
                    self.assertEqual(nav.status, 'settling')
                    nav.follow_client.send_goal_async.assert_not_called()
                    with patch('nara_navigation.time.monotonic', return_value=nav.node.odom_received + 3.):
                        nav.check_timeout()
                if mode != 'aligned':
                    nav.follow_client.send_goal_async.assert_not_called()
                    self.assertEqual(nav.status, 'failed')
                    continue
                sent = nav.follow_client.send_goal_async.call_args.args[0]
                first, last = sent.path.poses[0], sent.path.poses[-1]
                self.assertEqual((first.pose.position.x, first.pose.position.y), (.02,.03))
                self.assertEqual((last.pose.position.x,last.pose.position.y), (.6,0.))
                self.assertEqual(sent.controller_id, 'HandleApproach')
                self.assertEqual(sent.goal_checker_id, 'handle_goal_checker')
                self.assertEqual(nav.token, 1)
                self.assertEqual(nav.events[-1]['event'], 'EVENT_HANDLE_ALIGNED')
                self.assertIn('alignment_xy_err_m', nav.events[-1])
                self.assertIn('alignment_yaw_err_rad', nav.events[-1])
                self.assertIn('travel_heading_err_rad', nav.events[-1])
                self.assertIn('heading_to_travel_err_rad', nav.events[-1])
                self.assertIn('settling_wait_s', nav.events[-1])
                self.assertFalse(nav.events[-1]['tf_interpolated'])
                self.assertEqual(nav.status, 'sending')
                terminal, terminal_result, _ = handle()
                follow_acceptance.set_result(terminal)
                terminal_result.set_result(SimpleNamespace(status=GoalStatus.STATUS_SUCCEEDED))
                self.assertEqual(nav.events[-1]['status'], 'succeeded')
                self.assertEqual(nav.events[-1]['token'], 1)
                self.assertEqual(nav.events[-1]['handoff_stage'], 'stage2_handle')
                self.assertIn('stage2_terminal_xy_err_m', nav.events[-1])
                self.assertIn('stage2_terminal_yaw_err_rad', nav.events[-1])

    def test_table_sends_straight_path_only_after_measured_alignment(self):
        for mode in ('aligned', 'turned', 'blocked', 'stop', 'map_changed', 'late_stop'):
            with self.subTest(mode=mode):
                nav = service()
                nav.follow_client = Mock()
                follow_acceptance = Future()
                nav.follow_client.send_goal_async.return_value = follow_acceptance
                nav.node.mapping.generation = 1
                nav.costmap_snapshot = Mock(return_value=(nav.grid, nav.meta))
                tf = nav.node.mapping.tf.lookup_transform.return_value
                yaw = .61 if mode == 'turned' else 0.
                tf.transform = SimpleNamespace(
                    translation=SimpleNamespace(x=0., y=0.),
                    rotation=SimpleNamespace(x=0., y=0., z=np.sin(yaw / 2), w=np.cos(yaw / 2)))
                accepted, detail = nav.send_table_approach((0., 0., 0.), (.6, 0., 0.), expected_epoch=3)
                self.assertTrue(accepted, detail)
                alignment, alignment_result, _ = handle()
                nav.acceptance.set_result(alignment)
                nav.follow_client.send_goal_async.assert_not_called()
                if mode == 'blocked':
                    nav.grid[50, 64] = 100
                if mode == 'stop':
                    nav.node.stop_requested = True
                if mode == 'map_changed':
                    nav.node.mapping.generation += 1
                alignment_result.set_result(SimpleNamespace(status=GoalStatus.STATUS_SUCCEEDED))
                if mode not in ('aligned', 'late_stop'):
                    nav.follow_client.send_goal_async.assert_not_called()
                    self.assertNotEqual(nav.status, 'succeeded')
                    continue
                self.assertTrue(nav.active)
                self.assertEqual(nav.token, 1)
                follow = nav.follow_client.send_goal_async.call_args.args[0]
                self.assertEqual(follow.path.header.frame_id, nav.frame)
                self.assertEqual(follow.path.poses[-1].pose.position.x, .6)
                self.assertTrue(all(p.pose.position.y == 0. for p in follow.path.poses))
                self.assertFalse(any(e['event'] == 'EVENT_NAVIGATION_RESULT' for e in nav.events))
                terminal, terminal_result, _ = handle()
                if mode == 'late_stop':
                    nav.node.stop_requested = True
                    nav.node.motion_epoch += 1
                    follow_acceptance.set_result(terminal)
                    terminal.cancel_goal_async.assert_called_once()
                    self.assertEqual(nav.events[-1]['status'], 'canceled')
                    continue
                follow_acceptance.set_result(terminal)
                terminal_result.set_result(SimpleNamespace(status=GoalStatus.STATUS_SUCCEEDED))
                self.assertEqual(nav.events[-1]['status'], 'succeeded')

    def test_two_pose_route_is_one_typed_nav2_action_with_one_result(self):
        nav=service();nav.route_client=Mock();accepted=Future()
        nav.route_client.server_is_ready.return_value=True
        nav.route_client.send_goal_async.return_value=accepted
        ok,detail=nav.send_nav2_route([(0.,-2.,1.2),(0.,-1.4,1.2)],expected_epoch=3,behavior_tree='/configured/staged.xml')
        self.assertTrue(ok,detail);nav.client.send_goal_async.assert_not_called()
        sent=nav.route_client.send_goal_async.call_args.args[0]
        self.assertEqual(len(sent.poses),2);self.assertEqual(sent.behavior_tree,'/configured/staged.xml')
        self.assertTrue(all(p.header.frame_id=='noblenara/alfa/map' for p in sent.poses))
        goal,result,_=handle();accepted.set_result(goal)
        self.assertEqual(nav.status,'navigating')
        result.set_result(SimpleNamespace(status=GoalStatus.STATUS_SUCCEEDED,result=SimpleNamespace(error_code=0,error_msg='')))
        self.assertEqual(nav.status,'succeeded')

    def test_route_rejects_unknown_intermediate_footprint_and_invalid_sequences(self):
        for poses in ([(-2.,0.,0.),(2.,1.,0.)],[(2.,1.,float('nan')),(2.,1.,0.)],[(2.,1.,0.)]):
            nav=service();nav.route_client=Mock();nav.grid[50,30]=-1
            ok,_=nav.send_nav2_route(poses,expected_epoch=3)
            self.assertFalse(ok);nav.route_client.send_goal_async.assert_not_called()
            nav.client.send_goal_async.assert_not_called()

    def test_late_route_acceptance_after_emergency_stop_cancels_its_own_handle(self):
        nav=service();nav.route_client=Mock();accepted=Future()
        nav.route_client.server_is_ready.return_value=True;nav.route_client.send_goal_async.return_value=accepted
        self.assertTrue(nav.send_nav2_route([(0.,-2.,1.2),(0.,-1.4,1.2)],expected_epoch=3)[0])
        nav.node.stop_requested=True;nav.node.motion_epoch=4
        goal,_,_=handle();accepted.set_result(goal)
        goal.cancel_goal_async.assert_called_once()
        self.assertNotEqual(nav.status,'navigating')

    def test_internal_precision_tree_is_bound_to_this_goal_not_the_default_mission(self):
        nav=service()
        ok,reason=nav.send_nav2_goal(2.,1.,.5,expected_epoch=3,behavior_tree='/configured/handle_approach.xml')
        self.assertTrue(ok,reason)
        self.assertEqual(nav.client.send_goal_async.call_args.args[0].behavior_tree,'/configured/handle_approach.xml')
        nav=service();ok,reason=nav.send_nav2_goal(2.,1.,.5,expected_epoch=3)
        self.assertTrue(ok,reason);self.assertEqual(nav.client.send_goal_async.call_args.args[0].behavior_tree,'')

    def test_root_action_and_frame_can_be_configured_without_breaking_namespace_default(self):
        node=Mock();node.robot_codename='alfa'
        with patch('nara_navigation.ActionClient') as client, patch.dict('os.environ',{
            'NARA_NAV2_ACTION':'/navigate_to_pose','NARA_MAP_FRAME':'map',
            'NARA_NAV2_LIFECYCLE_SERVICE':'/bt_navigator/get_state'}):
            nav=NavigationService(node)
        self.assertEqual(nav.frame,'map');self.assertEqual(client.call_args.args[2],'/navigate_to_pose')
        self.assertEqual(node.create_client.call_args.args[1],'/bt_navigator/get_state')

    def send(self,nav):
        ok,reason=nav.send_nav2_goal(2.,1.,.5,expected_epoch=3)
        self.assertTrue(ok,reason);self.assertEqual(nav.status,'sending')

    def test_no_progress_cancels_once_and_emits_visual_trigger(self):
        nav=service();self.send(nav);goal,result,_=handle();nav.acceptance.set_result(goal)
        feedback=SimpleNamespace(feedback=SimpleNamespace(distance_remaining=2.,number_of_recoveries=0))
        nav._feedback(feedback,nav.token)
        nav.progress_time-=31
        nav._feedback(feedback,nav.token)  # repeated feedback is not progress
        nav.check_timeout()
        self.assertEqual(nav.status,'canceling')
        self.assertEqual(nav.events[-1]['event'],'EVENT_NAVIGATION_BLOCKED')
        nav.check_timeout()
        goal.cancel_goal_async.assert_called_once()

    def test_no_progress_reason_survives_nav2_cancel_result(self):
        nav=service();self.send(nav);goal,result,_=handle();nav.acceptance.set_result(goal)
        nav.progress_time-=31;nav.check_timeout()
        result.set_result(SimpleNamespace(status=GoalStatus.STATUS_CANCELED))
        self.assertIn('Sem progresso',nav.detail)
        self.assertNotEqual(nav.detail,'Missão cancelada')

    def test_final_heading_progress_is_not_mistaken_for_a_stalled_robot(self):
        nav=service();self.send(nav);goal,_,_=handle();nav.acceptance.set_result(goal)
        from geometry_msgs.msg import PoseStamped
        import math
        def feedback(yaw):
            p=PoseStamped();p.header.frame_id=nav.frame
            p.pose.position.x=nav.goal['x'];p.pose.position.y=nav.goal['y']
            p.pose.orientation.z=math.sin(yaw/2);p.pose.orientation.w=math.cos(yaw/2)
            return SimpleNamespace(feedback=SimpleNamespace(distance_remaining=.20,number_of_recoveries=0,current_pose=p))
        nav._feedback(feedback(1.),nav.token);nav.progress_time-=31
        nav._feedback(feedback(.8),nav.token);nav.check_timeout()
        self.assertEqual(nav.status,'navigating')
        nav.progress_time-=31;nav._feedback(feedback(.8),nav.token);nav.check_timeout()
        self.assertEqual(nav.status,'canceling')

    def test_initial_zero_path_feedback_does_not_poison_distance_progress(self):
        nav=service();self.send(nav);goal,_,_=handle();nav.acceptance.set_result(goal)
        from geometry_msgs.msg import PoseStamped
        pose=PoseStamped();pose.header.frame_id=nav.frame
        pose.pose.orientation.w=1.
        def feedback(distance):
            return SimpleNamespace(feedback=SimpleNamespace(distance_remaining=distance,
                number_of_recoveries=0,current_pose=pose))
        # Nav2 can publish its default distance before a path is available.
        # The accompanying map pose proves we are still far from (2, 1).
        nav._feedback(feedback(0.),nav.token)
        nav.progress_time-=31
        nav._feedback(feedback(3.),nav.token);nav.check_timeout()
        self.assertEqual(nav.status,'navigating')
        self.assertEqual(nav.best_remaining,3.)
        pose.pose.position.x=1.
        nav.progress_time-=31
        nav._feedback(feedback(1.5),nav.token);nav.check_timeout()
        self.assertEqual(nav.status,'navigating')
        # Repeated, unchanged feedback must still time out.
        nav.progress_time-=31
        nav._feedback(feedback(1.5),nav.token);nav.check_timeout()
        self.assertEqual(nav.status,'canceling')

    def test_send_is_nonblocking_and_serializes_map_pose(self):
        nav=service();self.send(nav)
        self.assertFalse(nav.acceptance.done())
        goal=nav.client.send_goal_async.call_args.args[0]
        self.assertEqual(goal.pose.header.frame_id,nav.frame)
        self.assertEqual((goal.pose.pose.position.x,goal.pose.pose.position.y),(2.,1.))
        self.assertAlmostEqual(goal.pose.pose.orientation.z,np.sin(.25))

    def test_success_aborted_and_server_canceled_are_terminal(self):
        for code,status in [(GoalStatus.STATUS_SUCCEEDED,'succeeded'),
                            (GoalStatus.STATUS_ABORTED,'failed'),(GoalStatus.STATUS_CANCELED,'canceled')]:
            with self.subTest(status=status):
                nav=service();self.send(nav);goal,result,_=handle();nav.acceptance.set_result(goal)
                self.assertEqual(nav.status,'navigating')
                feedback=SimpleNamespace(feedback=SimpleNamespace(distance_remaining=1.25,number_of_recoveries=2))
                nav.client.send_goal_async.call_args.kwargs['feedback_callback'](feedback)
                self.assertEqual(nav.feedback['distance_remaining'],1.25)
                result.set_result(SimpleNamespace(status=code))
                self.assertEqual(nav.status,status);self.assertFalse(nav.active)
                self.assertEqual(nav.events[-1]['ros_status'],code)
                self.assertEqual(nav.command().linear.x,0.)

    def test_rejection_and_transport_exception_stop(self):
        nav=service();self.send(nav);nav.acceptance.set_result(SimpleNamespace(accepted=False))
        self.assertEqual(nav.status,'rejected')
        nav=service();self.send(nav);nav.acceptance.set_exception(RuntimeError('transport'))
        self.assertEqual(nav.status,'failed')

    def test_abort_preserves_server_diagnostic_without_claiming_success(self):
        nav=service();self.send(nav);goal,result,_=handle();nav.acceptance.set_result(goal)
        result.set_result(SimpleNamespace(status=GoalStatus.STATUS_ABORTED,
            result=SimpleNamespace(error_code=202,error_msg='Transform unavailable')))
        self.assertEqual(nav.status,'failed')
        self.assertIn('Transform unavailable',nav.detail)
        self.assertEqual(nav.events[-1]['error_code'],202)
        self.assertEqual(nav.command().linear.x,0.)

    def test_missing_valid_control_is_reported_even_without_nav2_error_text(self):
        from nav2_msgs.action import FollowPath

        nav=service();self.send(nav);goal,result,_=handle();nav.acceptance.set_result(goal)
        result.set_result(SimpleNamespace(status=GoalStatus.STATUS_ABORTED,
            result=SimpleNamespace(error_code=FollowPath.Result.NO_VALID_CONTROL,error_msg='')))
        self.assertEqual(nav.status,'failed')
        self.assertEqual(nav.events[-1]['failure_reason'],'no_valid_control')
        self.assertIn('comando de movimento válido',nav.detail)
        self.assertEqual(nav.command().linear.x,0.)

    def test_cancel_before_acceptance_cannot_be_revived_by_success(self):
        nav=service();self.send(nav);nav.cancel()
        goal,result,_=handle();nav.acceptance.set_result(goal)
        goal.cancel_goal_async.assert_called_once()
        self.assertEqual(nav.status,'canceling')
        result.set_result(SimpleNamespace(status=GoalStatus.STATUS_SUCCEEDED))
        self.assertEqual(nav.status,'canceled');self.assertEqual(nav.command().linear.x,0.)
        self.assertNotIn('succeeded',[e['status'] for e in nav.events])

    def test_cancel_after_acceptance_wins_over_simultaneous_success(self):
        nav=service();self.send(nav);goal,result,cancel=handle();nav.acceptance.set_result(goal)
        nav.cancel();cancel.set_result(SimpleNamespace(goals_canceling=[object()]))
        self.assertEqual(nav.status,'canceling');self.assertEqual(nav.command().linear.x,0.)
        result.set_result(SimpleNamespace(status=GoalStatus.STATUS_SUCCEEDED))
        self.assertEqual(nav.status,'canceled')

    def test_cancel_error_or_timeout_stays_blocked_and_late_result_is_ignored(self):
        for mode in ('exception','rejected','timeout'):
            with self.subTest(mode=mode):
                nav=service();self.send(nav);goal,result,cancel=handle();nav.acceptance.set_result(goal);nav.cancel()
                if mode=='exception':cancel.set_exception(RuntimeError('connection lost'))
                elif mode=='rejected':cancel.set_result(SimpleNamespace(goals_canceling=[]))
                else:nav.cancel_time-=6;nav.check_timeout()
                self.assertEqual(nav.status,'failed')
                self.assertTrue(nav.requires_stop)
                result.set_result(SimpleNamespace(status=GoalStatus.STATUS_SUCCEEDED))
                self.assertEqual(nav.status,'failed');self.assertEqual(nav.command().linear.x,0.)

    def test_repeated_cancel_does_not_postpone_deadline(self):
        nav=service();self.send(nav);goal,_,_=handle();nav.acceptance.set_result(goal)
        nav.cancel();nav.cancel_time-=6
        nav.cancel();nav.check_timeout()
        self.assertEqual(nav.status,'failed');self.assertTrue(nav.requires_stop)
        goal.cancel_goal_async.assert_called_once()

    def test_result_transport_failure_requests_stop_without_inventing_ros_status(self):
        for stage in ('request','future'):
            with self.subTest(stage=stage):
                nav=service();self.send(nav);goal,result,_=handle()
                if stage=='request':goal.get_result_async.side_effect=RuntimeError('transport')
                nav.acceptance.set_result(goal)
                if stage=='future':result.set_exception(RuntimeError('transport'))
                self.assertEqual(nav.status,'failed');self.assertTrue(nav.requires_stop)
                self.assertIsNone(nav.events[-1]['ros_status'])

    def test_uncertain_cancel_revokes_real_gateway_lease(self):
        from geometry_msgs.msg import Twist
        from nara_agent_node import NaraRosNode
        nav=service();node=nav.node;node.navigation=nav
        node.stop_robot=lambda:NaraRosNode.stop_robot(node)
        node.lease_pub=Mock();node.cmd_pub=Mock();node.motion_epoch=3
        node.manual_command=Twist();node.last_command_time=0.;node.mission_proposal=None
        node.guarded_command=lambda command:command
        self.send(nav);goal,result,cancel=handle();nav.acceptance.set_result(goal);nav.cancel()
        cancel.set_result(SimpleNamespace(goals_canceling=[]))
        NaraRosNode.safety_tick(node)
        self.assertTrue(node.stop_requested);self.assertEqual(node.motion_epoch,4)
        import json
        lease=json.loads(node.lease_pub.publish.call_args.args[0].data)
        self.assertFalse(lease['enabled']);self.assertEqual(node.cmd_pub.publish.call_args.args[0].linear.x,0.)

    def test_stop_epoch_and_previous_result_cannot_control_new_mission(self):
        nav=service();self.send(nav);goal,result,_=handle();nav.acceptance.set_result(goal)
        nav.node.motion_epoch+=1;nav.node.stop_requested=True
        result.set_result(SimpleNamespace(status=GoalStatus.STATUS_SUCCEEDED))
        self.assertEqual(nav.status,'canceled')
        nav.token+=1;nav.status='sending'
        nav._result(completed(SimpleNamespace(status=GoalStatus.STATUS_SUCCEEDED)),1,3)
        self.assertEqual(nav.status,'sending')

    def test_late_acceptance_after_timeout_is_canceled(self):
        nav=service();self.send(nav);nav.sent_time-=6;nav.check_timeout()
        self.assertEqual(nav.status,'failed')
        goal,result,_=handle();nav.acceptance.set_result(goal)
        goal.cancel_goal_async.assert_called_once()
        result.set_result(SimpleNamespace(status=GoalStatus.STATUS_SUCCEEDED))
        self.assertNotEqual(nav.status,'succeeded')

    def test_safety_vetoes_prevent_action_requests(self):
        for invalid in ('epoch','stop','scan','server','tf','occupied','unknown','reset'):
            with self.subTest(invalid=invalid):
                nav=service()
                if invalid=='epoch':nav.node.motion_epoch=4
                elif invalid=='stop':nav.node.stop_requested=True
                elif invalid=='scan':nav.node.last_scan_time-=2
                elif invalid=='server':nav.client.server_is_ready.return_value=False
                elif invalid=='tf':nav.node.mapping.tf.lookup_transform.side_effect=RuntimeError('no tf')
                elif invalid=='occupied':nav.grid[:]=100
                elif invalid=='unknown':nav.grid[:]=-1
                else:nav.node.reset_in_progress=True
                ok,_=nav.send_nav2_goal(2.,1.,0.,expected_epoch=3)
                self.assertFalse(ok);nav.client.send_goal_async.assert_not_called()

    def test_postdated_rtabmap_tf_interpolates_on_send_and_stage2_handoff_while_out_of_range_fails_closed(self):
        import rclpy.duration

        def make_tf(stamp, x=.02, y=.02, yaw=0.):
            return SimpleNamespace(
                header=SimpleNamespace(stamp=stamp.to_msg()),
                transform=SimpleNamespace(
                    translation=SimpleNamespace(x=x, y=y),
                    rotation=SimpleNamespace(x=0., y=0., z=float(np.sin(yaw / 2)), w=float(np.cos(yaw / 2)))))

        # 1. send() interpolates a -80 ms RTAB-Map postdated TF cleanly.
        nav = service()
        now = nav.node.get_clock().now()
        def postdated_80ms(target, source, when):
            stamp = when if when.nanoseconds else now + rclpy.duration.Duration(seconds=.08)
            return make_tf(stamp)
        nav.node.mapping.tf.lookup_transform.side_effect = postdated_80ms
        ok, detail = nav.send_nav2_goal(2., 1., 0., expected_epoch=3)
        self.assertTrue(ok, detail)
        self.assertEqual(nav.node.mapping.tf.lookup_transform.call_count, 2)

        # 2. send() fails closed for -300 ms postdated TF or +1.2 s stale TF.
        for offset_s in (.30, -1.2):
            with self.subTest(send_offset_s=offset_s):
                nav = service()
                now = nav.node.get_clock().now()
                nav.node.mapping.tf.lookup_transform.return_value = make_tf(
                    now + rclpy.duration.Duration(seconds=offset_s))
                ok, _ = nav.send_nav2_goal(2., 1., 0., expected_epoch=3)
                self.assertFalse(ok)
                nav.client.send_goal_async.assert_not_called()

        def ros_time(seconds, nanoseconds=0):
            return rclpy.time.Time.from_msg(
                rclpy.time.Time(seconds=seconds, nanoseconds=nanoseconds).to_msg())

        # 3. Stage-1 -> Stage-2 settling interpolates -150 ms postdated TF and records telemetry.
        nav = service()
        nav.follow_client = Mock()
        follow_acceptance = Future()
        nav.follow_client.send_goal_async.return_value = follow_acceptance
        nav.costmap_snapshot = Mock(return_value=(nav.grid, nav.meta))
        nav.node.mapping.generation = 1
        nav.node.current_linear_speed = 0.
        nav.node.current_angular_speed = 0.
        clock = [ros_time(20)]
        nav.node.get_clock = lambda: SimpleNamespace(now=lambda: clock[0])
        nav.node.mapping.tf.lookup_transform.side_effect = lambda t, s, when: make_tf(
            when if when.nanoseconds else clock[0] + rclpy.duration.Duration(seconds=.15))
        self.assertTrue(nav.send_handle_approach((0., 0., 0.), (.6, 0., 0.), expected_epoch=3)[0])
        alignment, result, _ = handle()
        nav.acceptance.set_result(alignment)
        result.set_result(SimpleNamespace(status=GoalStatus.STATUS_SUCCEEDED))
        self.assertEqual(nav.status, 'settling')
        clock[0] = ros_time(20, 100_000_000)
        nav.node.odom_received = time.monotonic() + .05
        with patch('nara_navigation.time.monotonic', return_value=nav.node.odom_received + .01):
            nav.check_timeout()
        nav.follow_client.send_goal_async.assert_called_once()
        aligned = nav.events[-1]
        self.assertEqual(aligned['event'], 'EVENT_HANDLE_ALIGNED')
        self.assertTrue(aligned['tf_interpolated'])
        self.assertEqual(aligned['tf_age_ms'], 0.)

        # 4. Stage-1 -> Stage-2 settling fails closed on -300 ms postdated, +600 ms stale, or pre-alignment TF.
        for case, delta_s, expected_reason in [
            ('too_future', .30, 'tf_stale_or_postdated'),
            ('too_stale', -.60, 'tf_stale_or_postdated'),
            ('before_alignment', -.08, 'tf_older_than_alignment'),
        ]:
            with self.subTest(settling_case=case):
                nav = service()
                nav.follow_client = Mock()
                nav.costmap_snapshot = Mock(return_value=(nav.grid, nav.meta))
                nav.node.mapping.generation = 1
                nav.node.current_linear_speed = 0.
                nav.node.current_angular_speed = 0.
                clock = [ros_time(20)]
                nav.node.get_clock = lambda: SimpleNamespace(now=lambda: clock[0])
                nav.node.mapping.tf.lookup_transform.return_value = make_tf(clock[0])
                self.assertTrue(nav.send_handle_approach((0., 0., 0.), (.6, 0., 0.), expected_epoch=3)[0])
                alignment, result, _ = handle()
                nav.acceptance.set_result(alignment)
                result.set_result(SimpleNamespace(status=GoalStatus.STATUS_SUCCEEDED))
                clock[0] = ros_time(20, 50_000_000)
                nav.node.mapping.tf.lookup_transform.return_value = make_tf(
                    clock[0] + rclpy.duration.Duration(seconds=delta_s))
                nav.node.odom_received = time.monotonic() + .05
                with patch('nara_navigation.time.monotonic', return_value=nav.node.odom_received + .01):
                    nav.check_timeout()
                self.assertEqual(nav.status, 'settling')
                nav.follow_client.send_goal_async.assert_not_called()
                with patch('nara_navigation.time.monotonic', return_value=nav.node.odom_received + 2.5):
                    nav.check_timeout()
                self.assertEqual(nav.status, 'failed')
                self.assertEqual(nav.events[-1]['failure_reason'], 'settling_timeout')
                self.assertEqual(nav.events[-1]['settling_last_reason'], expected_reason)

    def test_stage1_to_stage2_tolerance_coupling_accepts_legal_opposite_sign_arrival_and_rejects_excess(self):
        cases = [
            ('legal_opposite_sign', .02, .04, .07, False, 'sending', None),
            ('legal_but_swept_blocked', .02, .04, .07, True, 'failed', 'corridor_blocked'),
            ('excess_stage1_yaw', .02, .02, .12, False, 'failed', 'alignment_out_of_tolerance'),
            ('corridor_off_axis', .02, .065, 0., False, 'failed', 'corridor_off_axis'),
            ('combined_excess_heading_to_travel', .02, .055, .095, False, 'failed', 'corridor_off_axis'),
        ]
        for label, x, y, yaw, block_corridor, expected_status, expected_reason in cases:
            with self.subTest(case=label):
                nav = service()
                nav.follow_client = Mock()
                nav.follow_client.send_goal_async.return_value = Future()
                nav.costmap_snapshot = Mock(return_value=(nav.grid, nav.meta))
                nav.node.mapping.generation = 1
                nav.node.current_linear_speed = 0.
                nav.node.current_angular_speed = 0.
                nav.node.mapping.tf.lookup_transform.return_value.transform = SimpleNamespace(
                    translation=SimpleNamespace(x=x, y=y),
                    rotation=SimpleNamespace(x=0., y=0., z=float(np.sin(yaw / 2)), w=float(np.cos(yaw / 2))))
                self.assertTrue(nav.send_handle_approach((0., 0., 0.), (.6, 0., 0.), expected_epoch=3)[0])
                alignment, result, _ = handle()
                nav.acceptance.set_result(alignment)
                result.set_result(SimpleNamespace(status=GoalStatus.STATUS_SUCCEEDED))
                if block_corridor:
                    nav.grid[50, 64] = 100
                nav.node.odom_received = time.monotonic() + .05
                with patch('nara_navigation.time.monotonic', return_value=nav.node.odom_received + .01):
                    nav.check_timeout()
                self.assertEqual(nav.status, expected_status)
                if expected_status == 'sending':
                    nav.follow_client.send_goal_async.assert_called_once()
                    self.assertEqual(nav.events[-1]['event'], 'EVENT_HANDLE_ALIGNED')
                    self.assertGreater(abs(nav.events[-1]['heading_to_travel_err_rad']), .10)
                    self.assertLessEqual(abs(nav.events[-1]['travel_heading_err_rad']), .10)
                else:
                    nav.follow_client.send_goal_async.assert_not_called()
                    self.assertEqual(nav.events[-1]['failure_reason'], expected_reason)

    def test_stage2_aligned_feedback_tracks_fine_distance_and_final_heading_progress(self):
        import rclpy.duration
        nav = service()
        nav.follow_client = Mock()
        follow_acceptance = Future()
        nav.follow_client.send_goal_async.return_value = follow_acceptance
        nav.costmap_snapshot = Mock(return_value=(nav.grid, nav.meta))
        nav.node.mapping.generation = 1
        nav.node.current_linear_speed = 0.
        nav.node.current_angular_speed = 0.
        yaw_state = [0.]
        now = nav.node.get_clock().now()
        def dynamic_tf(target, source, when):
            stamp = when if when.nanoseconds else now + rclpy.duration.Duration(seconds=.08)
            return SimpleNamespace(
                header=SimpleNamespace(stamp=stamp.to_msg()),
                transform=SimpleNamespace(
                    translation=SimpleNamespace(x=.01, y=.01),
                    rotation=SimpleNamespace(x=0., y=0., z=float(np.sin(yaw_state[0] / 2)),
                                             w=float(np.cos(yaw_state[0] / 2)))))
        nav.node.mapping.tf.lookup_transform.side_effect = dynamic_tf
        self.assertTrue(nav.send_handle_approach((0., 0., 0.), (.6, 0., 0.), expected_epoch=3)[0])
        alignment, result, _ = handle()
        nav.acceptance.set_result(alignment)
        result.set_result(SimpleNamespace(status=GoalStatus.STATUS_SUCCEEDED))
        nav.node.odom_received = time.monotonic() + .05
        with patch('nara_navigation.time.monotonic', return_value=nav.node.odom_received + .01):
            nav.check_timeout()
        stage2_handle, _, _ = handle()
        follow_acceptance.set_result(stage2_handle)
        self.assertEqual(nav.status, 'navigating')

        def fb(dist):
            return SimpleNamespace(feedback=SimpleNamespace(distance_to_goal=dist))

        # 2 cm linear progress (< old 5 cm threshold) refreshes progress watchdog.
        nav._aligned_feedback(fb(.40), nav.token)
        nav.progress_time -= 31
        nav._aligned_feedback(fb(.38), nav.token)
        nav.check_timeout()
        self.assertEqual(nav.status, 'navigating')

        # Near-goal slow rotation (< 8 cm) refreshes progress watchdog via interpolated TF yaw.
        yaw_state[0] = .08
        nav._aligned_feedback(fb(.03), nav.token)
        self.assertAlmostEqual(nav.feedback['heading_error_rad'], .08, places=3)
        nav.progress_time -= 31
        yaw_state[0] = .05
        nav._aligned_feedback(fb(.03), nav.token)
        nav.check_timeout()
        self.assertEqual(nav.status, 'navigating')
        self.assertAlmostEqual(nav.feedback['heading_error_rad'], .05, places=3)

        # Genuine stall at constant distance + constant heading still cancels after 30 s.
        nav.progress_time -= 31
        nav._aligned_feedback(fb(.03), nav.token)
        nav.check_timeout()
        self.assertEqual(nav.status, 'canceling')
        self.assertEqual(nav.events[-1]['event'], 'EVENT_NAVIGATION_BLOCKED')

    def test_handle_staged_approach_bt_has_guarded_replanning_and_bounded_wait_recovery(self):
        tree_path = Path(__file__).resolve().parents[1] / 'src/smartwheelchair/config/handle_staged_approach.xml'
        parsed = ET.parse(tree_path)
        root = parsed.getroot()
        self.assertEqual(root.get('BTCPP_format'), '4')
        self.assertEqual(root.get('main_tree_to_execute'), 'HandleStagedApproach')
        recovery = parsed.find('./BehaviorTree/RecoveryNode')
        self.assertIsNotNone(recovery)
        self.assertEqual(recovery.get('number_of_retries'), '1')
        self.assertIsNotNone(recovery.find('./Sequence/WouldAControllerRecoveryHelp'))
        self.assertIsNotNone(recovery.find('./Sequence/Wait'))
        for forbidden in ('Spin', 'BackUp', 'ClearEntireCostmap'):
            self.assertIsNone(parsed.find(f'.//{forbidden}'))
        init_seq = recovery.find('./Sequence')
        self.assertEqual(init_seq.find('ComputePathThroughPoses').get('planner_id'), 'HandleExact')
        extract = init_seq.find('GetPoseFromPath')
        self.assertIsNotNone(extract)
        self.assertEqual(extract.get('index'), '-1')
        self.assertEqual(extract.get('pose'), '{final_goal}')
        pipeline = init_seq.find('PipelineSequence')
        self.assertIsNotNone(pipeline)
        fallback = pipeline.find('./RateController/Fallback')
        self.assertIsNotNone(fallback)
        self.assertEqual(fallback.find('GoalReached').get('goal'), '{final_goal}')
        replan = fallback.find('ReactiveSequence')
        self.assertIsNotNone(replan.find('RemovePassedGoals'))
        self.assertEqual(replan.find('ComputePathThroughPoses').get('planner_id'), 'HandleExact')
        follow = pipeline.find('FollowPath')
        self.assertEqual(follow.get('controller_id'), 'HandleApproach')
        self.assertEqual(follow.get('goal_checker_id'), 'handle_goal_checker')
        self.assertEqual(follow.get('progress_checker_id'), 'handle_progress_checker')

    def test_navigation_service_isolates_timeout_timer_and_map_callback_groups(self):
        node = Mock()
        node.robot_codename = 'alfa'
        with patch('nara_navigation.ActionClient'):
            nav = NavigationService(node)

        # Verify dedicated 10 Hz steady-clock check_timeout timer on nav_timer_callbacks.
        timeout_timers = [
            call for call in node.create_timer.call_args_list
            if len(call.args) >= 2 and call.args[1] == nav.check_timeout
        ]
        self.assertEqual(len(timeout_timers), 1)
        self.assertAlmostEqual(timeout_timers[0].args[0], 0.1)
        self.assertIs(timeout_timers[0].kwargs.get('callback_group'), nav.nav_timer_callbacks)
        self.assertIsNotNone(timeout_timers[0].kwargs.get('clock'))

        # Verify lifecycle timer is isolated from check_timeout and map callbacks.
        lifecycle_timers = [
            call for call in node.create_timer.call_args_list
            if len(call.args) >= 2 and call.args[1] == nav._check_lifecycle
        ]
        self.assertEqual(len(lifecycle_timers), 1)
        self.assertIs(lifecycle_timers[0].kwargs.get('callback_group'), nav.nav_lifecycle_callbacks)
        self.assertIsNot(nav.nav_timer_callbacks, nav.nav_map_callbacks)

        # Heavy map & costmap subscriptions share nav_map_callbacks; /cmd_vel/safe stays isolated from PNG work.
        sub_groups = {
            call.args[1]: call.kwargs.get('callback_group')
            for call in node.create_subscription.call_args_list
        }
        self.assertIs(sub_groups['/noblenara/alfa/map'], nav.nav_map_callbacks)
        self.assertIs(sub_groups['/noblenara/alfa/global_costmap/costmap_raw'], nav.nav_map_callbacks)
        self.assertIs(sub_groups['/noblenara/alfa/local_costmap/costmap_raw'], nav.nav_map_callbacks)
        self.assertIsNot(sub_groups['/noblenara/alfa/cmd_vel/safe'], nav.nav_map_callbacks)

        # check_timeout runs independently of safety_tick and still sets requires_stop on 5 s sending timeout.
        nav_unit = service()
        self.send(nav_unit)
        nav_unit.sent_time -= 6.0
        nav_unit.check_timeout()
        self.assertEqual(nav_unit.status, 'failed')
        self.assertTrue(nav_unit.requires_stop)

    def test_cached_snapshot_avoids_redundant_work_and_invalidates_immediately_on_changes(self):
        import json
        from nav_msgs.msg import OccupancyGrid

        nav = service()
        nav.node.robot_codename = 'alfa'
        nav.action_name = '/noblenara/alfa/navigate_to_pose'
        nav.requires_stop = False
        nav.version = 1
        nav._state_rev = 0
        nav._snapshot_cache = None
        nav._snapshot_cache_lock = threading.Lock()
        nav.node.mapping.tf.lookup_transform.return_value.transform = SimpleNamespace(
            translation=SimpleNamespace(x=1.0, y=-2.0),
            rotation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
        )

        # snapshot() must invoke client.server_is_ready() OUTSIDE nav.lock.
        lock_state_during_ready = []
        orig_ready = nav.client.server_is_ready
        def check_lock_not_held():
            # Acquire from a separate thread with blocking=False to prove nav.lock is NOT held by caller.
            other_acquired = []
            def probe():
                got = nav.lock.acquire(blocking=False)
                other_acquired.append(got)
                if got:
                    nav.lock.release()
            probe_t = threading.Thread(target=probe)
            probe_t.start()
            probe_t.join(1.0)
            lock_state_during_ready.append(other_acquired[0])
            return orig_ready()
        nav.client.server_is_ready = check_lock_not_held

        t0 = 1000.0
        with patch('nara_navigation.time.monotonic', return_value=t0):
            snap1, raw1 = nav.cached_snapshot(max_age_s=0.5, include_json_bytes=True)
        self.assertEqual(lock_state_during_ready, [True], 'server_is_ready() was called while holding nav.lock!')
        self.assertEqual(json.loads(raw1.decode('utf-8'))['status'], 'idle')
        self.assertEqual(nav.node.mapping.tf.lookup_transform.call_count, 1)

        # Repeated poll within max_age_s reuses cached bytes without TF/DDS calls or nav.lock acquisition!
        with nav.lock:
            with patch('nara_navigation.time.monotonic', return_value=t0 + 0.05):
                # Prove cache hit succeeds from another thread even while nav.lock is held!
                results = []
                def poll_from_other_thread():
                    results.append(nav.cached_snapshot(max_age_s=0.5, include_json_bytes=True))
                t = threading.Thread(target=poll_from_other_thread)
                t.start()
                t.join(1.0)
                self.assertFalse(t.is_alive(), 'cached_snapshot blocked on nav.lock during cache hit!')
                snap2, raw2 = results[0]
        self.assertIs(raw2, raw1)
        self.assertEqual(snap2['status'], snap1['status'])
        self.assertEqual(nav.node.mapping.tf.lookup_transform.call_count, 1)

        # Immediate invalidation on safety stop_requested flip (zero stale safety state!).
        nav.node.stop_requested = True
        with patch('nara_navigation.time.monotonic', return_value=t0 + 0.06):
            snap3, raw3 = nav.cached_snapshot(max_age_s=0.5, include_json_bytes=True)
        self.assertTrue(snap3['stop_latched'])
        self.assertIn('Parada ativa', snap3['detail'])
        self.assertIsNot(raw3, raw1)
        self.assertEqual(nav.node.mapping.tf.lookup_transform.call_count, 2)

        # Immediate invalidation when a new occupancy grid arrives via _map(), plus map_png_snapshot().
        grid_msg = OccupancyGrid()
        grid_msg.header.frame_id = nav.frame
        grid_msg.info.width = 4
        grid_msg.info.height = 4
        grid_msg.info.resolution = 0.05
        grid_msg.info.origin.orientation.w = 1.0
        grid_msg.data = [0, 0, 100, -1] * 4
        with patch('nara_navigation.time.monotonic', return_value=t0 + 0.07):
            nav._map(grid_msg)
            snap4, raw4 = nav.cached_snapshot(max_age_s=0.5, include_json_bytes=True)
        self.assertEqual(snap4['grid']['version'], 2)
        self.assertEqual(snap4['grid']['known_cells'], 12)
        self.assertIsNot(raw4, raw3)
        png_ver, png_bytes = nav.map_png_snapshot()
        self.assertEqual(png_ver, 2)
        self.assertTrue(png_bytes.startswith(b'\x89PNG'))

        # TTL expiration refreshes TF transform even without state change.
        with patch('nara_navigation.time.monotonic', return_value=t0 + 1.0):
            nav.cached_snapshot(max_age_s=0.5)
        self.assertEqual(nav.node.mapping.tf.lookup_transform.call_count, 4)
