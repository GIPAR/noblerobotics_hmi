"""Real ROS 2 Action transport against a TEST server, not a Nav2 planner.

Run inside the offline Jazzy test container: no connection to robot actuators.
This checks the production ActionClient/futures/cancel protocol end to end.
"""
import sys
import copy
import math
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import rclpy
from rclpy.action import ActionServer,CancelResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.context import Context
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from nav2_msgs.action import NavigateToPose,NavigateThroughPoses,ComputePathToPose
from nav2_msgs.msg import Costmap
from lifecycle_msgs.srv import GetState

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/smartwheelchair/scripts'))
from nara_navigation import NavigationService


class ActionTransportTests(unittest.TestCase):
    def setUp(self):
        self.context=Context();rclpy.init(context=self.context)
        self.node=Node('phase2_client',context=self.context)
        self.server_node=Node('phase2_test_server',context=self.context)
        self.node.lock=threading.RLock();self.node.motion_epoch=1;self.node.stop_requested=False
        self.node.robot_codename='phase2_test'
        self.node.mapping=SimpleNamespace(tf=Mock())
        self.node.mapping.tf.lookup_transform.side_effect=lambda *args:SimpleNamespace(
            header=SimpleNamespace(stamp=self.node.get_clock().now().to_msg()))
        self.finish=threading.Event();self.mode='succeed';self.received=[]
        self.server=ActionServer(self.server_node,NavigateToPose,'/noblenara/phase2_test/navigate_to_pose',
                                 execute_callback=self.execute,cancel_callback=lambda _:CancelResponse.ACCEPT,
                                 callback_group=ReentrantCallbackGroup())
        self.route_received=[]
        self.route_server=ActionServer(self.server_node,NavigateThroughPoses,'/noblenara/phase2_test/navigate_through_poses',
            execute_callback=self.execute_route,cancel_callback=lambda _:CancelResponse.ACCEPT,
            callback_group=ReentrantCallbackGroup())
        self.path_mode='succeed';self.path_canceled=threading.Event()
        self.path_planner_ids=[]
        self.path_server=ActionServer(self.server_node,ComputePathToPose,'/noblenara/phase2_test/compute_path_to_pose',
            execute_callback=self.execute_path,cancel_callback=lambda _:CancelResponse.ACCEPT,
            callback_group=ReentrantCallbackGroup())
        self.lifecycle=self.server_node.create_service(GetState,'/noblenara/phase2_test/bt_navigator/get_state',
            lambda request,response:self.lifecycle_reply(response))
        self.nav=NavigationService(self.node)
        self.nav.grid=np.zeros((100,100),np.int8);self.nav.meta={'origin':[-5.,-5.],'resolution':.1}
        self.executor=MultiThreadedExecutor(num_threads=4,context=self.context)
        self.executor.add_node(self.node);self.executor.add_node(self.server_node)
        self.thread=threading.Thread(target=self.executor.spin,daemon=True);self.thread.start()
        self.await_condition(lambda:self.nav.client.server_is_ready() and self.nav.route_client.server_is_ready() and self.nav.planner.server_is_ready() and self.nav.navigator_active)

    def execute_route(self,handle):
        self.route_received.append(handle.request.poses)
        deadline=time.monotonic()+5.
        while not self.finish.wait(.01) and not handle.is_cancel_requested and time.monotonic()<deadline:
            feedback=NavigateThroughPoses.Feedback();feedback.distance_remaining=1.
            feedback.number_of_poses_remaining=2;handle.publish_feedback(feedback)
        if handle.is_cancel_requested:handle.canceled()
        elif self.mode=='abort':handle.abort()
        else:handle.succeed()
        return NavigateThroughPoses.Result()

    def execute_path(self,handle):
        result=ComputePathToPose.Result()
        self.path_planner_ids.append(handle.request.planner_id)
        if handle.request.planner_id not in {'GridBased', 'HandleExact'}:
            result.error_code=result.INVALID_PLANNER;handle.abort();return result
        if self.path_mode=='wait':
            end=time.monotonic()+3
            while not handle.is_cancel_requested and time.monotonic()<end:time.sleep(.01)
            if handle.is_cancel_requested:
                handle.canceled();self.path_canceled.set();return result
        if self.path_mode=='abort':
            result.error_code=result.NO_VALID_PATH;handle.abort();return result
        result.path.header.frame_id='wrong-map' if self.path_mode=='wrong-frame' else self.nav.frame
        start=copy.deepcopy(handle.request.goal);start.pose.position.x=0.;start.pose.position.y=0.
        result.path.poses=[start,copy.deepcopy(handle.request.goal)]
        if self.path_mode == 'nearby':
            result.path.poses[-1].pose.position.y += .112
        if self.path_mode == 'wrong-heading':
            result.path.poses[-1].pose.orientation.z = .08
            result.path.poses[-1].pose.orientation.w = math.sqrt(1 - .08**2)
        handle.succeed();return result

    def lifecycle_reply(self,response):
        response.current_state.id=3;return response

    def execute(self,goal_handle):
        self.received.append(goal_handle.request.pose)
        deadline=time.monotonic()+5.
        while not self.finish.wait(.01) and not goal_handle.is_cancel_requested and time.monotonic()<deadline:
            feedback=NavigateToPose.Feedback();feedback.distance_remaining=1.
            goal_handle.publish_feedback(feedback)
        if goal_handle.is_cancel_requested:goal_handle.canceled()
        elif self.mode=='abort':goal_handle.abort()
        else:goal_handle.succeed()
        return NavigateToPose.Result()

    def await_condition(self,predicate):
        deadline=time.monotonic()+6.
        while time.monotonic()<deadline:
            if predicate():return
            time.sleep(.01)
        self.fail('ROS Action/lifecycle did not reach expected state within 6 s')

    def test_real_action_success_abort_and_cancellation(self):
        for mode,expected in [('succeed','succeeded'),('abort','failed'),('cancel','canceled')]:
            with self.subTest(mode=mode):
                self.mode=mode;self.finish.clear();self.node.last_scan_time=time.monotonic()
                ok,reason=self.nav.send_nav2_goal(2.,1.,.25,expected_epoch=1)
                self.assertTrue(ok,reason)
                self.await_condition(lambda:self.nav.status=='navigating' and bool(self.nav.feedback))
                self.assertEqual(self.received[-1].header.frame_id,self.nav.frame)
                self.assertEqual(self.received[-1].pose.position.x,2.)
                if mode=='cancel':self.nav.cancel()
                else:self.finish.set()
                self.await_condition(lambda:not self.nav.active)
                self.assertEqual(self.nav.status,expected)
                self.assertEqual(self.nav.command().linear.x,0.)

    def test_real_through_poses_success_abort_and_cancellation_share_one_transaction(self):
        for mode,expected in [('succeed','succeeded'),('abort','failed'),('cancel','canceled')]:
            with self.subTest(mode=mode):
                self.mode=mode;self.finish.clear();self.node.last_scan_time=time.monotonic()
                ok,reason=self.nav.send_nav2_route([(0.,-2.,1.2),(0.,-1.4,1.2)],expected_epoch=1)
                self.assertTrue(ok,reason)
                self.await_condition(lambda:self.nav.status=='navigating' and bool(self.nav.feedback))
                self.assertEqual(len(self.route_received[-1]),2)
                self.assertEqual(self.route_received[-1][-1].header.frame_id,self.nav.frame)
                self.assertEqual(self.received,[])
                if mode=='cancel':self.nav.cancel()
                else:self.finish.set()
                self.await_condition(lambda:not self.nav.active)
                self.assertEqual(self.nav.status,expected)
                self.assertEqual(self.nav.command().linear.x,0.)

    def test_planner_queries_are_read_only_and_validate_ros_results(self):
        for mode in ('succeed','abort','wrong-frame'):
            self.path_mode=mode
            cost,reason=self.nav.path_cost(2.,1.,0.,expected_epoch=1)
            self.assertEqual(self.path_planner_ids[-1], 'GridBased')
            if mode=='succeed':self.assertAlmostEqual(cost,5**.5)
            else:self.assertIsNone(cost,reason)
            self.assertEqual(self.received,[])
            self.assertFalse(self.nav.active)

    def test_stop_cancels_planner_query_without_navigation_dispatch(self):
        self.path_mode='wait'
        timer=threading.Timer(.15,lambda:setattr(self.node,'stop_requested',True));timer.start()
        try:cost,_=self.nav.path_cost(2.,1.,0.,expected_epoch=1)
        finally:timer.join()
        self.assertIsNone(cost);self.await_condition(self.path_canceled.is_set)
        self.assertEqual(self.received,[])

    def test_nav2_costmap_subscription_keeps_unknown_and_lethal_distinct(self):
        publisher=self.server_node.create_publisher(Costmap,'/noblenara/phase2_test/global_costmap/costmap_raw',1)
        self.await_condition(lambda:publisher.get_subscription_count() == 1)
        message=Costmap();message.header.frame_id=self.nav.frame
        message.metadata.size_x=4;message.metadata.size_y=1;message.metadata.resolution=.05
        message.metadata.origin.orientation.w=1.
        message.data=[0,253,254,255]
        publisher.publish(message)
        self.await_condition(lambda:self.nav.costmap_snapshot() is not None)
        grid,meta=self.nav.costmap_snapshot()
        self.assertEqual(grid.tolist(),[[0,0,100,-1]])
        self.assertAlmostEqual(meta['resolution'],.05)
        self.nav.clear_session()
        self.assertIsNone(self.nav.costmap_snapshot())

    def test_handle_route_requires_the_planned_endpoint_to_fit_the_arrival_envelope(self):
        for mode in ('succeed', 'nearby', 'wrong-heading'):
            with self.subTest(mode=mode):
                self.path_mode = mode
                cost, reason = self.nav.path_cost(2., 1., 0., expected_epoch=1,
                                                  arrival_tolerance=(.02, .02))
                self.assertEqual(self.path_planner_ids[-1], 'HandleExact')
                self.assertEqual(cost is not None, mode == 'succeed', reason)
                self.assertEqual(self.received, [])

    def test_handle_staging_route_rejects_an_intermediate_obstacle_in_the_local_costmap(self):
        publisher = self.server_node.create_publisher(
            Costmap, '/noblenara/phase2_test/local_costmap/costmap_raw', 1)
        self.await_condition(lambda: publisher.get_subscription_count() == 1)
        self.node.mapping.tf.lookup_transform.side_effect = None
        self.node.mapping.tf.lookup_transform.return_value = SimpleNamespace(
            header=SimpleNamespace(stamp=self.node.get_clock().now().to_msg()),
            transform=SimpleNamespace(translation=SimpleNamespace(x=0., y=0.),
                                      rotation=SimpleNamespace(x=0., y=0., z=0., w=1.)))
        message = Costmap()
        message.header.frame_id = 'noblenara/phase2_test/odom'
        info = message.metadata
        info.size_x = info.size_y = 100
        info.resolution = .1
        info.origin.orientation.w = 1.
        info.origin.position.x = info.origin.position.y = -5.
        grid = np.zeros((100, 100), np.uint8)
        # The start and end footprints are free. The cell is on the right
        # side of the swept body, away from the planner's centre line.
        grid[47, 65] = 254
        message.data = grid.ravel().tolist()
        publisher.publish(message)
        self.await_condition(lambda: self.nav.local_costmap_snapshot() is not None)
        checked = dict(expected_epoch=1, arrival_tolerance=(.02, .02), require_local_clearance=True)
        cost, reason = self.nav.path_cost(2., 0., 0., **checked)
        self.assertIsNone(cost, reason)
        self.assertIn('grade local', reason)
        self.assertEqual(self.received, [])
        grid[47, 65] = 0
        message.data = grid.ravel().tolist()
        publisher.publish(message)
        self.await_condition(lambda: not np.any(self.nav.local_costmap_snapshot()[0]))
        self.assertAlmostEqual(self.nav.path_cost(2., 0., 0., **checked)[0], 2.)

        def postdated_transform(target, source, when):
            self.assertEqual((target, source), ('noblenara/phase2_test/odom', self.nav.frame))
            stamp = when if when.nanoseconds else self.node.get_clock().now() + rclpy.duration.Duration(seconds=.1)
            tf = copy.deepcopy(self.node.mapping.tf.lookup_transform.return_value)
            tf.header.stamp = stamp.to_msg()
            return tf

        self.node.mapping.tf.lookup_transform.side_effect = postdated_transform
        cost, reason = self.nav.path_cost(2., 0., 0., **checked)
        self.assertIsNotNone(cost, reason)
        self.assertAlmostEqual(cost, 2.)

    def tearDown(self):
        self.finish.set();self.executor.shutdown(timeout_sec=2.)
        self.thread.join(timeout=2.)
        self.server.destroy();self.route_server.destroy();self.path_server.destroy();self.node.destroy_node();self.server_node.destroy_node()
        self.context.shutdown()
