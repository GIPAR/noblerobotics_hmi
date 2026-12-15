#!/usr/bin/env python3
"""Session origin for simulated wheel odometry; sole odom->base TF publisher.

A Gazebo pose change does not reset wheel-integrated odometry. This relay changes
the coordinate origin coherently while retaining the physics and sensor scene.
"""
import copy
import math
import threading
import time

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_srvs.srv import Trigger
from tf2_ros import TransformBroadcaster


def relative_pose(x, y, yaw, origin):
    ox, oy, angle = origin
    c, s = math.cos(angle), math.sin(angle)
    return c*(x-ox)+s*(y-oy), -s*(x-ox)+c*(y-oy), math.atan2(math.sin(yaw-angle), math.cos(yaw-angle))


class SessionOdometry(Node):
    def __init__(self):
        super().__init__('session_odometry')
        self.lock = threading.RLock()
        self.origin = (0., 0., 0.)
        self.last_pose = None
        self.last_received = 0.
        self.last_stamp_ns = None
        self.last_reset_received = None
        self.last_reset_stamp_ns = None
        self.publisher = self.create_publisher(Odometry, 'odom', 10)
        self.tf = TransformBroadcaster(self)
        self.create_subscription(Odometry, 'odom_raw', self.update, qos_profile_sensor_data)
        self.create_service(Trigger, 'reset_session_odometry', self.reset)

    def reset(self, request, response):
        with self.lock:
            now = time.monotonic()
            if self.last_pose is None or now - self.last_received > .5:
                response.success=False;response.message='Odometria de rodas indisponível'
            elif (self.last_reset_received is not None
                  and self.last_received <= self.last_reset_received
                  and (self.last_stamp_ns is None or self.last_stamp_ns == self.last_reset_stamp_ns)):
                response.success=False;response.message='Aguardando nova amostra de odometria após o reinício anterior'
            else:
                self.origin=self.last_pose
                self.last_reset_received=self.last_received
                self.last_reset_stamp_ns=self.last_stamp_ns
                response.success=True;response.message='Origem da sessão reiniciada'
        return response

    def update(self, source):
        frame_id = getattr(getattr(source, 'header', None), 'frame_id', '').lstrip('/')
        child_frame_id = getattr(source, 'child_frame_id', '').lstrip('/')
        if not frame_id or not child_frame_id or frame_id == child_frame_id:
            return
        stamp = getattr(getattr(source, 'header', None), 'stamp', None)
        stamp_ns = None
        if stamp is not None:
            sec = getattr(stamp, 'sec', 0)
            nanosec = getattr(stamp, 'nanosec', 0)
            if (isinstance(sec, bool) or isinstance(nanosec, bool)
                    or not isinstance(sec, int) or not isinstance(nanosec, int)
                    or sec < 0 or not 0 <= nanosec < 1_000_000_000):
                return
            stamp_ns = sec * 1_000_000_000 + nanosec
        p, q = source.pose.pose.position, source.pose.pose.orientation
        if not all(math.isfinite(v) for v in (p.x, p.y, p.z, q.x, q.y, q.z, q.w)):
            return
        q_norm = math.sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w)
        if not math.isfinite(q_norm) or abs(q_norm - 1.0) > 0.02:
            return
        lin = source.twist.twist.linear
        ang = source.twist.twist.angular
        if not all(math.isfinite(v) for v in (lin.x, lin.y, lin.z, ang.x, ang.y, ang.z)):
            return
        pose_cov = np.asarray(source.pose.covariance, dtype=float)
        twist_cov = np.asarray(source.twist.covariance, dtype=float)
        if pose_cov.size != 36 or twist_cov.size != 36 or not (np.isfinite(pose_cov).all() and np.isfinite(twist_cov).all()):
            return
        yaw = math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
        if not math.isfinite(yaw):
            return
        with self.lock:
            if stamp_ns is not None and stamp_ns > 0:
                prev_stamp = getattr(self, 'last_stamp_ns', None)
                if prev_stamp is not None and stamp_ns <= prev_stamp:
                    return
                self.last_stamp_ns = stamp_ns
            self.last_pose=(p.x,p.y,yaw);self.last_received=time.monotonic()
            x,y,heading=relative_pose(p.x,p.y,yaw,self.origin)
            message=copy.deepcopy(source)
            message.pose.pose.position.x=x;message.pose.pose.position.y=y
            message.pose.pose.orientation.x=0.;message.pose.pose.orientation.y=0.
            message.pose.pose.orientation.z=math.sin(heading/2)
            message.pose.pose.orientation.w=math.cos(heading/2)
            # Pose covariance lives in the parent frame; twist remains in base.
            c,s=math.cos(self.origin[2]),math.sin(self.origin[2])
            rotation=np.eye(6);rotation[:2,:2]=[[c,s],[-s,c]]
            covariance=pose_cov.reshape(6,6)
            message.pose.covariance=(rotation@covariance@rotation.T).ravel().tolist()
            self.publisher.publish(message)
            transform=TransformStamped();transform.header=message.header
            transform.child_frame_id=message.child_frame_id
            transform.transform.translation.x=x;transform.transform.translation.y=y
            transform.transform.translation.z=message.pose.pose.position.z
            transform.transform.rotation=message.pose.pose.orientation
            self.tf.sendTransform(transform)


def main():
    rclpy.init();node=SessionOdometry()
    try:rclpy.spin(node)
    finally:node.destroy_node();rclpy.shutdown()


if __name__ == '__main__':main()
