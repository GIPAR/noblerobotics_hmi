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
        self.publisher = self.create_publisher(Odometry, 'odom', 10)
        self.tf = TransformBroadcaster(self)
        self.create_subscription(Odometry, 'odom_raw', self.update, qos_profile_sensor_data)
        self.create_service(Trigger, 'reset_session_odometry', self.reset)

    def reset(self, request, response):
        with self.lock:
            if self.last_pose is None or time.monotonic()-self.last_received > .5:
                response.success=False;response.message='Odometria de rodas indisponível'
            else:
                self.origin=self.last_pose
                response.success=True;response.message='Origem da sessão reiniciada'
        return response

    def update(self, source):
        p, q = source.pose.pose.position, source.pose.pose.orientation
        yaw = math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
        if not all(math.isfinite(v) for v in (p.x,p.y,yaw)):
            return
        with self.lock:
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
            covariance=np.array(source.pose.covariance).reshape(6,6)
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
