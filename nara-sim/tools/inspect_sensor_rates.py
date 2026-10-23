#!/usr/bin/env python3
"""Diagnóstico curto de frequência e cabeçalhos dos canais RGB-D."""
import json
import os
import time
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data, QoSProfile
from sensor_msgs.msg import Image, CameraInfo
rclpy.init()
node=Node('nara_sensor_rate_check')
counts={'image':0,'depth_image':0,'camera_info':0};headers={}
def callback(key):
    def receive(message):
        counts[key]+=1
        headers[key]={'stamp':message.header.stamp.sec+message.header.stamp.nanosec/1e9,
                      'frame':message.header.frame_id}
    return receive
qos=QoSProfile(depth=5) if os.getenv('NARA_RGBD_RELIABLE','1')=='1' else qos_profile_sensor_data
subscriptions=[node.create_subscription(CameraInfo if key=='camera_info' else Image,
               '/noblenara/alfa/camera_link/'+key,callback(key),qos) for key in counts]
started=time.monotonic()
while time.monotonic()-started<7:
    rclpy.spin_once(node,timeout_sec=.05)
print(json.dumps({'counts_7s':counts,'headers':headers}))
node.destroy_node();rclpy.shutdown()
