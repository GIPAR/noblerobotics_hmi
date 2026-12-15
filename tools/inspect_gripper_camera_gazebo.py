"""Read-only live observability of a hypothetical study finger approach.

Uses fresh registered depth/TF and an observed handle record. The record can
come from a failed navigation: this is a geometry query, never arrival proof,
grasp permission, simulated person consent or a robot motion command.
"""
import json,os,sys,time,hashlib
from pathlib import Path
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.time import Time
from sensor_msgs.msg import Image,CameraInfo
from cv_bridge import CvBridge
from tf2_ros import Buffer,TransformListener

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'nara-sim/src/smartwheelchair/scripts')]
from nara_mapping import transform_matrix
from nara_arm_geometry import vertical_approach
from nara_gripper_clearance import inspect_pad_path


def run(observation,output):
    if os.getenv('ROS_DOMAIN_ID')!='216' or os.getenv('GZ_PARTITION')!='nara_table_navigation_validation':
        raise SystemExit('Only the isolated study sensor session is supported')
    observation=Path(observation);output=Path(output)
    if output.exists():raise ValueError('Preserve earlier evidence')
    observed=json.loads(observation.read_text());frame=observed['map_scene']['frame_id']
    handle=observed['handle']
    assert handle['source']=='visual_rgbd_foreground'
    assert not handle.get('opposing_surfaces_confirmed',False)
    rclpy.init();node=Node('inspect_gripper_camera_no_actuator',parameter_overrides=[Parameter('use_sim_time',value=True)])
    tf=Buffer();listener=TransformListener(tf,node);bridge=CvBridge();pending={};info={};report=None
    ns='/noblenara/alfa';base=ns[1:]+'/base_link'
    node.create_subscription(Image,ns+'/camera_link/depth_image',lambda msg:pending.update(message=msg,at=time.monotonic()),1)
    node.create_subscription(CameraInfo,ns+'/camera_link/camera_info',lambda msg:info.update(message=msg),1)
    deadline=time.monotonic()+12.
    try:
        while time.monotonic()<deadline:
            rclpy.spin_once(node,timeout_sec=.05)
            if not pending or not info or time.monotonic()-pending['at']>.5:continue
            msg=pending['message'];calibration=info['message']
            age=(node.get_clock().now().nanoseconds-Time.from_msg(msg.header.stamp).nanoseconds)*1e-9
            if not 0<=age<=.5:continue
            try:
                pose=tf.lookup_transform(frame,base,Time.from_msg(msg.header.stamp))
                sensor=tf.lookup_transform(base,msg.header.frame_id,Time.from_msg(msg.header.stamp))
            except Exception:continue
            matrix=transform_matrix(sensor)
            if 'optical' not in msg.header.frame_id:
                optical=np.eye(4);optical[:3,:3]=[[0,0,1],[-1,0,0],[0,-1,0]];matrix=matrix@optical
            depth=bridge.imgmsg_to_cv2(msg,'passthrough').astype(np.float32)
            if msg.encoding=='16UC1':depth*=.001
            elif msg.encoding!='32FC1':raise ValueError('Unsupported depth encoding')
            if (calibration.height,calibration.width)!=depth.shape:raise ValueError('Depth/calibration mismatch')
            k=np.asarray(calibration.k).reshape(3,3)
            target=(np.linalg.inv(transform_matrix(pose))@np.r_[handle['position'],1.])[:3]
            path=vertical_approach(target)
            result=inspect_pad_path(path,depth,k,matrix,
                clamps={'occupant_front_clamp':-.01,'occupant_back_clamp':.02}) if path else {'status':'unreachable'}
            assert not any(p.node_name==node.get_name() for p in node.get_publishers_info_by_topic(ns+'/cmd_vel'))
            output.parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(output.with_suffix('.npz'),depth=depth,k=k,optical_to_base=matrix,target=target,
                                stamp=msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9)
            report={'scope':__doc__,'observation_file':str(observation),'observation_sha256':hashlib.sha256(observation.read_bytes()).hexdigest(),
                'navigation_status':observed['navigation']['status'],'depth_age_s':age,
                'target_base_link':target.tolist(),'inspection':result,'no_actuator_publisher':True}
            output.write_text(json.dumps(report,indent=2));print(json.dumps(report,ensure_ascii=False));break
        if report is None:raise TimeoutError('No current calibrated camera packet/TF within12s')
    finally:node.destroy_node();rclpy.shutdown()


if __name__=='__main__':run(*sys.argv[1:3])
