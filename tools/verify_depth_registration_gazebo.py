"""Isolated camera calibration rig, not robot autonomy or simulator perception.

Known plane/camera geometry is TEST ORACLE ONLY. No chair, actuator, Nav2 or
operator session participates. Checks axial-depth + CameraInfo projection;
does NOT validate production timestamp synchronization or moving robot TF.
"""
import json,math,os,subprocess,sys,time,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import rclpy
from rclpy.node import Node
from cv_bridge import CvBridge
from sensor_msgs.msg import Image,CameraInfo
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'nara-sim/src/smartwheelchair/scripts'))
from nara_mapping import project_pixels


def world_file(path):
    def add(parent,tag,text=None,**attrs):
        child=ET.SubElement(parent,tag,attrs)
        if text is not None:child.text=str(text)
        return child
    sdf=ET.Element('sdf',version='1.9');world=add(sdf,'world',name='depth_projection_validation')
    physics=add(world,'physics',name='physics',type='ignored');add(physics,'max_step_size','.001');add(physics,'real_time_factor','1')
    add(world,'plugin',filename='gz-sim-physics-system',name='gz::sim::systems::Physics')
    sensors=add(world,'plugin',filename='gz-sim-sensors-system',name='gz::sim::systems::Sensors');add(sensors,'render_engine','ogre2')
    add(world,'plugin',filename='gz-sim-scene-broadcaster-system',name='gz::sim::systems::SceneBroadcaster')
    wall=add(world,'model',name='test_oracle_plane');add(wall,'static','true');add(wall,'pose','3 0 1.6 0 0 0');link=add(wall,'link',name='board')
    visual=add(link,'visual',name='board');geo=add(visual,'geometry');add(add(geo,'box'),'size','.05 80 40')
    material=add(visual,'material');add(material,'ambient','.6 .6 .6 1');add(material,'diffuse','.6 .6 .6 1')
    for index,yaw in enumerate((-.5,0.,.5)):
        m=add(world,'model',name=f'test_camera_{index}');add(m,'static','true');add(m,'pose',f'0 0 1.6 0 0 {yaw}')
        link=add(m,'link',name='sensor');s=add(link,'sensor',name='rgbd',type='rgbd_camera')
        add(s,'always_on','true');add(s,'update_rate','4');add(s,'topic',f'/calib/camera_{index}')
        add(s,'gz_frame_id',f'calib/camera_{index}_optical');c=add(s,'camera')
        add(c,'horizontal_fov','1.91986');im=add(c,'image');add(im,'width','640');add(im,'height','480');add(im,'format','R8G8B8')
        clip=add(c,'clip');add(clip,'near','.1');add(clip,'far','20')
    ET.indent(sdf);ET.ElementTree(sdf).write(path,encoding='utf-8',xml_declaration=True)


def run(folder):
    if os.getenv('ROS_DOMAIN_ID')!='216' or os.getenv('GZ_PARTITION')!='nara_depth_projection_validation':
        raise SystemExit('Dedicated isolated calibration partition/domain required')
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    if (folder/'result.json').exists():raise ValueError('Preserve previous calibration result')
    world=folder/'calibration.sdf';world_file(world)
    rclpy.init();node=Node('depth_projection_test_oracle');bridge=CvBridge();samples={};infos={};processes=[];streams=[]
    def depth_cb(index,msg):samples[index]=msg
    def info_cb(index,msg):infos[index]=msg
    for i in range(3):
        node.create_subscription(Image,f'/calib/camera_{i}/depth_image',lambda m,index=i:depth_cb(index,m),1)
        node.create_subscription(CameraInfo,f'/calib/camera_{i}/camera_info',lambda m,index=i:info_cb(index,m),1)
    def start(args,name):
        f=(folder/name).open('w');streams.append(f);p=subprocess.Popen(args,stdout=f,stderr=subprocess.STDOUT,start_new_session=True);processes.append(p)
    try:
        start(['gz','sim','-s','-r','--headless-rendering',str(world)],'gazebo.log')
        topics=[]
        for i in range(3):
            topics.extend([f'/calib/camera_{i}/depth_image@sensor_msgs/msg/Image[gz.msgs.Image',f'/calib/camera_{i}/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo'])
        start(['ros2','run','ros_gz_bridge','parameter_bridge',*topics],'bridge.log')
        deadline=time.monotonic()+45.
        while time.monotonic()<deadline and (len(samples)<3 or len(infos)<3):rclpy.spin_once(node,timeout_sec=.1)
        if len(samples)<3 or len(infos)<3:raise TimeoutError('All three calibrated camera packets were not received')
        report={'scope':__doc__,'passed':True,'cameras':[]}
        for i,yaw in enumerate((-.5,0.,.5)):
            msg=samples[i];depth=bridge.imgmsg_to_cv2(msg,'passthrough').astype(np.float32)
            assert msg.encoding=='32FC1'
            k=np.asarray(infos[i].k).reshape(3,3)
            c,s=math.cos(yaw),math.sin(yaw)
            rotation=np.array([[c,-s,0],[s,c,0],[0,0,1.]])@np.array([[0,0,1.],[-1.,0,0],[0,-1.,0]])
            transform=np.eye(4);transform[:3,:3]=rotation;transform[:3,3]=[0,0,1.6]
            v,u=np.mgrid[48:432:3,64:576:3];z=depth[v,u];valid=np.isfinite(z)&(z>.3)&(z<19.9)
            cloud=project_pixels(u[valid],v[valid],z[valid],k,transform)
            error=np.abs(cloud[:,0]-2.975);_,_,axes=np.linalg.svd(cloud-cloud.mean(0),full_matrices=False)
            angle=math.acos(float(np.clip(abs(axes[-1,0]),0,1)))
            case={'yaw_rad':yaw,'pixels':len(cloud),'median_plane_error_m':float(np.median(error)),
                  'p95_plane_error_m':float(np.percentile(error,95)),'normal_error_rad':angle,
                  'encoding':msg.encoding,'k':k.tolist()}
            case['passed']=case['p95_plane_error_m']<.015 and angle<.01
            report['passed'] &= case['passed'];report['cameras'].append(case)
            np.savez_compressed(folder/f'camera-{i}.npz',depth=depth,k=k,transform=transform)
        (folder/'result.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,ensure_ascii=False))
        assert report['passed'],'Depth/CameraInfo projection does not match the test plane'
    finally:
        import signal
        for p in processes:
            if p.poll() is None:os.killpg(p.pid,signal.SIGTERM)
        for p in processes:
            try:p.wait(timeout=5)
            except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
        for f in streams:f.close()
        node.destroy_node();rclpy.shutdown()


if __name__=='__main__':run(sys.argv[1])
