"""Independent final writer. Stale lease, stale safe command or scans => zero."""
from pathlib import Path
import sys, time, math, json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'nara-sim/src/smartwheelchair/scripts'))
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from rclpy.clock import Clock, ClockType
from geometry_msgs.msg import Twist
from std_msgs.msg import String
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformListener
from nara_safety import swept_collision, FOOTPRINT
from nara_mapping import project_pixels


def transform_xy(tf,points):
    q=tf.transform.rotation;p=tf.transform.translation
    yaw=math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))
    c,s=math.cos(yaw),math.sin(yaw)
    return points@np.array([[c,s],[-s,c]])+np.array([p.x,p.y])


class SafetyNavigationBridge(Node):
    def __init__(self,robot='alfa'):
        super().__init__('nara_safety_bridge')
        self.ns=f'/noblenara/{robot}';self.base=self.ns[1:]+'/robot_footprint'
        self.tf=Buffer();self.listener=TransformListener(self.tf,self)
        self.estop=True;self.latch_reason='estop';self.lease=0.;self.safe_time=0.;self.command=Twist();self.epoch=-1;self.revoked_epoch=-1
        self.watchdog_paused=False;self.healthy_since=None
        self.scans={'front':0.,'rear':0.};self.points={'front':[],'rear':[]}
        self.final=self.create_publisher(Twist,self.ns+'/cmd_vel',1)
        self.status=self.create_publisher(String,self.ns+'/safety/status',1)
        self.create_subscription(Twist,self.ns+'/cmd_vel/safe',self.on_safe,1)
        self.create_subscription(String,self.ns+'/safety/lease',self.on_lease,1)
        for side,topic in [('front','scan'),('rear','scan_rear')]:
            self.create_subscription(LaserScan,self.ns+'/'+topic,lambda msg,s=side:self.on_scan(msg,s),1)
        self.create_timer(1/30,self.tick,clock=Clock(clock_type=ClockType.STEADY_TIME))
    def on_safe(self,msg):
        if not all(math.isfinite(x) for x in (msg.linear.x,msg.angular.z)):return
        self.command=msg;self.safe_time=time.monotonic()
    def on_lease(self,msg):
        try:data=json.loads(msg.data);epoch=int(data['epoch']);enabled=data['enabled'] is True
        except (ValueError,KeyError,TypeError):return
        if epoch<self.epoch:return
        self.epoch=epoch
        if not enabled:
            self.latch_reason='estop'
            self.watchdog_paused=False;self.healthy_since=None
            self.estop=True;self.revoked_epoch=max(self.revoked_epoch,epoch)
            self.command=Twist();self.safe_time=0.;self.final.publish(Twist())
        elif epoch>self.revoked_epoch and self.estop:
            self.estop=False;self.safe_time=0.
        self.lease=time.monotonic()
    def on_scan(self,msg,side):
        try:
            tf=self.tf.lookup_transform(self.base,msg.header.frame_id,Time())
            ranges=np.asarray(msg.ranges)
            usable=((np.isfinite(ranges)&(ranges>=msg.range_min)&(ranges<=msg.range_max))|np.isposinf(ranges))
            if not len(ranges) or usable.mean()<.8:return
            valid=np.isfinite(ranges)&(ranges>=msg.range_min)&(ranges<min(6,msg.range_max))
            angle=msg.angle_min+np.arange(len(ranges))*msg.angle_increment
            points=transform_xy(tf,np.column_stack((ranges[valid]*np.cos(angle[valid]),ranges[valid]*np.sin(angle[valid]))))
            xmin,xmax,ymin,ymax=FOOTPRINT
            own=(points[:,0]>=xmin)&(points[:,0]<=xmax)&(points[:,1]>=ymin)&(points[:,1]<=ymax)
            self.points[side]=points[~own].tolist();self.scans[side]=time.monotonic()
        except Exception:pass
    def tick(self):
        now=time.monotonic();cmd=self.command
        required=('front','rear') if cmd.linear.x<0 or cmd.angular.z else ('front',)
        reason='ready'
        if self.estop:reason=getattr(self,'latch_reason','estop')
        elif now-self.lease>.3:
            # A transport outage pauses the still-authorized mission. Explicit
            # stop/restart revokes its epoch through on_lease(enabled=False).
            reason='gateway_watchdog';self.watchdog_paused=True;self.healthy_since=None
            self.command=Twist();self.safe_time=0.
        elif now-self.safe_time>.25:reason='command_watchdog'
        elif any(now-self.scans[k]>.5 for k in required):reason='sensor_watchdog'
        elif abs(cmd.linear.x)>.36 or abs(cmd.angular.z)>.51:reason='velocity_limit'
        elif swept_collision(self.points['front']+self.points['rear'],cmd.linear.x,cmd.angular.z):reason='collision'
        if getattr(self,'watchdog_paused',False) and reason!='gateway_watchdog':
            if reason!='ready' or any(now-self.scans[k]>.5 for k in ('front','rear')):
                self.healthy_since=None
                if reason=='ready':reason='sensor_watchdog'
            else:
                if self.healthy_since is None:self.healthy_since=now
                if now-self.healthy_since<.5:reason='recovering_link'
                else:self.watchdog_paused=False;self.healthy_since=None
        self.final.publish(cmd if reason=='ready' else Twist())
        self.status.publish(String(data=reason))

if __name__=='__main__':
    rclpy.init();node=SafetyNavigationBridge(sys.argv[1] if len(sys.argv)>1 else 'alfa')
    try:rclpy.spin(node)
    finally:node.final.publish(Twist());node.destroy_node();rclpy.shutdown()
