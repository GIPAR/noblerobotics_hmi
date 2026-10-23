import json,time
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
rclpy.init();node=Node('nara_lease_audit');events=[]
node.create_subscription(String,'/noblenara/alfa/safety/lease',lambda m:events.append((time.monotonic(),json.loads(m.data))),10)
start=time.monotonic()
while time.monotonic()-start<15:rclpy.spin_once(node,timeout_sec=.03)
print('publishers',[(p.node_name,p.node_namespace) for p in node.get_publishers_info_by_topic('/noblenara/alfa/safety/lease')])
print('messages',len(events),'max_gap',max((b[0]-a[0] for a,b in zip(events,events[1:])),default=None))
print('gaps',[(round(b[0]-a[0],3),a[1],b[1]) for a,b in zip(events,events[1:]) if b[0]-a[0]>.2])
node.destroy_node();rclpy.shutdown()
