"""Regression: front clearance must not forbid safe reverse, even at WASD speed."""
import unittest,time,threading
from types import SimpleNamespace,MethodType
from unittest.mock import Mock
from geometry_msgs.msg import Twist
from nara_agent_node import NaraRosNode

class DirectionalEgressTests(unittest.TestCase):
 def node(self,points):
  now=time.monotonic()
  return SimpleNamespace(lock=threading.RLock(),stop_requested=False,reset_in_progress=False,map_backup_in_progress=False,
   scan_times={'front':now,'rear':now},obstacle_points={'front':points,'rear':[]},safety_reason='')
 def command(self,v,w=0.):
  cmd=Twist();cmd.linear.x=float(v);cmd.angular.z=float(w);return cmd
 def test_front_margin_permits_slow_straight_reverse_from_wasd_request(self):
  node=self.node([[1.02,0.]])
  out=NaraRosNode.guarded_command(node,self.command(-.23))
  self.assertLess(out.linear.x,0.,'Front-only obstacle deadlocked reverse')
  self.assertGreaterEqual(out.linear.x,-.10)
 def test_forward_rotation_rear_obstacle_stop_and_blindness_still_block(self):
  cases=[([[1.02,0.]],.2,0.,None),([[1.02,0.]],-.2,.15,None),
         ([[1.02,0.],[-.25,0.]],-.2,0.,None),([[.98,0.]],-.2,0.,None),
         ([[1.02,0.]],-.2,0.,'stop'),([[1.02,0.]],-.2,0.,'rear')]
  for points,v,w,fault in cases:
   node=self.node(points)
   if fault=='stop':node.stop_requested=True
   if fault=='rear':node.scan_times['rear']=0.
   out=NaraRosNode.guarded_command(node,self.command(v,w))
   self.assertEqual((out.linear.x,out.angular.z),(0.,0.))
