"""Camera mounting is explicit geometry/calibration, never an invisibility mask."""
import subprocess,sys,unittest,xml.etree.ElementTree as ET
import math,tempfile
import numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/smartwheelchair/scripts'))


def test_exported_gripper_stows_above_the_avatar_thigh_within_the_drive_interlock():
 from core.manual_pull import ArmEnvelopeInterlock
 from nara_arm_geometry import raised_preparation
 from nara_gripper_clearance import pad_geometry

 source = Path(__file__).resolve().parents[1]/'src/smartwheelchair/urdf/narawheelchair.xacro'
 xml = subprocess.run(['xacro', str(source), 'occupant:=true', 'assistance_arm:=true',
                       'assistance_gripper:=true'], capture_output=True, text=True, check=True).stdout
 robot = ET.fromstring(xml)
 initial = {plugin.findtext('joint_name'): float(plugin.findtext('initial_position'))
            for plugin in robot.findall('.//plugin') if plugin.findtext('initial_position') is not None}
 interlock = ArmEnvelopeInterlock(required=True)
 interlock.observe(initial.keys(), initial.values())
 assert interlock.reason() is None

 thigh = robot.find("link[@name='seated_occupant']/visual[@name='right_thigh']")
 centre = np.fromstring(thigh.find('origin').get('xyz'), sep=' ')
 radius = float(thigh.find('geometry/cylinder').get('radius'))
 target = [-.12, -.615, .99]
 preparation = raised_preparation(target)
 assert preparation
 # The first reference must not lower the elbow or wrist before the lift.
 first_reference = {**initial, **preparation[0]}
 for pose in (initial, first_reference):
  for pad in pad_geometry(pose):
   # The thigh is horizontal. Bound it by its highest point and compute
   # the exact lowest point on the oriented rectangular finger.
   lowest = pad['center'][2] - np.abs(pad['rotation'][2]) @ pad['half_size']
   assert lowest >= centre[2] + radius + .02


class OccupiedMountTests(unittest.TestCase):
 def test_gripper_uses_two_physical_contact_pads_and_preserves_topics_in_sdf(self):
  source=Path(__file__).resolve().parents[1]/'src/smartwheelchair/urdf/narawheelchair.xacro'
  xml=subprocess.run(['xacro',str(source),'occupant:=true','assistance_arm:=true','assistance_gripper:=true'],capture_output=True,text=True,check=True).stdout
  root=ET.fromstring(xml)
  self.assertIsNone(root.find("link[@name='occupant_hand']/collision"))
  for name in ('front','back'):
   self.assertEqual(root.find(f"joint[@name='occupant_{name}_clamp']").get('type'),'prismatic')
  with tempfile.NamedTemporaryFile(suffix='.urdf') as stream:
   stream.write(xml.encode());stream.flush()
   sdf=ET.fromstring(subprocess.run(['gz','sdf','-p',stream.name],capture_output=True,text=True,check=True).stdout)
  for name in ('front','back'):
   link=sdf.find(f".//link[@name='occupant_{name}_finger']")
   sensor=link.find("sensor[@type='contact']/contact")
   self.assertEqual(sensor.find('topic').text,f'/noblenara/alfa/occupant_arm/{name}_finger/contact')
   # The contact plugin resolves this name within the actual converted link.
   self.assertIsNotNone(link.find(f"collision[@name='{sensor.find('collision').text}']"))
 def test_optional_arm_has_physical_joints_and_measured_wrist_in_sdf(self):
  source=Path(__file__).resolve().parents[1]/'src/smartwheelchair/urdf/narawheelchair.xacro'
  xml=subprocess.run(['xacro',str(source),'occupant:=true','assistance_arm:=true'],capture_output=True,text=True,check=True).stdout
  root=ET.fromstring(xml)
  for name in ('occupant_shoulder_yaw','occupant_shoulder_pitch','occupant_elbow'):
   joint=root.find(f"joint[@name='{name}']")
   self.assertEqual(joint.get('type'),'revolute')
   self.assertIsNotNone(joint.find('limit'))
  for name in ('occupant_upper_arm','occupant_forearm','occupant_hand'):
   self.assertIsNotNone(root.find(f"link[@name='{name}']/collision"))
   self.assertIsNotNone(root.find(f"link[@name='{name}']/inertial"))
  self.assertIsNone(root.find("link[@name='seated_occupant']/visual[@name='right_hand']"))
  with tempfile.NamedTemporaryFile(suffix='.urdf') as stream:
   stream.write(xml.encode());stream.flush()
   converted=subprocess.run(['gz','sdf','-p',stream.name],capture_output=True,text=True,check=True)
  sdf=ET.fromstring(converted.stdout)
  self.assertIsNotNone(sdf.find(".//joint[@name='occupant_wrist_force']/sensor[@type='force_torque']"))
  self.assertIsNotNone(sdf.find(".//plugin[@name='gz::sim::systems::ForceTorque']"))
  # Forward kinematics from exported URDF. Shoulder yaw turns the extended
  # arm toward the right; elbow at rest leaves the hand on the armrest.
  def position(yaw,pitch,elbow):
   point=np.zeros(3);rotation=np.eye(3)
   for name,angle in [('occupant_shoulder_yaw',yaw),('occupant_shoulder_pitch',pitch),
                      ('occupant_elbow',elbow),('occupant_wrist_pitch',0.),('occupant_wrist_force',0.)]:
    joint=root.find(f"joint[@name='{name}']");origin=joint.find('origin')
    if origin is not None:point+=rotation@np.array(list(map(float,origin.get('xyz','0 0 0').split())))
    axis=joint.find('axis')
    if axis is not None:
     v=np.array(list(map(float,axis.get('xyz').split())));c,s=math.cos(angle),math.sin(angle)
     skew=np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]])
     rotation=rotation@(c*np.eye(3)+(1-c)*np.outer(v,v)+s*skew)
   return point
  self.assertTrue(np.allclose(position(0,0,-math.pi/2),[.15,-.195,.73]))
  self.assertTrue(np.allclose(position(-math.pi/2,-math.pi/2,0),[-.12,-.725,.99]))
 def test_original_mount_is_preserved_and_study_mount_changes_camera_tf(self):
  source=Path(__file__).resolve().parents[1]/'src/smartwheelchair/urdf/narawheelchair.xacro'
  for arguments,height,occupant in [([],1.34,False),(['occupant:=true','camera_height:=1.60'],1.60,True)]:
   with self.subTest(height=height):
    result=subprocess.run(['xacro',str(source),*arguments],capture_output=True,text=True,check=True)
    root=ET.fromstring(result.stdout)
    camera=root.find("joint[@name='camera_joint']/origin")
    self.assertEqual(list(map(float,camera.get('xyz').split())),[-.41,0.,height])
    self.assertEqual(root.find("link[@name='seated_occupant']") is not None,occupant)
    self.assertEqual(root.find("link[@name='camera_extension_mast']") is not None,occupant)
    self.assertNotIn('visibility_mask',result.stdout)

 def test_optional_mount_tilt_changes_real_camera_chain_without_changing_default_mount(self):
  source=Path(__file__).resolve().parents[1]/'src/smartwheelchair/urdf/narawheelchair.xacro'
  def camera_transform(arguments):
   xml=subprocess.run(['xacro',str(source),*arguments],capture_output=True,text=True,check=True).stdout
   root=ET.fromstring(xml);parents={j.find('child').get('link'):j for j in root.findall('joint')}
   chain=[];name='camera_link'
   while name!='base_link':
    joint=parents[name];chain.append(joint);name=joint.find('parent').get('link')
   matrix=np.eye(4)
   for joint in reversed(chain):
    origin=joint.find('origin');x,y,z=map(float,origin.get('xyz','0 0 0').split());r,p,yaw=map(float,origin.get('rpy','0 0 0').split())
    cr,sr=np.cos(r),np.sin(r);cp,sp=np.cos(p),np.sin(p);cy,sy=np.cos(yaw),np.sin(yaw)
    ry=np.array([[cp,0,sp],[0,1,0],[-sp,0,cp]])
    rx=np.array([[1,0,0],[0,cr,-sr],[0,sr,cr]]);rz=np.array([[cy,-sy,0],[sy,cy,0],[0,0,1]])
    step=np.eye(4);step[:3,:3]=rz@ry@rx;step[:3,3]=[x,y,z];matrix=matrix@step
   return matrix
  original=camera_transform([]);zero=camera_transform(['camera_pitch:=0.0']);tilted=camera_transform(['camera_pitch:=0.60'])
  self.assertTrue(np.allclose(original,zero))
  self.assertTrue(np.allclose(tilted[:3,3],original[:3,3]))
  expected=np.array([[np.cos(.6),0,np.sin(.6)],[0,1,0],[-np.sin(.6),0,np.cos(.6)]])
  self.assertTrue(np.allclose(tilted[:3,:3],original[:3,:3]@expected))
  self.assertLess(tilted[2,0],-.5,'Positive mounting pitch must look DOWN in the body frame')
