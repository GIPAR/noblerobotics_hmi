from collections import deque
import importlib.util,json,math,os,runpy,subprocess,sys,tempfile,unittest,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import yaml

ROOT=Path(__file__).resolve().parents[1]
REPO=ROOT.parent


def _parse_pose(elem):
 pose = list(map(float, elem.find('pose').text.split())) if elem is not None and elem.find('pose') is not None else [0.] * 6
 return np.array(pose[:3], dtype=float), tuple(pose[3:])


def _rot_matrix(rpy):
 r, p, y = rpy
 cr, sr = math.cos(r), math.sin(r)
 cp, sp = math.cos(p), math.sin(p)
 cy, sy = math.cos(y), math.sin(y)
 rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
 ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
 rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
 return rz @ ry @ rx


def _transform(elem):
 t, rpy = _parse_pose(elem)
 m = np.eye(4)
 m[:3, :3] = _rot_matrix(rpy)
 m[:3, 3] = t
 return m


def _box_aabb_world(world_tf, size):
 half = np.asarray(size, dtype=float) / 2.0
 center = world_tf[:3, 3]
 extent = np.abs(world_tf[:3, :3]) @ half
 return center - extent, center + extent


def _aabb_overlap(a_min, a_max, b_min, b_max, eps=1e-4):
 return bool(np.all(a_min < b_max - eps) and np.all(b_min < a_max - eps))


def _static_boxes(world, *, exclude_models=('floor',)):
 boxes = []
 for model in world.findall('model'):
  name = model.get('name', '')
  if name in exclude_models or (model.findtext('static') or '').strip().lower() != 'true':
   continue
  m_tf = _transform(model)
  for link in model.findall('link'):
   l_tf = m_tf @ _transform(link)
   for col in link.findall('collision'):
    box = col.find('geometry/box/size')
    cyl = col.find('geometry/cylinder')
    sph = col.find('geometry/sphere')
    c_tf = l_tf @ _transform(col)
    if box is not None:
     size = list(map(float, box.text.split()))
     boxes.append((name, col.get('name', ''), *_box_aabb_world(c_tf, size)))
    elif cyl is not None:
     r = float(cyl.findtext('radius'))
     length = float(cyl.findtext('length'))
     boxes.append((name, col.get('name', ''), *_box_aabb_world(c_tf, [2 * r, 2 * r, length])))
    elif sph is not None:
     r = float(sph.findtext('radius'))
     boxes.append((name, col.get('name', ''), *_box_aabb_world(c_tf, [2 * r, 2 * r, 2 * r])))
 return boxes


def _leaf_boxes_at_joint(model, q):
 m_tf = _transform(model)
 leaf = model.find("link[@name='leaf']")
 l_tf = _transform(leaf)
 joint = model.find("joint[@name='opening']")
 j_type = joint.get('type') if joint is not None else 'fixed'
 if j_type == 'prismatic':
  axis = np.array(list(map(float, joint.findtext('axis/xyz').split())), dtype=float)
  shift = np.eye(4)
  shift[:3, 3] = axis * q
  world_leaf = m_tf @ l_tf @ shift
 elif j_type == 'revolute':
  j_in_leaf = _transform(joint)
  rot = np.eye(4)
  rot[:3, :3] = _rot_matrix((0., 0., q))
  world_leaf = m_tf @ l_tf @ j_in_leaf @ rot @ np.linalg.inv(j_in_leaf)
 else:
  world_leaf = m_tf @ l_tf
 boxes = []
 for col in leaf.findall('collision'):
  size = list(map(float, col.find('geometry/box/size').text.split()))
  c_tf = world_leaf @ _transform(col)
  boxes.append((col.get('name', ''), *_box_aabb_world(c_tf, size)))
 return boxes


def _assert_chairs_face_table(testcase, world):
 table = world.find("model[@name='accessible_social_table']")
 testcase.assertIsNotNone(table)
 tx, ty = map(float, table.find('pose').text.split()[:2])
 chairs = [m for m in world.findall('model') if m.get('name', '').startswith('social_chair_')]
 testcase.assertEqual(len(chairs), 4)
 for chair in chairs:
  cx, cy, _, _, _, yaw = map(float, chair.find('pose').text.split())
  # Local backrest is at y=-0.21 so chair faces local +Y = (-sin(yaw), cos(yaw)).
  facing = np.array([-math.sin(yaw), math.cos(yaw)])
  to_table = np.array([tx - cx, ty - cy])
  to_table /= np.linalg.norm(to_table)
  dot = float(facing @ to_table)
  testcase.assertGreater(dot, 0.5, f"{chair.get('name')} must face accessible_social_table (dot={dot:.3f})")
  back_world = np.array([cx, cy]) + _rot_matrix((0., 0., yaw))[:2, :2] @ np.array([0., -0.21])
  testcase.assertGreater(
      np.linalg.norm(back_world - np.array([tx, ty])),
      np.linalg.norm(np.array([cx, cy]) - np.array([tx, ty])),
      f"{chair.get('name')} backrest must sit away from table edge",
  )


class DoorLabWorldTests(unittest.TestCase):
 def test_glass_handle_has_room_for_a_finger_behind_it(self):
  leaf=self.world().find("model[@name='gallery_glass']/link[@name='leaf']")
  glass=leaf.find("collision[@name='glass_collision']");handle=leaf.find("collision[@name='pull_handle_collision']")
  gy=float(glass.find('pose').text.split()[1]);gd=float(glass.find('geometry/box/size').text.split()[1])
  hy=float(handle.find('pose').text.split()[1]);hd=float(handle.find('geometry/box/size').text.split()[1])
  self.assertGreater((gy-gd/2)-(hy+hd/2),.04)
 def test_manual_leaves_are_passive_while_password_door_has_motor(self):
  w=self.world()
  for name in ('gallery_glass','classroom_swing','restroom_swing','emergency_exit_door','kitchen_interior_double'):
   self.assertIsNone(w.find(f"model[@name='{name}']/plugin[@name='gz::sim::systems::JointPositionController']"))
  for name in ('laboratory_access','corridor_elevator'):
   self.assertIsNotNone(w.find(f"model[@name='{name}']/plugin[@name='gz::sim::systems::JointPositionController']"))
  manifest=json.loads((ROOT/'src/smartwheelchair/worlds/nara_door_lab.json').read_text())
  by_id={f['id']:f for f in manifest['fixtures']}
  for fid,fix in by_id.items():
   self.assertEqual(fix['motorized'],fid in ('laboratory_access','corridor_elevator'))
   if fix['motorized']:self.assertIsNotNone(fix['target_topic'])
   else:self.assertIsNone(fix['target_topic'])
   for jspec in fix['joints']:
    lim=w.find(f"model[@name='{fid}']/joint[@name='{jspec['name']}']/axis/limit")
    self.assertIsNotNone(lim)
    self.assertAlmostEqual(float(jspec['closed']),float(lim.findtext('lower')),places=4)
    self.assertAlmostEqual(float(jspec['open']),float(lim.findtext('upper')),places=4)
 def world(self):return ET.parse(ROOT/'src/smartwheelchair/worlds/nara_door_lab.world').getroot().find('world')
 def test_three_door_types_have_collision_joint_limits_and_feedback(self):
  w=self.world()
  for name,kind in [('laboratory_access','prismatic'),('gallery_glass','prismatic'),('classroom_swing','revolute')]:
   m=w.find(f"model[@name='{name}']");self.assertIsNotNone(m)
   self.assertEqual(m.find("joint[@name='opening']").get('type'),kind)
   self.assertIsNotNone(m.find("link[@name='leaf']/collision"));self.assertEqual(m.find("joint[@name='world_anchor']/parent").text,'world')
   self.assertIsNotNone(m.find("plugin[@name='gz::sim::systems::JointStatePublisher']"))
   self.assertGreater(float(m.find("joint[@name='opening']/axis/limit/upper").text),1.)
  swing=w.find("model[@name='classroom_swing']/link[@name='leaf']")
  self.assertIsNotNone(swing.find("collision[@name='handle_collision']"))
  self.assertIsNotNone(swing.find("collision[@name='handle_back_collision']"))
 def test_internal_passages_have_frames_and_access_panel_exists(self):
  w=self.world()
  for x in (6,18):
   for y in (-8,8):self.assertIsNotNone(w.find(f"model[@name='interior_frame_{x}_{y}']"))
  keypad=w.find("model[@name='laboratory_keypad']")
  self.assertIsNotNone(keypad)
  kx,ky=map(float,keypad.find('pose').text.split()[:2])
  case_depth=float(keypad.find("link/collision[@name='case_collision']/geometry/box/size").text.split()[1])
  self.assertAlmostEqual(ky+case_depth/2,1.90,places=3)
  self.assertGreater(kx-0.11,24.97)
 def test_table_has_real_top_and_four_legs_and_empty_south_side(self):
  w=self.world();table_model=w.find("model[@name='accessible_social_table']");table=table_model.find('link')
  self.assertEqual(len(table.findall('collision')),5)
  tx,ty=map(float,table_model.find('pose').text.split()[:2])
  manifest=json.loads((ROOT/'src/smartwheelchair/worlds/nara_door_lab.json').read_text())
  self.assertEqual(manifest['table_fixture']['position'],[tx,ty])
  ys=[float(m.find('pose').text.split()[1]) for m in w.findall('model') if m.get('name','').startswith('social_chair_')]
  self.assertEqual(len(ys),4);self.assertTrue(all(y>=ty-1e-6 for y in ys))
  _assert_chairs_face_table(self,w)
 def test_sliding_handles_clear_existing_jambs_along_entire_travel(self):
  w=self.world()
  for name in ('laboratory_access','gallery_glass'):
   model=w.find(f"model[@name='{name}']");pose=list(map(float,model.find('pose').text.split()))
   # Existing jambs extend to y=2.15. The closest collision component must
   # remain behind them, including the glass pull handle, throughout sliding.
   for collision in model.findall("link[@name='leaf']/collision"):
    centre=list(map(float,collision.find('pose').text.split()));size=list(map(float,collision.find('geometry/box/size').text.split()))
    self.assertGreater(pose[1]+centre[1]-size[1]/2,2.15)
 def test_accessible_social_table_is_reachable_from_spawn_with_padded_footprint(self):
  w=self.world()
  tx,ty=map(float,w.find("model[@name='accessible_social_table']/pose").text.split()[:2])
  res=0.10
  x0,y0=-6.0,-14.0
  nx,ny=int(round(36.0/res)),int(round(28.0/res))
  occ=np.zeros((nx,ny),dtype=bool)
  inflate=0.99/2.0
  for name,_,bmin,bmax in _static_boxes(w):
   if bmax[2]<=0.05 or bmin[2]>=2.0:
    continue
   ix0=max(0,int(math.floor((bmin[0]-inflate-x0)/res)))
   ix1=min(nx-1,int(math.ceil((bmax[0]+inflate-x0)/res)))
   iy0=max(0,int(math.floor((bmin[1]-inflate-y0)/res)))
   iy1=min(ny-1,int(math.ceil((bmax[1]+inflate-y0)/res)))
   occ[ix0:ix1+1,iy0:iy1+1]=True
  def cell(x,y):
   return int(round((x-x0)/res)),int(round((y-y0)/res))
  start=cell(0.0,0.0)
  self.assertFalse(occ[start],'Spawn (0,0) must be free')
  visited={start}
  queue=deque([start])
  while queue:
   cx,cy=queue.popleft()
   for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)):
    nx_,ny_=cx+dx,cy+dy
    if 0<=nx_<nx and 0<=ny_<ny and not occ[nx_,ny_] and (nx_,ny_) not in visited:
     visited.add((nx_,ny_));queue.append((nx_,ny_))
  for label,goal_xy in (('south_parking',(tx,ty-2.0)),('south_alignment',(tx,ty-2.6))):
   g=cell(*goal_xy)
   self.assertFalse(occ[g],f'{label} {goal_xy} must not be blocked')
   self.assertIn(g,visited,f'Padded wheelchair path from (0,0) to {label} {goal_xy} must exist')
 def test_room105_interroom_doorways_have_wheelchair_turning_clearance_and_room106_reachability(self):
  w=self.world()
  # Collect both box and cylinder collision AABBs of the Room 105 ramp assembly.
  ramp_boxes=[]
  for mname in ('gentle_ramp','raised_platform','ramp_handrails'):
   m=w.find(f"model[@name='{mname}']")
   self.assertIsNotNone(m,mname)
   m_tf=_transform(m)
   for link in m.findall('link'):
    l_tf=m_tf@_transform(link)
    for col in link.findall('collision'):
     c_tf=l_tf@_transform(col)
     box_el=col.find('geometry/box/size')
     cyl_r=col.findtext('geometry/cylinder/radius')
     cyl_l=col.findtext('geometry/cylinder/length')
     if box_el is not None:
      sz=list(map(float,box_el.text.split()))
      ramp_boxes.append((mname,col.get('name'),*_box_aabb_world(c_tf,sz)))
     elif cyl_r is not None and cyl_l is not None:
      r=float(cyl_r);l=float(cyl_l)
      ramp_boxes.append((mname,col.get('name'),*_box_aabb_world(c_tf,[2*r,2*r,l])))
  self.assertGreater(len(ramp_boxes),10)
  ramp_xmin=min(b[2][0] for b in ramp_boxes)
  ramp_xmax=max(b[3][0] for b in ramp_boxes)
  west_frame=[b for b in _static_boxes(w) if b[0]=='interior_frame_6_-8']
  east_frame=[b for b in _static_boxes(w) if b[0]=='interior_frame_18_-8']
  west_face=max(b[3][0] for b in west_frame)
  east_face=min(b[2][0] for b in east_frame)
  self.assertGreaterEqual(ramp_xmin-west_face,1.50,f'West 104<->105 clearance {ramp_xmin-west_face:.3f} m < 1.50 m')
  self.assertGreaterEqual(east_face-ramp_xmax,1.50,f'East 105<->106 clearance {east_face-ramp_xmax:.3f} m < 1.50 m')
  # Room 106 corridor bathroom doorway at (24, -2) must stay narrow (~0.70 m) and untouched.
  bath_jambs=[b for b in _static_boxes(w) if b[0] in ('door_post_24_-2_-1','door_post_24_-2_1')]
  self.assertEqual(len(bath_jambs),2)
  bath_gap=min(b[2][0] for b in bath_jambs if b[2][0]>24.0)-max(b[3][0] for b in bath_jambs if b[3][0]<24.0)
  self.assertAlmostEqual(bath_gap,0.72,places=2)
  self.assertLess(bath_gap,0.80)
  # Padded wheelchair footprint BFS must traverse spawn -> Room 104 -> Room 105 -> Room 106 (x=18, y=-8).
  res=0.10
  x0,y0=-6.0,-14.0
  nx,ny=int(round(36.0/res)),int(round(28.0/res))
  occ=np.zeros((nx,ny),dtype=bool)
  inflate=0.99/2.0
  all_obs=list(_static_boxes(w))+ramp_boxes
  for _,_,bmin,bmax in all_obs:
   if bmax[2]<=0.05 or bmin[2]>=2.0:
    continue
   ix0=max(0,int(math.floor((bmin[0]-inflate-x0)/res)))
   ix1=min(nx-1,int(math.ceil((bmax[0]+inflate-x0)/res)))
   iy0=max(0,int(math.floor((bmin[1]-inflate-y0)/res)))
   iy1=min(ny-1,int(math.ceil((bmax[1]+inflate-y0)/res)))
   occ[ix0:ix1+1,iy0:iy1+1]=True
  def cell(x,y):
   return int(round((x-x0)/res)),int(round((y-y0)/res))
  start=cell(0.0,0.0)
  self.assertFalse(occ[start])
  visited={start}
  queue=deque([start])
  while queue:
   cx,cy=queue.popleft()
   for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)):
    nx_,ny_=cx+dx,cy+dy
    if 0<=nx_<nx and 0<=ny_<ny and not occ[nx_,ny_] and (nx_,ny_) not in visited:
     visited.add((nx_,ny_));queue.append((nx_,ny_))
  for label,goal_xy in (('room104_west_staging',(4.5,-8.0)),('room105_west_bay',(7.1,-8.0)),
                        ('room105_east_bay',(16.9,-8.0)),('room106_entry',(20.0,-8.0))):
   g=cell(*goal_xy)
   self.assertFalse(occ[g],f'{label} {goal_xy} must be free for padded footprint')
   self.assertIn(g,visited,f'Padded footprint path from spawn to {label} {goal_xy} must exist')
 def test_table_navigation_rig_preserves_inward_chairs_for_both_layouts(self):
  mod=runpy.run_path(str(REPO/'tools/generate_table_navigation_rig.py'))
  with tempfile.TemporaryDirectory() as tmp:
   for layout in ('front-free','side-free'):
    with self.subTest(layout=layout):
     out=Path(tmp)/f'{layout}.world'
     old=os.environ.get('NARA_TABLE_TRIAL_LAYOUT')
     os.environ['NARA_TABLE_TRIAL_LAYOUT']=layout
     try:
      mod['generate'](str(out))
     finally:
      if old is None:os.environ.pop('NARA_TABLE_TRIAL_LAYOUT',None)
      else:os.environ['NARA_TABLE_TRIAL_LAYOUT']=old
     world=ET.parse(out).getroot().find('world')
     _assert_chairs_face_table(self,world)
 def test_handle_navigation_rig_clears_jambs_across_full_sliding_stroke(self):
  mod=runpy.run_path(str(REPO/'tools/generate_handle_navigation_rig.py'))
  with tempfile.TemporaryDirectory() as tmp:
   out=Path(tmp)/'handle.world'
   mod['generate'](str(out))
   world=ET.parse(out).getroot().find('world')
   self.assertIsNotNone(world.find("model[@name='test_glass_frame']"))
   glass=world.find("model[@name='gallery_glass']")
   static=_static_boxes(world)
   for q in np.linspace(0.,1.75,36):
    for part,lmin,lmax in _leaf_boxes_at_joint(glass,float(q)):
     for sname,spart,smin,smax in static:
      self.assertFalse(_aabb_overlap(lmin,lmax,smin,smax),
          f'Collision at q={q:.3f}: {part} vs {sname}/{spart}')
 def test_open_door_navigation_rig_closes_flanking_gaps_and_clears_stroke(self):
  mod=runpy.run_path(str(REPO/'tools/generate_open_door_navigation_rig.py'))
  with tempfile.TemporaryDirectory() as tmp:
   for layout,env_extra,door_name,max_q in [
       ('automatic',{'NARA_DOOR_TRIAL_FURNISHED':'1'},'fixture_access',1.75),
       ('glass',{'NARA_DOOR_TRIAL_GLASS_OPENING_M':'0.0'},'fixture_glass',0.0),
       ('glass',{'NARA_DOOR_TRIAL_GLASS_OPENING_M':'1.75'},'fixture_glass',0.0),
       ('hinged',{'NARA_DOOR_TRIAL_FURNISHED':'1'},'fixture_swing',1.55),
   ]:
    with self.subTest(layout=layout,extra=env_extra):
     out=Path(tmp)/f'{layout}-{len(env_extra)}-{env_extra.get("NARA_DOOR_TRIAL_GLASS_OPENING_M","")}.world'
     saved={k:os.environ.get(k) for k in ('NARA_DOOR_TRIAL_LAYOUT','NARA_DOOR_TRIAL_FURNISHED','NARA_DOOR_TRIAL_GLASS_OPENING_M')}
     os.environ['NARA_DOOR_TRIAL_LAYOUT']=layout
     os.environ.pop('NARA_DOOR_TRIAL_FURNISHED',None)
     os.environ.pop('NARA_DOOR_TRIAL_GLASS_OPENING_M',None)
     os.environ.update(env_extra)
     try:
      mod['generate'](str(out))
     finally:
      for k,v in saved.items():
       if v is None:os.environ.pop(k,None)
       else:os.environ[k]=v
     world=ET.parse(out).getroot().find('world')
     door_model=world.find(f"model[@name='{door_name}']")
     self.assertIsNotNone(door_model)
     static=_static_boxes(world)
     jambs=[b for b in static if b[0]=='test_open_frame' and b[1].startswith('jamb_')]
     self.assertEqual(len(jambs),2)
     inner_pos=min(b[2][1] for b in jambs if b[2][1]>0)
     inner_neg=max(b[3][1] for b in jambs if b[3][1]<0)
     # Gap between 1.56 m closed leaf ([-0.78, +0.78]) and jambs must be <= 4 cm (no 12 cm flanking gap).
     self.assertLessEqual(inner_pos-0.78,0.04)
     self.assertLessEqual(-0.78-inner_neg,0.04)
     wall_jambs=[b for b in static if b[0]=='validation_room' and b[1].startswith('jamb_')]
     self.assertEqual(len(wall_jambs),2)
     self.assertAlmostEqual(min(b[2][1] for b in wall_jambs if b[2][1]>0),0.80,places=3)
     self.assertAlmostEqual(max(b[3][1] for b in wall_jambs if b[3][1]<0),-0.80,places=3)
     qs=np.linspace(0.,max_q,32) if max_q>0 else [0.0]
     for q in qs:
      for part,lmin,lmax in _leaf_boxes_at_joint(door_model,float(q)):
       for sname,spart,smin,smax in static:
        self.assertFalse(_aabb_overlap(lmin,lmax,smin,smax),
            f'{layout} collision at q={q:.3f}: {part} vs {sname}/{spart}')
     if env_extra.get('NARA_DOOR_TRIAL_FURNISHED')=='1':
      tbl=world.find("model[@name='accessible_social_table']")
      self.assertIsNotNone(tbl)
      tx,ty=map(float,tbl.find('pose').text.split()[:2])
      self.assertAlmostEqual(tx,5.4,places=2);self.assertAlmostEqual(ty,-2.2,places=2)
 def test_urdf_depth_clip_camera_frames_palm_clearance_and_xacro_variants(self):
  xacro=ROOT/'src/smartwheelchair/urdf/narawheelchair.xacro'
  for args in ([],['occupant:=true','camera_height:=1.60'],
      ['occupant:=true','assistance_arm:=true','assistance_gripper:=true',
       'assistance_depth_camera:=true','under_table_depth_camera:=true',
       'camera_height:=1.60','camera_pitch:=0.10']):
   xml=subprocess.run(['xacro',str(xacro),*args],capture_output=True,text=True,check=True).stdout
   root=ET.fromstring(xml)
   cam_rpy=list(map(float,root.find("joint[@name='camera_joint']/origin").get('rpy').split()))
   self.assertTrue(np.allclose(_rot_matrix(cam_rpy),np.eye(3),atol=1e-9))
   for wheel in ('LeftBwheel_1','RightBwheel_1'):
    gz=root.find(f"gazebo[@reference='{wheel}']")
    self.assertGreaterEqual(float(gz.findtext('mu1')),0.8)
  # Verify full optional expansion specifics
  self.assertIsNotNone(root.find("link[@name='camera_extension_mast']/inertial"))
  self.assertIsNotNone(root.find("link[@name='seated_occupant']/inertial"))
  self.assertIsNotNone(root.find("link[@name='seated_occupant']/collision[@name='head_collision']"))
  self.assertIsNotNone(root.find("link[@name='seated_occupant']/collision[@name='torso_collision']"))
  assist=root.find("gazebo[@reference='assistance_depth_link']/sensor[@name='assistance_depth']")
  self.assertIsNotNone(assist)
  self.assertEqual(assist.findtext('gz_frame_id'),'noblenara/alfa/assistance_depth_optical_link')
  self.assertGreaterEqual(float(assist.findtext('camera/clip/far')),12.0)
  self.assertGreaterEqual(float(assist.findtext('camera/depth_camera/clip/far')),12.0)
  knee=root.find("gazebo[@reference='knee_depth_link']/sensor[@name='knee_depth']")
  self.assertIsNotNone(knee)
  self.assertEqual(knee.findtext('gz_frame_id'),'noblenara/alfa/knee_depth_optical_link')
  self.assertGreaterEqual(float(knee.findtext('camera/clip/far')),12.0)
  base_x=float(root.find("joint[@name='robot_footprint_joint']/origin").get('xyz').split()[0])
  knee_xyz=list(map(float,root.find("joint[@name='knee_depth_joint']/origin").get('xyz').split()))
  self.assertTrue(0.55<=base_x+knee_xyz[0]<=0.65)
  self.assertAlmostEqual(knee_xyz[2],0.43,places=3)
  # Palm sphere in occupant_hand clears both finger pads across full clamp travel.
  palm_origin=np.array(list(map(float,root.find("link[@name='occupant_hand']/visual/origin").get('xyz').split())))
  palm_r=float(root.find("link[@name='occupant_hand']/visual/geometry/sphere").get('radius'))
  for fname in ('front','back'):
   joint=root.find(f"joint[@name='occupant_{fname}_clamp']")
   jxyz=np.array(list(map(float,joint.find('origin').get('xyz').split())))
   lo,hi=float(joint.find('limit').get('lower')),float(joint.find('limit').get('upper'))
   half=np.array(list(map(float,root.find(f"link[@name='occupant_{fname}_finger']/collision/geometry/box").get('size').split())))/2.0
   for q in np.linspace(lo,hi,21):
    center=jxyz+np.array([0.,0.,q])
    delta=np.maximum(np.abs(palm_origin-center)-half,0.)
    clearance=float(np.linalg.norm(delta))-palm_r
    self.assertGreaterEqual(clearance,0.015,f'Palm/finger clearance violated for {fname} at q={q:.3f}: {clearance:.4f}')
 def test_slam_toolbox_and_costmap_clearing_preserve_safety_margins(self):
  params=yaml.safe_load((ROOT/'src/smartwheelchair/config/mapper_params_online_async.yaml').read_text())['/**']['ros__parameters']
  self.assertEqual(params['mode'],'mapping')
  self.assertGreaterEqual(params['occupancy_threshold'],0.5)
  self.assertGreaterEqual(params['min_pass_through'],2)
  self.assertLessEqual(params['map_update_interval'],1.0)
  self.assertGreaterEqual(params['max_laser_range'],25.0)
  self.assertIn('lifelong_node_removal_score',params)
  nav=runpy.run_path(str(ROOT/'src/smartwheelchair/launch/research_navigation.launch.py'))
  slam=nav['slam_toolbox_parameters']('o','m','b','/s',lifelong=True)
  self.assertGreaterEqual(slam['occupancy_threshold'],0.5)
  self.assertLessEqual(slam['minimum_travel_distance'],0.10)
  self.assertIn('lifelong_node_removal_score',slam)
  for is_global in (False,True):
   cm=nav['costmap_parameters']('noblenara/alfa','m','o','b','/s',{'use_sim_time':True},is_global)
   self.assertAlmostEqual(cm['footprint_padding'],0.12)
   self.assertAlmostEqual(cm['inflation_layer']['inflation_radius'],1.30)
   self.assertEqual(cm['obstacle_layer']['combination_method'],1)
   scan=cm['obstacle_layer']['scan']
   self.assertTrue(scan['clearing'] and scan['marking'] and scan['inf_is_valid'])
   if is_global:
    self.assertTrue(cm['track_unknown_space'])
    self.assertTrue(cm['static_layer']['subscribe_to_updates'])
  door_launch=runpy.run_path(str(ROOT/'src/smartwheelchair/launch/door_lab.launch.py'))
  self.assertEqual(door_launch['_world_name'](str(ROOT/'src/smartwheelchair/worlds/nara_door_lab.world')),'nara_door_lab')


# ---------------------------------------------------------------------------
# Additive visual-quality guards (architectural upgrade). They only constrain
# the visual layer: decor must stay collision-free, shadow-free, compact, and
# out of every doorway aperture and door sweep. Physics tests above are intact.
# ---------------------------------------------------------------------------
TEXTURE_DIR=ROOT/'src/smartwheelchair/materials/textures'
DECOR_MODELS=('arch_floor_finishes','arch_wall_finishes','arch_ceiling_lighting')
WORLD_NAMES=('nara_research','nara_door_lab')


def _world_path(name):
 return ROOT/f'src/smartwheelchair/worlds/{name}.world'


def _visual_metal(world,xpath):
 visual=world.find(xpath)
 assert visual is not None,xpath
 metal=visual.find('material/pbr/metal')
 assert metal is not None,xpath
 return float(metal.findtext('roughness')),float(metal.findtext('metalness'))


def _luminance(color):
 r,g,b=map(float,color.split()[:3])
 return .2126*r+.7152*g+.0722*b


def _decor_visual_boxes(world):
 boxes=[]
 for name in DECOR_MODELS:
  model=world.find(f"model[@name='{name}']")
  m_tf=_transform(model)
  for link in model.findall('link'):
   l_tf=m_tf@_transform(link)
   for visual in link.findall('visual'):
    size=list(map(float,visual.find('geometry/box/size').text.split()))
    boxes.append((name,visual.get('name'),size,*_box_aabb_world(l_tf@_transform(visual),size)))
 return boxes


class DoorLabVisualQualityTests(unittest.TestCase):
 def worlds(self):
  return {name:ET.parse(_world_path(name)).getroot().find('world') for name in WORLD_NAMES}

 def test_lighting_is_shadow_free_directional_only(self):
  for name,w in self.worlds().items():
   self.assertEqual(w.findtext('scene/shadows').strip(),'false',name)
   lights=w.findall('light')
   self.assertTrue(1<=len(lights)<=3,f'{name}: key + at most two fills')
   for light in lights:
    self.assertEqual(light.get('type'),'directional',f'{name}/{light.get("name")}: no point-light arrays')
    self.assertEqual(light.findtext('cast_shadows').strip(),'false')

 def test_architectural_decor_is_static_and_collision_free(self):
  for name,w in self.worlds().items():
   for decor in DECOR_MODELS:
    m=w.find(f"model[@name='{decor}']")
    self.assertIsNotNone(m,f'{name}/{decor}')
    self.assertEqual(m.findtext('static'),'true')
    self.assertEqual(len(m.findall('.//collision')),0,f'{name}/{decor} must add zero physics load')
    self.assertGreater(len(m.findall('.//visual')),0)
    for visual in m.iter('visual'):
     self.assertEqual(visual.findtext('cast_shadows'),'false')
   # Wall-mounted finishes are thin (no depth step that could mimic a jamb).
   wall=w.find("model[@name='arch_wall_finishes']")
   for visual in wall.iter('visual'):
    size=list(map(float,visual.find('geometry/box/size').text.split()))
    self.assertLessEqual(min(size),.035,f'{visual.get("name")} protrudes too far from its wall')

 def test_door_hardware_upgrades_are_visual_only(self):
  w=self.worlds()['nara_door_lab']
  glass=w.find("model[@name='gallery_glass']/link[@name='leaf']")
  bands=[v for v in glass.findall('visual') if 'safety_band' in v.get('name') or 'manifestation' in v.get('name')]
  self.assertGreaterEqual(len(bands),6,'frosted safety + manifestation bands on both faces')
  names={c.get('name') for c in glass.findall('collision')}
  self.assertEqual(names,{'glass_collision','rail_-1_collision','rail_1_collision','bar_-1_collision','bar_1_collision',
                          'pull_handle_collision','pull_handle_back_collision'})
  for door in ('gallery_glass','laboratory_access','classroom_swing'):
   self.assertEqual(len(w.findall(f"model[@name='{door}']/link[@name='fixture']/collision")),0)
  for door in ('gallery_glass','laboratory_access'):
   self.assertIsNotNone(w.find(f"model[@name='{door}']/link[@name='fixture']/visual[@name='track_header_visual']"))

 def test_textures_exist_and_assets_stay_lightweight(self):
  for name,w in self.worlds().items():
   refs={e.text.strip() for tag in ('albedo_map','normal_map','emissive_map') for e in w.iter(tag)}
   self.assertGreater(len(refs),10,name)
   for uri in refs:
    self.assertIn('materials/textures/',uri)
    path=TEXTURE_DIR/uri.split('materials/textures/')[1]
    self.assertTrue(path.is_file(),uri)
    self.assertLess(path.stat().st_size,600_000,uri)
   self.assertLess(_world_path(name).stat().st_size,1_000_000,f'{name}.world must stay compact')
  total=sum(p.stat().st_size for p in TEXTURE_DIR.iterdir() if p.is_file())
  self.assertLess(total,6_000_000,'procedural texture set must stay lightweight')

 def test_pbr_presets_match_architectural_materials(self):
  w=self.worlds()['nara_door_lab']
  expect=[("model[@name='corridor_wall_2_0_0']/link/visual",(.88,0.)),
          ("model[@name='floor']/link/visual",(.45,.05)),
          ("model[@name='gallery_glass']/link[@name='leaf']/visual[@name='glass_visual']",(.10,.15)),
          ("model[@name='gallery_glass']/link[@name='leaf']/visual[@name='pull_handle_visual']",(.30,.35)),
          ("model[@name='classroom_swing']/link[@name='leaf']/visual[@name='panel_visual']",(.55,0.)),
          ("model[@name='accessible_social_table']/link/visual[@name='top_visual']",(.55,0.))]
  for xpath,(rough,metal) in expect:
   r,m=_visual_metal(w,xpath)
   self.assertAlmostEqual(r,rough,places=3,msg=xpath);self.assertAlmostEqual(m,metal,places=3,msg=xpath)
  glass=w.find("model[@name='gallery_glass']/link[@name='leaf']/visual[@name='glass_visual']")
  self.assertLess(float(glass.findtext('transparency')),1.)
  # Jambs/lintels keep the classic material: a <pbr> block measurably changed
  # the RGB-D detector's closed-glass-door decision (headless OGRE2 A/B).
  for xpath in ("model[@name='door_post_12_2_1']/link/visual","model[@name='door_lintel_24_2']/link/visual",
                "model[@name='interior_frame_6_8']/link/visual[@name='jamb_1_visual']"):
   visual=w.find(xpath);self.assertIsNotNone(visual,xpath)
   self.assertIsNone(visual.find('material/pbr'),xpath)
   self.assertLess(_luminance(visual.findtext('material/diffuse')),.35,xpath)

 def test_door_frames_contrast_with_walls(self):
  for name,w in self.worlds().items():
   wall=w.find("model[@name='corridor_wall_2_0_0']/link/visual/material/diffuse").text
   jamb=w.find("model[@name='door_post_0_2_1']/link/visual/material/diffuse").text
   self.assertGreater(_luminance(wall)-_luminance(jamb),.45,f'{name}: jamb/wall contrast for edge detection')

 def test_decor_stays_out_of_doorway_apertures_and_door_sweeps(self):
  for name,w in self.worlds().items():
   decor=_decor_visual_boxes(w)
   apertures=[]
   for y in (-2,2):
    for x in (0,12,24):
     gap=.70 if (y==-2 and x==24) else 1.60
     apertures.append((f'corridor_{x}_{y}',np.array([x-gap/2,y-.15,.02]),np.array([x+gap/2,y+.15,2.2])))
   for x in (6,18):
    for y in (-8,8):
     apertures.append((f'partition_{x}_{y}',np.array([x-.15,y-.8,.02]),np.array([x+.15,y+.8,2.2])))
   for model,visual,_,vmin,vmax in decor:
    for label,amin,amax in apertures:
     self.assertFalse(_aabb_overlap(vmin,vmax,amin,amax),f'{name}: {model}/{visual} intrudes into doorway {label}')
   if name!='nara_door_lab':
    continue
   for door,upper in (('laboratory_access',1.75),('gallery_glass',1.75),('classroom_swing',1.55)):
    model=w.find(f"model[@name='{door}']")
    for q in np.linspace(0.,upper,24):
     for part,lmin,lmax in _leaf_boxes_at_joint(model,float(q)):
      for dmodel,visual,_,vmin,vmax in decor:
       self.assertFalse(_aabb_overlap(lmin,lmax,vmin,vmax),f'{door} q={q:.2f}: {part} sweeps through {dmodel}/{visual}')
