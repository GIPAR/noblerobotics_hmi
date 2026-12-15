import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/smartwheelchair/scripts'))
from nara_object_surfaces import horizontal_patch,table_points,overlapping_table_surfaces,spatial_downsample_xy
from nara_mapping import RGBDMap
class ObjectSurfaceTests(unittest.TestCase):
 def camera(self):
  depth=np.full((120,160),1.2);k=np.array([[80.,0,80],[0,80.,60],[0,0,1]])
  tf=np.diag([1.,-1.,-1.,1.]);tf[2,3]=2.;return depth,k,tf
 def test_recovers_tabletop_from_registered_depth_without_environment_data(self):
  depth,k,tf=self.camera();p=horizontal_patch(depth,k,tf,[0,0,1,1]);self.assertIsNotNone(p)
  self.assertAlmostEqual(p['height_m'],.8);self.assertLessEqual(len(p['points']),400)
  self.assertTrue(np.allclose(np.asarray(p['points'])[:,2],.8))
 def test_wall_floor_nan_and_tiny_patch_are_not_tabletops(self):
  depth,k,tf=self.camera()
  for d,t,bbox in [(depth,np.eye(4),[0,0,1,1]),(depth*2,tf,[0,0,1,1]),(depth*np.nan,tf,[0,0,1,1]),(depth,tf,[.45,.45,.55,.55])]:
   self.assertIsNone(horizontal_patch(d,k,t,bbox))
 def test_slam_anchor_rebases_surface_points(self):
  o={'table_surface_evidence':[{'points':[[1,0,.8],[2,0,.8]],'anchor':{'id':3,'pose':{'x':0.,'y':0.,'yaw':0.}}}]}
  r=table_points(o,{3:{'x':4.,'y':2.,'yaw':np.pi/2}});np.testing.assert_allclose(r,[[4,3,.8],[4,4,.8]])
 def test_same_measured_table_keeps_one_identity_across_visual_label_variants(self):
  depth,k,tf=self.camera();mapping=RGBDMap()
  for stamp,label in enumerate(('mesa','mesa retangular','mesa')):
   rows=mapping.add_proposals([{'label':label,'bbox':[0,0,1,1],'source':'vlm_rgbd_surface'}],depth,k,tf,'vision','map',float(stamp))
   self.assertTrue(rows)
  objects=mapping.snapshot()['objects'];self.assertEqual(len(objects),1)
  self.assertEqual(len(objects[0]['table_surface_evidence']),3)
  self.assertEqual(set(objects[0]['label_aliases']),{'mesa','mesa retangular'})
  self.assertEqual(objects[0]['semantic_status'],'vlm_proposal')
 def test_disjoint_nearby_tabletops_do_not_merge_even_with_the_same_label(self):
  depth,_,tf=self.camera();k=np.array([[200.,0,80],[0,150.,60],[0,0,1.]])
  # Bound each tabletop by measured floor so the two 0.48 m tops shifted by 0.55 m are genuinely disjoint.
  bounded=np.full_like(depth,2.);bounded[20:100,40:120]=1.2
  mapping=RGBDMap()
  for stamp,offset in enumerate((0.,.55)):
   transform=tf.copy();transform[0,3]=offset
   rows=mapping.add_proposals([{'label':'mesa','bbox':[.25,.25,.75,.75],'source':'vlm_rgbd_surface'}],bounded,k,transform,'vision','map',float(stamp))
   self.assertTrue(rows)
  self.assertEqual(len(mapping.snapshot()['objects']),2)
  # Partial-overlap full-frame patches shifted by 0.55 m stay below the 0.45 hull-overlap gate.
  p0=horizontal_patch(depth,k,tf,[.25,.25,.75,.75])
  tf1=tf.copy();tf1[0,3]=.55
  p1=horizontal_patch(depth,k,tf1,[.25,.25,.75,.75])
  self.assertFalse(overlapping_table_surfaces(p0,p1))
 def test_partial_table_views_can_match_despite_centroid_shift_over_sixty_centimetres(self):
  depth,k,tf=self.camera();mapping=RGBDMap()
  for stamp,offset in enumerate((0.,.8)):
   transform=tf.copy();transform[0,3]=offset
   rows=mapping.add_proposals([{'label':'mesa','bbox':[0,0,1,1],'source':'vlm_rgbd_surface'}],depth,k,transform,'vision','map',float(stamp))
   self.assertTrue(rows)
  self.assertEqual(len(mapping.objects),1)
  self.assertEqual(len(mapping.objects[0]['table_surface_evidence']),2)
 def test_table_seed_grows_only_over_the_connected_observed_plane(self):
  depth,k,tf=self.camera();depth[:]=2.
  depth[20:100,40:120]=1.2
  # Another coplanar surface is separated by measured floor pixels.
  depth[20:100,145:]=1.2
  patch=horizontal_patch(depth,k,tf,[.25,.2,.55,.8])
  self.assertIsNotNone(patch)
  points=np.asarray(patch['points'])
  self.assertGreater(np.ptp(points[:,0]),.9)
  self.assertLess(points[:,0].max(),.7)
 def test_surface_association_is_rigid_transform_invariant_and_requires_same_height(self):
  depth,k,tf=self.camera();first=horizontal_patch(depth,k,tf,[0,0,1,1])
  points=np.array(first['points']);angle=.73;c,s=np.cos(angle),np.sin(angle)
  points[:,:2]=points[:,:2]@np.array([[c,s],[-s,c]])+[12.,-7.]
  moved={'points':points.tolist()}
  self.assertTrue(overlapping_table_surfaces(moved,moved))
  higher=points.copy();higher[:,2]+=.15
  self.assertFalse(overlapping_table_surfaces(moved,{'points':higher.tolist()}))
  self.assertFalse(overlapping_table_surfaces(moved,{'points':[[0,0,0]]}))

 def test_horizontal_patch_recovers_stencil_eroded_border_without_attaching_distant_wall(self):
  depth,k,tf=self.camera();depth[:]=2.
  # Tabletop occupies u in [40, 120) -> strided columns 42..117 -> x in [-0.57, +0.555].
  # Without 1-strided-pixel border recovery, normal central differences erode u=42 and u=117,
  # shrinking x to [-0.525, +0.510] (span 1.035 m vs true 1.20 m).
  depth[20:100,40:120]=1.2
  patch=horizontal_patch(depth,k,tf,[.25,.2,.75,.8])
  self.assertIsNotNone(patch)
  pts=np.asarray(patch['points'])
  self.assertLessEqual(pts[:,0].min(),-.54)
  self.assertGreaterEqual(pts[:,0].max(),.525)
  self.assertGreater(np.ptp(pts[:,0]),1.08)
  # Oblique view with a distant vertical wall at the same world height z=0.80 m right
  # next to the far tabletop edge in image space must NOT attach across the depth jump.
  h,w=240,320
  k_oblique=np.array([[220.,0.,160.],[0.,220.,120.],[0.,0.,1.]])
  # Camera at (0, 0, 1.35) looking forward (+X) pitched down 20 deg.
  pitch=np.radians(20.);cp,sp=np.cos(pitch),np.sin(pitch)
  body_to_world=np.array([[cp,0.,sp,0.],[0.,1.,0.,0.],[-sp,0.,cp,1.35],[0.,0.,0.,1.]])
  optical_to_body=np.array([[0.,0.,1.,0.],[-1.,0.,0.,0.],[0.,-1.,0.,0.],[0.,0.,0.,1.]])
  tf_oblique=body_to_world@optical_to_body
  vv,uu=np.mgrid[:h,:w]
  rays_opt=np.stack([(uu-k_oblique[0,2])/k_oblique[0,0],(vv-k_oblique[1,2])/k_oblique[1,1],np.ones_like(uu)],axis=-1)
  rays_world=rays_opt@tf_oblique[:3,:3].T
  # Intersect rays with horizontal plane z=0.80 m for tabletop in x in [1.0, 2.2], y in [-0.6, 0.6].
  with np.errstate(divide='ignore',invalid='ignore'):
   t_top=(0.80-tf_oblique[2,3])/rays_world[:,:,2]
   t_floor=(0.0-tf_oblique[2,3])/rays_world[:,:,2]
   t_wall=(5.0-tf_oblique[0,3])/rays_world[:,:,0]
  hit_top=tf_oblique[:3,3]+t_top[:,:,None]*rays_world
  on_table=(t_top>.3)&(t_top<8.)&(hit_top[:,:,0]>=1.0)&(hit_top[:,:,0]<=2.2)&(np.abs(hit_top[:,:,1])<=.6)
  depth_oblique=np.where(t_floor>0,t_floor,np.inf)
  # Distant wall at x=5.0 m behind the table (contains pixels at z=0.80 m right adjacent to far table edge).
  wall_mask=(t_wall>.3)&(t_wall<8.)&((tf_oblique[2,3]+t_wall*rays_world[:,:,2])>=0.)
  depth_oblique=np.where(wall_mask,np.minimum(depth_oblique,t_wall),depth_oblique)
  depth_oblique=np.where(on_table,t_top,depth_oblique)
  oblique_patch=horizontal_patch(depth_oblique,k_oblique,tf_oblique,[0.,0.,1.,1.])
  self.assertIsNotNone(oblique_patch)
  opts=np.asarray(oblique_patch['points'])
  self.assertLessEqual(len(opts),400)
  self.assertLess(opts[:,0].max(),2.35)
  self.assertGreater(opts[:,0].max(),2.10)
  self.assertLess(opts[:,0].min(),1.08)

 def test_spatial_voxel_downsampling_removes_near_far_density_bias_and_preserves_hull(self):
  # Construct a 2.4 m x 1.2 m tabletop with >10x higher raw density on the near half (x < 0)
  # than the far half (x > 0), both halves covering every 3 cm cell.
  nx,ny=np.meshgrid(np.linspace(-1.2,0.,160),np.linspace(-.6,.6,120))
  fx,fy=np.meshgrid(np.linspace(.02,1.2,42),np.linspace(-.6,.6,42))
  raw=np.vstack([
      np.column_stack((nx.ravel(),ny.ravel(),np.full(nx.size,.8))),
      np.column_stack((fx.ravel(),fy.ravel(),np.full(fx.size,.8))),
  ])
  self.assertLess(float(np.mean(raw[:,0])),-.45)
  sampled=spatial_downsample_xy(raw,cell_size=.03,max_points=400)
  self.assertLessEqual(len(sampled),400)
  self.assertLess(abs(float(np.mean(sampled[:,0]))),.04)
  self.assertLess(abs(float(np.mean(sampled[:,1]))),.04)
  # Outer boundary extent must remain accurate to within half a 3 cm cell on all sides.
  self.assertLess(abs(float(sampled[:,0].min())-(-1.2)),.025)
  self.assertLess(abs(float(sampled[:,0].max())-1.2),.025)
  self.assertLess(abs(float(sampled[:,1].min())-(-.6)),.025)
  self.assertLess(abs(float(sampled[:,1].max())-.6),.025)
